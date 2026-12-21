//! Pure Layer 1 multi-function Slab Core -> Linux x86-64 ELF64 compiler.
//! System V AMD64 ABI (RDI, RSI, RDX, RCX, R8, R9 args; RAX return; RBP stack frames).
//! Supports `fn`, `let`/`mut`, `=`/`+=`/`-=`, `if`/`else if`/`else`, `while`, `return`,
//! recursive `CALL rel32`, 1-instruction `byte_at`/`byte_set` (`MOVZX`/`MOV byte`),
//! 1-instruction scaled 64-bit `i64_at`/`i64_set` (`MOVQ` scale-8), `.rodata` `const_slice`,
//! CLI `argv[1]` file I/O (`SYS_open`/`SYS_read`/`SYS_close`), `SYS_mmap`, and `SYS_write`.
//! Zero LLVM, zero clang, zero linker, zero `slab_sys`.

const std = @import("std");
const slab_syntax = @import("hull_syntax");
const enc = @import("x64_enc.zig");
const elf64 = @import("elf64_enc.zig");
const rt = @import("core_x64_runtime.zig");
const expr = @import("core_x64_expr.zig");

const lexer = slab_syntax.lexer;
const Tag = lexer.Tag;
const Label = enc.Label;
const Assembler = enc.Assembler;
const ARG_REGS = rt.ARG_REGS;

pub const CoreCall = struct {
    fn_name: []const u8,
    args: []const i64 = &.{},
    /// Optional read-only byte slice embedded in `.rodata`, passed as `(ptr, len)` in `(RDI, RSI)`.
    const_slice: ?[]const u8 = null,
    /// Optional writable anonymous RW output buffer size (allocated via Linux `SYS_mmap` = 9),
    /// passed as `out_ptr` in `RDX` (or `RDI` without `const_slice`/`read_cli_file`).
    out_buf_size: usize = 0,
    /// When true (requires `out_buf_size > 0`), writes `out_buf[0..out_len]` to stdout via `SYS_write` loop.
    print_out_buf: bool = false,
    /// When true, reads `argv[1]` from Linux `_start` stack via `SYS_open`/`SYS_read`/`SYS_close`
    /// into an `SYS_mmap` input buffer and passes `(in_ptr, bytes_read)` in `(RDI, RSI)`.
    read_cli_file: bool = false,
    /// Input buffer capacity in bytes when `read_cli_file` is true (0 -> `DEFAULT_CLI_IN_BUF_SIZE`).
    in_buf_size: usize = 0,
};

pub const CoreEmitOptions = struct {
    calls: []const CoreCall = &.{},
};

pub const CompileError = enc.EncodeError || elf64.EmitError || error{
    SyntaxError, DuplicateFunction, InvalidInteger, UnknownFunction,
    ArityMismatch, UndefinedVariable, TooManyArguments, TooManyLocals,
    EmptyModule, MissingOutputBuffer, ConflictingInputMode,
};

pub const MAX_LOCALS: usize = 2048;

pub const FnInfo = struct { name: []const u8, params_pos: usize, arity: usize, body_pos: usize, label: Label };

/// Parses multi-function Slab Core source and compiles directly to a standalone
/// Linux x86-64 static ELF64 executable binary.
pub fn compileCoreToX64Elf(gpa: std.mem.Allocator, source: []const u8, opts: CoreEmitOptions) CompileError![]u8 {
    var tokens = try lexer.lex(gpa, source);
    defer tokens.deinit(gpa);
    var a = Assembler.init(gpa);
    defer a.deinit();
    var funcs: std.ArrayList(FnInfo) = .empty;
    defer funcs.deinit(gpa);

    var c: Compiler = .{
        .gpa = gpa, .source = source, .tokens = &tokens,
        .tags = tokens.items(.tag), .starts = tokens.items(.start), .a = &a, .funcs = &funcs,
    };
    try c.prescanFunctions();
    if (funcs.items.len == 0) return error.EmptyModule;

    const default_calls = [_]CoreCall{.{ .fn_name = "main" }};
    const calls = if (opts.calls.len > 0) opts.calls else &default_calls;

    var need_write_i64 = false;
    var need_mmap = false;
    var need_write_buf = false;
    var need_read_cli_file = false;
    var rodata_cap: usize = 0;
    for (calls) |cs| {
        const fi = c.findFunc(cs.fn_name) orelse return error.UnknownFunction;
        if (cs.read_cli_file and cs.const_slice != null) return error.ConflictingInputMode;
        if (cs.print_out_buf and cs.out_buf_size == 0) return error.MissingOutputBuffer;
        const has_in_slice = cs.read_cli_file or cs.const_slice != null;
        const total_args = cs.args.len +
            @as(usize, if (has_in_slice) 2 else 0) +
            @as(usize, if (cs.out_buf_size > 0) 1 else 0);
        if (total_args != funcs.items[fi].arity) return error.ArityMismatch;
        if (total_args > ARG_REGS.len) return error.TooManyArguments;
        if (cs.const_slice) |sl| rodata_cap += sl.len + 8;
        if (cs.read_cli_file) {
            need_read_cli_file = true;
            need_mmap = true;
        }
        if (cs.out_buf_size > 0) need_mmap = true;
        if (cs.print_out_buf) need_write_buf = true else need_write_i64 = true;
    }

    var rodata: std.ArrayList(u8) = .empty;
    defer rodata.deinit(gpa);
    if (rodata_cap > 0) try rodata.ensureTotalCapacity(gpa, rodata_cap);

    const rt_labels: rt.RuntimeLabels = .{
        .write_i64 = if (need_write_i64) try a.newLabel() else null,
        .mmap = if (need_mmap) try a.newLabel() else null,
        .write_buf = if (need_write_buf) try a.newLabel() else null,
        .read_cli_file = if (need_read_cli_file) try a.newLabel() else null,
    };

    if (need_read_cli_file) {
        try a.movLoadDisp(.r14, .rsp, 0); // argc = QWORD PTR [rsp]
        try a.movLoadDisp(.r15, .rsp, 16); // argv[1] = QWORD PTR [rsp + 16]
    }
    try a.pushReg(.rbp);
    try a.movReg(.rbp, .rsp);
    try a.subRsp(8);
    for (calls) |cs| {
        const fi = c.findFunc(cs.fn_name).?;
        const slice_off: ?u32 = if (cs.const_slice) |sl| blk: {
            const rem = rodata.items.len % 8;
            if (rem != 0) try rodata.appendNTimes(gpa, 0, 8 - rem);
            if (rodata.items.len > std.math.maxInt(u32)) return error.OffsetOutOfRange;
            const off: u32 = @intCast(rodata.items.len);
            try rodata.appendSlice(gpa, sl);
            break :blk off;
        } else null;
        try rt.emitEntryCall(&a, cs, funcs.items[fi].label, slice_off, rt_labels);
    }
    try a.movImm32(.rax, rt.SYS_EXIT);
    try a.xorReg32(.rdi, .rdi);
    try a.syscall();

    for (funcs.items) |fi| try c.emitFunction(fi);
    try rt.emitHelpers(&a, rt_labels);
    try a.patchBranches();
    if (a.rodata_fixups.items.len > 0) {
        if (rodata.items.len == 0) try rodata.append(gpa, 0);
        const layout = try elf64.computeLayout(a.code.items.len, rodata.items.len, 0);
        try a.patchRodataRefs(layout.text_vaddr, layout.rodata_vaddr);
    }
    return elf64.emitElf64Executable(gpa, a.code.items, rodata.items, 0);
}

pub const Compiler = struct {
    gpa: std.mem.Allocator, source: []const u8, tokens: *const lexer.TokenList,
    tags: []const Tag, starts: []const u32, pos: usize = 0, a: *Assembler,
    funcs: *std.ArrayList(FnInfo), locals: std.ArrayList([]const u8) = .empty,
    epilogue: Label = .{ .id = 0 }, eval_depth: u32 = 0,

    pub fn skip(self: *Compiler) Tag {
        while (self.pos < self.tags.len and self.tags[self.pos] == .comment) : (self.pos += 1) {}
        return self.peek();
    }
    fn nextNonComment(self: *const Compiler, start: usize) usize {
        var k = start;
        while (k < self.tags.len and self.tags[k] == .comment) : (k += 1) {}
        return k;
    }
    pub fn peek(self: *const Compiler) Tag { return if (self.pos < self.tags.len) self.tags[self.pos] else .eof; }
    fn peekAt(self: *const Compiler, off: usize) Tag { return if (self.pos + off < self.tags.len) self.tags[self.pos + off] else .eof; }
    pub fn slice(self: *const Compiler, idx: usize) []const u8 { return lexer.sliceOf(self.source, self.tokens, idx); }
    fn isWord(self: *const Compiler, w: []const u8) bool { return self.peek() == .ident and std.mem.eql(u8, self.slice(self.pos), w); }
    pub fn isPercent(self: *const Compiler) bool { return self.peek() == .percent or (self.peek() == .invalid and self.starts[self.pos] < self.source.len and self.source[self.starts[self.pos]] == '%'); }
    pub fn isShift(self: *const Compiler, t: Tag) bool { return self.pos + 1 < self.tags.len and self.tags[self.pos] == t and self.tags[self.pos + 1] == t and self.starts[self.pos + 1] == self.starts[self.pos] + 1; }
    pub fn expect(self: *Compiler, tag: Tag) CompileError!void { if (self.skip() != tag) return error.SyntaxError; self.pos += 1; }
    pub fn findFunc(self: *const Compiler, name: []const u8) ?usize {
        for (self.funcs.items, 0..) |f, i| if (std.mem.eql(u8, f.name, name)) return i;
        return null;
    }
    pub fn findLocalOff(self: *const Compiler, name: []const u8) ?i32 {
        for (self.locals.items, 0..) |n, i| if (std.mem.eql(u8, n, name)) return -@as(i32, @intCast((i + 1) * 8));
        return null;
    }
    fn addLocal(self: *Compiler, name: []const u8) CompileError!void {
        if (self.findLocalOff(name) != null) return;
        if (self.locals.items.len >= MAX_LOCALS) return error.TooManyLocals;
        try self.locals.append(self.gpa, name);
    }
    fn skipType(self: *Compiler) CompileError!void {
        if (self.skip() == .kw_mut) self.pos += 1;
        if (self.skip() != .ident) return error.SyntaxError;
        self.pos += 1;
    }
    pub fn emitSetBool(self: *Compiler, cc: enc.Cond) CompileError!void {
        try self.a.setcc(cc, .rax);
        try self.a.movzxByteReg(.rax, .rax);
    }

    pub fn tryConsumeSimpleLocal(self: *Compiler, follow: Tag) CompileError!?i32 {
        if (self.skip() != .ident) return null;
        const next_idx = self.nextNonComment(self.pos + 1);
        if (next_idx >= self.tags.len or self.tags[next_idx] != follow) return null;
        const off = self.findLocalOff(self.slice(self.pos)) orelse return error.UndefinedVariable;
        self.pos = next_idx + 1;
        return off;
    }

    fn parseParams(self: *Compiler, record: bool) CompileError!usize {
        var arity: usize = 0;
        while (self.skip() != .r_paren and self.peek() != .eof) {
            if (self.peek() == .kw_mut) self.pos += 1;
            if (self.skip() != .ident) return error.SyntaxError;
            if (record) {
                const pname = self.slice(self.pos);
                if (self.findLocalOff(pname) != null) return error.SyntaxError;
                try self.addLocal(pname);
            }
            self.pos += 1;
            if (self.skip() == .colon) { self.pos += 1; try self.skipType(); }
            arity += 1;
            if (self.skip() == .comma) self.pos += 1 else break;
        }
        try self.expect(.r_paren);
        return arity;
    }

    fn prescanFunctions(self: *Compiler) CompileError!void {
        self.pos = 0;
        while (self.skip() != .eof) {
            if (self.peek() == .kw_pub) self.pos += 1;
            if (self.skip() != .ident or !self.isWord("fn")) return error.SyntaxError;
            self.pos += 1;
            if (self.skip() != .ident) return error.SyntaxError;
            const name = self.slice(self.pos);
            if (self.findFunc(name) != null) return error.DuplicateFunction;
            self.pos += 1;
            try self.expect(.l_paren);
            const params_pos = self.pos;
            const arity = try self.parseParams(false);
            if (arity > ARG_REGS.len) return error.TooManyArguments;
            if (self.skip() == .arrow) { self.pos += 1; try self.skipType(); }
            if (self.skip() != .l_brace) return error.SyntaxError;
            const body_pos = self.pos;
            var depth: usize = 0;
            while (self.pos < self.tags.len) : (self.pos += 1) {
                if (self.tags[self.pos] == .l_brace) depth += 1 else if (self.tags[self.pos] == .r_brace) {
                    depth -= 1; if (depth == 0) { self.pos += 1; break; }
                }
            }
            if (depth != 0) return error.SyntaxError;
            try self.funcs.append(self.gpa, .{ .name = name, .params_pos = params_pos, .arity = arity, .body_pos = body_pos, .label = try self.a.newLabel() });
        }
    }

    fn emitFunction(self: *Compiler, fi: FnInfo) CompileError!void {
        self.locals = .empty;
        defer self.locals.deinit(self.gpa);
        self.eval_depth = 0;
        self.pos = fi.params_pos;
        _ = try self.parseParams(true);

        var scan = fi.body_pos;
        var depth: usize = 0;
        while (scan < self.tags.len) : (scan += 1) {
            if (self.tags[scan] == .l_brace) depth += 1 else if (self.tags[scan] == .r_brace) {
                depth -= 1; if (depth == 0) break;
            } else if (self.tags[scan] == .kw_let) {
                var k = scan + 1;
                while (k < self.tags.len and (self.tags[k] == .comment or self.tags[k] == .kw_mut)) : (k += 1) {}
                if (k < self.tags.len and self.tags[k] == .ident) try self.addLocal(self.slice(k));
            }
        }

        const frame_bytes: u64 = elf64.alignUp(@as(u64, self.locals.items.len) * 8, 16);
        self.a.bind(fi.label);
        self.epilogue = try self.a.newLabel();
        try self.a.pushReg(.rbp);
        try self.a.movReg(.rbp, .rsp);
        try self.a.subRsp(frame_bytes);
        for (0..fi.arity) |i| try self.a.movStoreDisp(.rbp, -@as(i32, @intCast((i + 1) * 8)), ARG_REGS[i]);
        self.pos = fi.body_pos;
        try self.emitBlock();
        std.debug.assert(self.eval_depth == 0);
        try self.a.xorReg32(.rax, .rax);
        self.a.bind(self.epilogue);
        try self.a.addRsp(frame_bytes);
        try self.a.popReg(.rbp);
        try self.a.ret();
    }

    fn emitBlock(self: *Compiler) CompileError!void {
        try self.expect(.l_brace);
        while (self.skip() != .r_brace and self.peek() != .eof) try self.emitStmt();
        try self.expect(.r_brace);
    }

    fn emitStmt(self: *Compiler) CompileError!void {
        switch (self.skip()) {
            .kw_let => {
                self.pos += 1;
                if (self.skip() == .kw_mut) self.pos += 1;
                if (self.skip() != .ident) return error.SyntaxError;
                const off = self.findLocalOff(self.slice(self.pos)) orelse return error.UndefinedVariable;
                self.pos += 1;
                if (self.skip() == .colon) { self.pos += 1; try self.skipType(); }
                try self.expect(.eq);
                try expr.emitPrec(self, 1);
                try self.a.movStoreDisp(.rbp, off, .rax);
            },
            .kw_if => try self.emitIf(),
            .kw_return => { self.pos += 1; try expr.emitPrec(self, 1); try self.a.jmp(self.epilogue); },
            .ident => {
                if (self.isWord("while")) {
                    self.pos += 1;
                    const l_cond = try self.a.newLabel();
                    const l_done = try self.a.newLabel();
                    self.a.bind(l_cond);
                    try expr.emitPrec(self, 1);
                    try self.a.cmpImm32(.rax, 0);
                    try self.a.je(l_done);
                    try self.emitBlock();
                    try self.a.jmp(l_cond);
                    self.a.bind(l_done);
                    return;
                }
                const next = self.peekAt(1);
                if (next == .eq or next == .plus_eq or next == .minus_eq) {
                    const off = self.findLocalOff(self.slice(self.pos)) orelse return error.UndefinedVariable;
                    self.pos += 2;
                    try expr.emitPrec(self, 1);
                    if (next != .eq) {
                        try self.a.movLoadDisp(.rcx, .rbp, off);
                        if (next == .plus_eq) try self.a.addReg(.rcx, .rax) else try self.a.subReg(.rcx, .rax);
                        try self.a.movStoreDisp(.rbp, off, .rcx);
                    } else try self.a.movStoreDisp(.rbp, off, .rax);
                    return;
                }
                try expr.emitPrec(self, 1);
            },
            else => return error.SyntaxError,
        }
    }

    fn emitIf(self: *Compiler) CompileError!void {
        self.pos += 1;
        const l_else = try self.a.newLabel();
        const l_end = try self.a.newLabel();
        try expr.emitPrec(self, 1);
        try self.a.cmpImm32(.rax, 0);
        try self.a.je(l_else);
        try self.emitBlock();
        if (self.skip() == .kw_else) {
            try self.a.jmp(l_end);
            self.a.bind(l_else);
            self.pos += 1;
            if (self.skip() == .kw_if) try self.emitIf() else try self.emitBlock();
            self.a.bind(l_end);
        } else self.a.bind(l_else);
    }
};
