//! Pure Layer 1 zero-dependency WebAssembly 2.0 + SIMD128 Virtual Machine (`hull-wasm-vm`).
//! Domain-neutral, zero OS I/O (`hull_sys` forbidden), zero leaks under `std.testing.allocator`.

const std = @import("std");
const ir = @import("ir.zig");
const eng = @import("engine.zig");
const decode = @import("decode.zig");
const exec = @import("exec.zig");

pub const ValType = ir.ValType;
pub const Value = ir.Value;
pub const FuncType = ir.FuncType;
pub const ExportKind = ir.ExportKind;
pub const Export = ir.Export;
pub const VmError = ir.VmError;
pub const TrapKind = eng.TrapKind;
pub const TrapInfo = eng.TrapInfo;
pub const IndirectTraceFn = ir.IndirectTraceFn;
pub const IndirectTraceHook = ir.IndirectTraceHook;
pub const SimdOp = ir.S;
pub const page_size = ir.page_size;

pub const Module = struct {
    inner: ir.Module,

    pub fn parse(gpa: std.mem.Allocator, wasm_bytes: []const u8) VmError!Module {
        return .{ .inner = try decode.decodeModule(gpa, wasm_bytes) };
    }

    pub fn deinit(self: *Module, gpa: std.mem.Allocator) void {
        self.inner.deinit(gpa);
    }

    pub fn findExportFunc(self: *const Module, name: []const u8) VmError!u32 {
        return self.inner.findExportFunc(name);
    }

    pub fn exportFuncType(self: *const Module, name: []const u8) VmError!FuncType {
        const idx = try self.inner.findExportFunc(name);
        return self.inner.types[self.inner.funcs[idx].type_idx];
    }

    /// Number of decoded `v128` instructions in an exported function; only `op` if it is set.
    pub fn countSimd(self: *const Module, name: []const u8, op: ?SimdOp) VmError!usize {
        var count: usize = 0;
        for (self.inner.funcs[try self.inner.findExportFunc(name)].insts) |inst| {
            const is_op = inst.op >= ir.code.simd_base and inst.op < ir.code.br_base;
            const is_mem = inst.op >= ir.code.mem(.v128_load, .reg) and inst.op <= ir.code.mem(.v128_store, .chk);
            count += @intFromBool(if (op) |want| inst.op == ir.code.simd(want) else is_op or is_mem);
        }
        return count;
    }

    pub fn memoryMinPages(self: *const Module) u32 {
        return self.inner.memory_min_pages;
    }

    pub fn exports(self: *const Module) []const Export {
        return self.inner.exports;
    }

    pub fn funcName(self: *const Module, idx: u32) ?[]const u8 {
        return self.inner.funcName(idx);
    }
};

pub const Instance = struct {
    inner: exec.Instance,

    pub fn init(gpa: std.mem.Allocator, mod: *const Module) VmError!Instance {
        return .{ .inner = try exec.Instance.init(gpa, &mod.inner) };
    }

    pub fn initWithMinPages(gpa: std.mem.Allocator, mod: *const Module, min_pages: u32) VmError!Instance {
        return .{ .inner = try exec.Instance.initWithMinPages(gpa, &mod.inner, min_pages) };
    }

    pub fn deinit(self: *Instance) void {
        self.inner.deinit();
    }

    pub fn call(self: *Instance, name: []const u8, args: []const Value) VmError!?Value {
        return self.inner.call(name, args);
    }

    pub fn lastTrap(self: *const Instance) ?TrapInfo {
        return self.inner.last_trap;
    }

    pub fn setIndirectTrace(self: *Instance, hook: ?IndirectTraceHook) void {
        self.inner.indirect_trace = hook;
    }

    pub fn setGlobalReadMask(self: *Instance, mask: ?[]bool) void {
        self.inner.global_read_mask = mask;
    }

    pub fn globalsSliceConst(self: *const Instance) []const [16]u8 {
        return self.inner.globals;
    }

    pub fn memorySlice(self: *Instance) []u8 {
        return self.inner.memory;
    }

    pub fn memorySliceConst(self: *const Instance) []const u8 {
        return self.inner.memory;
    }

    /// Restores memory, data segments, and globals to their post-instantiation state.
    pub fn resetState(self: *Instance) VmError!void {
        return self.inner.resetState();
    }

    /// Computes canonical 64-bit FNV-1a hash over `memory[offset .. offset+len]`.
    pub fn fnv1aHash(self: *const Instance, offset: usize, len: usize) VmError!u64 {
        const mem = self.inner.memory;
        const end = std.math.add(usize, offset, len) catch return error.MemoryOutOfBounds;
        if (end > mem.len) return error.MemoryOutOfBounds;
        var h: u64 = 0xcbf29ce484222325;
        for (mem[offset..end]) |b| {
            h ^= b;
            h *%= 0x00000100000001B3;
        }
        return h;
    }

    /// Computes SHA-256 digest over `memory[offset .. offset+len]`.
    pub fn sha256Hash(self: *const Instance, offset: usize, len: usize) VmError![32]u8 {
        const mem = self.inner.memory;
        const end = std.math.add(usize, offset, len) catch return error.MemoryOutOfBounds;
        if (end > mem.len) return error.MemoryOutOfBounds;
        var digest: [32]u8 = undefined;
        std.crypto.hash.sha2.Sha256.hash(mem[offset..end], &digest, .{});
        return digest;
    }

    pub fn sha256Hex(self: *const Instance, offset: usize, len: usize) VmError![64]u8 {
        const d = try self.sha256Hash(offset, len);
        return std.fmt.bytesToHex(d, .lower);
    }
};

test {
    _ = @import("tests_simd.zig");
    _ = @import("tests_wasm_vm.zig");
    _ = @import("tests_trap_info.zig");
    _ = @import("tests_lowering.zig");
    _ = @import("tests_robustness.zig");
}
