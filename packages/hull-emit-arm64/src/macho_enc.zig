//! Pure Layer 1 macOS ARM64 (`CPU_TYPE_ARM64`, `MH_EXECUTE`) 64-bit Mach-O executable emitter.
//! Zero external dependencies, zero LLVM, zero C compiler, zero linker.
//! Emits 16 KB page-aligned `__PAGEZERO`, `__TEXT` (`__text` + `__const`), and `__LINKEDIT`
//! segments with `LC_MAIN`, `LC_LOAD_DYLINKER`, `LC_BUILD_VERSION`, `LC_SYMTAB`, and
//! `LC_DYSYMTAB` (zero `LC_LOAD_DYLIB` — zero dynamic library dependencies, pure kernel
//! `SVC #0x80` syscalls) ready for `codesign -f -s -` and native Apple Silicon execution.

const std = @import("std");

pub const PAGE_SIZE: u64 = 0x4000; // 16 KB Apple Silicon page size
pub const TEXT_VMADDR: u64 = 0x0000_0001_0000_0000; // 4 GiB above __PAGEZERO
pub const TEXT_FILE_OFFSET: u32 = 0x400; // 1024 bytes: leaves room for codesign LC_CODE_SIGNATURE

pub const MH_MAGIC_64: u32 = 0xFEED_FACF;
pub const CPU_TYPE_ARM64: u32 = 0x0100_000C;
pub const CPU_SUBTYPE_ARM64_ALL: u32 = 0x0000_0000;
pub const MH_EXECUTE: u32 = 0x2;
pub const MH_FLAGS_PIE_DYLD: u32 = 0x0020_0085; // NOUNDEFS | DYLDLINK | TWOLEVEL | PIE

pub const LC_SEGMENT_64: u32 = 0x19;
pub const LC_SYMTAB: u32 = 0x02;
pub const LC_DYSYMTAB: u32 = 0x0B;
pub const LC_LOAD_DYLINKER: u32 = 0x0E;
pub const LC_BUILD_VERSION: u32 = 0x32;
pub const LC_MAIN: u32 = 0x8000_0028;

pub const VM_PROT_NONE: u32 = 0x0;
pub const VM_PROT_READ: u32 = 0x1;
pub const VM_PROT_EXEC: u32 = 0x4;
pub const VM_PROT_RX: u32 = VM_PROT_READ | VM_PROT_EXEC;

pub const S_REGULAR: u32 = 0x0000_0000;
pub const S_ATTR_TEXT: u32 = 0x8000_0400; // PURE_INSTRUCTIONS | SOME_INSTRUCTIONS

pub const PLATFORM_MACOS: u32 = 1;
pub const MACOS_14_0: u32 = 0x000E_0000;

pub const DYLINKER_PATH = "/usr/lib/dyld";

pub const EmitError = error{
    OutOfMemory,
    EmptyCodeSection,
    InvalidEntryOffset,
    HeaderOverflow,
};

pub const Layout = struct {
    text_off: u32,
    text_size: u32,
    const_off: u32,
    const_size: u32,
    text_seg_size: u64,
    linkedit_off: u64,
    linkedit_size: u64,
    entry_file_off: u64,
    total_size: usize,
};

pub fn alignUp(val: u64, alignment: u64) u64 {
    return (val + alignment - 1) & ~(alignment - 1);
}

pub fn computeLayout(text_len: usize, const_len: usize, entry_rel_off: u32) EmitError!Layout {
    if (text_len == 0) return error.EmptyCodeSection;
    if (entry_rel_off >= text_len or (entry_rel_off & 3) != 0) return error.InvalidEntryOffset;

    const text_off: u32 = TEXT_FILE_OFFSET;
    const const_off: u32 = @intCast(alignUp(@as(u64, text_off) + text_len, 8));
    const text_end: u64 = @as(u64, const_off) + const_len;
    const text_seg_size: u64 = alignUp(text_end, PAGE_SIZE);
    const linkedit_size: u64 = 16; // Minimal non-empty __LINKEDIT tail for symtab & codesign

    return .{
        .text_off = text_off,
        .text_size = @intCast(text_len),
        .const_off = const_off,
        .const_size = @intCast(const_len),
        .text_seg_size = text_seg_size,
        .linkedit_off = text_seg_size,
        .linkedit_size = linkedit_size,
        .entry_file_off = @as(u64, text_off) + entry_rel_off,
        .total_size = @intCast(text_seg_size + linkedit_size),
    };
}

/// Emits a complete, spec-valid 64-bit macOS ARM64 Mach-O executable binary.
/// `text_bytes` is placed at `__TEXT,__text` (offset `TEXT_FILE_OFFSET`).
/// `const_bytes` is placed immediately after `__text`, 8-byte aligned, in `__TEXT,__const`.
/// Caller owns the returned slice and must free it with `gpa.free`.
pub fn emitMachOExecutable(
    gpa: std.mem.Allocator,
    text_bytes: []const u8,
    const_bytes: []const u8,
    entry_rel_off: u32,
) EmitError![]u8 {
    const layout = try computeLayout(text_bytes.len, const_bytes.len, entry_rel_off);

    // Precompute load command sizes (all multiples of 8 bytes)
    const seg_pagezero_sz: u32 = 72;
    const n_text_sects: u32 = if (const_bytes.len > 0) 2 else 1;
    const seg_text_sz: u32 = 72 + n_text_sects * 80;
    const seg_linkedit_sz: u32 = 72;
    const symtab_sz: u32 = 24;
    const dysymtab_sz: u32 = 80;
    const dylinker_sz: u32 = @intCast(alignUp(12 + DYLINKER_PATH.len + 1, 8));
    const build_ver_sz: u32 = 24;
    const main_sz: u32 = 24;

    const ncmds: u32 = 8;
    const sizeofcmds: u32 = seg_pagezero_sz + seg_text_sz + seg_linkedit_sz +
        symtab_sz + dysymtab_sz + dylinker_sz + build_ver_sz + main_sz;

    if (32 + sizeofcmds + 64 > TEXT_FILE_OFFSET) return error.HeaderOverflow;

    const out = try gpa.alloc(u8, layout.total_size);
    @memset(out, 0);
    errdefer gpa.free(out);

    var w: Writer = .{ .buf = out };

    // 1. mach_header_64 (32 bytes)
    w.u32le(MH_MAGIC_64);
    w.u32le(CPU_TYPE_ARM64);
    w.u32le(CPU_SUBTYPE_ARM64_ALL);
    w.u32le(MH_EXECUTE);
    w.u32le(ncmds);
    w.u32le(sizeofcmds);
    w.u32le(MH_FLAGS_PIE_DYLD);
    w.u32le(0); // reserved

    // 2. LC_SEGMENT_64 __PAGEZERO
    writeSegment64(&w, "__PAGEZERO", 0, TEXT_VMADDR, 0, 0, VM_PROT_NONE, VM_PROT_NONE, 0);

    // 3. LC_SEGMENT_64 __TEXT (+ __text and optional __const sections)
    writeSegment64(&w, "__TEXT", TEXT_VMADDR, layout.text_seg_size, 0, layout.text_seg_size, VM_PROT_RX, VM_PROT_RX, n_text_sects);
    writeSection64(&w, "__text", "__TEXT", TEXT_VMADDR + layout.text_off, layout.text_size, layout.text_off, 2, S_ATTR_TEXT);
    if (const_bytes.len > 0) {
        writeSection64(&w, "__const", "__TEXT", TEXT_VMADDR + layout.const_off, layout.const_size, layout.const_off, 3, S_REGULAR);
    }

    // 4. LC_SEGMENT_64 __LINKEDIT
    writeSegment64(
        &w,
        "__LINKEDIT",
        TEXT_VMADDR + layout.text_seg_size,
        PAGE_SIZE,
        layout.linkedit_off,
        layout.linkedit_size,
        VM_PROT_READ,
        VM_PROT_READ,
        0,
    );

    // 5. LC_SYMTAB (0 symbols, minimal 4-byte null string table in __LINKEDIT)
    w.u32le(LC_SYMTAB);
    w.u32le(symtab_sz);
    w.u32le(@intCast(layout.linkedit_off));
    w.u32le(0);
    w.u32le(@intCast(layout.linkedit_off));
    w.u32le(4);

    // 6. LC_DYSYMTAB (all zero counts)
    w.u32le(LC_DYSYMTAB);
    w.u32le(dysymtab_sz);
    w.skip(dysymtab_sz - 8);

    // 7. LC_LOAD_DYLINKER (/usr/lib/dyld)
    w.u32le(LC_LOAD_DYLINKER);
    w.u32le(dylinker_sz);
    w.u32le(12);
    w.paddedStr(DYLINKER_PATH, dylinker_sz - 12);

    // 8. LC_BUILD_VERSION (macOS 14.0)
    w.u32le(LC_BUILD_VERSION);
    w.u32le(build_ver_sz);
    w.u32le(PLATFORM_MACOS);
    w.u32le(MACOS_14_0);
    w.u32le(MACOS_14_0);
    w.u32le(0);

    // 9. LC_MAIN (entryoff relative to __TEXT)
    w.u32le(LC_MAIN);
    w.u32le(main_sz);
    w.u64le(layout.entry_file_off);
    w.u64le(0);

    std.debug.assert(w.pos == 32 + sizeofcmds);

    // Copy __text and __const payloads into __TEXT segment
    @memcpy(out[layout.text_off..][0..text_bytes.len], text_bytes);
    if (const_bytes.len > 0) {
        @memcpy(out[layout.const_off..][0..const_bytes.len], const_bytes);
    }

    return out;
}

const Writer = struct {
    buf: []u8,
    pos: usize = 0,

    fn u32le(self: *Writer, v: u32) void {
        std.mem.writeInt(u32, self.buf[self.pos..][0..4], v, .little);
        self.pos += 4;
    }

    fn u64le(self: *Writer, v: u64) void {
        std.mem.writeInt(u64, self.buf[self.pos..][0..8], v, .little);
        self.pos += 8;
    }

    fn fixedName16(self: *Writer, name: []const u8) void {
        const n = @min(name.len, 16);
        @memcpy(self.buf[self.pos..][0..n], name[0..n]);
        self.pos += 16;
    }

    fn paddedStr(self: *Writer, s: []const u8, field_len: usize) void {
        @memcpy(self.buf[self.pos..][0..s.len], s);
        self.pos += field_len;
    }

    fn skip(self: *Writer, n: usize) void {
        self.pos += n;
    }
};

fn writeSegment64(
    w: *Writer,
    name: []const u8,
    vmaddr: u64,
    vmsize: u64,
    fileoff: u64,
    filesize: u64,
    maxprot: u32,
    initprot: u32,
    nsects: u32,
) void {
    w.u32le(LC_SEGMENT_64);
    w.u32le(72 + nsects * 80);
    w.fixedName16(name);
    w.u64le(vmaddr);
    w.u64le(vmsize);
    w.u64le(fileoff);
    w.u64le(filesize);
    w.u32le(maxprot);
    w.u32le(initprot);
    w.u32le(nsects);
    w.u32le(0);
}

fn writeSection64(
    w: *Writer,
    sectname: []const u8,
    segname: []const u8,
    addr: u64,
    size: u64,
    offset: u32,
    align_pow2: u32,
    flags: u32,
) void {
    w.fixedName16(sectname);
    w.fixedName16(segname);
    w.u64le(addr);
    w.u64le(size);
    w.u32le(offset);
    w.u32le(align_pow2);
    w.u32le(0); // reloff
    w.u32le(0); // nreloc
    w.u32le(flags);
    w.u32le(0); // reserved1
    w.u32le(0); // reserved2
    w.u32le(0); // reserved3
}
