//! Pure Layer 1 Linux x86-64 (`EM_X86_64`, `ET_EXEC`) 64-bit static ELF64 executable emitter.
//! Zero external dependencies, zero LLVM, zero C compiler, zero linker.
//! Emits a deterministic, `< 5 KB` spec-valid ELF64 binary with:
//! - 64-byte `Elf64_Ehdr`
//! - 2x 56-byte `Elf64_Phdr` (`PT_LOAD` `PF_R|PF_X` for `.text`, `PT_LOAD` `PF_R` for `.rodata`)
//! - 4x 64-byte `Elf64_Shdr` (`NULL`, `.text`, `.rodata`, `.shstrtab`) so `objdump -d` & `file`
//!   disassemble and inspect cleanly.

const std = @import("std");

pub const PAGE_SIZE: u64 = 0x1000; // 4 KB x86-64 page size
pub const VADDR_BASE: u64 = 0x0040_0000;

pub const EHDR_SIZE: u16 = 64;
pub const PHDR_SIZE: u16 = 56;
pub const SHDR_SIZE: u16 = 64;
pub const PHNUM: u16 = 2;
pub const SHNUM: u16 = 4; // NULL, .text, .rodata, .shstrtab
pub const SHSTRNDX: u16 = 3;

pub const TEXT_FILE_OFFSET: u64 = 0xC0; // 64 (Ehdr) + 112 (2*Phdr) = 176 -> 16-byte aligned to 192

pub const ELFCLASS64: u8 = 2;
pub const ELFDATA2LSB: u8 = 1;
pub const EV_CURRENT: u8 = 1;
pub const ELFOSABI_NONE: u8 = 0;

pub const ET_EXEC: u16 = 2;
pub const EM_X86_64: u16 = 62;

pub const PT_LOAD: u32 = 1;
pub const PF_X: u32 = 1;
pub const PF_W: u32 = 2;
pub const PF_R: u32 = 4;
pub const PF_RX: u32 = PF_R | PF_X;

pub const SHT_NULL: u32 = 0;
pub const SHT_PROGBITS: u32 = 1;
pub const SHT_STRTAB: u32 = 3;

pub const SHF_ALLOC: u64 = 0x2;
pub const SHF_EXECINSTR: u64 = 0x4;

pub const SHSTRTAB = "\x00.text\x00.rodata\x00.shstrtab\x00";
const SHNAME_TEXT: u32 = 1;
const SHNAME_RODATA: u32 = 7;
const SHNAME_SHSTRTAB: u32 = 15;

pub const MAX_USER_VADDR: u64 = 0x0000_8000_0000_0000; // Canonical x86-64 user-mode ceiling

pub const EmitError = error{
    OutOfMemory,
    EmptyCodeSection,
    InvalidEntryOffset,
    SectionTooLarge,
};

pub const Layout = struct {
    text_off: u64,
    text_size: u64,
    text_vaddr: u64,
    rodata_off: u64,
    rodata_size: u64,
    rodata_vaddr: u64,
    shstrtab_off: u64,
    shdr_off: u64,
    entry_vaddr: u64,
    total_size: usize,
};

pub fn alignUp(val: u64, alignment: u64) u64 {
    std.debug.assert(alignment != 0 and (alignment & (alignment - 1)) == 0);
    return (val + alignment - 1) & ~(alignment - 1);
}

pub fn alignUpChecked(val: u64, alignment: u64) EmitError!u64 {
    std.debug.assert(alignment != 0 and (alignment & (alignment - 1)) == 0);
    const bumped = std.math.add(u64, val, alignment - 1) catch return error.SectionTooLarge;
    return bumped & ~(alignment - 1);
}

/// Computes exact file offsets and virtual addresses for `.text` (`PF_R|PF_X`) and `.rodata` (`PF_R`).
/// Keeps `.rodata` on a separate virtual page while maintaining `p_vaddr % PAGE_SIZE == p_offset % PAGE_SIZE`
/// and compact file layout (no 4 KB zero padding gap between `.text` and `.rodata`).
pub fn computeLayout(text_len: usize, rodata_len: usize, entry_rel_off: u32) EmitError!Layout {
    if (text_len == 0) return error.EmptyCodeSection;
    if (entry_rel_off >= text_len) return error.InvalidEntryOffset;

    const text_off: u64 = TEXT_FILE_OFFSET;
    const text_size: u64 = text_len;
    const text_vaddr: u64 = VADDR_BASE + text_off;
    const text_end: u64 = std.math.add(u64, text_off, text_size) catch return error.SectionTooLarge;

    const rodata_off: u64 = try alignUpChecked(text_end, 16);
    const rodata_size: u64 = rodata_len;
    const text_page_end: u64 = try alignUpChecked(text_end, PAGE_SIZE);
    const rodata_page_base: u64 = std.math.add(u64, VADDR_BASE, text_page_end) catch return error.SectionTooLarge;
    const rodata_vaddr: u64 = std.math.add(u64, rodata_page_base, rodata_off % PAGE_SIZE) catch return error.SectionTooLarge;
    const rodata_vaddr_end: u64 = std.math.add(u64, rodata_vaddr, rodata_size) catch return error.SectionTooLarge;
    if (rodata_vaddr_end > MAX_USER_VADDR) return error.SectionTooLarge;

    const shstrtab_off: u64 = std.math.add(u64, rodata_off, rodata_size) catch return error.SectionTooLarge;
    const shstrtab_end: u64 = std.math.add(u64, shstrtab_off, SHSTRTAB.len) catch return error.SectionTooLarge;
    const shdr_off: u64 = try alignUpChecked(shstrtab_end, 8);
    const total_u64: u64 = std.math.add(u64, shdr_off, @as(u64, SHNUM) * SHDR_SIZE) catch return error.SectionTooLarge;
    const total_size: usize = std.math.cast(usize, total_u64) orelse return error.SectionTooLarge;

    return .{
        .text_off = text_off,
        .text_size = text_size,
        .text_vaddr = text_vaddr,
        .rodata_off = rodata_off,
        .rodata_size = rodata_size,
        .rodata_vaddr = rodata_vaddr,
        .shstrtab_off = shstrtab_off,
        .shdr_off = shdr_off,
        .entry_vaddr = text_vaddr + entry_rel_off,
        .total_size = total_size,
    };
}

/// Emits a complete, deterministic 64-bit little-endian Linux x86-64 static ELF64 executable.
/// Caller owns the returned slice and must free it with `gpa.free`.
pub fn emitElf64Executable(
    gpa: std.mem.Allocator,
    text_bytes: []const u8,
    rodata_bytes: []const u8,
    entry_rel_off: u32,
) EmitError![]u8 {
    const layout = try computeLayout(text_bytes.len, rodata_bytes.len, entry_rel_off);

    const out = try gpa.alloc(u8, layout.total_size);
    @memset(out, 0);
    errdefer gpa.free(out);

    var w: Writer = .{ .buf = out };

    // 1. Elf64_Ehdr (64 bytes)
    w.bytes(&.{ 0x7F, 'E', 'L', 'F', ELFCLASS64, ELFDATA2LSB, EV_CURRENT, ELFOSABI_NONE });
    w.skip(8); // EI_PAD
    w.u16le(ET_EXEC);
    w.u16le(EM_X86_64);
    w.u32le(EV_CURRENT);
    w.u64le(layout.entry_vaddr);
    w.u64le(EHDR_SIZE); // e_phoff
    w.u64le(layout.shdr_off); // e_shoff
    w.u32le(0); // e_flags
    w.u16le(EHDR_SIZE);
    w.u16le(PHDR_SIZE);
    w.u16le(PHNUM);
    w.u16le(SHDR_SIZE);
    w.u16le(SHNUM);
    w.u16le(SHSTRNDX);
    std.debug.assert(w.pos == EHDR_SIZE);

    // 2. Elf64_Phdr[0]: PT_LOAD PF_R|PF_X covering Ehdr + Phdrs + .text
    const text_seg_sz = layout.text_off + layout.text_size;
    writePhdr(&w, PT_LOAD, PF_RX, 0, VADDR_BASE, text_seg_sz, text_seg_sz, PAGE_SIZE);

    // 3. Elf64_Phdr[1]: PT_LOAD PF_R covering .rodata on a distinct virtual page
    writePhdr(&w, PT_LOAD, PF_R, layout.rodata_off, layout.rodata_vaddr, layout.rodata_size, layout.rodata_size, PAGE_SIZE);
    std.debug.assert(w.pos == EHDR_SIZE + @as(usize, PHNUM) * PHDR_SIZE);

    // 4. Copy .text, .rodata, and .shstrtab payloads
    @memcpy(out[@intCast(layout.text_off)..][0..text_bytes.len], text_bytes);
    if (rodata_bytes.len > 0) {
        @memcpy(out[@intCast(layout.rodata_off)..][0..rodata_bytes.len], rodata_bytes);
    }
    @memcpy(out[@intCast(layout.shstrtab_off)..][0..SHSTRTAB.len], SHSTRTAB);

    // 5. Elf64_Shdr[0..4] (NULL, .text, .rodata, .shstrtab)
    w.pos = @intCast(layout.shdr_off);
    writeShdr(&w, 0, SHT_NULL, 0, 0, 0, 0, 0);
    writeShdr(&w, SHNAME_TEXT, SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR, layout.text_vaddr, layout.text_off, layout.text_size, 16);
    writeShdr(&w, SHNAME_RODATA, SHT_PROGBITS, SHF_ALLOC, layout.rodata_vaddr, layout.rodata_off, layout.rodata_size, 8);
    writeShdr(&w, SHNAME_SHSTRTAB, SHT_STRTAB, 0, 0, layout.shstrtab_off, SHSTRTAB.len, 1);
    std.debug.assert(w.pos == layout.total_size);

    return out;
}

const Writer = struct {
    buf: []u8,
    pos: usize = 0,

    fn u16le(self: *Writer, v: u16) void {
        std.mem.writeInt(u16, self.buf[self.pos..][0..2], v, .little);
        self.pos += 2;
    }

    fn u32le(self: *Writer, v: u32) void {
        std.mem.writeInt(u32, self.buf[self.pos..][0..4], v, .little);
        self.pos += 4;
    }

    fn u64le(self: *Writer, v: u64) void {
        std.mem.writeInt(u64, self.buf[self.pos..][0..8], v, .little);
        self.pos += 8;
    }

    fn bytes(self: *Writer, data: []const u8) void {
        @memcpy(self.buf[self.pos..][0..data.len], data);
        self.pos += data.len;
    }

    fn skip(self: *Writer, n: usize) void {
        self.pos += n;
    }
};

fn writePhdr(
    w: *Writer,
    p_type: u32,
    p_flags: u32,
    p_offset: u64,
    p_vaddr: u64,
    p_filesz: u64,
    p_memsz: u64,
    p_align: u64,
) void {
    w.u32le(p_type);
    w.u32le(p_flags);
    w.u64le(p_offset);
    w.u64le(p_vaddr);
    w.u64le(p_vaddr); // p_paddr
    w.u64le(p_filesz);
    w.u64le(p_memsz);
    w.u64le(p_align);
}

fn writeShdr(
    w: *Writer,
    sh_name: u32,
    sh_type: u32,
    sh_flags: u64,
    sh_addr: u64,
    sh_offset: u64,
    sh_size: u64,
    sh_addralign: u64,
) void {
    w.u32le(sh_name);
    w.u32le(sh_type);
    w.u64le(sh_flags);
    w.u64le(sh_addr);
    w.u64le(sh_offset);
    w.u64le(sh_size);
    w.u32le(0); // sh_link
    w.u32le(0); // sh_info
    w.u64le(sh_addralign);
    w.u64le(0); // sh_entsize
}
