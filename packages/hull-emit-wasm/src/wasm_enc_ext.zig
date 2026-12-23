//! Extended WebAssembly 2.0 scalar/math/64-bit/call opcodes & bit-reinterpretation helpers.
//! Pure Layer 1 module: imports ONLY `std` and `wasm_enc.zig` (ZERO external deps, ZERO `slab_sys`).

const std = @import("std");
const enc = @import("wasm_enc.zig");

const FuncBuilder = enc.FuncBuilder;

fn op(fb: *FuncBuilder, opcode: u8) !void {
    fb.has_last_set = false;
    try fb.code.append(fb.gpa, opcode);
}

fn opU32(fb: *FuncBuilder, opcode: u8, imm: u32) !void {
    fb.has_last_set = false;
    try fb.code.append(fb.gpa, opcode);
    try enc.writeUleb128(fb.gpa, &fb.code, imm);
}

fn opMem(fb: *FuncBuilder, opcode: u8, align_log2: u32, offset: u32) !void {
    fb.has_last_set = false;
    try fb.code.append(fb.gpa, opcode);
    try enc.writeUleb128(fb.gpa, &fb.code, align_log2);
    try enc.writeUleb128(fb.gpa, &fb.code, offset);
}

// --- Control & Calls ---
pub fn unreachableOp(fb: *FuncBuilder) !void { try op(fb, 0x00); }
pub fn nop(fb: *FuncBuilder) !void { try op(fb, 0x01); }
pub fn call(fb: *FuncBuilder, func_idx: u32) !void { try opU32(fb, 0x10, func_idx); }
pub fn drop(fb: *FuncBuilder) !void { try op(fb, 0x1A); }
pub fn globalGet(fb: *FuncBuilder, idx: u32) !void { try opU32(fb, 0x23, idx); }
pub fn globalSet(fb: *FuncBuilder, idx: u32) !void { try opU32(fb, 0x24, idx); }

// --- Additional Linear Memory Loads & Stores ---
pub fn i64Load(fb: *FuncBuilder, align_log2: u32, offset: u32) !void { try opMem(fb, 0x29, align_log2, offset); }
pub fn f64Load(fb: *FuncBuilder, align_log2: u32, offset: u32) !void { try opMem(fb, 0x2B, align_log2, offset); }
pub fn i32Load8S(fb: *FuncBuilder, align_log2: u32, offset: u32) !void { try opMem(fb, 0x2C, align_log2, offset); }
pub fn i32Load16S(fb: *FuncBuilder, align_log2: u32, offset: u32) !void { try opMem(fb, 0x2E, align_log2, offset); }
pub fn i64Store(fb: *FuncBuilder, align_log2: u32, offset: u32) !void { try opMem(fb, 0x37, align_log2, offset); }
pub fn f64Store(fb: *FuncBuilder, align_log2: u32, offset: u32) !void { try opMem(fb, 0x39, align_log2, offset); }
pub fn i32Store8(fb: *FuncBuilder, align_log2: u32, offset: u32) !void { try opMem(fb, 0x3A, align_log2, offset); }
pub fn i32Store16(fb: *FuncBuilder, align_log2: u32, offset: u32) !void { try opMem(fb, 0x3B, align_log2, offset); }

// --- 64-bit Constants ---
pub fn i64Const(fb: *FuncBuilder, val: i64) !void {
    try op(fb, 0x42);
    try enc.writeSleb128_64(fb.gpa, &fb.code, val);
}
pub fn f64Const(fb: *FuncBuilder, val: f64) !void {
    try op(fb, 0x44);
    try enc.writeF64(fb.gpa, &fb.code, val);
}

// --- Additional i32 Arithmetic & Bitwise ---
pub fn i32Mul(fb: *FuncBuilder) !void { try op(fb, 0x6C); }
pub fn i32DivS(fb: *FuncBuilder) !void { try op(fb, 0x6D); }
pub fn i32DivU(fb: *FuncBuilder) !void { try op(fb, 0x6E); }
pub fn i32RemS(fb: *FuncBuilder) !void { try op(fb, 0x6F); }
pub fn i32RemU(fb: *FuncBuilder) !void { try op(fb, 0x70); }
pub fn i32Or(fb: *FuncBuilder) !void { try op(fb, 0x72); }
pub fn i32Xor(fb: *FuncBuilder) !void { try op(fb, 0x73); }
pub fn i32ShrS(fb: *FuncBuilder) !void { try op(fb, 0x75); }

// --- i64 Comparisons, Arithmetic & Bitwise ---
pub fn i64Eqz(fb: *FuncBuilder) !void { try op(fb, 0x50); }
pub fn i64Eq(fb: *FuncBuilder) !void { try op(fb, 0x51); }
pub fn i64Ne(fb: *FuncBuilder) !void { try op(fb, 0x52); }
pub fn i64LtS(fb: *FuncBuilder) !void { try op(fb, 0x53); }
pub fn i64LtU(fb: *FuncBuilder) !void { try op(fb, 0x54); }
pub fn i64GtS(fb: *FuncBuilder) !void { try op(fb, 0x55); }
pub fn i64GtU(fb: *FuncBuilder) !void { try op(fb, 0x56); }
pub fn i64LeS(fb: *FuncBuilder) !void { try op(fb, 0x57); }
pub fn i64LeU(fb: *FuncBuilder) !void { try op(fb, 0x58); }
pub fn i64GeS(fb: *FuncBuilder) !void { try op(fb, 0x59); }
pub fn i64GeU(fb: *FuncBuilder) !void { try op(fb, 0x5A); }

pub fn i64Add(fb: *FuncBuilder) !void { try op(fb, 0x7C); }
pub fn i64Sub(fb: *FuncBuilder) !void { try op(fb, 0x7D); }
pub fn i64Mul(fb: *FuncBuilder) !void { try op(fb, 0x7E); }
pub fn i64DivS(fb: *FuncBuilder) !void { try op(fb, 0x7F); }
pub fn i64DivU(fb: *FuncBuilder) !void { try op(fb, 0x80); }
pub fn i64RemS(fb: *FuncBuilder) !void { try op(fb, 0x81); }
pub fn i64RemU(fb: *FuncBuilder) !void { try op(fb, 0x82); }
pub fn i64And(fb: *FuncBuilder) !void { try op(fb, 0x83); }
pub fn i64Or(fb: *FuncBuilder) !void { try op(fb, 0x84); }
pub fn i64Xor(fb: *FuncBuilder) !void { try op(fb, 0x85); }
pub fn i64Shl(fb: *FuncBuilder) !void { try op(fb, 0x86); }
pub fn i64ShrS(fb: *FuncBuilder) !void { try op(fb, 0x87); }
pub fn i64ShrU(fb: *FuncBuilder) !void { try op(fb, 0x88); }

// --- Additional f32 Comparisons & Math ---
pub fn f32Eq(fb: *FuncBuilder) !void { try op(fb, 0x5B); }
pub fn f32Ne(fb: *FuncBuilder) !void { try op(fb, 0x5C); }
pub fn f32Ge(fb: *FuncBuilder) !void { try op(fb, 0x60); }
pub fn f32Abs(fb: *FuncBuilder) !void { try op(fb, 0x8B); }
pub fn f32Neg(fb: *FuncBuilder) !void { try op(fb, 0x8C); }
pub fn f32Ceil(fb: *FuncBuilder) !void { try op(fb, 0x8D); }
pub fn f32Floor(fb: *FuncBuilder) !void { try op(fb, 0x8E); }
pub fn f32Trunc(fb: *FuncBuilder) !void { try op(fb, 0x8F); }
pub fn f32Nearest(fb: *FuncBuilder) !void { try op(fb, 0x90); }
pub fn f32Sqrt(fb: *FuncBuilder) !void { try op(fb, 0x91); }
pub fn f32Div(fb: *FuncBuilder) !void { try op(fb, 0x95); }

// --- f64 Comparisons & Math ---
pub fn f64Eq(fb: *FuncBuilder) !void { try op(fb, 0x61); }
pub fn f64Ne(fb: *FuncBuilder) !void { try op(fb, 0x62); }
pub fn f64Lt(fb: *FuncBuilder) !void { try op(fb, 0x63); }
pub fn f64Gt(fb: *FuncBuilder) !void { try op(fb, 0x64); }
pub fn f64Le(fb: *FuncBuilder) !void { try op(fb, 0x65); }
pub fn f64Ge(fb: *FuncBuilder) !void { try op(fb, 0x66); }
pub fn f64Abs(fb: *FuncBuilder) !void { try op(fb, 0x99); }
pub fn f64Neg(fb: *FuncBuilder) !void { try op(fb, 0x9A); }
pub fn f64Ceil(fb: *FuncBuilder) !void { try op(fb, 0x9B); }
pub fn f64Floor(fb: *FuncBuilder) !void { try op(fb, 0x9C); }
pub fn f64Trunc(fb: *FuncBuilder) !void { try op(fb, 0x9D); }
pub fn f64Nearest(fb: *FuncBuilder) !void { try op(fb, 0x9E); }
pub fn f64Sqrt(fb: *FuncBuilder) !void { try op(fb, 0x9F); }
pub fn f64Add(fb: *FuncBuilder) !void { try op(fb, 0xA0); }
pub fn f64Sub(fb: *FuncBuilder) !void { try op(fb, 0xA1); }
pub fn f64Mul(fb: *FuncBuilder) !void { try op(fb, 0xA2); }
pub fn f64Div(fb: *FuncBuilder) !void { try op(fb, 0xA3); }
pub fn f64Min(fb: *FuncBuilder) !void { try op(fb, 0xA4); }
pub fn f64Max(fb: *FuncBuilder) !void { try op(fb, 0xA5); }

// --- Conversions & Reinterpretations ---
pub fn i32WrapI64(fb: *FuncBuilder) !void { try op(fb, 0xA7); }
pub fn i32TruncF32S(fb: *FuncBuilder) !void { try op(fb, 0xA8); }
pub fn i32TruncF32U(fb: *FuncBuilder) !void { try op(fb, 0xA9); }
pub fn i32TruncF64S(fb: *FuncBuilder) !void { try op(fb, 0xAA); }
pub fn i32TruncF64U(fb: *FuncBuilder) !void { try op(fb, 0xAB); }
pub fn i64ExtendI32S(fb: *FuncBuilder) !void { try op(fb, 0xAC); }
pub fn i64ExtendI32U(fb: *FuncBuilder) !void { try op(fb, 0xAD); }
pub fn i64TruncF32S(fb: *FuncBuilder) !void { try op(fb, 0xAE); }
pub fn i64TruncF32U(fb: *FuncBuilder) !void { try op(fb, 0xAF); }
pub fn i64TruncF64S(fb: *FuncBuilder) !void { try op(fb, 0xB0); }
pub fn i64TruncF64U(fb: *FuncBuilder) !void { try op(fb, 0xB1); }
pub fn f32ConvertI32S(fb: *FuncBuilder) !void { try op(fb, 0xB2); }
pub fn f32ConvertI32U(fb: *FuncBuilder) !void { try op(fb, 0xB3); }
pub fn f32ConvertI64S(fb: *FuncBuilder) !void { try op(fb, 0xB4); }
pub fn f32ConvertI64U(fb: *FuncBuilder) !void { try op(fb, 0xB5); }
pub fn f32DemoteF64(fb: *FuncBuilder) !void { try op(fb, 0xB6); }
pub fn f64ConvertI32S(fb: *FuncBuilder) !void { try op(fb, 0xB7); }
pub fn f64ConvertI32U(fb: *FuncBuilder) !void { try op(fb, 0xB8); }
pub fn f64ConvertI64S(fb: *FuncBuilder) !void { try op(fb, 0xB9); }
pub fn f64ConvertI64U(fb: *FuncBuilder) !void { try op(fb, 0xBA); }
pub fn f64PromoteF32(fb: *FuncBuilder) !void { try op(fb, 0xBB); }
pub fn i32ReinterpretF32(fb: *FuncBuilder) !void { try op(fb, 0xBC); }
pub fn i64ReinterpretF64(fb: *FuncBuilder) !void { try op(fb, 0xBD); }
pub fn f32ReinterpretI32(fb: *FuncBuilder) !void { try op(fb, 0xBE); }
pub fn f64ReinterpretI64(fb: *FuncBuilder) !void { try op(fb, 0xBF); }
