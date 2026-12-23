//! Pure Layer 1 `hull-prover` package (Pass 18 BCE + Div-Zero + Overflow Verifier).
//! Zero-Z3, zero-I/O, zero-external-dep Interval × Tristate Known-Bits (`Tnum`) abstract
//! interpretation prover consuming `slab_syntax.ParsedUnit` and `slab_ir.IrModule`
//! directly ("one parse, shared `hull-ir`").

pub const interval = @import("interval.zig");
pub const tnum = @import("tnum.zig");
pub const report = @import("report.zig");
pub const tok_scan = @import("tok_scan.zig");
pub const ast_walk = @import("ast_walk.zig");
pub const expr_eval = @import("expr_eval.zig");
pub const race_check = @import("race_check.zig");
pub const checker = @import("checker.zig");

pub const Interval = interval.Interval;
pub const Tnum = tnum.Tnum;
pub const AbsVal = tnum.AbsVal;
pub const IntType = tnum.IntType;
pub const CmpOp = tnum.CmpOp;
pub const refineCmp = tnum.refineCmp;

pub const Span = report.Span;
pub const Diagnostic = checker.Diagnostic;
pub const BceSite = checker.BceSite;
pub const ActionProof = checker.ActionProof;
pub const ProofOptions = checker.ProofOptions;
pub const ProofReport = checker.ProofReport;
pub const verifyModule = checker.verifyModule;
pub const verifyModuleWithOptions = checker.verifyModuleWithOptions;
pub const verifySource = checker.verifySource;
pub const verifySourceWithOptions = checker.verifySourceWithOptions;

test {
    _ = interval;
    _ = tnum;
    _ = report;
    _ = tok_scan;
    _ = ast_walk;
    _ = expr_eval;
    _ = checker;
    _ = @import("typed_ops.zig");
    _ = @import("tests.zig");
    _ = @import("tests_soundness.zig");
    _ = @import("tests_typed_ops.zig");
    _ = @import("tests_race.zig");
    _ = @import("tests_race_atomic.zig");
    _ = @import("tests_race_loops.zig");
    _ = @import("tests_race_scopes.zig");
}
