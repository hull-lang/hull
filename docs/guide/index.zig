//! Embedded offline guide cards for `hull guide [overview|list|<topic>]`.
//! Cards live in `docs/guide/*.md` and are compile-checked in `tests_guide_cli.zig`.

pub const OVERVIEW_BYTE_CAP: usize = 2400;
pub const TOTAL_BYTE_CAP: usize = 48000;

pub const Topic = struct {
    id: []const u8,
    max_bytes: usize,
    title: []const u8,
    summary: []const u8,
    body: []const u8,
};

pub const TOPICS = [_]Topic{
    .{
        .id = "language",
        .max_bytes = 4200,
        .title = "Hull Language & SoA Memory",
        .summary = "Locked syntax, hull tables, eviction, Handle(T), enum/match, @ephemeral, @budget, @unit",
        .body = @embedFile("language.md"),
    },
    .{
        .id = "compute",
        .max_bytes = 5200,
        .title = "Shared Math & GPU Compute",
        .summary = "@shared fn, @compute(x[,y[,z]]), gpu/@workgroup hull, @builtin, f16, barriers, subgroups, atomics",
        .body = @embedFile("compute.md"),
    },
    .{
        .id = "render",
        .max_bytes = 4000,
        .title = "Render Shaders & WGSL Verification",
        .summary = "uniform hull, @varying struct, @vertex/@fragment, @hull-structs, hull check --wgsl",
        .body = @embedFile("render.md"),
    },
    .{
        .id = "config",
        .max_bytes = 3800,
        .title = "Config, Layers & Capacities",
        .summary = ".config.hull packages, layers DAG, capacities overrides, --capacities-from, hull.lock",
        .body = @embedFile("config.md"),
    },
    .{
        .id = "wasm",
        .max_bytes = 4400,
        .title = "Wasm, SIMD128 & Tree-Shaking",
        .summary = "--target=wasm, HULL_LAYOUT, prog.simd, --keep/--no-simd, hull shake, pruneWasm()",
        .body = @embedFile("wasm.md"),
    },
    .{
        .id = "cli",
        .max_bytes = 5200,
        .title = "CLI Subcommands & Flags",
        .summary = "Complete catalog of every live `hull` subcommand, flags, and JSON/trace modes",
        .body = @embedFile("cli.md"),
    },
    .{
        .id = "host",
        .max_bytes = 4400,
        .title = "Vite, SDK & Opt-In Engine",
        .summary = "@hull-lang/vite query imports, hull-vite CLI, @hull-lang/sdk, Solid 2/React, @hull-lang/engine",
        .body = @embedFile("host.md"),
    },
    .{
        .id = "verify",
        .max_bytes = 3800,
        .title = "Verification, Determinism & Perf Gates",
        .summary = "<5 ms static proofs, rollback/reset-leak checks, hull vqa, 120 Hz Retina leak gate",
        .body = @embedFile("verify.md"),
    },
};
