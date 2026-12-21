# Zig 0.16 Idioms Guide (Anti-Drift Reference for Agents)

Hull Stage-0 is built with **Zig 0.16.0** and zero external dependencies as a multi-package monorepo under `packages/`. Zig's standard library changed significantly between 0.13/0.14 and 0.16. Follow these exact live-verified 0.16 APIs and route all OS/filesystem I/O strictly through `packages/hull-sys/src/root.zig`.

## 1. Entry Point (`std.process.Init`)
```zig
const std = @import("std");
const Io = std.Io;

pub fn main(init: std.process.Init) !void {
    const gpa = init.gpa;
    const arena = init.arena.allocator();
    const io = init.io;
    const args = try init.minimal.args.toSlice(arena);

    var out_buf: [4096]u8 = undefined;
    var out_writer: Io.File.Writer = .init(.stdout(), io, &out_buf);
    const stdout = &out_writer.interface;
    try stdout.print("args: {d}\n", .{args.len});
    try stdout.flush(); // Always flush!
}
```

## 2. Unmanaged Containers (Default in 0.16)
`std.ArrayList(T)` and `std.MultiArrayList(T)` are unmanaged by default—pass the allocator explicitly to every mutating call and `deinit`:
```zig
var list: std.ArrayList(u32) = .empty;
defer list.deinit(gpa);
try list.append(gpa, 42);

var nodes: std.MultiArrayList(Node) = .empty;
defer nodes.deinit(gpa);
try nodes.append(gpa, .{ .tag = .hull_decl, .tok = 0, .lhs = 0, .rhs = 0 });
const tags = nodes.items(.tag); // flat SoA slice
```

## 3. Filesystem I/O (`std.Io.Dir`)
Route all disk operations through `src/sys.zig`:
```zig
const cwd = Io.Dir.cwd();
const bytes = try cwd.readFileAlloc(io, path, gpa, .limited(16 * 1024 * 1024));
defer gpa.free(bytes);

try cwd.createDirPath(io, ".hull/cas");
try cwd.writeFile(io, .{ .sub_path = tmp_path, .data = payload });
try Io.Dir.rename(cwd, tmp_path, cwd, final_path, io);
```

## 4. Hashing (`std.crypto.hash.Blake3`) & Timing (`std.Io.Clock`)
```zig
var digest: [32]u8 = undefined;
std.crypto.hash.Blake3.hash(bytes, &digest, .{});

const t0 = Io.Clock.now(.awake, io);
// ... work ...
const elapsed_ns = t0.durationTo(Io.Clock.now(.awake, io)).nanoseconds;
```

## 5. Built-In Fuzzing & Leak Checking
- Always use `std.testing.allocator` in unit tests so Zig fails immediately on any leak.
- Use `std.testing.fuzz({}, testOne, .{})` for parser/verifier/simulator property fuzzing.
- `smith.valueRangeAtMost(T, lo, hi)` requires a fixed-width integer `T` (e.g., `u16`, not `usize`).
- `Io.Timestamp.nanoseconds` is `i96` (use `@truncate(@as(u96, @bitCast(ts.nanoseconds)))` when deriving a `u64` suffix).
- `build.zig.zon` requires an explicit `.fingerprint` field (`zig build` prints the exact value on first run).
- Avoid deep (5+) pass-through `anyerror!Struct` return chains over `union(enum)` payloads in recursive evaluators (use a flat precedence-climbing loop with `noinline` on recursive boundaries to avoid an ARM64 `ReleaseSafe`/`ReleaseFast` LLVM optimizer miscompilation).
- Build and test with `zig build test` and `zig build run -- <args>`.
