//! Offline `5 ms` Static WGSL Checker CLI (`hull check --wgsl [--json] [--rust-out=<path>] <file.wgsl|dir>...`).
//! Invokes pure Layer 1 `hull_emit_gpu.wgsl_check.check` on individual `.wgsl` files
//! or recursively across directories, emitting structured `E_WGSL_*` diagnostics and optional Rust `bindings.rs`.

const std = @import("std");
const Io = std.Io;
const sys = @import("hull_sys");
const trace = @import("hull_trace");
const emit_gpu = @import("hull_emit_gpu");
const emit_rust = @import("hull_emit_rust");
const cli = @import("main.zig");
const cli_args = @import("cli_args.zig");
const config_loader = @import("config_loader.zig");
const layer_check = @import("layer_check.zig");
const wgsl_expand = @import("wgsl_expand.zig");
const json_out = @import("json_out.zig");

const wgsl_check = emit_gpu.wgsl_check;
const WGSL_VALUE_FLAGS = [_][]const u8{ "--rust-out", "--capacities-from" };

pub fn wgslCodeName(code: wgsl_check.Code) []const u8 {
    return switch (code) {
        .unbalanced_delimiter => "E_WGSL_UNBALANCED_DELIMITER",
        .invalid_entry_point => "E_WGSL_INVALID_ENTRY_POINT",
        .duplicate_entry_point => "E_WGSL_DUPLICATE_ENTRY_POINT",
        .missing_workgroup_size => "E_WGSL_MISSING_WORKGROUP_SIZE",
        .duplicate_binding => "E_WGSL_DUPLICATE_BINDING",
        .duplicate_struct => "E_WGSL_DUPLICATE_STRUCT",
        .duplicate_declaration => "E_WGSL_DUPLICATE_DECLARATION",
        .derivative_uniformity => "E_WGSL_DERIVATIVE_UNIFORMITY",
        .barrier_uniformity => "E_WGSL_BARRIER_UNIFORMITY",
        .uniform_array_stride => "E_WGSL_UNIFORM_ARRAY_STRIDE",
        .uniform_runtime_array => "E_WGSL_UNIFORM_RUNTIME_ARRAY",
        .storage_runtime_array_position => "E_WGSL_STORAGE_RUNTIME_ARRAY_POSITION",
        .uniform_struct_align => "E_WGSL_UNIFORM_STRUCT_ALIGN",
        .invalid_align_attr => "E_WGSL_INVALID_ALIGN_ATTR",
        .invalid_binding_attr => "E_WGSL_INVALID_BINDING_ATTR",
        .reserved_word => "E_WGSL_RESERVED_WORD",
        .storage_buffer_limit => "E_WGSL_STORAGE_BUFFER_LIMIT",
        .storage_texture_limit => "E_WGSL_STORAGE_TEXTURE_LIMIT",
        .uniform_buffer_limit => "E_WGSL_UNIFORM_BUFFER_LIMIT",
        .unsupported_storage_texture_access => "E_WGSL_UNSUPPORTED_STORAGE_TEXTURE_ACCESS",
        .frag_tap_budget => "W_WGSL_FRAG_TAP_BUDGET",
        .frag_loop_mat_mul => "W_WGSL_FRAG_LOOP_MAT_MUL",
        .frag_loop_sample => "W_WGSL_FRAG_LOOP_SAMPLE",
        .compute_reg_pressure => "W_WGSL_COMPUTE_REG_PRESSURE",
        .spin_wait_deadlock => "W_WGSL_SPIN_WAIT",
        .invalid_tune_meta => "E_WGSL_INVALID_TUNE_META",
        .missing_enable_f16 => "E_WGSL_MISSING_ENABLE_F16",
        .missing_enable_subgroups => "E_WGSL_MISSING_ENABLE_SUBGROUPS",
        .workgroup_storage_limit => "W_WGSL_WORKGROUP_STORAGE_LIMIT",
    };
}

fn writeTuneSpacesJson(stdout: anytype, spaces: []const wgsl_check.TuneSpaceMeta) !void {
    try stdout.writeAll("],\"tune_spaces\":[");
    for (spaces, 0..) |*ts, tsi| {
        if (tsi > 0) try stdout.writeByte(',');
        try json_out.writeJsonKv(stdout, "{\"entryPoint\":", ts.entry_point);
        if (ts.items_entry_point) |iep| try json_out.writeJsonKv(stdout, ",\"itemsEntryPoint\":", iep);
        if (ts.vec4_entry_point) |v4| try json_out.writeJsonKv(stdout, ",\"vec4EntryPoint\":", v4);
        try stdout.writeAll(",\"workgroups\":[");
        for (ts.wgSlice(), 0..) |w, wi| {
            if (wi > 0) try stdout.writeByte(',');
            try stdout.print("{d}", .{w});
        }
        try stdout.writeAll("],\"items\":[");
        for (ts.itemSlice(), 0..) |it, ii| {
            if (ii > 0) try stdout.writeByte(',');
            try stdout.print("{d}", .{it});
        }
        try stdout.writeAll("],\"vecs\":[");
        for (ts.vecSlice(), 0..) |v, vi| {
            if (vi > 0) try stdout.writeByte(',');
            try stdout.print("{d}", .{v});
        }
        try stdout.print("],\"defaultWorkgroup\":{d},\"defaultItems\":{d},\"defaultVec\":{d}", .{
            ts.default_workgroup, ts.default_items, ts.default_vec,
        });
        try json_out.writeJsonKv(stdout, ",\"wgMarker\":", ts.wg_marker);
        try json_out.writeJsonKv(stdout, ",\"itemsMarker\":", ts.items_marker);
        try stdout.print(",\"bitExact\":{s}}}", .{if (ts.bit_exact) "true" else "false"});
    }
}

fn collectWgslPaths(io: Io, gpa: std.mem.Allocator, input_path: []const u8, out: *std.ArrayList([]u8)) !void {
    try out.ensureUnusedCapacity(gpa, 1);
    const cwd = Io.Dir.cwd();
    const st = cwd.statFile(io, input_path, .{}) catch {
        // Defer error reporting to per-file read so structured error output matches.
        out.appendAssumeCapacity(try gpa.dupe(u8, input_path));
        return;
    };
    if (st.kind != .directory) {
        out.appendAssumeCapacity(try gpa.dupe(u8, input_path));
        return;
    }

    var dir = try cwd.openDir(io, input_path, .{ .iterate = true });
    defer dir.close(io);
    const DirEntry = struct { name: []u8, is_dir: bool };
    var entries: std.ArrayList(DirEntry) = .empty;
    defer {
        for (entries.items) |e| gpa.free(e.name);
        entries.deinit(gpa);
    }
    var it = dir.iterate();
    while (try it.next(io)) |entry| {
        if (entry.kind == .directory or (entry.kind == .file and std.mem.endsWith(u8, entry.name, ".wgsl"))) {
            try entries.ensureUnusedCapacity(gpa, 1);
            entries.appendAssumeCapacity(.{ .name = try gpa.dupe(u8, entry.name), .is_dir = entry.kind == .directory });
        }
    }
    std.mem.sort(DirEntry, entries.items, {}, struct {
        fn lessThan(_: void, a: DirEntry, b: DirEntry) bool {
            return std.mem.order(u8, a.name, b.name) == .lt;
        }
    }.lessThan);

    for (entries.items) |e| {
        const joined = try std.fs.path.join(gpa, &.{ input_path, e.name });
        defer gpa.free(joined);
        if (e.is_dir) {
            try collectWgslPaths(io, gpa, joined, out);
        } else {
            try out.ensureUnusedCapacity(gpa, 1);
            out.appendAssumeCapacity(try gpa.dupe(u8, joined));
        }
    }
}

pub fn runWgslCheck(
    io: Io,
    gpa: std.mem.Allocator,
    raw_args: []const []const u8,
    stdout: anytype,
    tracer: ?*trace.Tracer,
) !u8 {
    if (cli_args.hasHelpFlag(raw_args)) {
        try cli_args.printSubcommandHelp(stdout, .check);
        return 0;
    }
    const json_mode = json_out.hasFlag(raw_args, "--json");
    var norm = switch (try cli_args.normalizeArgs(gpa, raw_args, &WGSL_VALUE_FLAGS)) {
        .ok => |n| n,
        .missing_value => |flag| {
            try cli_args.writeMissingValueError(stdout, json_mode, flag, "check");
            return 1;
        },
    };
    defer norm.deinit(gpa);
    const args = norm.items;

    var rust_out_path: ?[]const u8 = null;
    var cap_cfg: ?[]const u8 = null;
    var expand_structs = true;
    var inputs: std.ArrayList([]const u8) = .empty;
    defer inputs.deinit(gpa);

    for (args) |a| {
        if (cli.isGlobalFlag(a) or std.mem.eql(u8, a, "--json") or std.mem.eql(u8, a, "--wgsl")) continue;
        if (std.mem.eql(u8, a, "--no-expand")) {
            expand_structs = false;
        } else if (std.mem.startsWith(u8, a, "--wgsl=")) {
            const val = a["--wgsl=".len..];
            if (val.len == 0) {
                try json_out.writeCliError(stdout, json_mode, "E_CLI_ARGS", "", 1, 1, "`--wgsl=` requires a `.wgsl` file or directory path", "Run: `hull check --wgsl shader.wgsl` or `hull check --wgsl shaders/`.");
                return 1;
            }
            try inputs.append(gpa, val);
        } else if (std.mem.startsWith(u8, a, "--rust-out=")) {
            const val = a["--rust-out=".len..];
            if (val.len == 0) {
                try json_out.writeCliError(stdout, json_mode, "E_CLI_ARGS", "", 1, 1, "`--rust-out=` requires a non-empty output `.rs` path", "Run: `hull check --wgsl --rust-out=bindings.rs shader.wgsl`.");
                return 1;
            }
            rust_out_path = val;
        } else if (std.mem.startsWith(u8, a, "--capacities-from=")) {
            const val = a["--capacities-from=".len..];
            if (val.len == 0) {
                try json_out.writeCliError(stdout, json_mode, "E_CLI_ARGS", "", 1, 1, "`--capacities-from=` requires a non-empty `.config.hull` path", "Pass `--capacities-from=/path/to/.config.hull`.");
                return 1;
            }
            cap_cfg = val;
        } else if (std.mem.startsWith(u8, a, "-")) {
            try json_out.writeCliError(stdout, json_mode, "E_CLI_ARGS", a, 1, 1, "unknown flag for `hull check --wgsl`", "Use `--wgsl`, `--no-expand`, `--rust-out=<path>`, `--capacities-from=<path>`, `--json`, or `--debug`.");
            return 1;
        } else {
            try inputs.append(gpa, a);
        }
    }
    if (inputs.items.len == 0) {
        try json_out.writeCliError(stdout, json_mode, "E_CLI_ARGS", "", 1, 1, "`hull check --wgsl` requires a `.wgsl` file or directory", "Run: `hull check --wgsl shader.wgsl` or `hull check --wgsl shaders/`.");
        return 1;
    }

    var files: std.ArrayList([]u8) = .empty;
    defer {
        for (files.items) |f| gpa.free(f);
        files.deinit(gpa);
    }
    for (inputs.items) |inp| try collectWgslPaths(io, gpa, inp, &files);
    if (files.items.len == 0) {
        try json_out.writeCliError(stdout, json_mode, "E_WGSL_NO_FILES", inputs.items[0], 1, 1, "no `.wgsl` files found in target directory", "Pass a `.wgsl` file or a directory containing `.wgsl` shaders.");
        return 1;
    }
    if (rust_out_path != null and files.items.len > 1) {
        try json_out.writeCliError(stdout, json_mode, "E_CLI_ARGS", rust_out_path.?, 1, 1, "`--rust-out=` requires a single `.wgsl` input file", "Pass one `.wgsl` file when emitting Rust bindings.");
        return 1;
    }

    var structs_cache: wgsl_expand.StructsCache = .empty;
    defer wgsl_expand.deinitCache(gpa, &structs_cache);

    var any_err = false;
    const multi_json = json_mode and files.items.len > 1;
    if (multi_json) try stdout.writeAll("[\n");

    for (files.items, 0..) |path, fi| {
        const t0 = sys.nowMonotonic(io);
        const src = sys.readFileAlloc(io, gpa, path) catch |err| {
            any_err = true;
            if (rust_out_path) |rp| sys.deleteFileBestEffort(io, rp);
            if (json_mode) {
                if (fi > 0) try stdout.writeAll(",\n");
                if (multi_json) try stdout.writeAll("  ");
                try json_out.writeJsonKv(stdout, "{\"ok\":false,\"file\":", path);
                try json_out.writeJsonKv(stdout, ",\"diagnostics\":[{\"code\":\"E_IO\",\"severity\":\"error\",\"line\":1,\"col\":1,\"message\":", @errorName(err));
                try stdout.writeAll("}]}");
                if (!multi_json) try stdout.writeByte('\n');
            } else {
                try stdout.print("error[E_IO] {s}:1:1: {s}\n", .{ path, @errorName(err) });
            }
            continue;
        };
        defer gpa.free(src);

        var layer_diags: std.ArrayList(layer_check.WgslLayerDiag) = .empty;
        defer {
            for (layer_diags.items) |ld| ld.deinit(gpa);
            layer_diags.deinit(gpa);
        }
        var cfg = config_loader.loadNearestConfig(io, gpa, path) catch |err| switch (err) {
            error.OutOfMemory => return err,
            else => config_loader.SlabConfig{},
        };
        defer cfg.deinit(gpa);
        if (cfg.layers.items.len > 0) if (cfg.config_dir) |cdir| {
            try layer_check.checkWgslStructsLayers(io, gpa, cfg.layers.items, &cfg.packages, cdir, path, src, &layer_diags);
        };

        var expand_diags: std.ArrayList(wgsl_expand.ExpandDiag) = .empty;
        defer {
            for (expand_diags.items) |ed| ed.deinit(gpa);
            expand_diags.deinit(gpa);
        }
        var expanded: ?wgsl_expand.ExpandedWgsl = null;
        defer if (expanded) |*ex| ex.deinit(gpa);
        if (expand_structs and layer_diags.items.len == 0 and wgsl_expand.hasDirective(src)) {
            expanded = try wgsl_expand.expandWgsl(io, gpa, path, src, &cfg, cap_cfg, &structs_cache, &expand_diags);
        }

        const tok = if (tracer) |tr| tr.begin("wgsl_check", "gpu") else undefined;
        var rep = if (expand_diags.items.len == 0)
            try wgsl_check.check(gpa, if (expanded) |*ex| ex.source else src)
        else
            wgsl_check.CheckReport{};
        defer rep.deinit(gpa);
        if (tracer) |tr| try tr.end(gpa, tok);

        if (expanded) |*ex| try remapExpandedReport(gpa, ex, &rep);

        const elapsed_us = sys.elapsedUs(io, t0);
        var ok = rep.isOk() and layer_diags.items.len == 0 and expand_diags.items.len == 0;
        var rust_collision = false;

        if (ok) {
            if (rust_out_path) |rp| {
                const bindings_rs = emit_rust.emitWgslRustBindings(gpa, &rep) catch |err| switch (err) {
                    error.RustBindingNameCollision => blk: {
                        rust_collision = true;
                        ok = false;
                        sys.deleteFileBestEffort(io, rp);
                        break :blk null;
                    },
                    else => return err,
                };
                if (bindings_rs) |rs_bytes| {
                    defer gpa.free(rs_bytes);
                    if (std.fs.path.dirname(rp)) |parent| {
                        if (parent.len > 0) try sys.ensureDir(io, parent);
                    }
                    try sys.writeFile(io, rp, rs_bytes);
                }
            }
        } else if (rust_out_path) |rp| {
            sys.deleteFileBestEffort(io, rp);
        }
        if (!ok) any_err = true;

        if (json_mode) {
            if (fi > 0) try stdout.writeAll(",\n");
            if (multi_json) try stdout.writeAll("  ");
            try stdout.print("{{\"ok\":{s},\"file\":", .{if (ok) "true" else "false"});
            try json_out.writeJsonStr(stdout, path);
            try stdout.print(",\"entry_points\":{d},\"bindings\":{d},\"structs\":{d},\"elapsed_us\":{d},\"entry_point_list\":[", .{
                rep.entry_points, rep.bindings, rep.structs, elapsed_us,
            });
            for (rep.entry_point_list.items, 0..) |ep, ei| {
                if (ei > 0) try stdout.writeByte(',');
                try json_out.writeJsonKv(stdout, "{\"name\":", ep.name);
                try json_out.writeJsonKv(stdout, ",\"stage\":", ep.stage);
                try stdout.writeByte('}');
            }
            try stdout.writeAll("],\"binding_list\":[");
            for (rep.binding_list.items, 0..) |bd, bi| {
                if (bi > 0) try stdout.writeByte(',');
                try json_out.writeJsonKv(stdout, "{\"name\":", bd.name);
                try stdout.print(",\"group\":{d},\"binding\":{d}", .{ bd.group, bd.binding });
                try json_out.writeJsonKv(stdout, ",\"kind\":", bd.kind);
                try stdout.writeByte('}');
            }
            try stdout.writeAll("],\"entry_point_bindings\":[");
            for (rep.entry_point_bindings.items, 0..) |epb, ebi| {
                if (ebi > 0) try stdout.writeByte(',');
                try json_out.writeJsonKv(stdout, "{\"entry_point\":", epb.entry_point);
                try json_out.writeJsonKv(stdout, ",\"name\":", epb.name);
                try stdout.print(",\"group\":{d},\"binding\":{d}", .{ epb.group, epb.binding });
                try json_out.writeJsonKv(stdout, ",\"kind\":", epb.kind);
                try stdout.writeByte('}');
            }
            try stdout.writeAll("],\"struct_list\":[");
            for (rep.struct_list.items, 0..) |st, si| {
                if (si > 0) try stdout.writeByte(',');
                try json_out.writeJsonKv(stdout, "{\"name\":", st.name);
                try stdout.print(",\"size\":{d},\"align\":{d}}}", .{ st.size, st.align_bytes });
            }
            try stdout.writeAll("],\"frag_costs\":[");
            for (rep.frag_costs.items, 0..) |fc, fci| {
                if (fci > 0) try stdout.writeByte(',');
                try json_out.writeJsonKv(stdout, "{\"name\":", fc.name);
                try stdout.print(",\"unconditional_taps\":{d},\"total_taps\":{d},\"loop_samples\":{d}}}", .{
                    fc.unconditional_taps, fc.total_taps, fc.loop_samples,
                });
            }
            try stdout.writeAll("],\"compute_costs\":[");
            for (rep.compute_costs.items, 0..) |*cc, cci| {
                if (cci > 0) try stdout.writeByte(',');
                try json_out.writeJsonKv(stdout, "{\"name\":", cc.name);
                try stdout.print(",\"peak_live_scalars\":{d},\"peak_line\":{d}", .{
                    cc.peak_live_scalars, cc.peak_line,
                });
                try json_out.writeJsonKv(stdout, ",\"peak_fn\":", cc.peak_fn);
                try stdout.writeAll(",\"peak_live_vars\":[");
                for (cc.peakLiveVars(), 0..) |vn, vi| {
                    if (vi > 0) try stdout.writeByte(',');
                    try json_out.writeJsonStr(stdout, vn);
                }
                try stdout.print("],\"alu_ops\":{d},\"mem_ops\":{d}}}", .{ cc.alu_ops, cc.mem_ops });
            }
            try writeTuneSpacesJson(stdout, rep.tune_spaces.items);
            try stdout.print("],\"workgroup_bytes\":{d},\"enable_f16\":{s},\"enable_subgroups\":{s},\"diagnostics\":[", .{
                rep.workgroup_bytes,
                if (rep.enable_f16) "true" else "false",
                if (rep.enable_subgroups) "true" else "false",
            });
            var diag_emitted: usize = 0;
            for (rep.diagnostics.items) |d| {
                if (diag_emitted > 0) try stdout.writeByte(',');
                try json_out.writeJsonKv(stdout, "{\"code\":", wgslCodeName(d.code));
                try stdout.print(",\"severity\":\"{s}\",\"line\":{d},\"col\":{d},\"message\":", .{
                    if (d.severity == .err) "error" else "warning", d.line, d.col,
                });
                try json_out.writeJsonStr(stdout, d.message);
                try stdout.writeByte('}');
                diag_emitted += 1;
            }
            for (layer_diags.items) |ld| {
                if (diag_emitted > 0) try stdout.writeByte(',');
                try json_out.writeJsonKv(stdout, "{\"code\":", ld.code);
                try stdout.print(",\"severity\":\"error\",\"line\":{d},\"col\":{d},\"message\":", .{ ld.line, ld.col });
                try json_out.writeJsonStr(stdout, ld.message);
                try json_out.writeJsonKv(stdout, ",\"tip\":", ld.tip);
                try stdout.writeByte('}');
                diag_emitted += 1;
            }
            for (expand_diags.items) |ed| {
                if (diag_emitted > 0) try stdout.writeByte(',');
                try json_out.writeJsonKv(stdout, "{\"code\":", ed.code);
                try stdout.print(",\"severity\":\"error\",\"line\":{d},\"col\":{d},\"message\":", .{ ed.line, ed.col });
                try json_out.writeJsonStr(stdout, ed.message);
                try json_out.writeJsonKv(stdout, ",\"tip\":", ed.tip);
                try stdout.writeByte('}');
                diag_emitted += 1;
            }
            if (rust_collision) {
                if (diag_emitted > 0) try stdout.writeByte(',');
                try stdout.writeAll("{\"code\":\"E_WGSL_RUST_NAME_COLLISION\",\"severity\":\"error\",\"line\":1,\"col\":1,\"message\":\"distinct WGSL bindings collide on the same Rust SCREAMING_SNAKE constant name\"}");
            }
            try stdout.writeAll("]}");
            if (!multi_json) try stdout.writeByte('\n');
        } else if (ok) {
            try stdout.print("ok {s}: wgsl valid (entry_points={d}, bindings={d}, structs={d}, {d} us)\n", .{
                path, rep.entry_points, rep.bindings, rep.structs, elapsed_us,
            });
            for (rep.diagnostics.items) |d| {
                const sev = if (d.severity == .err) "error" else "warning";
                try stdout.print("{s}[{s}] {s}:{d}:{d}: {s}\n", .{ sev, wgslCodeName(d.code), path, d.line, d.col, d.message });
            }
        } else {
            for (rep.diagnostics.items) |d| {
                const sev = if (d.severity == .err) "error" else "warning";
                try stdout.print("{s}[{s}] {s}:{d}:{d}: {s}\n", .{ sev, wgslCodeName(d.code), path, d.line, d.col, d.message });
            }
            for (layer_diags.items) |ld| {
                try stdout.print("error[{s}] {s}:{d}:{d}: {s}\n  tip: {s}\n", .{ ld.code, path, ld.line, ld.col, ld.message, ld.tip });
            }
            for (expand_diags.items) |ed| {
                try stdout.print("error[{s}] {s}:{d}:{d}: {s}\n  tip: {s}\n", .{ ed.code, path, ed.line, ed.col, ed.message, ed.tip });
            }
            if (rust_collision) {
                try stdout.print(
                    "error[E_WGSL_RUST_NAME_COLLISION] {s}:1:1: distinct WGSL bindings collide on the same Rust SCREAMING_SNAKE constant name\n",
                    .{path},
                );
            }
        }
    }
    if (multi_json) try stdout.writeAll("\n]\n");
    return if (any_err) 1 else 0;
}

fn remapExpandedReport(gpa: std.mem.Allocator, ex: *const wgsl_expand.ExpandedWgsl, rep: *wgsl_check.CheckReport) !void {
    for (rep.diagnostics.items) |*d| d.line = ex.mapLine(d.line).line;
    var reg_diag_idx: usize = 0;
    for (rep.compute_costs.items) |*cc| {
        const mapped = ex.mapLine(cc.peak_line);
        cc.peak_line = mapped.line;
        if (cc.peak_live_scalars <= wgsl_check.MAX_COMPUTE_LIVE_SCALARS) continue;
        while (reg_diag_idx < rep.diagnostics.items.len) : (reg_diag_idx += 1) {
            if (rep.diagnostics.items[reg_diag_idx].code == .compute_reg_pressure) {
                const new_msg = try wgsl_check.formatComputeRegPressureMessage(gpa, cc, mapped.injected_spec);
                gpa.free(rep.diagnostics.items[reg_diag_idx].message);
                rep.diagnostics.items[reg_diag_idx].message = new_msg;
                reg_diag_idx += 1;
                break;
            }
        }
    }
}
