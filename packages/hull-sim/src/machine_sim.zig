//! Pure 1-byte-state finite state machine runtime stepper & deterministic PRNG fuzzer.
//! Pure Layer 1 module importing ONLY `std`, `slab_syntax` (tests), and `slab_ir` (NEVER `slab_sys`).

const std = @import("std");
const ir_mod = @import("hull_ir");

pub const MachineSpec = ir_mod.machine_ir.MachineSpec;

pub const MachineInstance = struct {
    spec: *const MachineSpec,
    state: u8,
    step_count: u32 = 0,
    last_action: []const u8 = "",
    last_exit_action: []const u8 = "",
    last_entry_action: []const u8 = "",

    pub fn init(spec: *const MachineSpec) MachineInstance {
        return .{
            .spec = spec,
            .state = spec.initial_idx,
            .step_count = 0,
            .last_entry_action = if (spec.initial_idx < spec.states.items.len)
                spec.states.items[spec.initial_idx].entry_action
            else
                "",
        };
    }

    pub fn currentStateName(self: *const MachineInstance) []const u8 {
        if (self.state >= self.spec.states.items.len) return "";
        return self.spec.states.items[self.state].name;
    }

    pub fn isTerminal(self: *const MachineInstance) bool {
        if (self.state >= self.spec.states.items.len) return true;
        return self.spec.states.items[self.state].is_terminal;
    }

    /// Dispatches `event_name` on the 1-byte state. Returns `true` if a transition fired.
    pub fn dispatch(self: *MachineInstance, event_name: []const u8) bool {
        const ev_idx = self.spec.findEvent(event_name) orelse return false;
        return self.dispatchEventIdx(ev_idx);
    }

    pub fn dispatchEventIdx(self: *MachineInstance, event_idx: u8) bool {
        const tr = self.spec.findTransition(self.state, event_idx) orelse return false;
        const next_state = tr.to_state orelse return false;
        if (next_state >= self.spec.states.items.len) return false;

        self.last_exit_action = if (self.state < self.spec.states.items.len)
            self.spec.states.items[self.state].exit_action
        else
            "";
        self.last_action = tr.action_name;
        self.state = next_state;
        self.last_entry_action = self.spec.states.items[next_state].entry_action;
        self.step_count += 1;
        return true;
    }
};

pub const FuzzReport = struct {
    steps_attempted: u32 = 0,
    transitions_taken: u32 = 0,
    visited_states: u16 = 0,
    reached_terminal: bool = false,
};

/// Deterministic PRNG reachability & bounds fuzzer: verifies every state stays in `0..states.len`.
pub fn fuzzMachine(spec: *const MachineSpec, seed: u64, steps: u32) !FuzzReport {
    var report: FuzzReport = .{};
    if (spec.states.items.len == 0) return report;

    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();

    var inst = MachineInstance.init(spec);
    if (inst.state >= spec.states.items.len) return error.StateOutOfBounds;

    var visited = [_]bool{false} ** 256;
    visited[inst.state] = true;
    report.visited_states = 1;

    const num_events = spec.events.items.len;
    if (num_events == 0) {
        report.reached_terminal = inst.isTerminal();
        return report;
    }

    for (0..steps) |_| {
        report.steps_attempted += 1;
        if (inst.isTerminal()) {
            report.reached_terminal = true;
            inst = MachineInstance.init(spec);
        }
        const ev_idx: u8 = @intCast(rng.uintLessThan(usize, num_events));
        if (inst.dispatchEventIdx(ev_idx)) {
            report.transitions_taken += 1;
        }
        if (inst.state >= spec.states.items.len) return error.StateOutOfBounds;
        if (!visited[inst.state]) {
            visited[inst.state] = true;
            report.visited_states += 1;
        }
        if (inst.isTerminal()) report.reached_terminal = true;
    }
    return report;
}

test "machine_sim steps 1-byte DialogState with hooks and fuzzes workflow reachability" {
    const gpa = std.testing.allocator;
    const syntax = @import("hull_syntax");
    const src =
        \\machine DialogState {
        \\  initial: Closed
        \\  state Closed {
        \\    on OPEN -> Open do on_open
        \\  }
        \\  state Open {
        \\    entry: focus_first
        \\    exit: restore_focus
        \\    on CLOSE -> Closed
        \\    on ESC -> Closed
        \\  }
        \\}
        \\machine CheckoutFlow {
        \\  initial: Cart
        \\  state Cart {
        \\    on SUBMIT -> Paying
        \\    on ABORT -> Cancelled
        \\  }
        \\  state Paying {
        \\    on PAID -> Done
        \\    on RETRY -> Cart
        \\  }
        \\  @terminal state Done {}
        \\  terminal state Cancelled {}
        \\}
    ;

    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    var ir = try ir_mod.lower(gpa, src, &unit);
    defer ir.deinit(gpa);

    const dlg_spec = ir.findMachine("DialogState").?;
    var inst = MachineInstance.init(dlg_spec);
    try std.testing.expectEqual(@as(u8, 0), inst.state);
    try std.testing.expectEqualStrings("Closed", inst.currentStateName());
    try std.testing.expect(!inst.dispatch("CLOSE")); // ignored in Closed
    try std.testing.expectEqual(@as(u32, 0), inst.step_count);

    try std.testing.expect(inst.dispatch("OPEN"));
    try std.testing.expectEqual(@as(u8, 1), inst.state);
    try std.testing.expectEqualStrings("Open", inst.currentStateName());
    try std.testing.expectEqualStrings("on_open", inst.last_action);
    try std.testing.expectEqualStrings("focus_first", inst.last_entry_action);

    try std.testing.expect(inst.dispatch("ESC"));
    try std.testing.expectEqual(@as(u8, 0), inst.state);
    try std.testing.expectEqualStrings("restore_focus", inst.last_exit_action);
    try std.testing.expectEqual(@as(u32, 2), inst.step_count);

    const dlg_fuzz = try fuzzMachine(dlg_spec, 0xB1647_0001, 500);
    try std.testing.expectEqual(@as(u16, 2), dlg_fuzz.visited_states);
    try std.testing.expect(dlg_fuzz.transitions_taken > 50);

    const flow_spec = ir.findMachine("CheckoutFlow").?;
    const flow_fuzz = try fuzzMachine(flow_spec, 0xB1647_0002, 1_000);
    try std.testing.expectEqual(@as(u16, 4), flow_fuzz.visited_states);
    try std.testing.expect(flow_fuzz.reached_terminal);
}
