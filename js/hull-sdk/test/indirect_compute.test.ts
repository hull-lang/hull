import { describe, expect, it } from "bun:test";
import {
  BUFFER_INDIRECT,
  INDIRECT_DISPATCH_STRIDE_BYTES,
  createIndirectDispatchBuffer,
  createTexturePair,
  createVolumePair,
  dispatchChainedCompute,
  dispatchCoalescedCompute,
  dispatchResidentLoop,
  type ComputeDispatchSpec,
  type IndirectDispatchArgs,
  type ResidentLoopStage,
  type TextureDeviceLike,
  type VolumeDeviceLike,
} from "../src/index";

interface MockIndirectBuffer {
  readonly label?: string | undefined;
  readonly size: number;
  readonly usage: number;
  destroyed: number;
  destroy(): void;
}

interface MockWriteBufferCall {
  readonly buffer: MockIndirectBuffer;
  readonly bufferOffset: number;
  readonly data: ArrayBuffer;
  readonly dataOffset: number | undefined;
  readonly size: number | undefined;
  readonly snapshot: Uint32Array;
}

function createMockIndirectDevice() {
  const createdBuffers: MockIndirectBuffer[] = [];
  const writeBufferCalls: MockWriteBufferCall[] = [];

  const queue = {
    writeBuffer(
      buffer: MockIndirectBuffer,
      bufferOffset: number,
      data: ArrayBuffer,
      dataOffset?: number,
      size?: number,
    ) {
      const start = dataOffset ?? 0;
      const len = size ?? data.byteLength - start;
      const snapshot = new Uint32Array(data.slice(start, start + len));
      writeBufferCalls.push({ buffer, bufferOffset, data, dataOffset, size, snapshot });
    },
  };

  const device = {
    queue,
    createBuffer(descriptor: { readonly label?: string; readonly size: number; readonly usage: number }) {
      const buf: MockIndirectBuffer = {
        label: descriptor.label,
        size: descriptor.size,
        usage: descriptor.usage,
        destroyed: 0,
        destroy() {
          this.destroyed += 1;
        },
      };
      createdBuffers.push(buf);
      return buf;
    },
  };

  return { device, queue, createdBuffers, writeBufferCalls };
}

interface RecordedPass {
  readonly descriptor: { readonly label?: string; readonly timestampWrites?: unknown } | undefined;
  readonly ops: string[];
}

function createRecordingComputeEncoder(opts: {
  readonly supportIndirect?: boolean;
  readonly throwOnDispatchCall?: number;
  readonly throwOnSetBindGroup?: (index: number, bindGroup: string | null) => boolean;
} = {}) {
  const supportIndirect = opts.supportIndirect ?? true;
  const passes: RecordedPass[] = [];
  let dispatchCalls = 0;

  const encoder = {
    beginComputePass(descriptor?: { readonly label?: string; readonly timestampWrites?: unknown }) {
      const record: RecordedPass = { descriptor, ops: [] };
      passes.push(record);
      const base = {
        setPipeline(pipeline: string) {
          record.ops.push(`pipeline:${pipeline}`);
        },
        setBindGroup(index: number, bindGroup: string | null, dynamicOffsets?: readonly number[]) {
          if (opts.throwOnSetBindGroup?.(index, bindGroup)) {
            throw new Error(`simulated setBindGroup failure at slot ${index}`);
          }
          if (dynamicOffsets !== undefined) {
            record.ops.push(`bg:${index}:${bindGroup}:[${dynamicOffsets.join(",")}]`);
          } else {
            record.ops.push(`bg:${index}:${bindGroup}`);
          }
        },
        dispatchWorkgroups(x: number, y?: number, z?: number) {
          dispatchCalls += 1;
          if (opts.throwOnDispatchCall !== undefined && dispatchCalls === opts.throwOnDispatchCall) {
            throw new Error("simulated dispatch failure");
          }
          record.ops.push(`dispatch:${x},${y},${z}`);
        },
        end() {
          record.ops.push("end");
        },
      };
      if (!supportIndirect) {
        return base;
      }
      return {
        ...base,
        dispatchWorkgroupsIndirect(indirectBuffer: MockIndirectBuffer, indirectOffset: number) {
          dispatchCalls += 1;
          if (opts.throwOnDispatchCall !== undefined && dispatchCalls === opts.throwOnDispatchCall) {
            throw new Error("simulated indirect dispatch failure");
          }
          record.ops.push(`indirect:${indirectBuffer.label ?? "buf"}@${indirectOffset}`);
        },
      };
    },
  };

  return { passes, encoder };
}

// =============================================================================
// 1. createIndirectDispatchBuffer
// =============================================================================

describe("createIndirectDispatchBuffer", () => {
  it("packs 12-byte u32 records, reuses staging buffer, batches writes, resets all 3 words, validates byteOffsetOf, and disposes idempotently", () => {
    const mock = createMockIndirectDevice();
    const handle = createIndirectDispatchBuffer(mock.device, 4, { label: "sim-indirect" });

    expect(INDIRECT_DISPATCH_STRIDE_BYTES).toBe(12);
    expect(handle.maxDispatches).toBe(4);
    expect(handle.byteLength).toBe(48);
    expect(mock.createdBuffers.length).toBe(1);
    expect(mock.createdBuffers[0]?.label).toBe("sim-indirect");
    expect(mock.createdBuffers[0]?.size).toBe(48);
    expect(mock.createdBuffers[0]?.usage).toBe(BUFFER_INDIRECT | 0x0080 | 0x0008);

    expect(handle.byteOffsetOf(0)).toBe(0);
    expect(handle.byteOffsetOf(1)).toBe(12);
    expect(handle.byteOffsetOf(3)).toBe(36);

    // Single writeDispatch with default y=1, z=1 and explicit 3D counts
    handle.writeDispatch(mock.queue, 1, { x: 64 });
    handle.writeDispatch(mock.queue, 2, { x: 8, y: 4, z: 2 });

    expect(mock.writeBufferCalls.length).toBe(2);
    const call0 = mock.writeBufferCalls[0];
    const call1 = mock.writeBufferCalls[1];
    expect(call0?.buffer).toBe(handle.buffer);
    expect(call0?.bufferOffset).toBe(12);
    expect(call0?.dataOffset).toBe(12);
    expect(call0?.size).toBe(12);
    expect(Array.from(call0?.snapshot ?? [])).toEqual([64, 1, 1]);

    expect(call1?.bufferOffset).toBe(24);
    expect(call1?.size).toBe(12);
    expect(Array.from(call1?.snapshot ?? [])).toEqual([8, 4, 2]);
    // Zero-allocation staging reuse: exact same ArrayBuffer identity across uploads
    expect(call1?.data).toBe(call0?.data);

    // Batch writeDispatches at firstIndex = 0 and non-zero firstIndex
    const batch: readonly IndirectDispatchArgs[] = [
      { x: 16, y: 2 },
      { x: 32, y: 3, z: 5 },
    ];
    handle.writeDispatches(mock.queue, batch);
    handle.writeDispatches(mock.queue, [{ x: 9, y: 7, z: 1 }], 3);
    handle.writeDispatches(mock.queue, [], 2); // empty batch is a clean no-op

    expect(mock.writeBufferCalls.length).toBe(4);
    expect(mock.writeBufferCalls[2]?.bufferOffset).toBe(0);
    expect(mock.writeBufferCalls[2]?.size).toBe(24);
    expect(Array.from(mock.writeBufferCalls[2]?.snapshot ?? [])).toEqual([16, 2, 1, 32, 3, 5]);
    expect(mock.writeBufferCalls[3]?.bufferOffset).toBe(36);
    expect(mock.writeBufferCalls[3]?.size).toBe(12);
    expect(Array.from(mock.writeBufferCalls[3]?.snapshot ?? [])).toEqual([9, 7, 1]);

    // Partial resetDispatches(2) zeroes all 3 words of slots [0..2) without touching slots [2..4)
    handle.resetDispatches(mock.queue, 2);
    expect(mock.writeBufferCalls.length).toBe(5);
    const resetPartial = mock.writeBufferCalls[4];
    expect(resetPartial?.bufferOffset).toBe(0);
    expect(resetPartial?.dataOffset).toBe(0);
    expect(resetPartial?.size).toBe(24);
    expect(Array.from(resetPartial?.snapshot ?? [])).toEqual([0, 0, 0, 0, 0, 0]);
    if (resetPartial) {
      // Slots 2 and 3 remain intact in staging buffer
      expect(Array.from(new Uint32Array(resetPartial.data, 24, 6))).toEqual([8, 4, 2, 9, 7, 1]);
    }

    // Full resetDispatches() zeroes all 4 slots (12 u32 words); count=0 is a no-op
    handle.resetDispatches(mock.queue, 0);
    expect(mock.writeBufferCalls.length).toBe(5);
    handle.resetDispatches(mock.queue);
    expect(mock.writeBufferCalls.length).toBe(6);
    expect(mock.writeBufferCalls[5]?.size).toBe(48);
    expect(Array.from(mock.writeBufferCalls[5]?.snapshot ?? [])).toEqual(new Array(12).fill(0));

    // Idempotent dispose destroys underlying buffer once and ignores subsequent writes
    handle.dispose();
    handle.dispose();
    expect(handle.buffer.destroyed).toBe(1);
    handle.writeDispatch(mock.queue, 0, { x: 1 });
    handle.writeDispatches(mock.queue, [{ x: 1 }]);
    handle.resetDispatches(mock.queue);
    expect(mock.writeBufferCalls.length).toBe(6);
  });

  it("enforces strict RangeError bounds checks on maxDispatches, index, firstIndex, and count", () => {
    const mock = createMockIndirectDevice();
    for (const badMax of [0, -1, 1.5, Number.NaN, Number.POSITIVE_INFINITY]) {
      expect(() => createIndirectDispatchBuffer(mock.device, badMax)).toThrow(RangeError);
    }

    const handle = createIndirectDispatchBuffer(mock.device, 3);
    expect(handle.buffer.label).toBe("hull-indirect-dispatches");

    for (const badIndex of [-1, 3, 1.25, Number.NaN]) {
      expect(() => handle.byteOffsetOf(badIndex)).toThrow(RangeError);
      expect(() => handle.writeDispatch(mock.queue, badIndex, { x: 1 })).toThrow(RangeError);
    }
    for (const badFirst of [-1, 0.5, Number.NaN]) {
      expect(() => handle.writeDispatches(mock.queue, [{ x: 1 }], badFirst)).toThrow(RangeError);
    }
    expect(() => handle.writeDispatches(mock.queue, [{ x: 1 }, { x: 2 }], 2)).toThrow(RangeError);
    for (const badCount of [-1, 4, 1.5, Number.NaN]) {
      expect(() => handle.resetDispatches(mock.queue, badCount)).toThrow(RangeError);
    }

    // Invalid u32 dispatch counts reject before mutating stagingU32
    handle.writeDispatch(mock.queue, 0, { x: 11, y: 22, z: 33 });
    expect(mock.writeBufferCalls.length).toBe(1);
    for (const badVal of [-1, Number.NaN, 1.9, 2 ** 32, Number.POSITIVE_INFINITY]) {
      expect(() => handle.writeDispatch(mock.queue, 0, { x: badVal })).toThrow(RangeError);
      expect(() => handle.writeDispatch(mock.queue, 0, { x: 1, y: badVal })).toThrow(RangeError);
      expect(() => handle.writeDispatch(mock.queue, 0, { x: 1, y: 1, z: badVal })).toThrow(
        RangeError,
      );
    }
    // Batch validation rejects atomically BEFORE mutating slot 0 in stagingU32
    expect(() =>
      handle.writeDispatches(mock.queue, [{ x: 99, y: 99, z: 99 }, { x: 1, y: -1 }], 0),
    ).toThrow(RangeError);
    expect(mock.writeBufferCalls.length).toBe(1);
    // Re-uploading slot 1 via resetDispatches(0) didn't change slot 0; check shadow buffer intact
    const shadow = mock.writeBufferCalls[0]?.data;
    expect(shadow ? Array.from(new Uint32Array(shadow, 0, 3)) : []).toEqual([11, 22, 33]);

    handle.dispose();
  });

  it("allocates CPU staging buffer before GPU buffer so staging OOM leaks zero GPU buffers", () => {
    const mock = createMockIndirectDevice();
    // Requesting a byteLength beyond ArrayBuffer max throws RangeError before device.createBuffer
    expect(() => createIndirectDispatchBuffer(mock.device, Number.MAX_SAFE_INTEGER)).toThrow(
      RangeError,
    );
    expect(mock.createdBuffers.length).toBe(0);
  });
});

// =============================================================================
// 2. Indirect dispatch in dispatchChainedCompute & dispatchCoalescedCompute
// =============================================================================

describe("indirect dispatch in dispatchChainedCompute & dispatchCoalescedCompute", () => {
  it("dispatches mixed direct and indirect specs in dispatchChainedCompute and fails fast on invalid offsets or missing method", () => {
    const mock = createMockIndirectDevice();
    const indBuf = createIndirectDispatchBuffer(mock.device, 4, { label: "ind" });
    const { passes, encoder } = createRecordingComputeEncoder();

    const specs: ComputeDispatchSpec<string, string, string, MockIndirectBuffer>[] = [
      { label: "setup", pipeline: "p_setup", bindGroups: ["bg0"], workgroups: [4] },
      {
        label: "indirect-default-offset",
        pipeline: "p_run",
        bindGroups: ["bg0", "bg1"],
        indirect: { buffer: indBuf.buffer },
      },
      {
        label: "indirect-slot2",
        pipeline: "p_run",
        bindGroups: ["bg0"],
        indirect: { buffer: indBuf.buffer, offset: indBuf.byteOffsetOf(2) },
      },
    ];

    dispatchChainedCompute(encoder, specs);

    expect(passes.length).toBe(3);
    expect(passes[0]?.descriptor).toBe(specs[0]);
    expect(passes[0]?.ops).toEqual(["pipeline:p_setup", "bg:0:bg0", "dispatch:4,1,1", "end"]);
    expect(passes[1]?.ops).toEqual([
      "pipeline:p_run",
      "bg:0:bg0",
      "bg:1:bg1",
      "indirect:ind@0",
      "end",
    ]);
    expect(passes[2]?.ops).toEqual(["pipeline:p_run", "bg:0:bg0", "indirect:ind@24", "end"]);

    // Unaligned, negative, and non-integer offsets fail fast BEFORE opening a pass
    for (const badOffset of [-4, 2, 6, 1.5, Number.NaN]) {
      const rec = createRecordingComputeEncoder();
      expect(() =>
        dispatchChainedCompute(rec.encoder, [
          { pipeline: "p", bindGroups: [], indirect: { buffer: indBuf.buffer, offset: badOffset } },
        ]),
      ).toThrow(RangeError);
      expect(rec.passes.length).toBe(0);
    }

    // Missing dispatchWorkgroupsIndirect throws a descriptive Error AND still ends the opened pass
    const noInd = createRecordingComputeEncoder({ supportIndirect: false });
    expect(() =>
      dispatchChainedCompute(noInd.encoder, [
        { pipeline: "p", bindGroups: [], indirect: { buffer: indBuf.buffer, offset: 0 } },
      ]),
    ).toThrow("dispatchWorkgroupsIndirect");
    expect(noInd.passes.length).toBe(1);
    expect(noInd.passes[0]?.ops.filter((op) => op === "end").length).toBe(1);

    // Offset + 12 exceeding buffer.size or missing BUFFER_INDIRECT usage fails fast BEFORE opening a pass
    const smallBuf = mock.device.createBuffer({
      label: "small",
      size: 24,
      usage: BUFFER_INDIRECT | 0x0080,
    });
    const noUsageBuf = mock.device.createBuffer({
      label: "no-indirect-usage",
      size: 48,
      usage: 0x0080 | 0x0008,
    });
    const sizeErrRec = createRecordingComputeEncoder();
    expect(() =>
      dispatchChainedCompute(sizeErrRec.encoder, [
        { pipeline: "p", bindGroups: [], indirect: { buffer: smallBuf, offset: 16 } },
      ]),
    ).toThrow(RangeError);
    expect(() =>
      dispatchChainedCompute(sizeErrRec.encoder, [
        { pipeline: "p", bindGroups: [], indirect: { buffer: noUsageBuf, offset: 0 } },
      ]),
    ).toThrow(RangeError);
    expect(sizeErrRec.passes.length).toBe(0);

    // Exact boundary offset (12 + 12 === 24) succeeds
    dispatchChainedCompute(sizeErrRec.encoder, [
      { pipeline: "p", bindGroups: [], indirect: { buffer: smallBuf, offset: 12 } },
    ]);
    expect(sizeErrRec.passes[0]?.ops).toEqual(["pipeline:p", "indirect:small@12", "end"]);

    indBuf.dispose();
  });

  it("deduplicates pipeline/bindGroups across mixed direct & indirect specs in dispatchCoalescedCompute and cleans scratch state on failure", () => {
    const mock = createMockIndirectDevice();
    const indBuf = createIndirectDispatchBuffer(mock.device, 3, { label: "ind" });
    const { passes, encoder } = createRecordingComputeEncoder();

    const specs: ComputeDispatchSpec<string, string, string, MockIndirectBuffer>[] = [
      { pipeline: "p_sim", bindGroups: ["bg_state", "bg_params"], workgroups: [16] },
      {
        pipeline: "p_sim",
        bindGroups: ["bg_state", "bg_params"],
        indirect: { buffer: indBuf.buffer, offset: indBuf.byteOffsetOf(0) },
      },
      {
        pipeline: "p_sim",
        bindGroups: ["bg_state", "bg_out"],
        indirect: { buffer: indBuf.buffer, offset: indBuf.byteOffsetOf(1) },
      },
      {
        label: "timed-indirect",
        pipeline: "p_sim",
        bindGroups: ["bg_state"],
        indirect: { buffer: indBuf.buffer, offset: indBuf.byteOffsetOf(2) },
        timestampWrites: "ts-ind",
      },
      { pipeline: "p_sim", bindGroups: ["bg_state"], workgroups: [2, 2, 1] },
    ];

    dispatchCoalescedCompute(encoder, specs, { label: "mixed" });

    expect(passes.length).toBe(3);
    expect(passes[0]?.ops).toEqual([
      "pipeline:p_sim",
      "bg:0:bg_state",
      "bg:1:bg_params",
      "dispatch:16,1,1",
      "indirect:ind@0",
      "bg:1:bg_out",
      "indirect:ind@12",
      "end",
    ]);
    expect(passes[1]?.descriptor).toBe(specs[3]);
    expect(passes[1]?.ops).toEqual(["pipeline:p_sim", "bg:0:bg_state", "indirect:ind@24", "end"]);
    expect(passes[2]?.ops).toEqual(["pipeline:p_sim", "bg:0:bg_state", "dispatch:2,2,1", "end"]);

    // Bad offset, out-of-bounds offset + 12 > buffer.size, or missing BUFFER_INDIRECT fails BEFORE opening any pass
    const badRec = createRecordingComputeEncoder();
    const noUsageBuf = mock.device.createBuffer({
      label: "no-indirect-usage",
      size: 48,
      usage: 0x0080 | 0x0008,
    });
    expect(() =>
      dispatchCoalescedCompute(badRec.encoder, [
        { pipeline: "p", bindGroups: ["bg0"], workgroups: [1] },
        { pipeline: "p", bindGroups: ["bg0"], indirect: { buffer: indBuf.buffer, offset: 6 } },
      ]),
    ).toThrow(RangeError);
    expect(() =>
      dispatchCoalescedCompute(badRec.encoder, [
        { pipeline: "p", bindGroups: ["bg0"], indirect: { buffer: indBuf.buffer, offset: 28 } },
      ]),
    ).toThrow(RangeError);
    expect(() =>
      dispatchCoalescedCompute(badRec.encoder, [
        { pipeline: "p", bindGroups: ["bg0"], indirect: { buffer: noUsageBuf, offset: 0 } },
      ]),
    ).toThrow(RangeError);
    expect(badRec.passes.length).toBe(0);

    // Missing dispatchWorkgroupsIndirect ends both coalesced and timed passes cleanly
    const noInd = createRecordingComputeEncoder({ supportIndirect: false });
    expect(() =>
      dispatchCoalescedCompute(noInd.encoder, [
        { pipeline: "p", bindGroups: ["bg0"], indirect: { buffer: indBuf.buffer } },
      ]),
    ).toThrow("dispatchWorkgroupsIndirect");
    expect(noInd.passes[0]?.ops.filter((op) => op === "end").length).toBe(1);

    const noIndTimed = createRecordingComputeEncoder({ supportIndirect: false });
    expect(() =>
      dispatchCoalescedCompute(noIndTimed.encoder, [
        {
          pipeline: "p",
          bindGroups: ["bg0"],
          indirect: { buffer: indBuf.buffer },
          timestampWrites: "ts",
        },
      ]),
    ).toThrow("dispatchWorkgroupsIndirect");
    expect(noIndTimed.passes[0]?.ops.filter((op) => op === "end").length).toBe(1);

    // Real P1 regression: throw on setBindGroup(1, "B") after binding slot 0 ("A") must clear
    // cachedBindGroups via fill(undefined) AND end() the pass once so [null, "B"] -> ["A", "B"]
    // on the next call still binds slot 0 ("A")!
    const throwBg = createRecordingComputeEncoder({
      throwOnSetBindGroup: (slot) => slot === 1,
    });
    expect(() =>
      dispatchCoalescedCompute(throwBg.encoder, [
        { pipeline: "p", bindGroups: ["A", "B"], workgroups: [1] },
      ]),
    ).toThrow("simulated setBindGroup failure at slot 1");
    expect(throwBg.passes.length).toBe(1);
    expect(throwBg.passes[0]?.ops.filter((op) => op === "end").length).toBe(1);

    const afterRec = createRecordingComputeEncoder();
    dispatchCoalescedCompute(afterRec.encoder, [
      { pipeline: "p", bindGroups: [null, "B"], workgroups: [1] },
      { pipeline: "p", bindGroups: ["A", "B"], workgroups: [1] },
    ]);
    expect(afterRec.passes[0]?.ops).toEqual([
      "pipeline:p",
      "bg:1:B",
      "dispatch:1,1,1",
      "bg:0:A",
      "dispatch:1,1,1",
      "end",
    ]);

    indBuf.dispose();
  });
});

// =============================================================================
// 3. dispatchResidentLoop
// =============================================================================

describe("dispatchResidentLoop", () => {
  it("encodes 16 steps x 2 stages (32 dispatches) in ONE single beginComputePass with exact parity alternation and dedup", () => {
    const { passes, encoder } = createRecordingComputeEncoder();

    const stages: readonly ResidentLoopStage<string, string, MockIndirectBuffer>[] = [
      {
        label: "diffuse",
        pipeline: "p_diffuse",
        bindGroupsByParity: [
          ["bg_const", "bg_a_to_b"],
          ["bg_const", "bg_b_to_a"],
        ],
        workgroups: [32, 32],
      },
      {
        label: "project",
        pipeline: "p_project",
        bindGroupsByParity: [
          ["bg_const", "bg_b_proj"],
          ["bg_const", "bg_a_proj"],
        ],
        workgroups: [32, 32],
      },
    ];

    const loopSpec = {
      label: "fluid-16-substeps",
      steps: 16,
      stages,
      timestampWrites: "ts-loop",
    };

    const endParity = dispatchResidentLoop(encoder, loopSpec);
    expect(endParity).toBe(0);
    expect(passes.length).toBe(1);
    // Zero-alloc descriptor forwarding
    expect(passes[0]?.descriptor).toBe(loopSpec);

    const ops = passes[0]?.ops ?? [];
    const dispatches = ops.filter((op) => op.startsWith("dispatch:"));
    const bg0Calls = ops.filter((op) => op.startsWith("bg:0:"));
    const bg1Calls = ops.filter((op) => op.startsWith("bg:1:"));

    expect(dispatches.length).toBe(32);
    // Slot 0 ("bg_const") is identical across all 32 dispatches -> bound ONCE!
    expect(bg0Calls).toEqual(["bg:0:bg_const"]);
    // Slot 1 alternates cleanly: a_to_b, b_proj, b_to_a, a_proj, ...
    expect(bg1Calls.length).toBe(32);
    expect(bg1Calls.slice(0, 6)).toEqual([
      "bg:1:bg_a_to_b",
      "bg:1:bg_b_proj",
      "bg:1:bg_b_to_a",
      "bg:1:bg_a_proj",
      "bg:1:bg_a_to_b",
      "bg:1:bg_b_proj",
    ]);
    expect(ops[ops.length - 1]).toBe("end");
  });

  it("tracks odd step counts and non-zero initialParity, supports indirect stages and static bindGroups, and deduplicates constant pipelines", () => {
    const mock = createMockIndirectDevice();
    const indBuf = createIndirectDispatchBuffer(mock.device, 2, { label: "gate" });
    const { passes, encoder } = createRecordingComputeEncoder();

    const stages: readonly ResidentLoopStage<string, string, MockIndirectBuffer>[] = [
      {
        pipeline: "p_step",
        bindGroupsByParity: [["bg_even"], ["bg_odd"]],
        indirect: { buffer: indBuf.buffer, offset: indBuf.byteOffsetOf(1) },
      },
      {
        pipeline: "p_step",
        bindGroups: ["bg_static"],
        dynamicOffsets: [[256]],
        workgroups: [4],
      },
    ];

    const end1 = dispatchResidentLoop(encoder, { steps: 3, initialParity: 1, stages });
    expect(end1).toBe(0); // (1 + 3) & 1 === 0
    expect(passes.length).toBe(1);
    expect(passes[0]?.descriptor).toBeUndefined();
    expect(passes[0]?.ops).toEqual([
      // Pipeline bound ONCE across all 6 dispatches!
      "pipeline:p_step",
      // step 0 (parity 1)
      "bg:0:bg_odd",
      "indirect:gate@12",
      "bg:0:bg_static:[256]",
      "dispatch:4,1,1",
      // step 1 (parity 0)
      "bg:0:bg_even",
      "indirect:gate@12",
      "bg:0:bg_static:[256]",
      "dispatch:4,1,1",
      // step 2 (parity 1)
      "bg:0:bg_odd",
      "indirect:gate@12",
      "bg:0:bg_static:[256]",
      "dispatch:4,1,1",
      "end",
    ]);

    // Odd steps from parity 0 -> returns 1
    const rec2 = createRecordingComputeEncoder();
    const end2 = dispatchResidentLoop(rec2.encoder, {
      steps: 1,
      initialParity: 0,
      stages: [
        { pipeline: "p", bindGroups: ["bg0", "bg1"], workgroups: [1] },
        { pipeline: "p", bindGroups: ["bg0"], workgroups: [1] },
      ],
    });
    expect(end2).toBe(1);
    expect(rec2.passes[0]?.ops).toEqual([
      "pipeline:p",
      "bg:0:bg0",
      "bg:1:bg1",
      "dispatch:1,1,1",
      "bg:1:null",
      "dispatch:1,1,1",
      "end",
    ]);

    indBuf.dispose();
  });

  it("treats steps === 0 and empty stages as clean no-ops, rejects invalid steps/offsets, and cleans cached state after throw", () => {
    const mock = createMockIndirectDevice();
    const indBuf = createIndirectDispatchBuffer(mock.device, 1, { label: "ind" });
    const { passes, encoder } = createRecordingComputeEncoder();

    const singleStage: readonly ResidentLoopStage<string, string, MockIndirectBuffer>[] = [
      { pipeline: "p", bindGroups: ["bg0"], workgroups: [1] },
    ];

    expect(dispatchResidentLoop(encoder, { steps: 0, initialParity: 0, stages: singleStage })).toBe(0);
    expect(dispatchResidentLoop(encoder, { steps: 0, initialParity: 1, stages: singleStage })).toBe(1);
    expect(dispatchResidentLoop(encoder, { steps: 5, initialParity: 0, stages: [] })).toBe(1);
    expect(passes.length).toBe(0);

    for (const badSteps of [-1, 1.5, Number.NaN, Number.POSITIVE_INFINITY]) {
      expect(() =>
        dispatchResidentLoop(encoder, { steps: badSteps, stages: singleStage }),
      ).toThrow(RangeError);
    }

    // Invalid indirect offset, offset + 12 > buffer.size, or missing BUFFER_INDIRECT fails before opening pass
    const noUsageBuf = mock.device.createBuffer({
      label: "no-indirect-usage",
      size: 24,
      usage: 0x0080,
    });
    expect(() =>
      dispatchResidentLoop(encoder, {
        steps: 4,
        stages: [
          { pipeline: "p", bindGroups: ["bg0"], indirect: { buffer: indBuf.buffer, offset: 2 } },
        ],
      }),
    ).toThrow(RangeError);
    expect(() =>
      dispatchResidentLoop(encoder, {
        steps: 4,
        stages: [
          { pipeline: "p", bindGroups: ["bg0"], indirect: { buffer: indBuf.buffer, offset: 4 } },
        ],
      }),
    ).toThrow(RangeError);
    expect(() =>
      dispatchResidentLoop(encoder, {
        steps: 4,
        stages: [
          { pipeline: "p", bindGroups: ["bg0"], indirect: { buffer: noUsageBuf, offset: 0 } },
        ],
      }),
    ).toThrow(RangeError);
    expect(passes.length).toBe(0);

    // Real P1 regression: throw on setBindGroup(1, "B") after binding slot 0 ("A") must clear
    // cachedBindGroups via fill(undefined) AND end() the pass once so [null, "B"] -> ["A", "B"]
    // on the next call still binds slot 0 ("A")!
    const failingBg = createRecordingComputeEncoder({
      throwOnSetBindGroup: (slot) => slot === 1,
    });
    expect(() =>
      dispatchResidentLoop(failingBg.encoder, {
        steps: 2,
        stages: [{ pipeline: "p", bindGroups: ["A", "B"], workgroups: [1] }],
      }),
    ).toThrow("simulated setBindGroup failure at slot 1");
    expect(failingBg.passes.length).toBe(1);
    expect(failingBg.passes[0]?.ops.filter((op) => op === "end").length).toBe(1);

    const after = createRecordingComputeEncoder();
    dispatchResidentLoop(after.encoder, {
      steps: 1,
      stages: [
        { pipeline: "p", bindGroups: [null, "B"], workgroups: [1] },
        { pipeline: "p", bindGroups: ["A", "B"], workgroups: [1] },
      ],
    });
    expect(after.passes[0]?.ops).toEqual([
      "pipeline:p",
      "bg:1:B",
      "dispatch:1,1,1",
      "bg:0:A",
      "dispatch:1,1,1",
      "end",
    ]);

    indBuf.dispose();
  });
});

// =============================================================================
// 4. createTexturePair & VolumePairHandle.reset()
// =============================================================================

describe("createTexturePair & VolumePairHandle.reset", () => {
  interface MockTex2D {
    readonly label: string;
    readonly usage: number;
    readonly size: readonly [number, number];
    readonly format: string;
    destroyed: number;
    createView(): { readonly of: string };
    destroy(): void;
  }

  function createTexture2DDevice(failAt: { texture?: number; view?: number } = {}) {
    const textures: MockTex2D[] = [];
    const writes: {
      readonly label: string;
      readonly origin: readonly [number, number, number];
      readonly bytesPerRow: number;
      readonly rowsPerImage: number;
      readonly size: readonly [number, number, number];
      readonly byteLength: number;
      readonly firstF32: number;
    }[] = [];

    const device: TextureDeviceLike<{ readonly of: string }, MockTex2D> = {
      queue: {
        writeTexture(destination, data, dataLayout, size) {
          const bytes = ArrayBuffer.isView(data)
            ? new Uint8Array(data.buffer, data.byteOffset, data.byteLength)
            : new Uint8Array(data);
          const firstF32 =
            bytes.byteLength >= 4
              ? new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength).getFloat32(0, true)
              : 0;
          writes.push({
            label: destination.texture.label,
            origin: destination.origin,
            bytesPerRow: dataLayout.bytesPerRow,
            rowsPerImage: dataLayout.rowsPerImage,
            size,
            byteLength: data.byteLength,
            firstF32,
          });
        },
      },
      createTexture(descriptor) {
        const ordinal = textures.length;
        if (ordinal === failAt.texture) throw new Error("texture failed");
        expect(descriptor.dimension).toBe("2d");
        const tex: MockTex2D = {
          label: descriptor.label,
          usage: descriptor.usage,
          size: descriptor.size,
          format: descriptor.format,
          destroyed: 0,
          createView() {
            if (ordinal === failAt.view) throw new Error("view failed");
            return { of: descriptor.label };
          },
          destroy() {
            this.destroyed += 1;
          },
        };
        textures.push(tex);
        return tex;
      },
    };

    return { device, textures, writes };
  }

  it("allocates 2D rgba32float and r32float pairs, swaps, resets, clears, uploads to read texture, and disposes idempotently", () => {
    const { device, textures, writes } = createTexture2DDevice();
    const pair = createTexturePair(device, {
      size: [16, 8],
      format: "rgba32float",
      label: "stencil",
    });

    expect(pair.size).toEqual([16, 8]);
    expect(pair.format).toBe("rgba32float");
    expect(textures.map((t) => [t.label, t.size, t.format, t.usage])).toEqual([
      ["stencil-a", [16, 8], "rgba32float", 0x0f],
      ["stencil-b", [16, 8], "rgba32float", 0x0f],
    ]);

    const [a, b] = pair.textures;
    const [viewA, viewB] = pair.views;
    expect(pair.index).toBe(0);
    expect(pair.read).toBe(a);
    expect(pair.write).toBe(b);
    expect(pair.readView).toBe(viewA);
    expect(pair.writeView).toBe(viewB);

    pair.swap();
    expect(pair.index).toBe(1);
    expect(pair.read).toBe(b);
    expect(pair.write).toBe(a);
    expect(pair.readView).toBe(viewB);
    expect(pair.writeView).toBe(viewA);

    // Upload writes to current `read` texture (b)
    const f32 = new Float32Array(16 * 8 * 4);
    f32[0] = 3.5;
    pair.upload(f32);
    expect(writes.length).toBe(1);
    expect(writes[0]).toEqual({
      label: "stencil-b",
      origin: [0, 0, 0],
      bytesPerRow: 16 * 16,
      rowsPerImage: 8,
      size: [16, 8, 1],
      byteLength: 16 * 8 * 16,
      firstF32: 3.5,
    });

    // reset() returns index to 0 (read === a)
    pair.reset();
    expect(pair.index).toBe(0);
    expect(pair.read).toBe(a);
    expect(pair.readView).toBe(viewA);

    // Upload ArrayBuffer to read texture (a)
    f32[0] = 7.25;
    pair.upload(f32.buffer);
    expect(writes[1]?.label).toBe("stencil-a");
    expect(writes[1]?.firstF32).toBe(7.25);

    // Undersized upload throws RangeError
    expect(() => pair.upload(new Float32Array(4))).toThrow(RangeError);

    // clear() zeroes both textures
    pair.clear();
    expect(writes.length).toBe(4);
    expect(writes.slice(2)).toEqual([
      {
        label: "stencil-a",
        origin: [0, 0, 0],
        bytesPerRow: 256,
        rowsPerImage: 8,
        size: [16, 8, 1],
        byteLength: 2048,
        firstF32: 0,
      },
      {
        label: "stencil-b",
        origin: [0, 0, 0],
        bytesPerRow: 256,
        rowsPerImage: 8,
        size: [16, 8, 1],
        byteLength: 2048,
        firstF32: 0,
      },
    ]);

    // Idempotent dispose destroys once and makes clear/upload no-ops
    pair.dispose();
    pair.dispose();
    pair.clear();
    pair.upload(f32);
    expect(textures.map((t) => t.destroyed)).toEqual([1, 1]);
    expect(writes.length).toBe(4);

    // r32float (4 bytes/texel) + subarray upload
    const r32Dev = createTexture2DDevice();
    const scalarPair = createTexturePair(r32Dev.device, { size: [4, 2], format: "r32float" });
    const padded = new Float32Array([99, 1.25, 2, 3, 4, 5, 6, 7, 8]);
    scalarPair.upload(padded.subarray(1));
    expect(r32Dev.writes[0]).toEqual({
      label: "hull-texture-a",
      origin: [0, 0, 0],
      bytesPerRow: 16,
      rowsPerImage: 2,
      size: [4, 2, 1],
      byteLength: 32,
      firstF32: 1.25,
    });
    scalarPair.dispose();
  });

  it("rolls back partial allocations on throw and rejects invalid 2D sizes", () => {
    for (const [failAt, message, destroyed] of [
      [{ texture: 1 }, "texture failed", [1]],
      [{ view: 0 }, "view failed", [1, 1]],
      [{ view: 1 }, "view failed", [1, 1]],
    ] as const) {
      const { device, textures } = createTexture2DDevice(failAt);
      expect(() => createTexturePair(device, { size: [8, 8], format: "rgba32float" })).toThrow(
        message,
      );
      expect(textures.map((t) => t.destroyed)).toEqual([...destroyed]);
    }

    const { device, textures } = createTexture2DDevice();
    for (const badSize of [
      [0, 8],
      [8, -2],
      [4.5, 4],
      [Number.NaN, 4],
    ] as const) {
      expect(() => createTexturePair(device, { size: badSize, format: "r32float" })).toThrow(
        RangeError,
      );
    }
    expect(textures.length).toBe(0);
  });

  it("VolumePairHandle.reset() resets parity back to 0", () => {
    const device: VolumeDeviceLike<{ readonly id: string }, { createView(): { readonly id: string }; destroy(): void }> = {
      queue: { writeTexture() {} },
      createTexture(desc) {
        return {
          createView: () => ({ id: desc.label }),
          destroy() {},
        };
      },
    };
    const vol = createVolumePair(device, { size: [2, 2, 2], format: "r32float", label: "vol" });
    vol.swap();
    expect(vol.index).toBe(1);
    expect(vol.readView.id).toBe("vol-b");
    vol.reset();
    expect(vol.index).toBe(0);
    expect(vol.readView.id).toBe("vol-a");
    vol.dispose();
  });

  it("accepts native WebGPU types cleanly with zero assertions", () => {
    const checkNativeTypes = (
      device: GPUDevice,
      encoder: GPUCommandEncoder,
      pipeline: GPUComputePipeline,
      bgA: GPUBindGroup,
      bgB: GPUBindGroup,
      timestampWrites: GPUComputePassTimestampWrites,
    ) => {
      const ind = createIndirectDispatchBuffer(device, 2);
      const indBuf: GPUBuffer = ind.buffer;
      ind.writeDispatch(device.queue, 0, { x: 64 });
      ind.resetDispatches(device.queue);

      const texPair = createTexturePair(device, { size: [64, 64], format: "rgba32float" });
      const readTex: GPUTexture = texPair.read;
      const readView: GPUTextureView = texPair.readView;

      const parity: 0 | 1 = dispatchResidentLoop(encoder, {
        label: "native-resident",
        steps: 8,
        initialParity: texPair.index,
        timestampWrites,
        stages: [
          {
            pipeline,
            bindGroupsByParity: [[bgA], [bgB]],
            indirect: { buffer: indBuf, offset: ind.byteOffsetOf(0) },
          },
        ],
      });

      dispatchCoalescedCompute(encoder, [
        { pipeline, bindGroups: [bgA], indirect: { buffer: indBuf, offset: 0 } },
      ]);
      dispatchChainedCompute(encoder, [
        { pipeline, bindGroups: [bgA], indirect: { buffer: indBuf } },
      ]);

      return { indBuf, readTex, readView, parity };
    };
    expect(checkNativeTypes).toBeFunction();
  });
});
