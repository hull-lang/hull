import { describe, expect, test } from "bun:test";
import {
  createComputeBatchRunner,
  type BatchCommandEncoderLike,
  type BatchDeviceLike,
  type BatchReadbackBufferLike,
} from "../src/compute_batch";

function createFakeBatchDevice(metricsSeq: readonly number[][]) {
  let submitCount = 0;
  let dispatchCount = 0;
  let buffersCreated = 0;
  let buffersDestroyed = 0;
  let mapCount = 0;
  let unmapCount = 0;
  let lastCopiedOffset = -1;

  const stagingBufs: BatchReadbackBufferLike[] = [];

  const device: BatchDeviceLike<string, string, { label: string }, { id: string }> = {
    queue: {
      submit(cbs) {
        expect(cbs.length).toBe(1);
        submitCount += 1;
      },
      async onSubmittedWorkDone() {},
    },
    createCommandEncoder(): BatchCommandEncoderLike<string, string, { label: string }, { id: string }> {
      return {
        beginComputePass() {
          return {
            setPipeline() {},
            setBindGroup() {},
            dispatchWorkgroups() {
              dispatchCount += 1;
            },
            end() {},
          };
        },
        copyBufferToBuffer(_src, srcOffset) {
          lastCopiedOffset = srcOffset;
        },
        finish() {
          return { ok: true };
        },
      };
    },
    createBuffer(desc) {
      buffersCreated += 1;
      const raw = new ArrayBuffer(desc.size);
      const view = new Float32Array(raw);
      const buf: BatchReadbackBufferLike = {
        size: desc.size,
        async mapAsync() {
          mapCount += 1;
          const seq = metricsSeq[Math.min(submitCount - 1, metricsSeq.length - 1)] ?? [0];
          for (let i = 0; i < view.length; i++) view[i] = seq[i] ?? 0;
        },
        getMappedRange() {
          return raw;
        },
        unmap() {
          unmapCount += 1;
        },
        destroy() {
          buffersDestroyed += 1;
        },
      };
      stagingBufs.push(buf);
      return buf;
    },
  };

  return {
    device,
    stats: () => ({ submitCount, dispatchCount, buffersCreated, buffersDestroyed, mapCount, unmapCount, lastCopiedOffset }),
  };
}

describe("createComputeBatchRunner", () => {
  test("batches N steps into 1 submit, reuses 1 staging buffer, tracks parity, and supports early stop", async () => {
    const fake = createFakeBatchDevice([[1.0, 0.5], [0.25, 0.1], [0.01, 0.005]]);
    const runner = createComputeBatchRunner({
      device: fake.device,
      label: "train-mlp",
      stages: [
        { pipeline: "fwd_bwd", bindGroupsByParity: [["bg_even"], ["bg_odd"]], workgroups: [16] },
        { pipeline: "adamw", bindGroups: ["bg_opt"], workgroups: [4] },
      ],
      readout: { buffer: { id: "loss" }, byteOffset: 8, floatCount: 2 },
    });

    const seen: Array<{ step: number; loss: number }> = [];
    const summary = await runner.runBatches(192, 64, (metrics, step) => {
      if (metrics === null) throw new Error("expected readout metrics");
      const loss = metrics[0] ?? Number.NaN;
      seen.push({ step, loss });
      if (loss <= 0.25) return false;
      return true;
    });

    expect(summary.totalSteps).toBe(128);
    expect(summary.submits).toBe(2);
    expect(summary.stoppedEarly).toBe(true);
    expect(summary.endParity).toBe(0);
    expect(runner.totalSteps).toBe(128);
    expect(seen).toEqual([
      { step: 64, loss: 1.0 },
      { step: 128, loss: 0.25 },
    ]);

    const st = fake.stats();
    expect(st.submitCount).toBe(2);
    expect(st.dispatchCount).toBe(256); // 128 steps * 2 stages
    expect(st.buffersCreated).toBe(1); // single pre-allocated staging buffer
    expect(st.mapCount).toBe(2);
    expect(st.unmapCount).toBe(2);
    expect(st.lastCopiedOffset).toBe(8);

    // Odd step flips parity cleanly
    await runner.runBatch(3);
    expect(runner.parity).toBe(1);
    expect(runner.totalSteps).toBe(131);

    // Idempotent dispose destroys staging buffer once and rejects subsequent calls
    runner.dispose();
    runner.dispose();
    expect(runner.disposed).toBe(true);
    expect(fake.stats().buffersDestroyed).toBe(1);
    await expect(runner.runBatch(1)).rejects.toThrow(/dispose/);
  });

  test("validates readout alignment and step counts fail-fast", () => {
    const fake = createFakeBatchDevice([]);
    expect(() =>
      createComputeBatchRunner({
        device: fake.device,
        stages: [],
        readout: { buffer: { id: "loss" }, byteOffset: 2, floatCount: 1 },
      }),
    ).toThrow(/multiple of 4/);
    expect(() =>
      createComputeBatchRunner({
        device: fake.device,
        stages: [],
        readout: { buffer: { id: "loss" }, floatCount: 0 },
      }),
    ).toThrow(/positive integer/);
  });
});
