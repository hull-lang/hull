import { describe, expect, test } from "bun:test";
import {
  createComputeBatchRunner,
  type BatchDeviceLike,
  type BatchReadbackBufferLike,
} from "../src/compute_batch";

function createFakeDevice(opts?: {
  failSubmit?: boolean;
  deferMap?: boolean;
}) {
  let buffersCreated = 0;
  let buffersDestroyed = 0;
  let submits = 0;
  let dispatches = 0;
  let copies = 0;
  let workDoneCalls = 0;
  let unmaps = 0;
  let pendingMap = false;
  let resolveMap: (() => void) | null = null;
  const readoutBacking = new Float32Array([0.0, 0.0]);

  const device: BatchDeviceLike<string, string, string, string, string> = {
    queue: {
      submit(commandBuffers) {
        const list = Array.from(commandBuffers);
        if (opts?.failSubmit) throw new Error("synthetic submit failure");
        submits += list.length;
      },
      async onSubmittedWorkDone() {
        workDoneCalls += 1;
      },
    },
    createCommandEncoder() {
      return {
        beginComputePass() {
          return {
            setPipeline() {},
            setBindGroup() {},
            dispatchWorkgroups() {
              dispatches += 1;
              readoutBacking[0] = Math.max(0.001, 1.0 / (dispatches + 1));
              readoutBacking[1] = dispatches;
            },
            dispatchWorkgroupsIndirect() {
              dispatches += 1;
            },
            end() {},
          };
        },
        copyBufferToBuffer() {
          copies += 1;
        },
        finish() {
          return `cmd-${submits + 1}`;
        },
      };
    },
    createBuffer(desc): BatchReadbackBufferLike {
      buffersCreated += 1;
      let destroyed = false;
      return {
        size: desc.size,
        async mapAsync() {
          if (pendingMap) throw new Error("buffer already has a pending mapAsync");
          if (destroyed) throw new Error("buffer already destroyed");
          pendingMap = true;
          if (opts?.deferMap) {
            await new Promise<void>((res) => {
              resolveMap = res;
            });
          }
        },
        getMappedRange(offset = 0, size = desc.size) {
          return readoutBacking.buffer.slice(offset, offset + size);
        },
        unmap() {
          pendingMap = false;
          unmaps += 1;
        },
        destroy() {
          destroyed = true;
          buffersDestroyed += 1;
        },
      };
    },
  };

  return {
    device,
    releaseMap() {
      const fn = resolveMap;
      resolveMap = null;
      fn?.();
    },
    stats: () => ({
      buffersCreated,
      buffersDestroyed,
      submits,
      dispatches,
      copies,
      workDoneCalls,
      unmaps,
      pendingMap,
    }),
  };
}

// Compile-time type check ensuring real WebGPU `@webgpu/types` `GPUDevice` is accepted cleanly.
export function _typeCheckRealGpuDevice(
  device: GPUDevice,
  pipeline: GPUComputePipeline,
  bindGroup: GPUBindGroup,
  metricsBuf: GPUBuffer,
) {
  return createComputeBatchRunner({
    device,
    stages: [{ pipeline, bindGroups: [bindGroup], workgroups: [1] }],
    readout: { buffer: metricsBuf, floatCount: 2 },
    label: "real-gpu-check",
  });
}

describe("createComputeBatchRunner", () => {
  test("batches N steps per submit with a single reusable staging buffer and early stop", async () => {
    const fake = createFakeDevice();
    const runner = createComputeBatchRunner({
      device: fake.device,
      label: "mlp-train",
      stages: [
        {
          pipeline: "train_step",
          bindGroupsByParity: [["bg-even"], ["bg-odd"]],
          workgroups: [1],
        },
      ],
      readout: { buffer: "metrics-buf", byteOffset: 0, floatCount: 2 },
    });

    const first = await runner.runBatch(50);
    expect(first).not.toBeNull();
    expect(first?.[1]).toBe(50);
    expect(runner.totalSteps).toBe(50);
    expect(runner.parity).toBe(0);

    const seen: number[] = [];
    const summary = await runner.runBatches(500, 100, (metrics, completed) => {
      expect(metrics).toBe(first);
      seen.push(completed);
      if (completed >= 200) return false;
      return true;
    });

    expect(seen).toEqual([100, 200]);
    expect(summary.totalSteps).toBe(200);
    expect(summary.submits).toBe(2);
    expect(summary.stoppedEarly).toBe(true);
    expect(runner.totalSteps).toBe(250);

    const st = fake.stats();
    expect(st.buffersCreated).toBe(1);
    expect(st.submits).toBe(3);
    expect(st.dispatches).toBe(250);
    expect(st.copies).toBe(3);

    runner.dispose();
    runner.dispose();
    expect(runner.disposed).toBe(true);
    expect(fake.stats().buffersDestroyed).toBe(1);
    await expect(runner.runBatch(10)).rejects.toThrow("dispose()");
  });

  test("works without readout, preserves parity on submit error, and rejects overlapping/mid-flight dispose", async () => {
    const fake = createFakeDevice();
    const runner = createComputeBatchRunner({
      device: fake.device,
      stages: [{ pipeline: "step", bindGroups: ["bg0"], workgroups: [4] }],
    });

    const out = await runner.runBatch(7);
    expect(out).toBeNull();
    expect(runner.parity).toBe(1);
    expect(fake.stats().buffersCreated).toBe(0);
    expect(fake.stats().workDoneCalls).toBe(1);
    runner.dispose();

    // Failed submit must not advance parity or totalSteps
    const failFake = createFakeDevice({ failSubmit: true });
    const failRunner = createComputeBatchRunner({
      device: failFake.device,
      stages: [{ pipeline: "step", bindGroupsByParity: [["e"], ["o"]], workgroups: [1] }],
    });
    await expect(failRunner.runBatch(1)).rejects.toThrow("synthetic submit failure");
    expect(failRunner.parity).toBe(0);
    expect(failRunner.totalSteps).toBe(0);
    failRunner.dispose();

    // Overlapping runBatch rejected and mid-flight dispose unmaps + destroys cleanly without null deref
    const deferFake = createFakeDevice({ deferMap: true });
    const deferRunner = createComputeBatchRunner({
      device: deferFake.device,
      stages: [{ pipeline: "step", bindGroups: ["bg0"], workgroups: [1] }],
      readout: { buffer: "m", floatCount: 2 },
    });
    const p1 = deferRunner.runBatch(1);
    await expect(deferRunner.runBatch(1)).rejects.toThrow("overlapping");
    deferRunner.dispose();
    deferFake.releaseMap();
    await expect(p1).rejects.toThrow("disposed");
    expect(deferFake.stats().unmaps).toBe(1);
    expect(deferFake.stats().buffersDestroyed).toBe(1);

    expect(() =>
      createComputeBatchRunner({
        device: fake.device,
        stages: [{ pipeline: "step", bindGroups: ["bg0"], workgroups: [1] }],
        readout: { buffer: "m", byteOffset: 2, floatCount: 1 },
      }),
    ).toThrow("multiple of 4");
  });
});
