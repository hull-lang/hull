import { describe, expect, test } from "bun:test";
import {
  classifyMemoryTier,
  createMemoryBudgetSentinel,
  createTuneCache,
  recommendedWasmThreads,
  selectComputeBackend,
} from "../src/index";

const MB = 1024 * 1024;

function makeMockStorage(initial?: Record<string, string>): Storage {
  const map = new Map<string, string>(Object.entries(initial ?? {}));
  return {
    get length() {
      return map.size;
    },
    clear() {
      map.clear();
    },
    getItem(key) {
      return map.get(key) ?? null;
    },
    key(index) {
      return Array.from(map.keys())[index] ?? null;
    },
    removeItem(key) {
      map.delete(key);
    },
    setItem(key, value) {
      map.set(key, value);
    },
  };
}

function makeThrowingStorage(): Storage {
  const boom = (): never => {
    throw new Error("QuotaExceededError: storage disabled");
  };
  return {
    get length() {
      return 0;
    },
    clear: boom,
    getItem: boom,
    key: boom,
    removeItem: boom,
    setItem: boom,
  };
}

describe("classifyMemoryTier & createMemoryBudgetSentinel", () => {
  test("classifies discrete, uma, and mobile adapters accurately", () => {
    expect(classifyMemoryTier({ vendor: "nvidia", description: "NVIDIA RTX 4090" }, false)).toBe(
      "discrete",
    );
    expect(classifyMemoryTier({ vendor: "amd", description: "AMD Radeon RX 7900 XTX" }, false)).toBe(
      "discrete",
    );
    expect(classifyMemoryTier(null, false)).toBe("discrete");
    expect(classifyMemoryTier({ vendor: "apple", architecture: "metal-3" }, false)).toBe("uma");
    expect(classifyMemoryTier({ vendor: "intel", description: "Intel Iris Xe Graphics" }, false)).toBe(
      "uma",
    );
    expect(classifyMemoryTier({ vendor: "amd", description: "AMD Radeon 780M Graphics" }, false)).toBe(
      "uma",
    );
    expect(classifyMemoryTier({ vendor: "nvidia", description: "RTX 4090" }, true)).toBe("mobile");
    expect(classifyMemoryTier({ vendor: "qualcomm", description: "Adreno 750" }, true)).toBe(
      "mobile",
    );
  });

  test("applies tier defaults and caps initial budget using maxBufferSize", () => {
    const discrete = createMemoryBudgetSentinel({
      adapterInfo: { vendor: "nvidia" },
      isMobile: false,
      storage: null,
    });
    expect(discrete.tier).toBe("discrete");
    expect(discrete.budgetBytes).toBe(2560 * MB);

    const uma = createMemoryBudgetSentinel({
      adapterInfo: { vendor: "apple" },
      isMobile: false,
      storage: null,
    });
    expect(uma.tier).toBe("uma");
    expect(uma.budgetBytes).toBe(2048 * MB);

    const mobile = createMemoryBudgetSentinel({ isMobile: true, storage: null });
    expect(mobile.tier).toBe("mobile");
    expect(mobile.budgetBytes).toBe(1024 * MB);

    const capped = createMemoryBudgetSentinel({
      adapterInfo: { vendor: "nvidia" },
      isMobile: false,
      maxBufferSize: 256 * MB,
      storage: null,
    });
    expect(capped.budgetBytes).toBe(1024 * MB);
  });

  test("normal guardAllocation writes pending marker before allocate and clears after confirm", async () => {
    const storage = makeMockStorage();
    const key = "test-sentinel-key";
    let t = 1000;
    const sentinel = createMemoryBudgetSentinel({
      storageKey: key,
      storage,
      isMobile: false,
      adapterInfo: { vendor: "apple" },
      now: () => t,
    });

    let seenDuringAllocate: unknown = null;
    let seenDuringConfirm: unknown = null;
    const allocBytes = 512 * MB;

    const handle = await sentinel.guardAllocation(
      allocBytes,
      async () => {
        const raw = storage.getItem(key);
        expect(raw).not.toBeNull();
        seenDuringAllocate = JSON.parse(raw ?? "{}");
        t = 1250;
        return { id: "gpu-buf-1" };
      },
      async (res) => {
        expect(res.id).toBe("gpu-buf-1");
        const raw = storage.getItem(key);
        seenDuringConfirm = JSON.parse(raw ?? "{}");
      },
    );

    expect(handle).toEqual({ id: "gpu-buf-1" });
    expect(seenDuringAllocate).toMatchObject({ pendingBytes: allocBytes, startedAt: 1000 });
    expect(seenDuringConfirm).toMatchObject({ pendingBytes: allocBytes });
    expect(JSON.parse(storage.getItem(key) ?? "{}")).toMatchObject({
      pendingBytes: null,
      startedAt: null,
    });
    expect(sentinel.recoveredFromOomCrash).toBe(false);
    expect(sentinel.lastCrashBytes).toBeNull();
  });

  test("detects silent OOM tab kill from leftover pending marker and ratchets repeatedly down to minBudgetMb floor", () => {
    const storage = makeMockStorage();
    const key = "oom-ratchet-key";

    // Simulate previous tab killed mid-allocation at 1600 MB.
    storage.setItem(
      key,
      JSON.stringify({
        pendingBytes: 1600 * MB,
        startedAt: 42,
        budgetBytes: 2048 * MB,
      }),
    );

    const boot1 = createMemoryBudgetSentinel({
      storageKey: key,
      storage,
      isMobile: false,
      adapterInfo: { vendor: "apple" },
      minBudgetMb: 256,
      crashRatchetRatio: 0.75,
    });
    expect(boot1.recoveredFromOomCrash).toBe(true);
    expect(boot1.lastCrashBytes).toBe(1600 * MB);
    expect(boot1.budgetBytes).toBe(1200 * MB);
    expect(boot1.canFit(1200 * MB)).toBe(true);
    expect(boot1.canFit(1201 * MB)).toBe(false);

    // Marker should now be cleared, so a clean reload preserves the ratcheted budget without flagging another crash.
    const cleanReload = createMemoryBudgetSentinel({
      storageKey: key,
      storage,
      isMobile: false,
      adapterInfo: { vendor: "apple" },
      minBudgetMb: 256,
      crashRatchetRatio: 0.75,
    });
    expect(cleanReload.recoveredFromOomCrash).toBe(false);
    expect(cleanReload.budgetBytes).toBe(1200 * MB);
    expect(cleanReload.lastCrashBytes).toBe(1600 * MB);

    // Repeated silent crash near floor ratchets down to minBudgetMb (256 MB) and never goes below.
    storage.setItem(
      key,
      JSON.stringify({
        pendingBytes: 300 * MB,
        startedAt: 99,
        budgetBytes: 1200 * MB,
      }),
    );
    const boot2 = createMemoryBudgetSentinel({
      storageKey: key,
      storage,
      isMobile: false,
      adapterInfo: { vendor: "apple" },
      minBudgetMb: 256,
      crashRatchetRatio: 0.75,
    });
    expect(boot2.recoveredFromOomCrash).toBe(true);
    expect(boot2.lastCrashBytes).toBe(300 * MB);
    expect(boot2.budgetBytes).toBe(256 * MB);

    // resetBudget restores tier default and clears persisted ratchet.
    boot2.resetBudget();
    expect(boot2.budgetBytes).toBe(2048 * MB);
    expect(boot2.lastCrashBytes).toBeNull();
    expect(storage.getItem(key)).toBeNull();
  });

  test("rejects negative/non-finite bytes, enforces budgetBytes ceiling, and ratchets on explicit OOM errors", async () => {
    const storage = makeMockStorage();
    const sentinel = createMemoryBudgetSentinel({
      storage,
      isMobile: true,
      defaultMobileMb: 1024,
      minBudgetMb: 128,
      crashRatchetRatio: 0.75,
    });

    await expect(sentinel.guardAllocation(-1, () => 1)).rejects.toThrow(RangeError);
    await expect(sentinel.guardAllocation(Number.NaN, () => 1)).rejects.toThrow(RangeError);
    await expect(sentinel.guardAllocation(1025 * MB, () => 1)).rejects.toThrow(/exceeds VRAM budget/);

    // Non-OOM JS error clears pending marker without ratcheting by default.
    await expect(
      sentinel.guardAllocation(800 * MB, () => {
        throw new Error("shader syntax bug");
      }),
    ).rejects.toThrow("shader syntax bug");
    expect(sentinel.budgetBytes).toBe(1024 * MB);

    // Explicit OOM error clears pending marker AND ratchets budget.
    await expect(
      sentinel.guardAllocation(800 * MB, () => {
        throw new Error("GPUOutOfMemoryError: out of memory allocating storage buffer");
      }),
    ).rejects.toThrow(/out of memory/i);
    expect(sentinel.budgetBytes).toBe(600 * MB);
    expect(sentinel.lastCrashBytes).toBe(800 * MB);

    // ratchetOnError: true ratchets even on generic error messages.
    await expect(
      sentinel.guardAllocation(
        500 * MB,
        () => {
          throw new Error("device lost");
        },
        undefined,
        { ratchetOnError: true },
      ),
    ).rejects.toThrow("device lost");
    expect(sentinel.budgetBytes).toBe(375 * MB);

    // Manual override persists across reloads.
    sentinel.setBudgetBytes(700 * MB);
    expect(sentinel.budgetBytes).toBe(700 * MB);
    const reloaded = createMemoryBudgetSentinel({ storage, isMobile: true });
    expect(reloaded.budgetBytes).toBe(700 * MB);
  });

  test("recovers gracefully from corrupt JSON and throwing Storage", async () => {
    const corruptStorage = makeMockStorage({ "corrupt-key": "{not-valid-json!!!" });
    const s1 = createMemoryBudgetSentinel({
      storageKey: "corrupt-key",
      storage: corruptStorage,
      isMobile: true,
    });
    expect(s1.recoveredFromOomCrash).toBe(false);
    expect(s1.budgetBytes).toBe(1024 * MB);
    expect(corruptStorage.getItem("corrupt-key")).toBeNull();

    const s2 = createMemoryBudgetSentinel({
      storage: makeThrowingStorage(),
      isMobile: false,
      adapterInfo: { vendor: "apple" },
    });
    expect(s2.budgetBytes).toBe(2048 * MB);
    const val = await s2.guardAllocation(64 * MB, () => "ok");
    expect(val).toBe("ok");
    s2.setBudgetBytes(512 * MB);
    expect(s2.budgetBytes).toBe(512 * MB);
    s2.resetBudget();
    expect(s2.budgetBytes).toBe(2048 * MB);
  });

  test("validates crashRatchetRatio bounds", () => {
    expect(() =>
      createMemoryBudgetSentinel({ crashRatchetRatio: 0.1, storage: null }),
    ).toThrow(RangeError);
    expect(() =>
      createMemoryBudgetSentinel({ crashRatchetRatio: 0.96, storage: null }),
    ).toThrow(RangeError);
  });
});

describe("recommendedWasmThreads", () => {
  test("returns 1 when not cross-origin isolated", () => {
    expect(
      recommendedWasmThreads({
        crossOriginIsolated: false,
        hardwareConcurrency: 16,
        isMobile: false,
      }),
    ).toBe(1);
    expect(
      recommendedWasmThreads({
        crossOriginIsolated: false,
        hardwareConcurrency: 8,
        isMobile: true,
      }),
    ).toBe(1);
  });

  test("avoids the mobile big.LITTLE 2-3 thread barrier cliff across core counts", () => {
    expect(
      recommendedWasmThreads({
        crossOriginIsolated: true,
        isMobile: true,
        hardwareConcurrency: 4,
      }),
    ).toBe(1);
    expect(
      recommendedWasmThreads({
        crossOriginIsolated: true,
        isMobile: true,
        hardwareConcurrency: 5,
      }),
    ).toBe(1);
    expect(
      recommendedWasmThreads({
        crossOriginIsolated: true,
        isMobile: true,
        hardwareConcurrency: 5,
        maxThreads: 4,
      }),
    ).toBe(4);
    expect(
      recommendedWasmThreads({
        crossOriginIsolated: true,
        isMobile: true,
        hardwareConcurrency: 6,
      }),
    ).toBe(4);
    expect(
      recommendedWasmThreads({
        crossOriginIsolated: true,
        isMobile: true,
        hardwareConcurrency: 8,
      }),
    ).toBe(6);

    // Exhaustive check: mobile recommendation never lands on the 2T or 3T cliff.
    for (let cores = 1; cores <= 16; cores++) {
      for (const maxThreads of [undefined, 1, 2, 3, 4, 6, 8]) {
        const opts =
          maxThreads === undefined
            ? { crossOriginIsolated: true, isMobile: true, hardwareConcurrency: cores }
            : { crossOriginIsolated: true, isMobile: true, hardwareConcurrency: cores, maxThreads };
        const rec = recommendedWasmThreads(opts);
        expect(rec).not.toBe(2);
        expect(rec).not.toBe(3);
      }
    }
  });

  test("scales desktop threads to cores - 1 capped by maxThreads", () => {
    expect(
      recommendedWasmThreads({
        crossOriginIsolated: true,
        isMobile: false,
        hardwareConcurrency: 16,
      }),
    ).toBe(15);
    expect(
      recommendedWasmThreads({
        crossOriginIsolated: true,
        isMobile: false,
        hardwareConcurrency: 32,
      }),
    ).toBe(16);
    expect(
      recommendedWasmThreads({
        crossOriginIsolated: true,
        isMobile: false,
        hardwareConcurrency: 16,
        maxThreads: 8,
      }),
    ).toBe(8);
  });
});

describe("selectComputeBackend", () => {
  test("picks webgpu on fast desktop when speedup clears margin and compile is within budget", async () => {
    const decision = await selectComputeBackend({
      hasWebGpu: true,
      isMobile: false,
      hardwareConcurrency: 16,
      crossOriginIsolated: true,
      probeWasm: () => ({ stepMs: 4.5 }),
      probeGpu: async () => ({ stepMs: 0.6, compileMs: 180 }),
    });

    expect(decision.backend).toBe("webgpu");
    expect(decision.reason).toBe("faster");
    expect(decision.gpuStepMs).toBe(0.6);
    expect(decision.gpuCompileMs).toBe(180);
    expect(decision.wasmStepMs).toBe(4.5);
    expect(decision.wasmThreads).toBe(15);
    expect(decision.cached).toBe(false);
  });

  test("demotes to wasm when mobile WebGPU compile stalls past maxGpuCompileMs (Ninada 7700 ms scenario)", async () => {
    const decision = await selectComputeBackend({
      hasWebGpu: true,
      isMobile: true,
      hardwareConcurrency: 8,
      crossOriginIsolated: true,
      probeWasm: () => ({ stepMs: 8.2 }),
      probeGpu: async () => ({ stepMs: 3.1, compileMs: 7700 }),
    });

    expect(decision.backend).toBe("wasm");
    expect(decision.reason).toBe("gpu-compile-timeout");
    expect(decision.gpuStepMs).toBe(3.1);
    expect(decision.gpuCompileMs).toBe(7700);
    expect(decision.wasmStepMs).toBe(8.2);
    expect(decision.wasmThreads).toBe(6);
    expect(decision.cached).toBe(false);
  });

  test("picks wasm when GPU is slower than Wasm, fails, or is unavailable", async () => {
    const slowerGpu = await selectComputeBackend({
      hasWebGpu: true,
      isMobile: false,
      probeWasm: () => ({ stepMs: 1.0 }),
      probeGpu: async () => ({ stepMs: 0.98, compileMs: 50 }), // 0.98 * 1.05 = 1.029 >= 1.0
    });
    expect(slowerGpu.backend).toBe("wasm");
    expect(slowerGpu.reason).toBe("faster");

    const failedGpu = await selectComputeBackend({
      hasWebGpu: true,
      isMobile: false,
      probeWasm: () => ({ stepMs: 2.0 }),
      probeGpu: async () => {
        throw new Error("GPUDevice lost");
      },
    });
    expect(failedGpu.backend).toBe("wasm");
    expect(failedGpu.reason).toBe("gpu-failed");
    expect(failedGpu.gpuStepMs).toBeNull();
    expect(failedGpu.gpuCompileMs).toBeNull();
    expect(failedGpu.wasmStepMs).toBe(2.0);

    const noGpu = await selectComputeBackend({
      hasWebGpu: false,
      isMobile: false,
      probeWasm: () => ({ stepMs: 3.5 }),
      probeGpu: async () => {
        throw new Error("should not be invoked");
      },
    });
    expect(noGpu.backend).toBe("wasm");
    expect(noGpu.reason).toBe("gpu-unavailable");
    expect(noGpu.wasmStepMs).toBe(3.5);
  });

  test("caches decisions and invalidates cached webgpu if hasWebGpu later becomes false", async () => {
    const cache = createTuneCache({ indexedDB: null, localStorage: null });
    const adapterInfo = { vendor: "apple", architecture: "metal-3" };
    let gpuProbeCalls = 0;
    let wasmProbeCalls = 0;

    const first = await selectComputeBackend({
      hasWebGpu: true,
      cache,
      cacheKey: "sim-kernel-v1",
      adapterInfo,
      isMobile: false,
      hardwareConcurrency: 12,
      crossOriginIsolated: true,
      probeWasm: () => {
        wasmProbeCalls += 1;
        return { stepMs: 5.0 };
      },
      probeGpu: async () => {
        gpuProbeCalls += 1;
        return { stepMs: 0.8, compileMs: 120 };
      },
    });
    expect(first.backend).toBe("webgpu");
    expect(first.cached).toBe(false);
    expect(gpuProbeCalls).toBe(1);
    expect(wasmProbeCalls).toBe(1);

    // Second call hits cache without invoking either probe.
    const second = await selectComputeBackend({
      hasWebGpu: true,
      cache,
      cacheKey: "sim-kernel-v1",
      adapterInfo,
      isMobile: false,
      hardwareConcurrency: 12,
      crossOriginIsolated: true,
      probeWasm: () => {
        wasmProbeCalls += 1;
        return { stepMs: 5.0 };
      },
      probeGpu: async () => {
        gpuProbeCalls += 1;
        return { stepMs: 0.8, compileMs: 120 };
      },
    });
    expect(second.backend).toBe("webgpu");
    expect(second.reason).toBe("cached");
    expect(second.cached).toBe(true);
    expect(gpuProbeCalls).toBe(1);
    expect(wasmProbeCalls).toBe(1);

    // Third call flips hasWebGpu -> false: cached webgpu MUST NOT be returned.
    const third = await selectComputeBackend({
      hasWebGpu: false,
      cache,
      cacheKey: "sim-kernel-v1",
      adapterInfo,
      isMobile: false,
      hardwareConcurrency: 12,
      crossOriginIsolated: true,
      probeWasm: () => {
        wasmProbeCalls += 1;
        return { stepMs: 4.8 };
      },
      probeGpu: async () => {
        gpuProbeCalls += 1;
        return { stepMs: 0.8, compileMs: 120 };
      },
    });
    expect(third.backend).toBe("wasm");
    expect(third.reason).toBe("gpu-unavailable");
    expect(third.cached).toBe(false);
    expect(third.wasmStepMs).toBe(4.8);
    expect(gpuProbeCalls).toBe(1);
    expect(wasmProbeCalls).toBe(2);

    cache.close();
  });

  test("returns wasm-unavailable when WebGPU succeeds and no Wasm probe is available", async () => {
    const decision = await selectComputeBackend({
      hasWebGpu: true,
      isMobile: false,
      probeGpu: async () => ({ stepMs: 1.2, compileMs: 90 }),
    });
    expect(decision.backend).toBe("webgpu");
    expect(decision.reason).toBe("wasm-unavailable");
    expect(decision.wasmStepMs).toBeNull();
  });
});
