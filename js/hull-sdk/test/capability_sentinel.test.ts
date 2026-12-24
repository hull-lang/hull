import { describe, expect, test } from "bun:test";
import {
  classifyMemoryTier,
  createMemoryBudgetSentinel,
  createTuneCache,
  recommendedWasmThreads,
  selectComputeBackend,
  type LockManagerLike,
  type SentinelWindowLike,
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

function makeMockLocks(): {
  readonly locks: LockManagerLike;
  readonly heldNames: () => string[];
  readonly forceRelease: (name: string) => void;
} {
  const held = new Set<string>();
  const waiters = new Map<string, Array<() => void>>();

  const releaseName = (name: string): void => {
    held.delete(name);
    const q = waiters.get(name);
    const next = q?.shift();
    if (q && q.length === 0) waiters.delete(name);
    if (next) next();
  };

  const locks: LockManagerLike = {
    async request<T>(
      name: string,
      options: { readonly ifAvailable?: boolean },
      callback: (lock: object | null) => Promise<T> | T,
    ): Promise<T> {
      while (held.has(name)) {
        if (options.ifAvailable) {
          return await callback(null);
        }
        await new Promise<void>((resolve) => {
          let q = waiters.get(name);
          if (!q) {
            q = [];
            waiters.set(name, q);
          }
          q.push(resolve);
        });
      }
      held.add(name);
      try {
        return await callback({ name });
      } finally {
        releaseName(name);
      }
    },
    async query() {
      return { held: Array.from(held).map((name) => ({ name })) };
    },
  };
  return {
    locks,
    heldNames: () => Array.from(held),
    forceRelease: releaseName,
  };
}

function createDeferred<T>(): {
  readonly promise: Promise<T>;
  readonly resolve: (value: T) => void;
} {
  let resolveFn: (value: T) => void = () => {};
  const promise = new Promise<T>((resolve) => {
    resolveFn = resolve;
  });
  return { promise, resolve: resolveFn };
}

function makeMockWindow(): {
  readonly win: SentinelWindowLike;
  readonly listenerCount: () => number;
  readonly dispatchPageHide: () => void;
} {
  const listeners = new Set<() => void>();
  return {
    win: {
      addEventListener(_type, fn) {
        listeners.add(fn);
      },
      removeEventListener(_type, fn) {
        listeners.delete(fn);
      },
    },
    listenerCount: () => listeners.size,
    dispatchPageHide: () => {
      for (const fn of Array.from(listeners)) fn();
    },
  };
}

describe("classifyMemoryTier & createMemoryBudgetSentinel", () => {
  test("classifies discrete, uma, and mobile adapters conservatively (including AMD trademark stripping & unknown desktop -> uma)", () => {
    expect(classifyMemoryTier({ vendor: "nvidia", description: "NVIDIA RTX 4090" }, false)).toBe(
      "discrete",
    );
    expect(classifyMemoryTier({ vendor: "amd", description: "AMD Radeon RX 7900 XTX" }, false)).toBe(
      "discrete",
    );
    // Conservative unknown/missing desktop adapter -> uma (P2 #10).
    expect(classifyMemoryTier(null, false)).toBe("uma");
    expect(classifyMemoryTier(undefined, false)).toBe("uma");
    expect(classifyMemoryTier({ vendor: "unknown-vendor" }, false)).toBe("uma");
    expect(classifyMemoryTier({ vendor: "apple", architecture: "metal-3" }, false)).toBe("uma");
    expect(classifyMemoryTier({ vendor: "intel", description: "Intel Iris Xe Graphics" }, false)).toBe(
      "uma",
    );
    // AMD iGPUs with (TM)/(R) trademarks and gcn-5 / Vega / 780M / 680M (P2 #10).
    expect(
      classifyMemoryTier({ vendor: "amd", description: "AMD Radeon(TM) Graphics" }, false),
    ).toBe("uma");
    expect(
      classifyMemoryTier({ vendor: "amd", description: "AMD Radeon(R) 780M Graphics" }, false),
    ).toBe("uma");
    expect(
      classifyMemoryTier({ vendor: "amd", description: "AMD Radeon™ 680M" }, false),
    ).toBe("uma");
    expect(
      classifyMemoryTier({ vendor: "amd", architecture: "gcn-5", description: "AMD Radeon Vega" }, false),
    ).toBe("uma");
    expect(classifyMemoryTier({ vendor: "nvidia", description: "RTX 4090" }, true)).toBe("mobile");
    expect(classifyMemoryTier({ vendor: "qualcomm", description: "Adreno 750" }, true)).toBe(
      "mobile",
    );
  });

  test("detects iPadOS desktop-mode UA (Macintosh + maxTouchPoints > 1) as mobile (P2 #10)", () => {
    const originalNavigator = globalThis.navigator;
    Object.defineProperty(globalThis, "navigator", {
      configurable: true,
      value: {
        userAgent:
          "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.0 Safari/605.1.15",
        maxTouchPoints: 5,
      },
    });
    try {
      expect(classifyMemoryTier({ vendor: "apple", architecture: "metal-3" })).toBe("mobile");
    } finally {
      Object.defineProperty(globalThis, "navigator", {
        configurable: true,
        value: originalNavigator,
      });
    }
  });

  test("applies tier defaults, caps with maxBufferSize without minBudgetMb override, and rejects single allocation > maxBufferSize (P2 #8)", async () => {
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

    // Small maxBufferSize (16 MB -> aggregate 64 MB) must NOT be overridden upward by minBudgetMb (128 MB).
    const smallCap = createMemoryBudgetSentinel({
      adapterInfo: { vendor: "nvidia" },
      isMobile: false,
      maxBufferSize: 16 * MB,
      minBudgetMb: 128,
      storage: null,
    });
    expect(smallCap.budgetBytes).toBe(64 * MB);
    expect(smallCap.canFit(16 * MB)).toBe(true);
    expect(smallCap.canFit(17 * MB)).toBe(false);
    await expect(smallCap.guardAllocation(17 * MB, () => "nope")).rejects.toThrow(
      /exceeds device maxBufferSize/,
    );
  });

  test("normal guardAllocation writes pending marker without persisting untouched default budget and clears after confirm (P2 #6)", async () => {
    const storage = makeMockStorage();
    const key = "test-sentinel-key";
    let t = 1000;
    const sentinel = createMemoryBudgetSentinel({
      storageKey: key,
      storage,
      locks: null,
      window: null,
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
        expect(sentinel.activePendingBytes).toBe(allocBytes);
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
    expect(sentinel.activePendingBytes).toBe(0);
    expect(seenDuringAllocate).toMatchObject({ pendingBytes: allocBytes, startedAt: 1000 });
    expect(seenDuringConfirm).toMatchObject({ pendingBytes: allocBytes });
    const after = JSON.parse(storage.getItem(key) ?? "{}");
    expect(after).toMatchObject({ pendingBytes: null, startedAt: null });
    // Untouched default budget must NOT be persisted into storage.
    expect("ratchetedBudgetBytes" in after).toBe(false);
    expect("budgetBytes" in after).toBe(false);
    expect(sentinel.recoveredFromOomCrash).toBe(false);
    expect(sentinel.lastCrashBytes).toBeNull();
  });

  test("rejects concurrent allocations exceeding budgetBytes and ratchets cleanly without stalling when crashBytes > budgetBytes (P1 #1)", async () => {
    const storage = makeMockStorage();
    const sentinel = createMemoryBudgetSentinel({
      storage,
      locks: null,
      window: null,
      isMobile: true,
      defaultMobileMb: 1000,
      minBudgetMb: 128,
      crashRatchetRatio: 0.75,
    });

    const firstDeferred = createDeferred<string>();
    const first = sentinel.guardAllocation(600 * MB, () => firstDeferred.promise);

    expect(sentinel.activePendingBytes).toBe(600 * MB);
    expect(sentinel.canFit(400 * MB)).toBe(true);
    expect(sentinel.canFit(401 * MB)).toBe(false);

    // Concurrent 600 MB + 500 MB > 1000 MB must fail fast immediately.
    await expect(sentinel.guardAllocation(500 * MB, () => "second")).rejects.toThrow(
      /exceeds VRAM budget/,
    );
    expect(sentinel.activePendingBytes).toBe(600 * MB);

    firstDeferred.resolve("first-ok");
    expect(await first).toBe("first-ok");
    expect(sentinel.activePendingBytes).toBe(0);

    // Ratchet stall guard: leftover crash marker with sum >= budget / ratio still ratchets downward.
    storage.setItem(
      "stall-key",
      JSON.stringify({
        pendingBytes: 1800 * MB,
        startedAt: 10,
      }),
    );
    const recovered = createMemoryBudgetSentinel({
      storageKey: "stall-key",
      storage,
      locks: null,
      window: null,
      isMobile: true,
      defaultMobileMb: 1000,
      minBudgetMb: 128,
      crashRatchetRatio: 0.75,
    });
    expect(recovered.recoveredFromOomCrash).toBe(true);
    // Math.floor(Math.min(1000 MB, 1800 MB) * 0.75) === 750 MB (never stalled at 1000 MB!)
    expect(recovered.budgetBytes).toBe(750 * MB);
  });

  test("cross-tab Web Locks prevent live tab false-positive crashes, detect dead tab crashes, and preserve tighter ratchets across tabs (P1 #2)", async () => {
    const storage = makeMockStorage();
    const key = "cross-tab-key";
    const { locks, heldNames, forceRelease } = makeMockLocks();

    const tabA = createMemoryBudgetSentinel({
      storageKey: key,
      storage,
      locks,
      window: null,
      instanceId: "tab-a",
      isMobile: false,
      adapterInfo: { vendor: "apple" },
    });

    const allocADeferred = createDeferred<string>();
    const allocA = tabA.guardAllocation(800 * MB, () => allocADeferred.promise);
    // Allow lock acquisition microtask to settle.
    await Promise.resolve();
    await Promise.resolve();
    expect(heldNames()).toEqual([`hull-vram-lock:${key}:tab-a`]);

    // Tab B starts while Tab A holds its lock -> NOT an OOM crash!
    const tabB = createMemoryBudgetSentinel({
      storageKey: key,
      storage,
      locks,
      window: null,
      instanceId: "tab-b",
      isMobile: false,
      adapterInfo: { vendor: "apple" },
    });
    await tabB.ready;
    expect(tabB.recoveredFromOomCrash).toBe(false);
    expect(tabB.budgetBytes).toBe(2048 * MB);

    // Tab B experiences an OOM error and ratchets to 900 MB.
    await expect(
      tabB.guardAllocation(1200 * MB, () => {
        throw new Error("out of device memory");
      }),
    ).rejects.toThrow(/out of device memory/);
    expect(tabB.budgetBytes).toBe(900 * MB);

    // Tab A finishes cleanly -> merges storage and MUST NOT overwrite Tab B's 900 MB ratchet!
    allocADeferred.resolve("a-done");
    expect(await allocA).toBe("a-done");
    expect(heldNames()).toEqual([]);
    expect(tabA.budgetBytes).toBe(900 * MB);

    // Simulate Tab C silently killed: pending entry in storage, Web Lock force-released (dead tab).
    const tabC = createMemoryBudgetSentinel({
      storageKey: key,
      storage,
      locks,
      window: null,
      instanceId: "tab-c",
      isMobile: false,
      adapterInfo: { vendor: "apple" },
    });
    await tabC.ready;
    // Start allocation on Tab C that never resolves (tab killed).
    void tabC.guardAllocation(600 * MB, () => new Promise<never>(() => {}));
    await Promise.resolve();
    await Promise.resolve();
    // OS kills Tab C -> lock disappears while pending entry remains in storage.
    forceRelease(`hull-vram-lock:${key}:tab-c`);

    const tabD = createMemoryBudgetSentinel({
      storageKey: key,
      storage,
      locks,
      window: null,
      instanceId: "tab-d",
      isMobile: false,
      adapterInfo: { vendor: "apple" },
    });
    await tabD.ready;
    expect(tabD.recoveredFromOomCrash).toBe(true);
    expect(tabD.lastCrashBytes).toBe(600 * MB);
    expect(tabD.budgetBytes).toBe(450 * MB);
  });

  test("attaches pagehide listener only while allocations are active, clears pending marker on navigation, and leaks zero listeners (P1 #2)", async () => {
    const storage = makeMockStorage();
    const key = "pagehide-key";
    const { win, listenerCount, dispatchPageHide } = makeMockWindow();

    const sentinel = createMemoryBudgetSentinel({
      storageKey: key,
      storage,
      locks: null,
      window: win,
      instanceId: "tab-nav",
      isMobile: true,
    });
    expect(listenerCount()).toBe(0);

    const navDeferred = createDeferred<string>();
    const p = sentinel.guardAllocation(400 * MB, () => navDeferred.promise);
    expect(listenerCount()).toBe(1);

    // Normal navigation fires pagehide -> clears pending entry so reload is NOT an OOM crash.
    dispatchPageHide();
    const reloaded = createMemoryBudgetSentinel({
      storageKey: key,
      storage,
      locks: null,
      window: null,
      isMobile: true,
    });
    expect(reloaded.recoveredFromOomCrash).toBe(false);
    expect(reloaded.budgetBytes).toBe(1024 * MB);

    navDeferred.resolve("ok");
    await p;
    expect(listenerCount()).toBe(0);

    // Also verify dispose() cleans up active listener & marker.
    void sentinel.guardAllocation(200 * MB, () => new Promise<never>(() => {}));
    expect(listenerCount()).toBe(1);
    sentinel.dispose();
    expect(listenerCount()).toBe(0);
    expect(sentinel.activePendingBytes).toBe(0);
  });

  test("resetBudget during active allocation keeps pending marker in storage (P2 #9)", async () => {
    const storage = makeMockStorage();
    const key = "reset-active-key";
    storage.setItem(
      key,
      JSON.stringify({
        ratchetedBudgetBytes: 512 * MB,
        lastCrashBytes: 700 * MB,
        pending: {},
        pendingBytes: null,
        startedAt: null,
      }),
    );

    const sentinel = createMemoryBudgetSentinel({
      storageKey: key,
      storage,
      locks: null,
      window: null,
      isMobile: true,
    });
    expect(sentinel.budgetBytes).toBe(512 * MB);

    const activeDeferred = createDeferred<string>();
    const p = sentinel.guardAllocation(300 * MB, () => activeDeferred.promise);

    sentinel.resetBudget();
    expect(sentinel.budgetBytes).toBe(1024 * MB);
    // Active pending marker MUST still be present in storage while allocation is in flight.
    const mid = JSON.parse(storage.getItem(key) ?? "{}");
    expect(mid.pendingBytes).toBe(300 * MB);
    expect("ratchetedBudgetBytes" in mid).toBe(false);

    activeDeferred.resolve("ok");
    await p;
  });

  test("rejects corrupt 1e300 budgets, caps ratcheted budgets at tier default, and avoids Wasm bounds OOM false positives (P2 #6, #11)", async () => {
    const storage = makeMockStorage({
      "corrupt-huge": JSON.stringify({ ratchetedBudgetBytes: 1e300, pendingBytes: null }),
      "over-tier": JSON.stringify({ ratchetedBudgetBytes: 99999 * MB, pendingBytes: null }),
    });

    const sHuge = createMemoryBudgetSentinel({
      storageKey: "corrupt-huge",
      storage,
      locks: null,
      window: null,
      isMobile: true,
    });
    expect(sHuge.budgetBytes).toBe(1024 * MB);

    const sOver = createMemoryBudgetSentinel({
      storageKey: "over-tier",
      storage,
      locks: null,
      window: null,
      isMobile: true,
    });
    expect(sOver.budgetBytes).toBe(1024 * MB);

    // Wasm bounds error containing "exceeds ... memory" must NOT trigger an OOM ratchet (P2 #11).
    await expect(
      sOver.guardAllocation(800 * MB, () => {
        throw new RangeError("Buffer offset exceeds memory length");
      }),
    ).rejects.toThrow(/exceeds memory length/);
    expect(sOver.budgetBytes).toBe(1024 * MB);

    // Genuine out-of-device-memory error DOES ratchet.
    await expect(
      sOver.guardAllocation(800 * MB, () => {
        throw new Error("VK_ERROR_OUT_OF_DEVICE_MEMORY: out of device memory");
      }),
    ).rejects.toThrow(/out of device memory/i);
    expect(sOver.budgetBytes).toBe(600 * MB);
  });

  test("detects silent OOM tab kill from legacy pending marker and ratchets down to minBudgetMb floor", () => {
    const storage = makeMockStorage();
    const key = "oom-ratchet-key";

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
      locks: null,
      window: null,
      isMobile: false,
      adapterInfo: { vendor: "apple" },
      minBudgetMb: 256,
      crashRatchetRatio: 0.75,
    });
    expect(boot1.recoveredFromOomCrash).toBe(true);
    expect(boot1.lastCrashBytes).toBe(1600 * MB);
    expect(boot1.budgetBytes).toBe(1200 * MB);

    const cleanReload = createMemoryBudgetSentinel({
      storageKey: key,
      storage,
      locks: null,
      window: null,
      isMobile: false,
      adapterInfo: { vendor: "apple" },
      minBudgetMb: 256,
      crashRatchetRatio: 0.75,
    });
    expect(cleanReload.recoveredFromOomCrash).toBe(false);
    expect(cleanReload.budgetBytes).toBe(1200 * MB);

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
      locks: null,
      window: null,
      isMobile: false,
      adapterInfo: { vendor: "apple" },
      minBudgetMb: 256,
      crashRatchetRatio: 0.75,
    });
    expect(boot2.recoveredFromOomCrash).toBe(true);
    expect(boot2.budgetBytes).toBe(256 * MB);

    boot2.resetBudget();
    expect(boot2.budgetBytes).toBe(2048 * MB);
    const afterReset = JSON.parse(storage.getItem(key) ?? "{}");
    expect("ratchetedBudgetBytes" in afterReset).toBe(false);
    expect("manualBudgetBytes" in afterReset).toBe(false);
    expect("lastCrashBytes" in afterReset).toBe(false);
    expect(afterReset.budgetRev).toBeGreaterThan(0);
  });

  test("re-reads storage inside Web Lock startup probe so a tab finishing right before lock acquisition is never flagged as a crash (F2)", async () => {
    const storage = makeMockStorage();
    const key = "lock-reread-key";

    // Tab A has a pending entry in storage, and finishes cleanly BEFORE Tab B's lock callback executes.
    storage.setItem(
      key,
      JSON.stringify({
        budgetRev: 0,
        pending: { "tab-a": { bytes: 800 * MB, startedAt: 1 } },
        pendingBytes: 800 * MB,
        startedAt: 1,
      }),
    );

    const racingLocks: LockManagerLike = {
      async request<T>(
        name: string,
        _options: { readonly ifAvailable?: boolean },
        callback: (lock: object | null) => Promise<T> | T,
      ): Promise<T> {
        // Simulate Tab A finishing cleanly and clearing its pending entry just before Tab B acquires the lock.
        storage.setItem(
          key,
          JSON.stringify({
            budgetRev: 0,
            pending: {},
            pendingBytes: null,
            startedAt: null,
          }),
        );
        return await callback({ name });
      },
    };

    const tabB = createMemoryBudgetSentinel({
      storageKey: key,
      storage,
      locks: racingLocks,
      window: null,
      instanceId: "tab-b",
      isMobile: false,
      adapterInfo: { vendor: "apple" },
    });
    await tabB.ready;
    expect(tabB.recoveredFromOomCrash).toBe(false);
    expect(tabB.budgetBytes).toBe(2048 * MB);
  });

  test("monotonic budgetRev prevents sibling tabs from reverting resetBudget() or setBudgetBytes() increases (F3)", async () => {
    const storage = makeMockStorage();
    const key = "budget-rev-key";

    // Start with a ratcheted budget of 600 MB at rev 1.
    storage.setItem(
      key,
      JSON.stringify({
        budgetRev: 1,
        ratchetedBudgetBytes: 600 * MB,
        lastCrashBytes: 800 * MB,
        pending: {},
        pendingBytes: null,
        startedAt: null,
      }),
    );

    const tabA = createMemoryBudgetSentinel({
      storageKey: key,
      storage,
      locks: null,
      window: null,
      instanceId: "tab-a",
      isMobile: true,
    });
    const tabB = createMemoryBudgetSentinel({
      storageKey: key,
      storage,
      locks: null,
      window: null,
      instanceId: "tab-b",
      isMobile: true,
    });
    expect(tabA.budgetBytes).toBe(600 * MB);
    expect(tabB.budgetBytes).toBe(600 * MB);

    // Tab A calls resetBudget() (rev 1 -> 2). Tab B runs an allocation and MUST adopt the reset, not revert it!
    tabA.resetBudget();
    expect(tabA.budgetBytes).toBe(1024 * MB);
    await tabB.guardAllocation(200 * MB, () => "ok");
    expect(tabB.budgetBytes).toBe(1024 * MB);

    // Tab A raises manual budget via setBudgetBytes(1500 MB) (rev 2 -> 3).
    // Tab B runs an allocation and MUST adopt 1500 MB instead of reverting to 1024 MB!
    tabA.setBudgetBytes(1500 * MB);
    expect(tabA.budgetBytes).toBe(1500 * MB);
    await tabB.guardAllocation(200 * MB, () => "ok");
    expect(tabB.budgetBytes).toBe(1500 * MB);
  });

  test("caps manualBudgetBytes on load and setBudgetBytes, rejects > MAX_SAFE_INTEGER (F4)", () => {
    const storage = makeMockStorage({
      "cap-manual": JSON.stringify({
        budgetRev: 2,
        manualBudgetBytes: 50_000 * MB,
        pending: {},
        pendingBytes: null,
      }),
    });

    // Without maxBufferSize: mobile default 1024 MB -> maxManual = 4096 MB.
    const s1 = createMemoryBudgetSentinel({
      storageKey: "cap-manual",
      storage,
      locks: null,
      window: null,
      isMobile: true,
    });
    expect(s1.budgetBytes).toBe(4096 * MB);
    s1.setBudgetBytes(99_999 * MB);
    expect(s1.budgetBytes).toBe(4096 * MB);
    expect(() => s1.setBudgetBytes(Number.MAX_SAFE_INTEGER + 1024)).toThrow(RangeError);

    // With maxBufferSize = 128 MB -> maxManual = 512 MB.
    const s2 = createMemoryBudgetSentinel({
      storageKey: "cap-manual-dev",
      storage: makeMockStorage(),
      locks: null,
      window: null,
      isMobile: false,
      adapterInfo: { vendor: "nvidia" },
      maxBufferSize: 128 * MB,
    });
    s2.setBudgetBytes(2000 * MB);
    expect(s2.budgetBytes).toBe(512 * MB);
  });

  test("ratchets from total in-flight bytes on OOM error (F5) and throws in guardAllocation after dispose() (F6)", async () => {
    const sentinel = createMemoryBudgetSentinel({
      storage: makeMockStorage(),
      locks: null,
      window: null,
      isMobile: true,
      defaultMobileMb: 1000,
      minBudgetMb: 128,
      crashRatchetRatio: 0.75,
    });

    const bigInFlight = createDeferred<string>();
    const p1 = sentinel.guardAllocation(800 * MB, () => bigInFlight.promise);

    // Small 100 MB allocation triggers OOM while 800 MB is already in-flight -> total peak = 900 MB.
    // Ratchet should be floor(900 MB * 0.75) = 675 MB (NOT 100 MB * 0.75 -> 128 MB floor!).
    await expect(
      sentinel.guardAllocation(100 * MB, () => {
        throw new Error("out of device memory");
      }),
    ).rejects.toThrow(/out of device memory/);
    expect(sentinel.lastCrashBytes).toBe(900 * MB);
    expect(sentinel.budgetBytes).toBe(675 * MB);

    bigInFlight.resolve("done");
    await p1;

    // F6: disposed sentinel must reject guardAllocation and report canFit === false.
    sentinel.dispose();
    expect(sentinel.canFit(16 * MB)).toBe(false);
    await expect(sentinel.guardAllocation(16 * MB, () => "nope")).rejects.toThrow(/disposed/i);
  });

  test("ratchets ONCE across multiple dead tabs on the Web Locks path (two 300 MB dead tabs -> 450 MB, lastCrashBytes 600 MB)", async () => {
    const storage = makeMockStorage();
    const key = "multi-dead-locks-key";
    const { locks } = makeMockLocks();

    storage.setItem(
      key,
      JSON.stringify({
        budgetRev: 0,
        pending: {
          "dead-tab-1": { bytes: 300 * MB, startedAt: 10 },
          "dead-tab-2": { bytes: 300 * MB, startedAt: 11 },
        },
        pendingBytes: 600 * MB,
        startedAt: 11,
      }),
    );

    const survivor = createMemoryBudgetSentinel({
      storageKey: key,
      storage,
      locks,
      window: null,
      instanceId: "survivor",
      isMobile: true,
      defaultMobileMb: 1024,
      minBudgetMb: 128,
      crashRatchetRatio: 0.75,
    });
    await survivor.ready;

    expect(survivor.recoveredFromOomCrash).toBe(true);
    expect(survivor.lastCrashBytes).toBe(600 * MB);
    expect(survivor.budgetBytes).toBe(450 * MB);
  });

  test("serializes simultaneous recovery across two tabs booting after two dead 300 MB tabs (both converge to 450 MB, never 168.75 MB)", async () => {
    const storage = makeMockStorage();
    const key = "dual-boot-recover-key";
    const { locks } = makeMockLocks();

    storage.setItem(
      key,
      JSON.stringify({
        budgetRev: 0,
        pending: {
          "dead-tab-1": { bytes: 300 * MB, startedAt: 10 },
          "dead-tab-2": { bytes: 300 * MB, startedAt: 11 },
        },
        pendingBytes: 600 * MB,
        startedAt: 11,
      }),
    );

    const tabB = createMemoryBudgetSentinel({
      storageKey: key,
      storage,
      locks,
      window: null,
      instanceId: "tab-b",
      isMobile: true,
      defaultMobileMb: 1024,
      minBudgetMb: 128,
      crashRatchetRatio: 0.75,
    });
    const tabC = createMemoryBudgetSentinel({
      storageKey: key,
      storage,
      locks,
      window: null,
      instanceId: "tab-c",
      isMobile: true,
      defaultMobileMb: 1024,
      minBudgetMb: 128,
      crashRatchetRatio: 0.75,
    });

    await Promise.all([tabB.ready, tabC.ready]);

    expect(tabB.budgetBytes).toBe(450 * MB);
    expect(tabC.budgetBytes).toBe(450 * MB);
    expect(tabB.lastCrashBytes).toBe(600 * MB);
    expect(tabC.lastCrashBytes).toBe(600 * MB);
    expect(tabB.recoveredFromOomCrash).toBe(true);
    expect(tabC.recoveredFromOomCrash).toBe(false);
  });

  test("ratchets ONCE per concurrent OOM wave (eight 100 MB OOM failures -> 600 MB, lastCrashBytes 800 MB) and rejects post-lock dispose", async () => {
    const sentinel = createMemoryBudgetSentinel({
      storage: makeMockStorage(),
      locks: null,
      window: null,
      isMobile: true,
      defaultMobileMb: 1024,
      minBudgetMb: 128,
      crashRatchetRatio: 0.75,
    });

    const gates = Array.from({ length: 8 }, () => createDeferred<void>());
    const wave = gates.map((g) =>
      sentinel.guardAllocation(100 * MB, async () => {
        await g.promise;
        throw new Error("out of device memory");
      }),
    );
    expect(sentinel.activePendingBytes).toBe(800 * MB);

    for (const g of gates) g.resolve();
    const settled = await Promise.allSettled(wave);
    expect(settled.every((r) => r.status === "rejected")).toBe(true);
    expect(sentinel.activePendingBytes).toBe(0);
    expect(sentinel.lastCrashBytes).toBe(800 * MB);
    expect(sentinel.budgetBytes).toBe(600 * MB);

    // Post-lock dispose guard: disposing while awaiting lock acquisition must abort before allocate().
    const lockGate = createDeferred<void>();
    const slowLocks: LockManagerLike = {
      async request<T>(
        name: string,
        _options: { readonly ifAvailable?: boolean },
        callback: (lock: object | null) => Promise<T> | T,
      ): Promise<T> {
        await lockGate.promise;
        return await callback({ name });
      },
    };
    const lockSentinel = createMemoryBudgetSentinel({
      storage: makeMockStorage(),
      locks: slowLocks,
      window: null,
      isMobile: true,
    });
    let allocateCalled = false;
    const pendingAlloc = lockSentinel.guardAllocation(64 * MB, () => {
      allocateCalled = true;
      return "should-not-run";
    });
    lockSentinel.dispose();
    lockGate.resolve();
    await expect(pendingAlloc).rejects.toThrow(/disposed/i);
    expect(allocateCalled).toBe(false);
    expect(lockSentinel.activePendingBytes).toBe(0);
  });

  test("detects Android tablets as mobile even when userAgentData.mobile is false (F9)", () => {
    const originalNavigator = globalThis.navigator;
    Object.defineProperty(globalThis, "navigator", {
      configurable: true,
      value: {
        userAgent:
          "Mozilla/5.0 (Linux; Android 14; Pixel Tablet) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
        userAgentData: { mobile: false },
      },
    });
    try {
      expect(classifyMemoryTier({ vendor: "arm", description: "Mali-G710" })).toBe("mobile");
    } finally {
      Object.defineProperty(globalThis, "navigator", {
        configurable: true,
        value: originalNavigator,
      });
    }
  });

  test("recovers gracefully from corrupt JSON, throwing Storage, and validates crashRatchetRatio", async () => {
    const corruptStorage = makeMockStorage({ "corrupt-key": "{not-valid-json!!!" });
    const s1 = createMemoryBudgetSentinel({
      storageKey: "corrupt-key",
      storage: corruptStorage,
      locks: null,
      window: null,
      isMobile: true,
    });
    expect(s1.recoveredFromOomCrash).toBe(false);
    expect(s1.budgetBytes).toBe(1024 * MB);
    expect(corruptStorage.getItem("corrupt-key")).toBeNull();

    const s2 = createMemoryBudgetSentinel({
      storage: makeThrowingStorage(),
      locks: null,
      window: null,
      isMobile: false,
      adapterInfo: { vendor: "apple" },
    });
    expect(await s2.guardAllocation(64 * MB, () => "ok")).toBe("ok");
    s2.setBudgetBytes(512 * MB);
    expect(s2.budgetBytes).toBe(512 * MB);
    s2.resetBudget();
    expect(s2.budgetBytes).toBe(2048 * MB);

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
      recommendedWasmThreads({ crossOriginIsolated: true, isMobile: true, hardwareConcurrency: 4 }),
    ).toBe(1);
    expect(
      recommendedWasmThreads({ crossOriginIsolated: true, isMobile: true, hardwareConcurrency: 5 }),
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
      recommendedWasmThreads({ crossOriginIsolated: true, isMobile: true, hardwareConcurrency: 6 }),
    ).toBe(4);
    expect(
      recommendedWasmThreads({ crossOriginIsolated: true, isMobile: true, hardwareConcurrency: 8 }),
    ).toBe(6);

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

  test("races hung probeGpu against real maxGpuCompileMs timer, aborts AbortSignal, and never leaks unhandledRejection (P1 #3)", async () => {
    let signalAborted = false;
    const t0 = performance.now();
    const decision = await selectComputeBackend({
      hasWebGpu: true,
      isMobile: true,
      maxGpuCompileMs: 25,
      probeWasm: () => ({ stepMs: 6.0 }),
      probeGpu: (signal) =>
        new Promise((_resolve, reject) => {
          signal?.addEventListener("abort", () => {
            signalAborted = true;
            // Late rejection after timeout must be safely swallowed without unhandledRejection.
            setTimeout(() => reject(new Error("late GPU abort error")), 5);
          });
        }),
    });
    const elapsed = performance.now() - t0;

    expect(decision.backend).toBe("wasm");
    expect(decision.reason).toBe("gpu-compile-timeout");
    expect(decision.gpuStepMs).toBeNull();
    expect(decision.gpuCompileMs).toBe(25);
    expect(decision.wasmStepMs).toBe(6.0);
    expect(signalAborted).toBe(true);
    expect(elapsed).toBeLessThan(250);
    // Wait briefly to confirm late rejection triggers zero unhandledRejection.
    await new Promise((r) => setTimeout(r, 20));
  });

  test("demotes to wasm when mobile WebGPU reports compileMs > maxGpuCompileMs (Ninada 7700 ms scenario)", async () => {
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
  });

  test("never caches temporary gpu-failed or gpu-unavailable fallbacks, surfaces probe errors, and throws AggregateError when both fail (P1 #4, P2 #14)", async () => {
    const cache = createTuneCache({ indexedDB: null, localStorage: null });
    const adapterInfo = { vendor: "apple", architecture: "metal-3" };

    // 1. gpu-unavailable must NOT be cached.
    const unavail = await selectComputeBackend({
      hasWebGpu: false,
      cache,
      cacheKey: "transient-key",
      adapterInfo,
      probeWasm: () => ({ stepMs: 3.5 }),
    });
    expect(unavail.backend).toBe("wasm");
    expect(unavail.reason).toBe("gpu-unavailable");
    expect(await cache.get("transient-key")).toBeUndefined();

    // 2. gpu-failed must NOT be cached and must expose gpuError.
    const gpuBoom = new Error("GPUDevice lost");
    const failed = await selectComputeBackend({
      hasWebGpu: true,
      cache,
      cacheKey: "transient-key",
      adapterInfo,
      probeWasm: () => ({ stepMs: 3.5 }),
      probeGpu: async () => {
        throw gpuBoom;
      },
    });
    expect(failed.backend).toBe("wasm");
    expect(failed.reason).toBe("gpu-failed");
    if (failed.backend === "wasm") {
      expect(failed.gpuError).toBe(gpuBoom);
    }
    expect(await cache.get("transient-key")).toBeUndefined();

    // 3. When both probes fail, throw AggregateError containing both errors.
    const wasmBoom = new Error("Wasm instantiate failed");
    let caught: unknown = null;
    try {
      await selectComputeBackend({
        hasWebGpu: true,
        probeWasm: async () => {
          throw wasmBoom;
        },
        probeGpu: async () => {
          throw gpuBoom;
        },
      });
    } catch (err) {
      caught = err;
    }
    expect(caught).toBeInstanceOf(AggregateError);
    if (caught instanceof AggregateError) {
      expect(caught.errors).toEqual([gpuBoom, wasmBoom]);
    }

    // 4. When Wasm fails but GPU succeeds, surface wasmError and do NOT persist partial failure.
    const gpuOnlyFallback = await selectComputeBackend({
      hasWebGpu: true,
      cache,
      cacheKey: "transient-key",
      adapterInfo,
      probeWasm: async () => {
        throw wasmBoom;
      },
      probeGpu: async () => ({ stepMs: 1.1, compileMs: 50 }),
    });
    expect(gpuOnlyFallback.backend).toBe("webgpu");
    expect(gpuOnlyFallback.reason).toBe("wasm-unavailable");
    if (gpuOnlyFallback.backend === "webgpu") {
      expect(gpuOnlyFallback.wasmError).toBe(wasmBoom);
    }
    expect(await cache.get("transient-key")).toBeUndefined();

    cache.close();
  });

  test("validates cache against wasmThreads, envSignature, maxGpuCompileMs, gpuSpeedupMargin, and skips caching unkeyed GPU comparisons (P1 #5, P2 #12)", async () => {
    const cache = createTuneCache({ indexedDB: null, localStorage: null });
    const adapterInfo = { vendor: "apple", architecture: "metal-3" };
    let gpuCalls = 0;
    let wasmCalls = 0;

    // 1. Unkeyed GPU comparison (no adapterInfo, no envSignature) MUST skip cache write.
    await selectComputeBackend({
      hasWebGpu: true,
      cache,
      cacheKey: "unkeyed",
      isMobile: false,
      probeWasm: () => ({ stepMs: 5.0 }),
      probeGpu: async () => ({ stepMs: 1.0, compileMs: 100 }),
    });
    expect(await cache.get("unkeyed")).toBeUndefined();

    // 2. Keyed comparison caches raw measurements (gpu=1.0ms, compile=600ms, wasm=2.0ms).
    const first = await selectComputeBackend({
      hasWebGpu: true,
      cache,
      cacheKey: "sim-key",
      adapterInfo,
      isMobile: false,
      hardwareConcurrency: 12,
      crossOriginIsolated: true,
      maxGpuCompileMs: 1500,
      gpuSpeedupMargin: 1.05,
      probeWasm: () => {
        wasmCalls += 1;
        return { stepMs: 2.0 };
      },
      probeGpu: async () => {
        gpuCalls += 1;
        return { stepMs: 1.0, compileMs: 600 };
      },
    });
    expect(first.backend).toBe("webgpu");
    expect(first.cached).toBe(false);
    expect(gpuCalls).toBe(1);
    expect(wasmCalls).toBe(1);

    // 3. Tightening maxGpuCompileMs to 400 re-evaluates cached measurements -> wasm WITHOUT re-probing!
    const tightenedCompile = await selectComputeBackend({
      hasWebGpu: true,
      cache,
      cacheKey: "sim-key",
      adapterInfo,
      isMobile: false,
      hardwareConcurrency: 12,
      crossOriginIsolated: true,
      maxGpuCompileMs: 400,
      gpuSpeedupMargin: 1.05,
      probeWasm: () => {
        wasmCalls += 1;
        return { stepMs: 2.0 };
      },
      probeGpu: async () => {
        gpuCalls += 1;
        return { stepMs: 1.0, compileMs: 600 };
      },
    });
    expect(tightenedCompile.backend).toBe("wasm");
    expect(tightenedCompile.reason).toBe("cached");
    expect(tightenedCompile.cached).toBe(true);
    expect(gpuCalls).toBe(1);
    expect(wasmCalls).toBe(1);

    // 4. Raising gpuSpeedupMargin to 2.5 re-evaluates cached measurements (1.0 * 2.5 >= 2.0) -> wasm WITHOUT re-probing!
    const tightenedMargin = await selectComputeBackend({
      hasWebGpu: true,
      cache,
      cacheKey: "sim-key",
      adapterInfo,
      isMobile: false,
      hardwareConcurrency: 12,
      crossOriginIsolated: true,
      maxGpuCompileMs: 1500,
      gpuSpeedupMargin: 2.5,
      probeWasm: () => {
        wasmCalls += 1;
        return { stepMs: 2.0 };
      },
      probeGpu: async () => {
        gpuCalls += 1;
        return { stepMs: 1.0, compileMs: 600 };
      },
    });
    expect(tightenedMargin.backend).toBe("wasm");
    expect(tightenedMargin.cached).toBe(true);
    expect(gpuCalls).toBe(1);

    // 5. Changing wasmThreads (crossOriginIsolated -> false: 1 thread vs 11) MUST miss cache and re-probe!
    const differentThreads = await selectComputeBackend({
      hasWebGpu: true,
      cache,
      cacheKey: "sim-key",
      adapterInfo,
      isMobile: false,
      hardwareConcurrency: 12,
      crossOriginIsolated: false,
      probeWasm: () => {
        wasmCalls += 1;
        return { stepMs: 8.0 };
      },
      probeGpu: async () => {
        gpuCalls += 1;
        return { stepMs: 1.0, compileMs: 600 };
      },
    });
    expect(differentThreads.cached).toBe(false);
    expect(differentThreads.wasmThreads).toBe(1);
    expect(gpuCalls).toBe(2);
    expect(wasmCalls).toBe(2);

    // 6. Flipping hasWebGpu -> false invalidates cached webgpu and runs live Wasm probe.
    const noGpu = await selectComputeBackend({
      hasWebGpu: false,
      cache,
      cacheKey: "sim-key",
      adapterInfo,
      isMobile: false,
      hardwareConcurrency: 12,
      crossOriginIsolated: false,
      probeWasm: () => {
        wasmCalls += 1;
        return { stepMs: 7.5 };
      },
      probeGpu: async () => {
        gpuCalls += 1;
        return { stepMs: 1.0, compileMs: 600 };
      },
    });
    expect(noGpu.backend).toBe("wasm");
    expect(noGpu.reason).toBe("gpu-unavailable");
    expect(noGpu.cached).toBe(false);
    expect(gpuCalls).toBe(2);
    expect(wasmCalls).toBe(3);

    // 7. Slow GPU-only cache hit (no probeWasm) MUST NOT be demoted by maxGpuCompileMs (P2 #12).
    let gpuOnlyCalls = 0;
    const gpuOnly1 = await selectComputeBackend({
      hasWebGpu: true,
      cache,
      cacheKey: "gpu-only-slow",
      adapterInfo,
      maxGpuCompileMs: 100,
      probeGpu: async () => {
        gpuOnlyCalls += 1;
        return { stepMs: 1.2, compileMs: 5000 };
      },
    });
    expect(gpuOnly1.backend).toBe("webgpu");
    expect(gpuOnly1.reason).toBe("wasm-unavailable");
    expect(gpuOnlyCalls).toBe(1);

    const gpuOnly2 = await selectComputeBackend({
      hasWebGpu: true,
      cache,
      cacheKey: "gpu-only-slow",
      adapterInfo,
      maxGpuCompileMs: 100,
      probeGpu: async () => {
        gpuOnlyCalls += 1;
        return { stepMs: 1.2, compileMs: 5000 };
      },
    });
    expect(gpuOnly2.backend).toBe("webgpu");
    expect(gpuOnly2.reason).toBe("cached");
    expect(gpuOnly2.cached).toBe(true);
    expect(gpuOnlyCalls).toBe(1);

    cache.close();
  });

  test("coalesces concurrent in-flight selectComputeBackend calls sharing cache + decision key (P2 #13)", async () => {
    const cache = createTuneCache({ indexedDB: null, localStorage: null });
    const adapterInfo = { vendor: "nvidia", architecture: "ada" };
    let gpuCalls = 0;
    let wasmCalls = 0;

    const opts = {
      hasWebGpu: true,
      cache,
      cacheKey: "coalesce-key",
      adapterInfo,
      isMobile: false,
      hardwareConcurrency: 16,
      crossOriginIsolated: true,
      probeWasm: async () => {
        wasmCalls += 1;
        await new Promise((r) => setTimeout(r, 10));
        return { stepMs: 4.0 };
      },
      probeGpu: async () => {
        gpuCalls += 1;
        await new Promise((r) => setTimeout(r, 10));
        return { stepMs: 0.5, compileMs: 40 };
      },
    };

    const [a, b] = await Promise.all([selectComputeBackend(opts), selectComputeBackend(opts)]);
    expect(a).toEqual(b);
    expect(a.backend).toBe("webgpu");
    expect(gpuCalls).toBe(1);
    expect(wasmCalls).toBe(1);

    cache.close();
  });

  test("markCompileDone clears compile timer so slow step sampling is never aborted by maxGpuCompileMs (F1)", async () => {
    let wasAborted = false;
    const decision = await selectComputeBackend({
      hasWebGpu: true,
      isMobile: true,
      maxGpuCompileMs: 25,
      probeWasm: () => ({ stepMs: 10.0 }),
      probeGpu: async (signal, markCompileDone) => {
        signal.addEventListener("abort", () => {
          wasAborted = true;
        });
        // Compile finishes in 5 ms, then step sampling takes 55 ms (> maxGpuCompileMs of 25 ms).
        await new Promise((r) => setTimeout(r, 5));
        markCompileDone();
        await new Promise((r) => setTimeout(r, 55));
        return { stepMs: 1.5, compileMs: 5 };
      },
    });

    expect(wasAborted).toBe(false);
    expect(decision.backend).toBe("webgpu");
    expect(decision.reason).toBe("faster");
    expect(decision.gpuStepMs).toBe(1.5);
    expect(decision.gpuCompileMs).toBe(5);
  });

  test("always enforces maxGpuCompileMs timer even when probeWasm is absent or throws (F7)", async () => {
    // 1. No probeWasm + hung probeGpu -> rejects with timeout Error instead of hanging forever.
    await expect(
      selectComputeBackend({
        hasWebGpu: true,
        maxGpuCompileMs: 25,
        probeGpu: () => new Promise(() => {}),
      }),
    ).rejects.toThrow(/timed out/);

    // 2. Failing probeWasm + hung probeGpu -> rejects with AggregateError.
    let caught: unknown = null;
    try {
      await selectComputeBackend({
        hasWebGpu: true,
        maxGpuCompileMs: 25,
        probeWasm: async () => {
          throw new Error("wasm broken");
        },
        probeGpu: () => new Promise(() => {}),
      });
    } catch (err) {
      caught = err;
    }
    expect(caught).toBeInstanceOf(AggregateError);
  });

  test("skips GPU cache on blank/empty adapterInfo and never returns wasm from cache when probeWasm is omitted (F8)", async () => {
    const cache = createTuneCache({ indexedDB: null, localStorage: null });

    // Blank adapterInfo must skip cache write just like omitted adapterInfo.
    await selectComputeBackend({
      hasWebGpu: true,
      cache,
      cacheKey: "blank-adapter",
      adapterInfo: { vendor: "   ", architecture: "" },
      probeWasm: () => ({ stepMs: 4.0 }),
      probeGpu: async () => ({ stepMs: 1.0, compileMs: 20 }),
    });
    expect(await cache.get("blank-adapter")).toBeUndefined();

    // Seed cache with a comparison where Wasm won (gpu slower than Wasm).
    const adapterInfo = { vendor: "apple", architecture: "metal-3" };
    const withWasm = await selectComputeBackend({
      hasWebGpu: true,
      cache,
      cacheKey: "gpu-slower-cached",
      adapterInfo,
      probeWasm: () => ({ stepMs: 1.0 }),
      probeGpu: async () => ({ stepMs: 5.0, compileMs: 50 }),
    });
    expect(withWasm.backend).toBe("wasm");

    // Subsequent GPU-only caller (no probeWasm) hits cache and MUST get webgpu, NEVER wasm!
    const gpuOnly = await selectComputeBackend({
      hasWebGpu: true,
      cache,
      cacheKey: "gpu-slower-cached",
      adapterInfo,
      probeGpu: async () => {
        throw new Error("should hit cache");
      },
    });
    expect(gpuOnly.backend).toBe("webgpu");
    expect(gpuOnly.reason).toBe("cached");
    expect(gpuOnly.cached).toBe(true);
    expect(gpuOnly.wasmStepMs).toBeNull();

    cache.close();
  });
});
