// OOM crash-sentinel VRAM budgeter with tier classification and crash-ratchet persistence.

import type { GpuAdapterInfoLike } from "./autotune_cache";

export type MemoryTier = "discrete" | "uma" | "mobile";

export interface MemoryBudgetSentinelOptions {
  readonly storageKey?: string;
  readonly adapterInfo?: GpuAdapterInfoLike | null;
  readonly maxBufferSize?: number;
  readonly isMobile?: boolean;
  readonly defaultDiscreteMb?: number;
  readonly defaultUmaMb?: number;
  readonly defaultMobileMb?: number;
  readonly minBudgetMb?: number;
  readonly crashRatchetRatio?: number;
  readonly ratchetOnError?: boolean;
  readonly storage?: Storage | null;
  readonly now?: () => number;
}

export interface GuardAllocationOptions {
  readonly ratchetOnError?: boolean;
}

export interface MemoryBudgetSentinelHandle {
  readonly tier: MemoryTier;
  readonly budgetBytes: number;
  readonly recoveredFromOomCrash: boolean;
  readonly lastCrashBytes: number | null;
  canFit(bytes: number): boolean;
  guardAllocation<T>(
    bytes: number,
    allocate: () => T | Promise<T>,
    confirm?: (resource: T) => void | Promise<void>,
    opts?: GuardAllocationOptions,
  ): Promise<T>;
  setBudgetBytes(bytes: number): void;
  resetBudget(): void;
}

interface PersistedSentinelRecord {
  readonly budgetBytes: number | null;
  readonly pendingBytes: number | null;
  readonly startedAt: number | null;
  readonly lastCrashBytes: number | null;
}

const BYTES_PER_MB = 1024 * 1024;
const DEFAULT_STORAGE_KEY = "hull-vram-sentinel-v1";
const DEFAULT_DISCRETE_MB = 2560;
const DEFAULT_UMA_MB = 2048;
const DEFAULT_MOBILE_MB = 1024;
const DEFAULT_MIN_BUDGET_MB = 128;
const DEFAULT_CRASH_RATCHET_RATIO = 0.75;

const MOBILE_UA_RE = /android|iphone|ipad|ipod|mobile|blackberry|iemobile|opera mini/i;
const DISCRETE_INTEL_RE = /\barc\b.*\b(a[357]\d0|b[57]\d0|pro\s+a)/i;
const INTEGRATED_AMD_RE =
  /\b(apu|integrated|vega\s*[3-9]|vega\s*1[01]|radeon\s*[678]\d0m|radeon\s*graphics|van\s*gogh|rembrandt|phoenix|hawk\s*point|strix|mendocino|cezanne|renoir|lucienne|picasso|raven)\b/i;
const MOBILE_OR_SOC_GPU_RE = /\b(qualcomm|adreno|mali|immortalis|powervr|imgtec)\b/i;
const OOM_ERROR_RE =
  /out[-_\s]?of[-_\s]?memory|\boom\b|allocation failed|could not allocate|failed to allocate|insufficient memory|memory limit|exceeds.*memory/i;

/** Conservatively detects mobile devices from UA-CH or `navigator.userAgent`. */
export function detectIsMobile(): boolean {
  if (typeof navigator === "undefined") return false;
  const nav: object = navigator;
  if ("userAgentData" in nav) {
    const uad: unknown = nav.userAgentData;
    if (typeof uad === "object" && uad !== null && "mobile" in uad && typeof uad.mobile === "boolean") {
      return uad.mobile;
    }
  }
  return typeof navigator.userAgent === "string" ? MOBILE_UA_RE.test(navigator.userAgent) : false;
}

/** Classifies GPU memory architecture into `"mobile"`, `"uma"`, or `"discrete"`. */
export function classifyMemoryTier(
  adapterInfo?: GpuAdapterInfoLike | null,
  isMobile?: boolean,
): MemoryTier {
  if (isMobile ?? detectIsMobile()) return "mobile";
  if (!adapterInfo) return "discrete";

  const vendor = (adapterInfo.vendor ?? "").toLowerCase();
  const combined = [
    vendor,
    adapterInfo.architecture ?? "",
    adapterInfo.device ?? "",
    adapterInfo.description ?? "",
  ]
    .join(" ")
    .toLowerCase();

  if (combined.trim().length === 0) return "discrete";
  if (vendor.includes("apple") || combined.includes("apple")) return "uma";
  if (
    vendor.includes("nvidia") ||
    combined.includes("nvidia") ||
    combined.includes("geforce") ||
    combined.includes("rtx") ||
    combined.includes("gtx") ||
    combined.includes("quadro")
  ) {
    return "discrete";
  }
  if (vendor.includes("intel") || combined.includes("intel")) {
    return DISCRETE_INTEL_RE.test(combined) ? "discrete" : "uma";
  }
  if (vendor.includes("amd") || combined.includes("amd") || combined.includes("radeon")) {
    return INTEGRATED_AMD_RE.test(combined) ? "uma" : "discrete";
  }
  if (MOBILE_OR_SOC_GPU_RE.test(combined)) return "uma";
  return "discrete";
}

function assertPositiveFinite(name: string, value: number): number {
  if (!Number.isFinite(value) || value <= 0) {
    throw new RangeError(`${name} must be a finite positive number (got ${value})`);
  }
  return value;
}

function resolveDefaultStorage(): Storage | null {
  try {
    if (typeof globalThis === "undefined" || typeof globalThis.localStorage === "undefined") {
      return null;
    }
    const ls = globalThis.localStorage;
    const probe = "__hull_vram_sentinel_probe__";
    ls.setItem(probe, "1");
    ls.removeItem(probe);
    return ls;
  } catch {
    return null;
  }
}

function parseNonNegativeFinite(v: unknown): number | null {
  return typeof v === "number" && Number.isFinite(v) && v >= 0 ? v : null;
}

function parsePersistedRecord(raw: unknown): PersistedSentinelRecord | null {
  if (typeof raw !== "object" || raw === null) return null;
  const budgetBytes = parseNonNegativeFinite("budgetBytes" in raw ? raw.budgetBytes : null);
  const pendingBytes = parseNonNegativeFinite("pendingBytes" in raw ? raw.pendingBytes : null);
  const startedAt = parseNonNegativeFinite("startedAt" in raw ? raw.startedAt : null);
  const lastCrashBytes = parseNonNegativeFinite("lastCrashBytes" in raw ? raw.lastCrashBytes : null);
  if (budgetBytes === null && pendingBytes === null && lastCrashBytes === null) {
    return null;
  }
  return { budgetBytes, pendingBytes, startedAt, lastCrashBytes };
}

function isOutOfMemoryError(err: unknown): boolean {
  if (typeof err === "string") return OOM_ERROR_RE.test(err);
  if (typeof err !== "object" || err === null) return false;
  if ("name" in err && typeof err.name === "string" && /outofmemory/i.test(err.name)) {
    return true;
  }
  if ("message" in err && typeof err.message === "string" && OOM_ERROR_RE.test(err.message)) {
    return true;
  }
  return false;
}

/**
 * Creates an OOM crash-sentinel VRAM budgeter that writes a pending-allocation marker
 * before allocation and ratchets the persisted budget if a previous tab was silently killed.
 */
export function createMemoryBudgetSentinel(
  opts?: MemoryBudgetSentinelOptions,
): MemoryBudgetSentinelHandle {
  const storageKey = opts?.storageKey ?? DEFAULT_STORAGE_KEY;
  const minBudgetMb = assertPositiveFinite("minBudgetMb", opts?.minBudgetMb ?? DEFAULT_MIN_BUDGET_MB);
  const defaultDiscreteMb = assertPositiveFinite(
    "defaultDiscreteMb",
    opts?.defaultDiscreteMb ?? DEFAULT_DISCRETE_MB,
  );
  const defaultUmaMb = assertPositiveFinite("defaultUmaMb", opts?.defaultUmaMb ?? DEFAULT_UMA_MB);
  const defaultMobileMb = assertPositiveFinite(
    "defaultMobileMb",
    opts?.defaultMobileMb ?? DEFAULT_MOBILE_MB,
  );
  const crashRatchetRatio = opts?.crashRatchetRatio ?? DEFAULT_CRASH_RATCHET_RATIO;
  if (!Number.isFinite(crashRatchetRatio) || crashRatchetRatio <= 0.1 || crashRatchetRatio > 0.95) {
    throw new RangeError(
      `crashRatchetRatio must be in (0.1, 0.95] (got ${crashRatchetRatio})`,
    );
  }
  if (opts?.maxBufferSize !== undefined) {
    assertPositiveFinite("maxBufferSize", opts.maxBufferSize);
  }

  const defaultRatchetOnError = opts?.ratchetOnError ?? false;
  const now = opts?.now ?? (() => Date.now());
  const tier = classifyMemoryTier(opts?.adapterInfo, opts?.isMobile);

  const minBudgetBytes = Math.floor(minBudgetMb * BYTES_PER_MB);
  const rawTierDefaultBytes = Math.floor(
    (tier === "mobile"
      ? defaultMobileMb
      : tier === "uma"
        ? defaultUmaMb
        : defaultDiscreteMb) * BYTES_PER_MB,
  );
  const cappedTierDefaultBytes =
    opts?.maxBufferSize !== undefined
      ? Math.min(rawTierDefaultBytes, Math.floor(opts.maxBufferSize * 4))
      : rawTierDefaultBytes;
  const defaultBudgetBytes = Math.max(minBudgetBytes, cappedTierDefaultBytes);

  let storage: Storage | null =
    opts?.storage !== undefined ? opts.storage : resolveDefaultStorage();
  let budgetBytes = defaultBudgetBytes;
  let recoveredFromOomCrash = false;
  let lastCrashBytes: number | null = null;

  let nextAllocToken = 1;
  const activeAllocations = new Map<number, number>();

  const persist = (pendingBytes: number | null, startedAt: number | null): void => {
    if (!storage) return;
    try {
      storage.setItem(
        storageKey,
        JSON.stringify({
          pendingBytes,
          startedAt,
          budgetBytes,
          lastCrashBytes,
        }),
      );
    } catch {
      storage = null;
    }
  };

  const sumActivePendingBytes = (): number | null => {
    if (activeAllocations.size === 0) return null;
    let total = 0;
    for (const b of activeAllocations.values()) total += b;
    return total;
  };

  const ratchetBudgetForCrash = (crashBytes: number): void => {
    const safeCrashBytes = Math.floor(crashBytes);
    lastCrashBytes = safeCrashBytes;
    const ratcheted = Math.floor(safeCrashBytes * crashRatchetRatio);
    budgetBytes = Math.max(minBudgetBytes, Math.min(budgetBytes, ratcheted));
  };

  // Recover persisted budget and detect silent OOM tab kills from leftover pending markers.
  if (storage) {
    let rawText: string | null = null;
    try {
      rawText = storage.getItem(storageKey);
    } catch {
      storage = null;
    }
    if (rawText !== null) {
      let parsed: PersistedSentinelRecord | null = null;
      try {
        parsed = parsePersistedRecord(JSON.parse(rawText));
      } catch {
        parsed = null;
      }
      if (!parsed) {
        try {
          storage?.removeItem(storageKey);
        } catch {
          storage = null;
        }
      } else {
        if (parsed.budgetBytes !== null && parsed.budgetBytes > 0) {
          budgetBytes = Math.max(minBudgetBytes, Math.floor(parsed.budgetBytes));
        }
        if (parsed.lastCrashBytes !== null && parsed.lastCrashBytes > 0) {
          lastCrashBytes = Math.floor(parsed.lastCrashBytes);
        }
        if (parsed.pendingBytes !== null && parsed.pendingBytes > 0) {
          recoveredFromOomCrash = true;
          ratchetBudgetForCrash(parsed.pendingBytes);
          persist(null, null);
        }
      }
    }
  }

  return {
    get tier(): MemoryTier {
      return tier;
    },
    get budgetBytes(): number {
      return budgetBytes;
    },
    get recoveredFromOomCrash(): boolean {
      return recoveredFromOomCrash;
    },
    get lastCrashBytes(): number | null {
      return lastCrashBytes;
    },
    canFit(bytes: number): boolean {
      return Number.isFinite(bytes) && bytes >= 0 && bytes <= budgetBytes;
    },
    async guardAllocation<T>(
      bytes: number,
      allocate: () => T | Promise<T>,
      confirm?: (resource: T) => void | Promise<void>,
      guardOpts?: GuardAllocationOptions,
    ): Promise<T> {
      if (!Number.isFinite(bytes) || bytes < 0) {
        throw new RangeError(`guardAllocation bytes must be finite and >= 0 (got ${bytes})`);
      }
      if (bytes > budgetBytes) {
        throw new Error(
          `Allocation of ${bytes} bytes exceeds VRAM budget of ${budgetBytes} bytes`,
        );
      }

      const token = nextAllocToken++;
      activeAllocations.set(token, bytes);
      persist(sumActivePendingBytes(), now());

      try {
        const resource = await allocate();
        if (confirm) await confirm(resource);
        activeAllocations.delete(token);
        const remaining = sumActivePendingBytes();
        persist(remaining, remaining !== null ? now() : null);
        return resource;
      } catch (err: unknown) {
        activeAllocations.delete(token);
        const shouldRatchet =
          (guardOpts?.ratchetOnError ?? defaultRatchetOnError) || isOutOfMemoryError(err);
        if (shouldRatchet && bytes > 0) {
          ratchetBudgetForCrash(bytes);
        }
        const remaining = sumActivePendingBytes();
        persist(remaining, remaining !== null ? now() : null);
        throw err;
      }
    },
    setBudgetBytes(bytes: number): void {
      assertPositiveFinite("budgetBytes", bytes);
      budgetBytes = Math.max(minBudgetBytes, Math.floor(bytes));
      const remaining = sumActivePendingBytes();
      persist(remaining, remaining !== null ? now() : null);
    },
    resetBudget(): void {
      budgetBytes = defaultBudgetBytes;
      lastCrashBytes = null;
      if (storage) {
        try {
          storage.removeItem(storageKey);
        } catch {
          storage = null;
        }
      }
    },
  };
}
