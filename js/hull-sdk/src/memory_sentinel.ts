// OOM crash-sentinel VRAM budgeter with tier classification, cross-tab lock hygiene,
// and crash-ratchet persistence.

import type { GpuAdapterInfoLike } from "./autotune_cache";

export type MemoryTier = "discrete" | "uma" | "mobile";

export interface LockInfoLike {
  readonly name?: string;
}

export interface LockManagerSnapshotLike {
  readonly held?: readonly LockInfoLike[];
}

export interface LockManagerLike {
  request<T>(
    name: string,
    options: { readonly ifAvailable?: boolean },
    callback: (lock: object | null) => Promise<T> | T,
  ): Promise<T>;
  query?(): Promise<LockManagerSnapshotLike>;
}

export interface SentinelWindowLike {
  addEventListener(type: "pagehide", listener: () => void): void;
  removeEventListener(type: "pagehide", listener: () => void): void;
}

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
  readonly locks?: LockManagerLike | null;
  readonly window?: SentinelWindowLike | null;
  readonly instanceId?: string;
  readonly now?: () => number;
}

export interface GuardAllocationOptions {
  readonly ratchetOnError?: boolean;
}

export interface MemoryBudgetSentinelHandle {
  readonly tier: MemoryTier;
  readonly budgetBytes: number;
  readonly activePendingBytes: number;
  readonly recoveredFromOomCrash: boolean;
  readonly lastCrashBytes: number | null;
  readonly ready: Promise<void>;
  canFit(bytes: number): boolean;
  /**
   * Guards an in-flight allocation during `allocate()` + optional `confirm()` (e.g.
   * `device.queue.onSubmittedWorkDone()`). Counts in-flight bytes against `budgetBytes`
   * until settlement and persists a crash-sentinel marker while the allocation is active.
   */
  guardAllocation<T>(
    bytes: number,
    allocate: () => T | Promise<T>,
    confirm?: (resource: T) => void | Promise<void>,
    opts?: GuardAllocationOptions,
  ): Promise<T>;
  setBudgetBytes(bytes: number): void;
  resetBudget(): void;
  dispose(): void;
}

interface PendingInstanceEntry {
  readonly bytes: number;
  readonly startedAt: number;
}

interface ParsedPersistedState {
  readonly budgetRev: number;
  readonly ratchetedBudgetBytes: number | null;
  readonly manualBudgetBytes: number | null;
  readonly legacyBudgetBytes: number | null;
  readonly legacyPendingBytes: number | null;
  readonly lastCrashBytes: number | null;
  readonly pending: Record<string, PendingInstanceEntry>;
}

const BYTES_PER_MB = 1024 * 1024;
const DEFAULT_STORAGE_KEY = "hull-vram-sentinel-v1";
const DEFAULT_DISCRETE_MB = 2560;
const DEFAULT_UMA_MB = 2048;
const DEFAULT_MOBILE_MB = 1024;
const DEFAULT_MIN_BUDGET_MB = 128;
const DEFAULT_CRASH_RATCHET_RATIO = 0.75;

const ANDROID_UA_RE = /android/i;
const MOBILE_UA_RE = /android|iphone|ipad|ipod|mobile|blackberry|iemobile|opera mini/i;
const TRADEMARK_RE = /\((?:tm|r)\)|[™®]/gi;
const DISCRETE_INTEL_RE = /\barc\b.*\b(a[357]\d0|b[57]\d0|pro\s+a)/i;
const INTEGRATED_AMD_RE =
  /\b(apu|integrated|vega(?!\s*(?:56|64|frontier))|radeon\s*[678]\d0m|radeon\s*graphics|gcn-?5|van\s*gogh|rembrandt|phoenix|hawk\s*point|strix|mendocino|cezanne|renoir|lucienne|picasso|raven)\b/i;
const MOBILE_OR_SOC_GPU_RE = /\b(qualcomm|adreno|mali|immortalis|powervr|imgtec)\b/i;
const OOM_ERROR_RE =
  /out[ _-]?of[ _-]?(?:device|host|gpu)?[ _-]?memory|\boom\b|allocation failed|could not allocate|failed to allocate|insufficient memory/i;

let nextInstanceSeq = 1;

function createInstanceId(): string {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return crypto.randomUUID();
  }
  const seq = nextInstanceSeq++;
  return `inst-${Date.now().toString(36)}-${seq.toString(36)}-${Math.random().toString(36).slice(2, 8)}`;
}

/** Conservatively detects mobile devices (including Android tablets and iPadOS desktop UA). */
export function detectIsMobile(): boolean {
  if (typeof navigator === "undefined") return false;
  const ua = typeof navigator.userAgent === "string" ? navigator.userAgent : "";
  // Check Android UA before trusting userAgentData.mobile === false (Android tablets).
  if (ANDROID_UA_RE.test(ua)) return true;

  const nav: object = navigator;
  if ("userAgentData" in nav) {
    const uad: unknown = nav.userAgentData;
    if (
      typeof uad === "object" &&
      uad !== null &&
      "mobile" in uad &&
      typeof uad.mobile === "boolean" &&
      uad.mobile
    ) {
      return true;
    }
  }
  if (MOBILE_UA_RE.test(ua)) return true;
  if (
    /macintosh/i.test(ua) &&
    "maxTouchPoints" in nav &&
    typeof nav.maxTouchPoints === "number" &&
    nav.maxTouchPoints > 1
  ) {
    return true;
  }
  return false;
}

/**
 * Classifies GPU memory architecture into `"mobile"`, `"uma"`, or `"discrete"`.
 * Defaults conservatively to `"uma"` when desktop adapter info is missing or unrecognized.
 */
export function classifyMemoryTier(
  adapterInfo?: GpuAdapterInfoLike | null,
  isMobile?: boolean,
): MemoryTier {
  if (isMobile ?? detectIsMobile()) return "mobile";
  if (!adapterInfo) return "uma";

  const vendor = (adapterInfo.vendor ?? "").replace(TRADEMARK_RE, "").toLowerCase();
  const combined = [
    vendor,
    adapterInfo.architecture ?? "",
    adapterInfo.device ?? "",
    adapterInfo.description ?? "",
  ]
    .join(" ")
    .replace(TRADEMARK_RE, "")
    .replace(/\s+/g, " ")
    .trim()
    .toLowerCase();

  if (combined.length === 0) return "uma";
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
  return "uma";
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

function resolveDefaultLocks(): LockManagerLike | null {
  try {
    if (typeof navigator === "undefined") return null;
    const nav: object = navigator;
    if ("locks" in nav && typeof nav.locks === "object" && nav.locks !== null) {
      const candidate: object = nav.locks;
      if ("request" in candidate && typeof candidate.request === "function") {
        return navigator.locks;
      }
    }
    return null;
  } catch {
    return null;
  }
}

function resolveDefaultWindow(): SentinelWindowLike | null {
  try {
    if (typeof globalThis === "undefined" || typeof globalThis.window === "undefined") {
      return null;
    }
    const win = globalThis.window;
    if (typeof win.addEventListener === "function" && typeof win.removeEventListener === "function") {
      return win;
    }
    return null;
  } catch {
    return null;
  }
}

function parseSafePositiveBytes(v: unknown): number | null {
  return typeof v === "number" && Number.isFinite(v) && v > 0 && v <= Number.MAX_SAFE_INTEGER
    ? Math.floor(v)
    : null;
}

function parseSafeNonNegative(v: unknown): number | null {
  return typeof v === "number" && Number.isFinite(v) && v >= 0 && v <= Number.MAX_SAFE_INTEGER
    ? Math.floor(v)
    : null;
}

function parsePendingMap(raw: unknown): Record<string, PendingInstanceEntry> {
  const out: Record<string, PendingInstanceEntry> = {};
  if (typeof raw !== "object" || raw === null || Array.isArray(raw)) return out;
  for (const [id, entry] of Object.entries(raw)) {
    if (typeof entry !== "object" || entry === null) continue;
    const bytes = parseSafePositiveBytes("bytes" in entry ? entry.bytes : null);
    const startedAt = parseSafeNonNegative("startedAt" in entry ? entry.startedAt : null) ?? 0;
    if (bytes !== null) {
      out[id] = { bytes, startedAt };
    }
  }
  return out;
}

function parsePersistedState(raw: unknown): ParsedPersistedState | null {
  if (typeof raw !== "object" || raw === null || Array.isArray(raw)) return null;
  const budgetRev = parseSafeNonNegative("budgetRev" in raw ? raw.budgetRev : null) ?? 0;
  const ratchetedBudgetBytes = parseSafePositiveBytes(
    "ratchetedBudgetBytes" in raw ? raw.ratchetedBudgetBytes : null,
  );
  const manualBudgetBytes = parseSafePositiveBytes(
    "manualBudgetBytes" in raw ? raw.manualBudgetBytes : null,
  );
  const legacyBudgetBytes = parseSafePositiveBytes("budgetBytes" in raw ? raw.budgetBytes : null);
  const legacyPendingBytes = parseSafePositiveBytes("pendingBytes" in raw ? raw.pendingBytes : null);
  const lastCrashBytes = parseSafePositiveBytes("lastCrashBytes" in raw ? raw.lastCrashBytes : null);
  const hasPendingField = "pending" in raw;
  const pending = hasPendingField ? parsePendingMap(raw.pending) : {};
  const hasAnyValidField =
    budgetRev > 0 ||
    ratchetedBudgetBytes !== null ||
    manualBudgetBytes !== null ||
    legacyBudgetBytes !== null ||
    legacyPendingBytes !== null ||
    lastCrashBytes !== null ||
    Object.keys(pending).length > 0 ||
    ("pendingBytes" in raw && raw.pendingBytes === null);
  if (!hasAnyValidField) return null;
  return {
    budgetRev,
    ratchetedBudgetBytes,
    manualBudgetBytes,
    legacyBudgetBytes,
    legacyPendingBytes: Object.keys(pending).length === 0 ? legacyPendingBytes : null,
    lastCrashBytes,
    pending,
  };
}

function isOutOfMemoryError(err: unknown): boolean {
  if (typeof GPUOutOfMemoryError !== "undefined" && err instanceof GPUOutOfMemoryError) {
    return true;
  }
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
 * Creates an OOM crash-sentinel VRAM budgeter that writes a per-instance pending-allocation
 * marker before allocation and ratchets the persisted budget if a previous tab was silently killed.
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
  const maxBufferSize =
    opts?.maxBufferSize !== undefined
      ? Math.floor(assertPositiveFinite("maxBufferSize", opts.maxBufferSize))
      : undefined;

  const defaultRatchetOnError = opts?.ratchetOnError ?? false;
  const now = opts?.now ?? (() => Date.now());
  const tier = classifyMemoryTier(opts?.adapterInfo, opts?.isMobile);
  const instanceId = opts?.instanceId ?? createInstanceId();

  const rawMinBudgetBytes = Math.floor(minBudgetMb * BYTES_PER_MB);
  const rawTierDefaultBytes = Math.floor(
    (tier === "mobile"
      ? defaultMobileMb
      : tier === "uma"
        ? defaultUmaMb
        : defaultDiscreteMb) * BYTES_PER_MB,
  );
  const defaultBudgetBytes =
    maxBufferSize !== undefined
      ? Math.max(1, Math.min(rawTierDefaultBytes, Math.floor(maxBufferSize * 4)))
      : Math.max(1, rawTierDefaultBytes);
  const effectiveMinBytes = Math.max(1, Math.min(rawMinBudgetBytes, defaultBudgetBytes));
  const maxManualBudgetBytes = Math.max(
    effectiveMinBytes,
    Math.min(
      Number.MAX_SAFE_INTEGER,
      maxBufferSize !== undefined
        ? Math.floor(maxBufferSize * 4)
        : Math.floor(defaultBudgetBytes * 4),
    ),
  );

  let storage: Storage | null =
    opts?.storage !== undefined ? opts.storage : resolveDefaultStorage();
  const locks: LockManagerLike | null =
    opts?.locks !== undefined ? opts.locks : resolveDefaultLocks();
  const win: SentinelWindowLike | null =
    opts?.window !== undefined ? opts.window : resolveDefaultWindow();

  let localBudgetRev = 0;
  let ratchetedBudgetBytes: number | null = null;
  let manualBudgetBytes: number | null = null;
  let recoveredFromOomCrash = false;
  let lastCrashBytes: number | null = null;
  let disposed = false;

  let nextAllocToken = 1;
  const activeAllocations = new Map<number, number>();
  let wavePeakBytes = 0;
  let waveRatcheted = false;
  let pageHideAttached = false;
  let releaseInstanceLock: (() => void) | null = null;
  let acquiringLockPromise: Promise<void> | null = null;

  const currentBudgetBytes = (): number => {
    if (manualBudgetBytes !== null) return manualBudgetBytes;
    if (ratchetedBudgetBytes !== null) return ratchetedBudgetBytes;
    return defaultBudgetBytes;
  };

  const sumActivePending = (): number => {
    let total = 0;
    for (const b of activeAllocations.values()) total += b;
    return total;
  };

  const clampRatcheted = (raw: number): number =>
    Math.max(effectiveMinBytes, Math.min(defaultBudgetBytes, Math.floor(raw)));

  const clampManual = (raw: number): number =>
    Math.max(effectiveMinBytes, Math.min(maxManualBudgetBytes, Math.floor(raw)));

  const readParsedFromStorage = (): ParsedPersistedState | null => {
    if (!storage) return null;
    let rawText: string | null = null;
    try {
      rawText = storage.getItem(storageKey);
    } catch {
      storage = null;
      return null;
    }
    if (rawText === null) return null;
    try {
      const parsed = parsePersistedState(JSON.parse(rawText));
      if (!parsed) {
        try {
          storage.removeItem(storageKey);
        } catch {
          storage = null;
        }
        return null;
      }
      return parsed;
    } catch {
      try {
        storage.removeItem(storageKey);
      } catch {
        storage = null;
      }
      return null;
    }
  };

  const mergeStoredBudgets = (stored: ParsedPersistedState | null): void => {
    if (!stored) return;
    if (stored.budgetRev > localBudgetRev) {
      localBudgetRev = stored.budgetRev;
      manualBudgetBytes =
        stored.manualBudgetBytes !== null ? clampManual(stored.manualBudgetBytes) : null;
      const storedRatchet = stored.ratchetedBudgetBytes ?? stored.legacyBudgetBytes;
      ratchetedBudgetBytes = storedRatchet !== null ? clampRatcheted(storedRatchet) : null;
      lastCrashBytes = stored.lastCrashBytes;
      return;
    }
    if (stored.budgetRev < localBudgetRev) {
      return;
    }
    // Same revision (e.g. concurrent tab ratchet or legacy record without budgetRev): take tighter bound.
    if (stored.manualBudgetBytes !== null) {
      const clampedManual = clampManual(stored.manualBudgetBytes);
      manualBudgetBytes =
        manualBudgetBytes === null ? clampedManual : Math.min(manualBudgetBytes, clampedManual);
    }
    const storedRatchet = stored.ratchetedBudgetBytes ?? stored.legacyBudgetBytes;
    if (storedRatchet !== null) {
      const clamped = clampRatcheted(storedRatchet);
      ratchetedBudgetBytes =
        ratchetedBudgetBytes === null ? clamped : Math.min(ratchetedBudgetBytes, clamped);
    }
    if (stored.lastCrashBytes !== null && lastCrashBytes === null) {
      lastCrashBytes = stored.lastCrashBytes;
    }
  };

  const writeState = (
    ownPendingBytes: number | null,
    startedAt: number | null,
    optsWrite?: {
      readonly dropPendingIds?: readonly string[];
      readonly skipMerge?: boolean;
    },
  ): void => {
    if (!storage) return;
    const stored = readParsedFromStorage();
    if (!optsWrite?.skipMerge) {
      mergeStoredBudgets(stored);
    }

    const pending: Record<string, PendingInstanceEntry> = {};
    if (stored) {
      for (const [id, entry] of Object.entries(stored.pending)) {
        if (id === instanceId) continue;
        if (optsWrite?.dropPendingIds?.includes(id)) continue;
        pending[id] = entry;
      }
    }
    if (ownPendingBytes !== null && ownPendingBytes > 0) {
      pending[instanceId] = { bytes: ownPendingBytes, startedAt: startedAt ?? now() };
    }

    let totalPending = 0;
    let latestStartedAt: number | null = null;
    for (const entry of Object.values(pending)) {
      totalPending += entry.bytes;
      if (latestStartedAt === null || entry.startedAt > latestStartedAt) {
        latestStartedAt = entry.startedAt;
      }
    }

    const payload: Record<string, unknown> = {
      budgetRev: localBudgetRev,
      pending,
      pendingBytes: totalPending > 0 ? totalPending : null,
      startedAt: totalPending > 0 ? latestStartedAt : null,
    };
    if (ratchetedBudgetBytes !== null) {
      payload.ratchetedBudgetBytes = ratchetedBudgetBytes;
    }
    if (manualBudgetBytes !== null) {
      payload.manualBudgetBytes = manualBudgetBytes;
    }
    if (lastCrashBytes !== null) {
      payload.lastCrashBytes = lastCrashBytes;
    }

    try {
      storage.setItem(storageKey, JSON.stringify(payload));
    } catch {
      storage = null;
    }
  };

  const applyCrashRatchet = (crashBytes: number): void => {
    const stored = readParsedFromStorage();
    mergeStoredBudgets(stored);
    const safeCrashBytes = Math.floor(crashBytes);
    lastCrashBytes = safeCrashBytes;
    const current = currentBudgetBytes();
    const basis = Math.min(current, safeCrashBytes);
    const ratcheted = Math.floor(basis * crashRatchetRatio);
    const nextBudget = Math.max(effectiveMinBytes, Math.min(current, ratcheted));
    ratchetedBudgetBytes = clampRatcheted(nextBudget);
    if (manualBudgetBytes !== null) {
      manualBudgetBytes = clampManual(Math.min(manualBudgetBytes, nextBudget));
    }
    localBudgetRev = Math.max(localBudgetRev, stored?.budgetRev ?? 0) + 1;
  };

  const lockNameFor = (id: string): string => `hull-vram-lock:${storageKey}:${id}`;

  const releaseLockIfHeld = (): void => {
    const release = releaseInstanceLock;
    releaseInstanceLock = null;
    acquiringLockPromise = null;
    if (release) release();
  };

  const ensureInstanceLock = async (): Promise<void> => {
    if (!locks || releaseInstanceLock !== null) return;
    if (acquiringLockPromise) {
      await acquiringLockPromise;
      return;
    }
    acquiringLockPromise = new Promise<void>((resolveAcquired) => {
      let settled = false;
      const done = (): void => {
        if (!settled) {
          settled = true;
          resolveAcquired();
        }
      };
      try {
        const req = locks.request(lockNameFor(instanceId), { ifAvailable: true }, (lock) => {
          if (!lock) {
            done();
            return;
          }
          return new Promise<void>((release) => {
            releaseInstanceLock = release;
            done();
          });
        });
        req.catch(() => {
          done();
        });
      } catch {
        done();
      }
    });
    await acquiringLockPromise;
    acquiringLockPromise = null;
  };

  const onPageHide = (): void => {
    writeState(null, null);
    releaseLockIfHeld();
  };

  const syncPageHideListener = (): void => {
    if (!win) return;
    const shouldAttach = !disposed && activeAllocations.size > 0;
    if (shouldAttach && !pageHideAttached) {
      win.addEventListener("pagehide", onPageHide);
      pageHideAttached = true;
    } else if (!shouldAttach && pageHideAttached) {
      win.removeEventListener("pagehide", onPageHide);
      pageHideAttached = false;
    }
  };

  // Startup recovery: merge persisted ratchets and detect silent OOM tab kills.
  let startupProbePending = false;
  let readyPromise: Promise<void> = Promise.resolve();

  const initialStored = readParsedFromStorage();
  if (initialStored) {
    mergeStoredBudgets(initialStored);
    const pendingEntries = Object.entries(initialStored.pending);

    if (initialStored.legacyPendingBytes !== null && initialStored.legacyPendingBytes > 0) {
      recoveredFromOomCrash = true;
      applyCrashRatchet(initialStored.legacyPendingBytes);
      writeState(null, null, { skipMerge: true });
    } else if (pendingEntries.length > 0) {
      if (!locks) {
        const deadIds: string[] = [];
        let deadBytes = 0;
        for (const [id, entry] of pendingEntries) {
          deadIds.push(id);
          deadBytes += entry.bytes;
        }
        if (deadBytes > 0) {
          recoveredFromOomCrash = true;
          applyCrashRatchet(deadBytes);
          writeState(null, null, { dropPendingIds: deadIds, skipMerge: true });
        }
      } else {
        startupProbePending = true;
        readyPromise = (async () => {
          try {
            await locks.request(`hull-vram-recover:${storageKey}`, {}, async () => {
              const latest = readParsedFromStorage();
              if (!latest) return;
              mergeStoredBudgets(latest);
              const candidates = Object.entries(latest.pending);
              if (candidates.length === 0) return;

              const deadIds: string[] = [];
              let totalDeadBytes = 0;
              for (const [id] of candidates) {
                try {
                  await locks.request(lockNameFor(id), { ifAvailable: true }, (lock) => {
                    if (lock === null) return;
                    // Re-read storage WHILE holding the tab's lock so a tab finishing right
                    // before lock acquisition is never falsely flagged as an OOM crash.
                    const fresh = readParsedFromStorage();
                    const stillPending = fresh?.pending[id];
                    if (!stillPending || stillPending.bytes <= 0) return;
                    deadIds.push(id);
                    totalDeadBytes += stillPending.bytes;
                  });
                } catch {
                  // Ignore lock errors; do not falsely ratchet when lock status is unknown.
                }
              }

              if (totalDeadBytes > 0) {
                recoveredFromOomCrash = true;
                applyCrashRatchet(totalDeadBytes);
                writeState(sumActivePending() > 0 ? sumActivePending() : null, now(), {
                  dropPendingIds: deadIds,
                  skipMerge: true,
                });
              }
            });
          } catch {
            // Ignore recovery lock errors; avoid falsely ratcheting when lock status is unknown.
          }
        })().finally(() => {
          startupProbePending = false;
        });
      }
    }
  }

  return {
    get tier(): MemoryTier {
      return tier;
    },
    get budgetBytes(): number {
      return currentBudgetBytes();
    },
    get activePendingBytes(): number {
      return sumActivePending();
    },
    get recoveredFromOomCrash(): boolean {
      return recoveredFromOomCrash;
    },
    get lastCrashBytes(): number | null {
      return lastCrashBytes;
    },
    get ready(): Promise<void> {
      return readyPromise;
    },
    canFit(bytes: number): boolean {
      if (disposed || !Number.isFinite(bytes) || bytes < 0) return false;
      if (maxBufferSize !== undefined && bytes > maxBufferSize) return false;
      return sumActivePending() + bytes <= currentBudgetBytes();
    },
    async guardAllocation<T>(
      bytes: number,
      allocate: () => T | Promise<T>,
      confirm?: (resource: T) => void | Promise<void>,
      guardOpts?: GuardAllocationOptions,
    ): Promise<T> {
      if (disposed) {
        throw new Error("MemoryBudgetSentinel has been disposed");
      }
      if (!Number.isFinite(bytes) || bytes < 0) {
        throw new RangeError(`guardAllocation bytes must be finite and >= 0 (got ${bytes})`);
      }
      if (maxBufferSize !== undefined && bytes > maxBufferSize) {
        throw new Error(
          `Allocation of ${bytes} bytes exceeds device maxBufferSize of ${maxBufferSize} bytes`,
        );
      }

      if (startupProbePending) {
        await readyPromise;
        if (disposed) {
          throw new Error("MemoryBudgetSentinel has been disposed");
        }
      }

      mergeStoredBudgets(readParsedFromStorage());
      const budget = currentBudgetBytes();
      const pendingBefore = sumActivePending();
      if (pendingBefore + bytes > budget) {
        throw new Error(
          `Allocation of ${bytes} bytes (+ ${pendingBefore} in-flight) exceeds VRAM budget of ${budget} bytes`,
        );
      }

      const token = nextAllocToken++;
      activeAllocations.set(token, bytes);
      wavePeakBytes = Math.max(wavePeakBytes, sumActivePending());
      syncPageHideListener();

      if (locks) {
        await ensureInstanceLock();
        if (disposed) {
          activeAllocations.delete(token);
          if (activeAllocations.size === 0) {
            wavePeakBytes = 0;
            waveRatcheted = false;
            releaseLockIfHeld();
          }
          syncPageHideListener();
          throw new Error("MemoryBudgetSentinel has been disposed");
        }
      }
      writeState(sumActivePending(), now());

      try {
        const resource = await allocate();
        if (confirm) await confirm(resource);
        activeAllocations.delete(token);
        const remaining = sumActivePending();
        if (remaining === 0) {
          wavePeakBytes = 0;
          waveRatcheted = false;
        }
        writeState(remaining > 0 ? remaining : null, remaining > 0 ? now() : null);
        if (remaining === 0) {
          releaseLockIfHeld();
        }
        syncPageHideListener();
        return resource;
      } catch (err: unknown) {
        // Ratchet at most once per concurrent allocation wave from the wave's peak load.
        const peakForWave = Math.max(wavePeakBytes, sumActivePending());
        activeAllocations.delete(token);
        const shouldRatchet =
          !waveRatcheted &&
          ((guardOpts?.ratchetOnError ?? defaultRatchetOnError) || isOutOfMemoryError(err));
        if (shouldRatchet && peakForWave > 0) {
          waveRatcheted = true;
          applyCrashRatchet(peakForWave);
        }
        const remaining = sumActivePending();
        if (remaining === 0) {
          wavePeakBytes = 0;
          waveRatcheted = false;
        }
        writeState(remaining > 0 ? remaining : null, remaining > 0 ? now() : null, {
          skipMerge: shouldRatchet && peakForWave > 0,
        });
        if (remaining === 0) {
          releaseLockIfHeld();
        }
        syncPageHideListener();
        throw err;
      }
    },
    setBudgetBytes(bytes: number): void {
      assertPositiveFinite("budgetBytes", bytes);
      if (bytes > Number.MAX_SAFE_INTEGER) {
        throw new RangeError(
          `budgetBytes must be <= Number.MAX_SAFE_INTEGER (got ${bytes})`,
        );
      }
      const stored = readParsedFromStorage();
      localBudgetRev = Math.max(localBudgetRev, stored?.budgetRev ?? 0) + 1;
      manualBudgetBytes = clampManual(bytes);
      const remaining = sumActivePending();
      writeState(remaining > 0 ? remaining : null, remaining > 0 ? now() : null, {
        skipMerge: true,
      });
    },
    resetBudget(): void {
      const stored = readParsedFromStorage();
      localBudgetRev = Math.max(localBudgetRev, stored?.budgetRev ?? 0) + 1;
      ratchetedBudgetBytes = null;
      manualBudgetBytes = null;
      lastCrashBytes = null;
      const remaining = sumActivePending();
      writeState(remaining > 0 ? remaining : null, remaining > 0 ? now() : null, {
        skipMerge: true,
      });
    },
    dispose(): void {
      if (disposed) return;
      disposed = true;
      if (activeAllocations.size > 0) {
        activeAllocations.clear();
        writeState(null, null);
      }
      wavePeakBytes = 0;
      waveRatcheted = false;
      releaseLockIfHeld();
      syncPageHideListener();
    },
  };
}
