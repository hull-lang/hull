// Persistent client-side autotune cache with IndexedDB -> localStorage -> in-memory fallback.

export interface TuneCacheOptions {
  readonly dbName?: string;
  readonly storeName?: string;
  readonly ttlMs?: number;
  readonly storageKeyPrefix?: string;
  readonly now?: () => number;
  readonly indexedDB?: IDBFactory | null;
  readonly localStorage?: Storage | null;
}

export interface TuneCacheKeyParts {
  readonly hullVersion: string;
  readonly layoutHash: string | number;
  readonly kernelName: string;
  readonly envSignature: string;
}

export interface GpuAdapterInfoLike {
  readonly vendor?: string;
  readonly architecture?: string;
  readonly device?: string;
  readonly description?: string;
}

export interface TuneCacheRecord<T = unknown> {
  readonly key: string;
  readonly value: T;
  readonly updatedAt: number;
  readonly expiresAt: number;
}

export type TuneCacheBackend = "indexeddb" | "localstorage" | "memory";

export interface TuneCacheHandle {
  readonly backend: TuneCacheBackend;
  get<T>(key: string): Promise<T | undefined>;
  set<T>(key: string, value: T, ttlMs?: number): Promise<void>;
  delete(key: string): Promise<void>;
  clear(): Promise<void>;
  invalidate(prefixOrPredicate?: string | ((key: string) => boolean)): Promise<number>;
  close(): void;
}

const DEFAULT_DB_NAME = "hull-autotune-v1";
const DEFAULT_STORE_NAME = "configs";
const DEFAULT_STORAGE_PREFIX = "hull-autotune-v1:";
const DEFAULT_TTL_MS = 14 * 24 * 60 * 60 * 1000;

/** Deterministic dual-32-bit FNV-1a hex fingerprint (64-bit, zero external dependencies). */
export function hashTuneContent(input: string): string {
  let h1 = 0x811c9dc5;
  let h2 = 0x811c9dc5 ^ 0x9e3779b9;
  for (let i = 0; i < input.length; i++) {
    const c = input.charCodeAt(i);
    h1 = Math.imul(h1 ^ c, 0x01000193);
    h2 = Math.imul(h2 ^ (c + i), 0x01000193);
  }
  return `${(h1 >>> 0).toString(16).padStart(8, "0")}${(h2 >>> 0).toString(16).padStart(8, "0")}`;
}

function sanitizeToken(raw: string, fallback = "unknown"): string {
  const lower = raw.toLowerCase();
  let out = "";
  let dash = false;
  for (let i = 0; i < lower.length && out.length < 32; i++) {
    const c = lower.charCodeAt(i);
    const keep = (c >= 97 && c <= 122) || (c >= 48 && c <= 57) || c === 46 || c === 95;
    if (keep) {
      if (dash && out.length < 31) out += "-";
      dash = false;
      out += lower[i] ?? "";
    } else if (out.length > 0) {
      dash = true;
    }
  }
  return out.length > 0 ? out : fallback;
}

/** Builds a collision-free canonical autotune cache key. */
export function buildTuneCacheKey(parts: TuneCacheKeyParts): string {
  return [
    "hull-tune:v1",
    encodeURIComponent(parts.hullVersion),
    encodeURIComponent(String(parts.layoutHash)),
    encodeURIComponent(parts.kernelName),
    encodeURIComponent(parts.envSignature),
  ].join("|");
}

function detectEngineFamily(): string {
  if (typeof globalThis !== "undefined") {
    if ("Bun" in globalThis) return "bun";
    if ("Deno" in globalThis) return "deno";
    if ("process" in globalThis && typeof navigator === "undefined") return "node";
  }
  if (typeof navigator === "undefined" || typeof navigator.userAgent !== "string") return "unknown";
  const ua = navigator.userAgent;
  if (ua.includes("Firefox/")) return "gecko";
  if (ua.includes("Chrome/") || ua.includes("Chromium/") || ua.includes("Edg/")) return "blink";
  if (ua.includes("Safari/")) return "webkit";
  return "unknown";
}

/**
 * Derives a portable browser/GPU vendor+architecture cache key without PII
 * (never includes full userAgent, hostnames, serials, or locale).
 */
export function detectEnvSignature(gpuAdapterInfo?: GpuAdapterInfoLike | null): string {
  const engine = detectEngineFamily();
  if (!gpuAdapterInfo) return `env:${engine}:cpu`;
  const vendor = sanitizeToken(gpuAdapterInfo.vendor ?? "", "unknown");
  const arch = sanitizeToken(gpuAdapterInfo.architecture ?? "", "unknown");
  return `env:${engine}:${vendor}:${arch}`;
}

function isRecordEnvelope(raw: unknown): raw is TuneCacheRecord<unknown> {
  return (
    typeof raw === "object" &&
    raw !== null &&
    "key" in raw &&
    typeof raw.key === "string" &&
    "updatedAt" in raw &&
    typeof raw.updatedAt === "number" &&
    "expiresAt" in raw &&
    typeof raw.expiresAt === "number" &&
    "value" in raw
  );
}

function resolveDefaultIndexedDB(): IDBFactory | null {
  try {
    return typeof globalThis !== "undefined" && typeof globalThis.indexedDB !== "undefined"
      ? globalThis.indexedDB
      : null;
  } catch {
    return null;
  }
}

function resolveDefaultLocalStorage(): Storage | null {
  try {
    if (typeof globalThis === "undefined" || typeof globalThis.localStorage === "undefined") return null;
    const ls = globalThis.localStorage;
    const probe = "__hull_tune_probe__";
    ls.setItem(probe, "1");
    ls.removeItem(probe);
    return ls;
  } catch {
    return null;
  }
}

function openIndexedDB(idb: IDBFactory, dbName: string, storeName: string): Promise<IDBDatabase | null> {
  return new Promise((resolve) => {
    try {
      const req = idb.open(dbName, 1);
      req.onupgradeneeded = () => {
        try {
          if (!req.result.objectStoreNames.contains(storeName)) {
            req.result.createObjectStore(storeName, { keyPath: "key" });
          }
        } catch {
          // Handled by fallback when open fails.
        }
      };
      req.onsuccess = () => resolve(req.result);
      req.onerror = () => resolve(null);
      req.onblocked = () => resolve(null);
    } catch {
      resolve(null);
    }
  });
}

function idbRequest<T>(req: IDBRequest<T>): Promise<T> {
  return new Promise((resolve, reject) => {
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error ?? new Error("IndexedDB request failed"));
  });
}

function matchesFilter(key: string, filter?: string | ((k: string) => boolean)): boolean {
  if (filter === undefined) return true;
  return typeof filter === "string" ? key.startsWith(filter) : filter(key);
}

/**
 * Creates a client-side autotune cache backed by IndexedDB (`hull-autotune-v1` / `configs`),
 * automatically falling back to `localStorage` and finally an in-memory `Map` without throwing.
 */
export function createTuneCache(opts?: TuneCacheOptions): TuneCacheHandle {
  const dbName = opts?.dbName ?? DEFAULT_DB_NAME;
  const storeName = opts?.storeName ?? DEFAULT_STORE_NAME;
  const defaultTtlMs = Math.max(1, opts?.ttlMs ?? DEFAULT_TTL_MS);
  const prefix = opts?.storageKeyPrefix ?? DEFAULT_STORAGE_PREFIX;
  const now = opts?.now ?? (() => Date.now());

  const idbFactory = opts?.indexedDB !== undefined ? opts.indexedDB : resolveDefaultIndexedDB();
  let storage = opts?.localStorage !== undefined ? opts.localStorage : resolveDefaultLocalStorage();
  const memory = new Map<string, TuneCacheRecord<unknown>>();
  let activeBackend: TuneCacheBackend = idbFactory ? "indexeddb" : storage ? "localstorage" : "memory";
  let dbPromise: Promise<IDBDatabase | null> | null = null;
  let openDb: IDBDatabase | null = null;
  let closed = false;

  const getDb = async (): Promise<IDBDatabase | null> => {
    if (!idbFactory || closed) return null;
    if (!dbPromise) {
      dbPromise = openIndexedDB(idbFactory, dbName, storeName).then((db) => {
        if (!db) {
          activeBackend = storage ? "localstorage" : "memory";
          return null;
        }
        if (closed) {
          db.close();
          return null;
        }
        openDb = db;
        return db;
      });
    }
    return dbPromise;
  };

  const fallbackFromStorage = (): void => {
    storage = null;
    activeBackend = "memory";
  };

  const tryIdb = async <T>(
    mode: IDBTransactionMode,
    run: (store: IDBObjectStore) => Promise<T>,
  ): Promise<{ readonly ok: true; readonly value: T } | { readonly ok: false }> => {
    const db = await getDb();
    if (!db) return { ok: false };
    try {
      const value = await run(db.transaction(storeName, mode).objectStore(storeName));
      return { ok: true, value };
    } catch {
      activeBackend = storage ? "localstorage" : "memory";
      return { ok: false };
    }
  };

  const readRecord = async (key: string): Promise<TuneCacheRecord<unknown> | undefined> => {
    const idbRes = await tryIdb("readonly", (s) => idbRequest(s.get(key)));
    if (idbRes.ok) return isRecordEnvelope(idbRes.value) ? idbRes.value : undefined;
    if (storage) {
      let text: string | null;
      try { text = storage.getItem(prefix + key); } catch { fallbackFromStorage(); return memory.get(key); }
      if (text === null) return undefined;
      try {
        const parsed: unknown = JSON.parse(text);
        if (isRecordEnvelope(parsed)) return parsed;
      } catch { /* Corrupt JSON: purge below without disabling localStorage. */ }
      try { storage.removeItem(prefix + key); } catch { /* Ignore removal error. */ }
      return undefined;
    }
    return memory.get(key);
  };

  const writeRecord = async (record: TuneCacheRecord<unknown>): Promise<void> => {
    const idbRes = await tryIdb("readwrite", (s) => idbRequest(s.put(record)));
    if (idbRes.ok) return;
    if (storage) {
      try { storage.setItem(prefix + record.key, JSON.stringify(record)); return; } catch { fallbackFromStorage(); }
    }
    memory.set(record.key, record);
  };

  const deleteKey = async (key: string): Promise<void> => {
    const idbRes = await tryIdb("readwrite", (s) => idbRequest(s.delete(key)));
    if (idbRes.ok) return;
    if (storage) {
      try { storage.removeItem(prefix + key); return; } catch { fallbackFromStorage(); }
    }
    memory.delete(key);
  };

  const invalidate = async (filter?: string | ((key: string) => boolean)): Promise<number> => {
    const idbRes = await tryIdb("readwrite", async (store) => {
      const allKeys = await idbRequest(store.getAllKeys());
      let removed = 0;
      for (const rawKey of allKeys) {
        if (matchesFilter(String(rawKey), filter)) {
          await idbRequest(store.delete(rawKey));
          removed += 1;
        }
      }
      return removed;
    });
    if (idbRes.ok) return idbRes.value;
    if (storage) {
      try {
        const toRemove: string[] = [];
        for (let i = 0; i < storage.length; i++) {
          const fullKey = storage.key(i);
          if (fullKey && fullKey.startsWith(prefix) && matchesFilter(fullKey.slice(prefix.length), filter)) {
            toRemove.push(fullKey);
          }
        }
        for (const fullKey of toRemove) storage.removeItem(fullKey);
        return toRemove.length;
      } catch {
        fallbackFromStorage();
      }
    }
    let removed = 0;
    for (const key of Array.from(memory.keys())) {
      if (matchesFilter(key, filter)) {
        memory.delete(key);
        removed += 1;
      }
    }
    return removed;
  };

  return {
    get backend(): TuneCacheBackend {
      return activeBackend;
    },
    async get<T>(key: string): Promise<T | undefined> {
      const record = await readRecord(key);
      if (!record) return undefined;
      if (now() >= record.expiresAt) {
        await deleteKey(key);
        return undefined;
      }
      return record.value as T;
    },
    async set<T>(key: string, value: T, ttlMs?: number): Promise<void> {
      const updatedAt = now();
      const ttl = ttlMs !== undefined ? Math.max(1, ttlMs) : defaultTtlMs;
      await writeRecord({ key, value, updatedAt, expiresAt: updatedAt + ttl });
    },
    delete: deleteKey,
    async clear(): Promise<void> {
      await invalidate();
    },
    invalidate,
    close(): void {
      if (closed) return;
      closed = true;
      if (openDb) {
        openDb.close();
        openDb = null;
      }
      dbPromise = null;
    },
  };
}

let sharedDefaultCache: TuneCacheHandle | null = null;

/** Returns the shared process/page-wide default autotune cache to avoid leaking IDB handles. */
export function getDefaultTuneCache(): TuneCacheHandle {
  if (!sharedDefaultCache) sharedDefaultCache = createTuneCache();
  return sharedDefaultCache;
}
