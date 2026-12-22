// Zero-allocation double-buffered WebGPU `timestamp-query` pass profiler.

import { allocateAll } from "./cleanup";

export interface GpuQuerySetLike {
  destroy(): void;
}

export interface GpuReadbackBufferLike {
  mapAsync(mode: number, offset?: number, size?: number): Promise<void>;
  getMappedRange(offset?: number, size?: number): ArrayBuffer;
  unmap(): void;
  destroy(): void;
}

export interface GpuPassTimerDeviceLike<
  TQuerySet extends GpuQuerySetLike = GPUQuerySet,
  TBuffer extends GpuReadbackBufferLike = GPUBuffer,
> {
  readonly features: ReadonlySet<string>;
  createQuerySet(descriptor: {
    readonly type: "timestamp";
    readonly count: number;
    readonly label?: string;
  }): TQuerySet;
  createBuffer(descriptor: {
    readonly size: number;
    readonly usage: number;
    readonly label?: string;
  }): TBuffer;
}

export interface GpuPassTimerEncoderLike<
  TQuerySet extends GpuQuerySetLike = GPUQuerySet,
  TBuffer extends GpuReadbackBufferLike = GPUBuffer,
> {
  resolveQuerySet(
    querySet: TQuerySet,
    firstQuery: number,
    queryCount: number,
    destination: TBuffer,
    destinationOffset: number,
  ): void;
  copyBufferToBuffer(
    source: TBuffer,
    sourceOffset: number,
    destination: TBuffer,
    destinationOffset: number,
    size?: number,
  ): void;
}

export interface GpuPassTimestampWrites<TQuerySet extends GpuQuerySetLike = GPUQuerySet> {
  readonly querySet: TQuerySet;
  readonly beginningOfPassWriteIndex: number;
  readonly endOfPassWriteIndex: number;
}

export interface GpuPassTimerHandle<
  TQuerySet extends GpuQuerySetLike = GPUQuerySet,
  TBuffer extends GpuReadbackBufferLike = GPUBuffer,
> {
  readonly supported: boolean;
  passWrites(index: number): GpuPassTimestampWrites<TQuerySet> | undefined;
  resolve(encoder: GpuPassTimerEncoderLike<TQuerySet, TBuffer>): void;
  poll(): void;
  /** Smoothed durations by pass. totalUs counts overlapping GPU time once. */
  getPassUs(): Readonly<Record<string, number>>;
  dispose(): void;
}

const EMPTY_PASS_US: Readonly<Record<string, number>> = Object.freeze({});
const SLOT_IDLE = 0;
const SLOT_SUBMITTED = 1;
const SLOT_MAPPING = 2;

function getBufferUsageFlags(): {
  readonly MAP_READ: number;
  readonly COPY_SRC: number;
  readonly COPY_DST: number;
  readonly QUERY_RESOLVE: number;
} {
  if (typeof GPUBufferUsage !== "undefined") {
    return {
      MAP_READ: GPUBufferUsage.MAP_READ,
      COPY_SRC: GPUBufferUsage.COPY_SRC,
      COPY_DST: GPUBufferUsage.COPY_DST,
      QUERY_RESOLVE: GPUBufferUsage.QUERY_RESOLVE,
    };
  }
  return {
    MAP_READ: 0x0001,
    COPY_SRC: 0x0004,
    COPY_DST: 0x0008,
    QUERY_RESOLVE: 0x0200,
  };
}

function getMapReadMode(): number {
  return typeof GPUMapMode !== "undefined" ? GPUMapMode.READ : 0x0001;
}

/**
 * Zero-allocation WebGPU per-pass GPU timestamp profiler using double-buffered `MAP_READ` staging.
 * Falls back to a zero-overhead no-op when `device.features.has("timestamp-query")` is false
 * or `passLabels` is empty.
 */
export function createGpuPassTimer<
  TQuerySet extends GpuQuerySetLike = GPUQuerySet,
  TBuffer extends GpuReadbackBufferLike = GPUBuffer,
>(
  device: GpuPassTimerDeviceLike<TQuerySet, TBuffer>,
  passLabels: readonly string[],
): GpuPassTimerHandle<TQuerySet, TBuffer> {
  const passCount = passLabels.length;
  if (passCount === 0 || !device.features.has("timestamp-query")) {
    return {
      supported: false,
      passWrites: () => undefined,
      resolve: () => {},
      poll: () => {},
      getPassUs: () => EMPTY_PASS_US,
      dispose: () => {},
    };
  }

  const usage = getBufferUsageFlags();
  const mapReadMode = getMapReadMode();
  const queryCount = passCount * 2;
  const byteLength = queryCount * 8;

  const { querySet, resolveBuffer, readBuffers } = allocateAll((own) => {
    const createReadBuffer = (label: string): TBuffer =>
      own(
        device.createBuffer({
          size: byteLength,
          usage: usage.COPY_DST | usage.MAP_READ,
          label,
        }),
      );
    return {
      querySet: own(
        device.createQuerySet({
          type: "timestamp",
          count: queryCount,
          label: "hull-pass-timer-qs",
        }),
      ),
      resolveBuffer: own(
        device.createBuffer({
          size: byteLength,
          usage: usage.QUERY_RESOLVE | usage.COPY_SRC,
          label: "hull-pass-timer-resolve",
        }),
      ),
      readBuffers: [
        createReadBuffer("hull-pass-timer-read-0"),
        createReadBuffer("hull-pass-timer-read-1"),
      ] as const,
    };
  });

  // Preallocate readonly timestampWrites descriptors (zero per-frame allocations)
  const writes: readonly GpuPassTimestampWrites<TQuerySet>[] = passLabels.map((_, i) =>
    Object.freeze({
      querySet,
      beginningOfPassWriteIndex: i * 2,
      endOfPassWriteIndex: i * 2 + 1,
    }),
  );

  const slotState = new Uint8Array(2);
  const smoothedUs = new Float64Array(passCount);
  const hasSample = new Uint8Array(passCount);
  const byStart = new Uint32Array(passCount);
  let totalUs: number | undefined;
  const labels = passLabels.slice();
  const snapshot: Record<string, number> = { totalUs: 0 };
  for (let i = 0; i < passCount; i++) {
    const label = labels[i];
    if (label !== undefined) snapshot[label] = 0;
  }

  let writeIdx = 0;
  let disposed = false;

  const passWrites = (index: number): GpuPassTimestampWrites<TQuerySet> | undefined => {
    if (disposed || index < 0 || index >= passCount) return undefined;
    return writes[index];
  };

  const resolve = (encoder: GpuPassTimerEncoderLike<TQuerySet, TBuffer>): void => {
    if (disposed) return;
    let slot = -1;
    if (slotState[writeIdx] === SLOT_IDLE) {
      slot = writeIdx;
    } else if (slotState[writeIdx ^ 1] === SLOT_IDLE) {
      slot = writeIdx ^ 1;
    }
    if (slot < 0) return;

    const dst = slot === 0 ? readBuffers[0] : readBuffers[1];
    encoder.resolveQuerySet(querySet, 0, queryCount, resolveBuffer, 0);
    encoder.copyBufferToBuffer(resolveBuffer, 0, dst, 0, byteLength);
    slotState[slot] = SLOT_SUBMITTED;
    writeIdx = slot ^ 1;
  };

  const pollSlot = (slot: 0 | 1): void => {
    if (slotState[slot] !== SLOT_SUBMITTED) return;
    const buf = readBuffers[slot];
    slotState[slot] = SLOT_MAPPING;
    void buf.mapAsync(mapReadMode).then(
      () => {
        if (disposed) {
          try {
            buf.unmap();
          } catch {
            // Buffer may already be destroyed
          }
          slotState[slot] = SLOT_IDLE;
          return;
        }
        try {
          const range = buf.getMappedRange(0, byteLength);
          const stamps = new BigUint64Array(range);
          let count = 0;
          for (let i = 0; i < passCount; i++) {
            const begin = stamps[i * 2] ?? 0n;
            const end = stamps[i * 2 + 1] ?? 0n;
            if (end >= begin) {
              // A later Metal pass can start vertex work while an earlier
              // pass still shades fragments. Sort by actual GPU start time,
              // which need not match the caller's label order.
              let j = count++;
              while (j > 0) {
                const prior = byStart[j - 1] ?? 0;
                if ((stamps[prior] ?? 0n) <= begin) break;
                byStart[j--] = prior;
              }
              byStart[j] = i * 2;
              const us = Number(end - begin) * 0.001;
              if (hasSample[i] === 0) {
                smoothedUs[i] = us;
                hasSample[i] = 1;
              } else {
                smoothedUs[i] = (smoothedUs[i] ?? 0) * 0.8 + us * 0.2;
              }
            }
            const cur = smoothedUs[i] ?? 0;
            const label = labels[i];
            if (label !== undefined) snapshot[label] = cur;
          }
          let through = 0n;
          let busy = 0n;
          for (let i = 0; i < count; i++) {
            const index = byStart[i] ?? 0;
            const begin = stamps[index] ?? 0n;
            const end = stamps[index + 1] ?? 0n;
            if (end <= through) continue;
            busy += end - (through > begin ? through : begin);
            through = end;
          }
          if (count > 0) {
            const us = Number(busy) * 0.001;
            totalUs = totalUs === undefined ? us : totalUs * 0.8 + us * 0.2;
            snapshot.totalUs = totalUs;
          }
        } finally {
          buf.unmap();
          slotState[slot] = SLOT_IDLE;
        }
      },
      () => {
        slotState[slot] = SLOT_IDLE;
      },
    );
  };

  const poll = (): void => {
    if (disposed) return;
    pollSlot(0);
    pollSlot(1);
  };

  const getPassUs = (): Readonly<Record<string, number>> => snapshot;

  const dispose = (): void => {
    if (disposed) return;
    disposed = true;
    querySet.destroy();
    resolveBuffer.destroy();
    readBuffers[0].destroy();
    readBuffers[1].destroy();
  };

  return {
    supported: true,
    passWrites,
    resolve,
    poll,
    getPassUs,
    dispose,
  };
}
