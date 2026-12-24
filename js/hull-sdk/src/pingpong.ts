// Read/write resource pairs for iterative GPU simulations: storage buffers, 2D textures, and 3D textures.
// One pass reads `read` and writes `write`; `swap()` then exchanges the two roles.

import { allocateAll, runCleanups } from "./cleanup";
import {
  BUFFER_COPY_DST,
  BUFFER_STORAGE,
  createHullTableBuffer,
  type HullLayoutLike,
  type TableBufferDeviceLike,
  type TableBufferLike,
} from "./graph";

const BUFFER_COPY_SRC = 0x0004;
const TEXTURE_COPY_SRC = 0x01;
const TEXTURE_COPY_DST = 0x02;
const TEXTURE_BINDING = 0x04;
const TEXTURE_STORAGE_BINDING = 0x08;

export type PingPongBuffersOptions<TLayout extends HullLayoutLike<string>> = {
  /** Label prefix. The buffers get the suffixes `-a` and `-b`. */
  readonly label?: string;
  /** Buffer usage bitmask (default: `STORAGE | COPY_DST | COPY_SRC`). */
  readonly usage?: number;
} & (
  | { /** Bytes in each buffer. */ readonly size: number }
  | {
      /** `HULL_LAYOUT` of a compiled program. */
      readonly layout: TLayout;
      /** Table that sets the buffer size. */
      readonly table: keyof TLayout["tables"] & string;
    }
);

export interface PingPongBuffersHandle<TBuffer extends TableBufferLike = GPUBuffer> {
  /** `[A, B]` in creation order. `swap()` does not change this order. */
  readonly buffers: readonly [TBuffer, TBuffer];
  /** 0 when `read` is A, 1 when `read` is B. Use it to select a pre-created bind group. */
  readonly index: 0 | 1;
  readonly read: TBuffer;
  readonly write: TBuffer;
  swap(): void;
  /** Makes A the `read` buffer again. Does not change buffer contents. */
  reset(): void;
  /** Writes `data` to the start of the current `read` buffer. */
  upload(data: ArrayBuffer | ArrayBufferView<ArrayBuffer>): void;
  /** Idempotently destroys both buffers. */
  dispose(): void;
}

/**
 * Allocates two equal storage buffers for passes that cannot update their input in place.
 * If the second allocation throws, the first buffer is destroyed.
 */
export function createPingPongBuffers<
  TBuffer extends TableBufferLike = GPUBuffer,
  TLayout extends HullLayoutLike<string> = HullLayoutLike<string>,
>(
  device: TableBufferDeviceLike<TBuffer>,
  opts: PingPongBuffersOptions<TLayout>,
): PingPongBuffersHandle<TBuffer> {
  const usage = opts.usage ?? (BUFFER_STORAGE | BUFFER_COPY_DST | BUFFER_COPY_SRC);
  const label = opts.label ?? ("table" in opts ? opts.table : "hull-ping-pong");

  let create: (suffix: string) => TBuffer;
  if ("table" in opts) {
    const table = opts.layout.tables[opts.table];
    if (!table) throw new Error(`Unknown Hull table in layout: ${opts.table}`);
    create = (suffix) => createHullTableBuffer(device, table, label + suffix, usage);
  } else {
    const { size } = opts;
    if (!Number.isInteger(size) || size <= 0 || size % 4 !== 0) {
      throw new RangeError(`Ping-pong buffer size must be a positive multiple of 4, got ${size}`);
    }
    create = (suffix) => device.createBuffer({ label: label + suffix, size, usage });
  }
  const buffers = allocateAll((own): readonly [TBuffer, TBuffer] => [own(create("-a")), own(create("-b"))]);

  let index: 0 | 1 = 0;
  let disposed = false;
  return {
    buffers,
    get index() {
      return index;
    },
    get read() {
      return buffers[index];
    },
    get write() {
      return buffers[index === 0 ? 1 : 0];
    },
    swap() {
      index = index === 0 ? 1 : 0;
    },
    reset() {
      index = 0;
    },
    upload(data) {
      if (disposed) return;
      if (ArrayBuffer.isView(data)) {
        device.queue.writeBuffer(buffers[index], 0, data.buffer, data.byteOffset, data.byteLength);
      } else {
        device.queue.writeBuffer(buffers[index], 0, data);
      }
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      runCleanups([() => buffers[0].destroy(), () => buffers[1].destroy()]);
    },
  };
}

/** Bytes per texel of each color format that WebGPU Core allows for storage textures. */
const VOLUME_TEXEL_BYTES = {
  r32float: 4,
  r32sint: 4,
  r32uint: 4,
  rg32float: 8,
  rg32sint: 8,
  rg32uint: 8,
  rgba16float: 8,
  rgba16sint: 8,
  rgba16uint: 8,
  rgba32float: 16,
  rgba32sint: 16,
  rgba32uint: 16,
  rgba8sint: 4,
  rgba8snorm: 4,
  rgba8uint: 4,
  rgba8unorm: 4,
} as const satisfies Partial<Record<GPUTextureFormat, number>>;

export type VolumeFormat = keyof typeof VOLUME_TEXEL_BYTES;

export interface VolumeTextureLike<TView = GPUTextureView> {
  createView(descriptor?: GPUTextureViewDescriptor): TView;
  destroy(): void;
}

export interface VolumeDeviceLike<TView, TTexture extends VolumeTextureLike<TView>> {
  readonly queue: {
    writeTexture(
      destination: { readonly texture: TTexture; readonly origin: [number, number, number] },
      data: Uint8Array<ArrayBuffer>,
      dataLayout: { readonly bytesPerRow: number; readonly rowsPerImage: number },
      size: [number, number, number],
    ): void;
  };
  createTexture(descriptor: {
    readonly label: string;
    readonly dimension: "3d";
    readonly size: [number, number, number];
    readonly format: VolumeFormat;
    readonly usage: number;
  }): TTexture;
}

export interface VolumePairOptions {
  /** Texel counts `[width, height, depth]`. */
  readonly size: readonly [number, number, number];
  readonly format: VolumeFormat;
  /** Label prefix. The textures get the suffixes `-a` and `-b`. */
  readonly label?: string;
  /** Texture usage bitmask (default: `STORAGE_BINDING | TEXTURE_BINDING | COPY_DST | COPY_SRC`). */
  readonly usage?: number;
}

export interface VolumePairHandle<TView = GPUTextureView, TTexture = GPUTexture> {
  /** `[A, B]` in creation order. `swap()` does not change this order. */
  readonly textures: readonly [TTexture, TTexture];
  /** Views of `textures`, created one time. */
  readonly views: readonly [TView, TView];
  /** 0 when `read` is A, 1 when `read` is B. Use it to select a pre-created bind group. */
  readonly index: 0 | 1;
  readonly read: TTexture;
  readonly write: TTexture;
  readonly readView: TView;
  readonly writeView: TView;
  readonly size: readonly [number, number, number];
  readonly format: VolumeFormat;
  swap(): void;
  /** Makes A the `read` texture again. Does not change texture contents. */
  reset(): void;
  /** Sets all texels of both textures to zero. Needs `COPY_DST` usage. */
  clear(): void;
  /** Idempotently destroys both textures. */
  dispose(): void;
}

/**
 * Allocates two equal 3D textures and their views for volume simulations.
 * If a later allocation step throws, the textures that exist are destroyed.
 */
export function createVolumePair<
  TView = GPUTextureView,
  TTexture extends VolumeTextureLike<TView> = GPUTexture & VolumeTextureLike<TView>,
>(
  device: VolumeDeviceLike<TView, TTexture>,
  opts: VolumePairOptions,
): VolumePairHandle<TView, TTexture> {
  const [width, height, depth] = opts.size;
  for (const extent of opts.size) {
    if (!Number.isInteger(extent) || extent <= 0) {
      throw new RangeError(`Volume size must have positive integers, got [${opts.size.join(", ")}]`);
    }
  }
  const { format } = opts;
  const label = opts.label ?? "hull-volume";
  const usage =
    opts.usage ?? (TEXTURE_STORAGE_BINDING | TEXTURE_BINDING | TEXTURE_COPY_DST | TEXTURE_COPY_SRC);

  const { textures, views } = allocateAll((own) => {
    const create = (suffix: string): TTexture =>
      own(
        device.createTexture({
          label: label + suffix,
          dimension: "3d",
          size: [width, height, depth],
          format,
          usage,
        }),
      );
    const textures: readonly [TTexture, TTexture] = [create("-a"), create("-b")];
    const views: readonly [TView, TView] = [textures[0].createView(), textures[1].createView()];
    return { textures, views };
  });

  let index: 0 | 1 = 0;
  let disposed = false;
  return {
    textures,
    views,
    size: [width, height, depth],
    format,
    get index() {
      return index;
    },
    get read() {
      return textures[index];
    },
    get write() {
      return textures[index === 0 ? 1 : 0];
    },
    get readView() {
      return views[index];
    },
    get writeView() {
      return views[index === 0 ? 1 : 0];
    },
    swap() {
      index = index === 0 ? 1 : 0;
    },
    reset() {
      index = 0;
    },
    clear() {
      if (disposed) return;
      const bytesPerRow = width * VOLUME_TEXEL_BYTES[format];
      // One zero slice for all layers keeps the CPU allocation small.
      const slice = new Uint8Array(bytesPerRow * height);
      for (const texture of textures) {
        for (let z = 0; z < depth; z++) {
          device.queue.writeTexture(
            { texture, origin: [0, 0, z] },
            slice,
            { bytesPerRow, rowsPerImage: height },
            [width, height, 1],
          );
        }
      }
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      runCleanups([() => textures[0].destroy(), () => textures[1].destroy()]);
    },
  };
}

export interface TextureDeviceLike<
  TView = GPUTextureView,
  TTexture extends VolumeTextureLike<TView> = GPUTexture & VolumeTextureLike<TView>,
> {
  readonly queue: {
    writeTexture(
      destination: { readonly texture: TTexture; readonly origin: [number, number, number] },
      data: ArrayBuffer | ArrayBufferView<ArrayBuffer>,
      dataLayout: { readonly bytesPerRow: number; readonly rowsPerImage: number },
      size: [number, number, number],
    ): void;
  };
  createTexture(descriptor: {
    readonly label: string;
    readonly dimension: "2d";
    readonly size: [number, number];
    readonly format: VolumeFormat;
    readonly usage: number;
  }): TTexture;
}

export interface TexturePairOptions {
  /** Texel counts `[width, height]`. */
  readonly size: readonly [number, number];
  readonly format: VolumeFormat;
  /** Label prefix. The textures get the suffixes `-a` and `-b`. */
  readonly label?: string;
  /** Texture usage bitmask (default: `STORAGE_BINDING | TEXTURE_BINDING | COPY_DST | COPY_SRC`). */
  readonly usage?: number;
}

export interface TexturePairHandle<TView = GPUTextureView, TTexture = GPUTexture> {
  /** `[A, B]` in creation order. `swap()` does not change this order. */
  readonly textures: readonly [TTexture, TTexture];
  /** Views of `textures`, created one time. */
  readonly views: readonly [TView, TView];
  /** 0 when `read` is A, 1 when `read` is B. Use it to select a pre-created bind group. */
  readonly index: 0 | 1;
  readonly read: TTexture;
  readonly write: TTexture;
  readonly readView: TView;
  readonly writeView: TView;
  readonly size: readonly [number, number];
  readonly format: VolumeFormat;
  swap(): void;
  /** Makes A the `read` texture again. Does not change texture contents. */
  reset(): void;
  /** Sets all texels of both textures to zero. Needs `COPY_DST` usage. */
  clear(): void;
  /** Writes `data` into the current `read` texture. Needs `COPY_DST` usage. */
  upload(data: ArrayBuffer | ArrayBufferView<ArrayBuffer>): void;
  /** Idempotently destroys both textures. */
  dispose(): void;
}

/**
 * Allocates two equal 2D storage textures and their views for spatial stencil sweeps
 * (`textureLoad` read + `textureStore` write). If a later allocation step throws,
 * the textures that exist are destroyed.
 */
export function createTexturePair<
  TView = GPUTextureView,
  TTexture extends VolumeTextureLike<TView> = GPUTexture & VolumeTextureLike<TView>,
>(
  device: TextureDeviceLike<TView, TTexture>,
  opts: TexturePairOptions,
): TexturePairHandle<TView, TTexture> {
  const [width, height] = opts.size;
  for (const extent of opts.size) {
    if (!Number.isInteger(extent) || extent <= 0) {
      throw new RangeError(
        `Texture size must have positive integers, got [${opts.size.join(", ")}]`,
      );
    }
  }
  const { format } = opts;
  const label = opts.label ?? "hull-texture";
  const usage =
    opts.usage ?? (TEXTURE_STORAGE_BINDING | TEXTURE_BINDING | TEXTURE_COPY_DST | TEXTURE_COPY_SRC);
  const bytesPerRow = width * VOLUME_TEXEL_BYTES[format];
  const expectedBytes = bytesPerRow * height;

  const { textures, views } = allocateAll((own) => {
    const create = (suffix: string): TTexture =>
      own(
        device.createTexture({
          label: label + suffix,
          dimension: "2d",
          size: [width, height],
          format,
          usage,
        }),
      );
    const textures: readonly [TTexture, TTexture] = [create("-a"), create("-b")];
    const views: readonly [TView, TView] = [textures[0].createView(), textures[1].createView()];
    return { textures, views };
  });

  let index: 0 | 1 = 0;
  let disposed = false;
  return {
    textures,
    views,
    size: [width, height],
    format,
    get index() {
      return index;
    },
    get read() {
      return textures[index];
    },
    get write() {
      return textures[index === 0 ? 1 : 0];
    },
    get readView() {
      return views[index];
    },
    get writeView() {
      return views[index === 0 ? 1 : 0];
    },
    swap() {
      index = index === 0 ? 1 : 0;
    },
    reset() {
      index = 0;
    },
    clear() {
      if (disposed) return;
      const zero = new Uint8Array(expectedBytes);
      for (const texture of textures) {
        device.queue.writeTexture(
          { texture, origin: [0, 0, 0] },
          zero,
          { bytesPerRow, rowsPerImage: height },
          [width, height, 1],
        );
      }
    },
    upload(data) {
      if (disposed) return;
      if (data.byteLength < expectedBytes) {
        throw new RangeError(
          `Texture upload requires at least ${expectedBytes} bytes for ${width}x${height} ${format}, got ${data.byteLength}`,
        );
      }
      device.queue.writeTexture(
        { texture: textures[index], origin: [0, 0, 0] },
        data,
        { bytesPerRow, rowsPerImage: height },
        [width, height, 1],
      );
    },
    dispose() {
      if (disposed) return;
      disposed = true;
      runCleanups([() => textures[0].destroy(), () => textures[1].destroy()]);
    },
  };
}
