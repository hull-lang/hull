// Typed zero-drift WebGPU bind-group builders driven by static WGSL shader binding maps.

export type ShaderBindingKind =
  | "uniform"
  | "storage"
  | "storage_texture"
  | "texture"
  | "external_texture"
  | "sampler"
  | "other";

export interface ShaderBindingMeta {
  readonly group: number;
  readonly binding: number;
  readonly kind: string;
}

export type ShaderBindingMap = Readonly<Record<string, ShaderBindingMeta>>;

export interface BufferResourceLike {
  readonly __brand?: "GPUBuffer";
  readonly size: number;
  readonly buffer?: never;
}

export interface GPUBufferBindingLike<TBuffer = BufferResourceLike> {
  readonly buffer: TBuffer;
  readonly offset?: number;
  readonly size?: number;
}

export interface TextureViewResourceLike {
  readonly __brand?: "GPUTextureView";
  readonly label?: string;
  readonly size?: never;
  readonly buffer?: never;
  readonly destroy?: never;
}

export interface SamplerResourceLike {
  readonly __brand?: "GPUSampler";
  readonly label?: string;
  readonly size?: never;
  readonly buffer?: never;
  readonly destroy?: never;
}

export interface ExternalTextureResourceLike {
  readonly __brand?: "GPUExternalTexture";
  readonly label?: string;
  readonly size?: never;
  readonly buffer?: never;
  readonly destroy?: never;
}

export type ShaderResourceForKind<
  TKind extends string,
  TBuffer = GPUBuffer,
  TTextureView = GPUTextureView,
  TSampler = GPUSampler,
  TExternalTexture = GPUExternalTexture,
  TOther = GPUBindingResource,
> = TKind extends "uniform" | "storage"
  ? TBuffer | GPUBufferBindingLike<TBuffer>
  : TKind extends "texture" | "storage_texture"
    ? TTextureView
    : TKind extends "external_texture"
      ? TExternalTexture
      : TKind extends "sampler"
        ? TSampler
        : TOther;

export type ShaderGroupKeys<
  TBindings extends ShaderBindingMap,
  TGroup extends number,
> = {
  [K in keyof TBindings & string]: TBindings[K]["group"] extends TGroup ? K : never;
}[keyof TBindings & string];

export type ShaderGroupResources<
  TBindings extends ShaderBindingMap,
  TGroup extends number,
  TBuffer = GPUBuffer,
  TTextureView = GPUTextureView,
  TSampler = GPUSampler,
  TExternalTexture = GPUExternalTexture,
  TOther = GPUBindingResource,
> = {
  readonly [K in ShaderGroupKeys<TBindings, TGroup>]: ShaderResourceForKind<
    TBindings[K]["kind"],
    TBuffer,
    TTextureView,
    TSampler,
    TExternalTexture,
    TOther
  >;
};

export type MergedShaderGroupResources<
  TVertex extends ShaderBindingMap,
  TFragment extends ShaderBindingMap,
  TGroup extends number,
  TBuffer = GPUBuffer,
  TTextureView = GPUTextureView,
  TSampler = GPUSampler,
  TExternalTexture = GPUExternalTexture,
  TOther = GPUBindingResource,
> = {
  readonly [K in
    | ShaderGroupKeys<TVertex, TGroup>
    | ShaderGroupKeys<TFragment, TGroup>]: K extends ShaderGroupKeys<TVertex, TGroup>
    ? K extends ShaderGroupKeys<TFragment, TGroup>
      ? ShaderResourceForKind<
          TVertex[K]["kind"],
          TBuffer,
          TTextureView,
          TSampler,
          TExternalTexture,
          TOther
        > &
          ShaderResourceForKind<
            TFragment[K]["kind"],
            TBuffer,
            TTextureView,
            TSampler,
            TExternalTexture,
            TOther
          >
      : ShaderResourceForKind<
          TVertex[K]["kind"],
          TBuffer,
          TTextureView,
          TSampler,
          TExternalTexture,
          TOther
        >
    : K extends ShaderGroupKeys<TFragment, TGroup>
      ? ShaderResourceForKind<
          TFragment[K]["kind"],
          TBuffer,
          TTextureView,
          TSampler,
          TExternalTexture,
          TOther
        >
      : never;
};

export interface ShaderBindGroupOptions {
  readonly label?: string;
}

export interface BindGroupEntryLike<TResource = GPUBindingResource> {
  readonly binding: number;
  readonly resource: TResource;
}

export interface BindGroupDescriptorLike<
  TLayout = GPUBindGroupLayout,
  TResource = GPUBindingResource,
> {
  readonly label?: string;
  readonly layout: TLayout;
  readonly entries: readonly BindGroupEntryLike<TResource>[];
}

export interface BindGroupDeviceLike<
  TLayout = GPUBindGroupLayout,
  TBindGroup = GPUBindGroup,
  TResource = GPUBindingResource,
> {
  createBindGroup(descriptor: BindGroupDescriptorLike<TLayout, TResource>): TBindGroup;
}

export interface BindGroupPipelineLike<TLayout = GPUBindGroupLayout> {
  getBindGroupLayout(index: number): TLayout;
}

type ExtractBufferFromResource<TResource> = unknown extends TResource
  ? BufferResourceLike
  :
      | Extract<TResource, BufferResourceLike>
      | (TResource extends GPUBufferBindingLike<infer TBuffer> ? TBuffer : never);

type ExtractTextureViewFromResource<TResource> = unknown extends TResource
  ? TextureViewResourceLike & TResource
  : Extract<TResource, TextureViewResourceLike>;

type ExtractSamplerFromResource<TResource> = unknown extends TResource
  ? SamplerResourceLike & TResource
  : Extract<TResource, SamplerResourceLike>;

type ExtractExternalTextureFromResource<TResource> = unknown extends TResource
  ? ExternalTextureResourceLike & TResource
  : Extract<TResource, ExternalTextureResourceLike>;

interface ResolvedBindingSlot {
  readonly name: string;
  readonly binding: number;
  readonly kind: string;
}

function collectGroupSlots(
  bindings: ShaderBindingMap,
  groupIndex: number,
  byBinding: Map<number, ResolvedBindingSlot>,
  byName: Map<string, ResolvedBindingSlot>,
): void {
  for (const name in bindings) {
    if (!Object.prototype.hasOwnProperty.call(bindings, name)) continue;
    const meta = bindings[name];
    if (!meta || meta.group !== groupIndex) continue;

    const existingSlot = byBinding.get(meta.binding);
    if (existingSlot) {
      if (existingSlot.name !== name || existingSlot.kind !== meta.kind) {
        throw new Error(
          `Conflicting shader binding at @group(${groupIndex}) @binding(${meta.binding}): ` +
            `"${existingSlot.name}" (${existingSlot.kind}) vs "${name}" (${meta.kind})`,
        );
      }
      continue;
    }

    const existingName = byName.get(name);
    if (existingName) {
      throw new Error(
        `Conflicting shader binding name "${name}" in @group(${groupIndex}): ` +
          `@binding(${existingName.binding}) (${existingName.kind}) vs @binding(${meta.binding}) (${meta.kind})`,
      );
    }

    const slot: ResolvedBindingSlot = { name, binding: meta.binding, kind: meta.kind };
    byBinding.set(meta.binding, slot);
    byName.set(name, slot);
  }
}

function isBufferBindingLike<TBuffer>(
  value: unknown,
): value is GPUBufferBindingLike<TBuffer> {
  return typeof value === "object" && value !== null && "buffer" in value;
}

function isRawBufferLike<TBuffer>(value: unknown): value is TBuffer {
  return (
    typeof value === "object" &&
    value !== null &&
    !("buffer" in value) &&
    "size" in value &&
    typeof value.size === "number"
  );
}

function finalizeBindGroup<TLayout, TBindGroup, TBuffer, TResource>(
  device: BindGroupDeviceLike<TLayout, TBindGroup, TResource | GPUBufferBindingLike<TBuffer>>,
  pipeline: BindGroupPipelineLike<TLayout>,
  groupIndex: number,
  byBinding: Map<number, ResolvedBindingSlot>,
  resources: Readonly<Record<string, TResource | TBuffer | GPUBufferBindingLike<TBuffer>>>,
  opts: ShaderBindGroupOptions | undefined,
): TBindGroup {
  if (byBinding.size === 0) {
    throw new Error(`No shader bindings found for bind group ${groupIndex}`);
  }

  const slots = Array.from(byBinding.values());
  slots.sort((a, b) => a.binding - b.binding);

  const entries: BindGroupEntryLike<TResource | GPUBufferBindingLike<TBuffer>>[] = [];
  for (let i = 0; i < slots.length; i++) {
    const slot = slots[i];
    if (!slot) continue;
    const raw = Object.prototype.hasOwnProperty.call(resources, slot.name)
      ? resources[slot.name]
      : undefined;
    if (raw === undefined || raw === null) {
      throw new Error(
        `Missing resource for shader binding "${slot.name}" (@group(${groupIndex}) @binding(${slot.binding}), kind: ${slot.kind})`,
      );
    }

    if (slot.kind === "uniform" || slot.kind === "storage") {
      if (isBufferBindingLike<TBuffer>(raw)) {
        if (raw.buffer === undefined || raw.buffer === null) {
          throw new Error(
            `Invalid buffer binding for shader binding "${slot.name}" (@group(${groupIndex}) @binding(${slot.binding})): missing buffer`,
          );
        }
        entries.push({ binding: slot.binding, resource: raw });
      } else if (isRawBufferLike<TBuffer>(raw)) {
        entries.push({ binding: slot.binding, resource: { buffer: raw } });
      } else {
        throw new Error(
          `Invalid buffer resource for shader binding "${slot.name}" (@group(${groupIndex}) @binding(${slot.binding})): expected buffer or { buffer }`,
        );
      }
    } else if (isRawBufferLike<TBuffer>(raw)) {
      throw new Error(
        `Invalid resource for shader binding "${slot.name}" (@group(${groupIndex}) @binding(${slot.binding}), kind: ${slot.kind}): unexpected raw buffer`,
      );
    } else {
      entries.push({ binding: slot.binding, resource: raw });
    }
  }

  const layout = pipeline.getBindGroupLayout(groupIndex);
  const descriptor: BindGroupDescriptorLike<TLayout, TResource | GPUBufferBindingLike<TBuffer>> =
    opts?.label !== undefined
      ? { label: opts.label, layout, entries }
      : { layout, entries };

  return device.createBindGroup(descriptor);
}

/**
 * Creates a `GPUBindGroup` for `groupIndex` directly from a shader binding map,
 * enforcing exact binding keys, valid group numbers, and resource kinds at compile time
 * and auto-wrapping raw buffers for `"uniform"` / `"storage"` slots.
 */
export function createShaderBindGroup<
  const TBindings extends ShaderBindingMap,
  const TGroup extends TBindings[keyof TBindings]["group"],
  TLayout = GPUBindGroupLayout,
  TBindGroup = GPUBindGroup,
  TResource = GPUBindingResource,
>(
  device: BindGroupDeviceLike<TLayout, TBindGroup, TResource> &
    BindGroupDeviceLike<
      TLayout,
      TBindGroup,
      TResource | GPUBufferBindingLike<ExtractBufferFromResource<NoInfer<TResource>>>
    >,
  pipeline: BindGroupPipelineLike<TLayout>,
  bindings: TBindings,
  groupIndex: TGroup,
  resources: ShaderGroupResources<
    TBindings,
    TGroup,
    ExtractBufferFromResource<TResource>,
    ExtractTextureViewFromResource<TResource>,
    ExtractSamplerFromResource<TResource>,
    ExtractExternalTextureFromResource<TResource>,
    TResource
  >,
  opts?: ShaderBindGroupOptions,
): TBindGroup {
  const byBinding = new Map<number, ResolvedBindingSlot>();
  const byName = new Map<string, ResolvedBindingSlot>();
  collectGroupSlots(bindings, groupIndex, byBinding, byName);
  return finalizeBindGroup<TLayout, TBindGroup, ExtractBufferFromResource<TResource>, TResource>(
    device,
    pipeline,
    groupIndex,
    byBinding,
    resources,
    opts,
  );
}

/**
 * Merges vertex and fragment shader binding maps for `groupIndex`, deduplicating
 * identical shared slots, failing fast on conflicting `(group, binding)` slots,
 * and creating a strongly typed `GPUBindGroup`.
 */
export function createRenderBindGroup<
  const TVertex extends ShaderBindingMap,
  const TFragment extends ShaderBindingMap,
  const TGroup extends TVertex[keyof TVertex]["group"] | TFragment[keyof TFragment]["group"],
  TLayout = GPUBindGroupLayout,
  TBindGroup = GPUBindGroup,
  TResource = GPUBindingResource,
>(
  device: BindGroupDeviceLike<TLayout, TBindGroup, TResource> &
    BindGroupDeviceLike<
      TLayout,
      TBindGroup,
      TResource | GPUBufferBindingLike<ExtractBufferFromResource<NoInfer<TResource>>>
    >,
  pipeline: BindGroupPipelineLike<TLayout>,
  vertexBindings: TVertex,
  fragmentBindings: TFragment,
  groupIndex: TGroup,
  resources: MergedShaderGroupResources<
    TVertex,
    TFragment,
    TGroup,
    ExtractBufferFromResource<TResource>,
    ExtractTextureViewFromResource<TResource>,
    ExtractSamplerFromResource<TResource>,
    ExtractExternalTextureFromResource<TResource>,
    TResource
  >,
  opts?: ShaderBindGroupOptions,
): TBindGroup {
  const byBinding = new Map<number, ResolvedBindingSlot>();
  const byName = new Map<string, ResolvedBindingSlot>();
  collectGroupSlots(vertexBindings, groupIndex, byBinding, byName);
  collectGroupSlots(fragmentBindings, groupIndex, byBinding, byName);
  return finalizeBindGroup<TLayout, TBindGroup, ExtractBufferFromResource<TResource>, TResource>(
    device,
    pipeline,
    groupIndex,
    byBinding,
    resources,
    opts,
  );
}
