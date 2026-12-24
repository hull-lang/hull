import { describe, expect, test } from "bun:test";
import {
  specializeComputeWgsl,
  tuneComputeKernel,
  type AutotuneGpuDeviceLike,
  type HullGpuTuneSpace,
} from "../src/index";
import { buildGpuFingerprint } from "../src/autotune_wgsl";

const WGSL = `
const _hull_items_k: u32 = 1u;
@compute @workgroup_size(64) /* @hull-tune:k */ fn k() {}
@compute @workgroup_size(64) /* @hull-tune:k */ fn k_items() {}
@compute @workgroup_size(64) /* @hull-tune:k */ fn k_vec4() {}
`;

const SPACE: HullGpuTuneSpace = {
  entryPoint: "k",
  itemsEntryPoint: "k_items",
  vec4EntryPoint: "k_vec4",
  workgroups: [32, 64, 128],
  items: [1, 2, 4],
  vecs: [1, 4],
  defaultWorkgroup: 64,
  defaultItems: 1,
  defaultVec: 1,
  wgMarker: "@workgroup_size(64) /* @hull-tune:k */",
  itemsMarker: "const _hull_items_k: u32 = 1u;",
  bitExact: true,
};

describe("GPU @tune itemsEntryPoint routing and fail-closed guards", () => {
  test("routes items===1 to loop-free entryPoint, items>1 to itemsEntryPoint, and vec===4 to vec4EntryPoint", () => {
    expect(specializeComputeWgsl(WGSL, SPACE, { workgroup: 64, items: 1, vec: 1 }).entryPoint).toBe("k");
    expect(specializeComputeWgsl(WGSL, SPACE, { workgroup: 64, items: 2, vec: 1 }).entryPoint).toBe("k_items");
    expect(specializeComputeWgsl(WGSL, SPACE, { workgroup: 64, items: 4, vec: 1 }).entryPoint).toBe("k_items");
    expect(specializeComputeWgsl(WGSL, SPACE, { workgroup: 64, items: 1, vec: 4 }).entryPoint).toBe("k_vec4");
    expect(specializeComputeWgsl(WGSL, SPACE, { workgroup: 64, items: 2, vec: 4 }).entryPoint).toBe("k_vec4");

    // Explicit defaultItems>1 keeps coarsened loop in entryPoint (itemsEntryPoint omitted).
    const coarsenedDefault: HullGpuTuneSpace = {
      ...SPACE,
      itemsEntryPoint: undefined,
      items: [2, 4],
      defaultItems: 2,
      itemsMarker: "const _hull_items_k: u32 = 2u;",
    };
    const wgsl2 = WGSL.replace("= 1u;", "= 2u;");
    expect(specializeComputeWgsl(wgsl2, coarsenedDefault, { workgroup: 64, items: 4, vec: 1 }).entryPoint).toBe("k");
  });

  test("fails closed when defaultItems===1 with items>1 omits itemsEntryPoint", async () => {
    const missingItemsSpace: HullGpuTuneSpace = { ...SPACE, itemsEntryPoint: undefined };
    expect(() =>
      specializeComputeWgsl(WGSL, missingItemsSpace, { workgroup: 64, items: 2, vec: 1 }),
    ).toThrow(/itemsEntryPoint/);

    // Fingerprint changes when itemsEntryPoint changes.
    expect(buildGpuFingerprint(WGSL, SPACE, 1024)).not.toBe(
      buildGpuFingerprint(WGSL, missingItemsSpace, 1024),
    );

    const mockDev: AutotuneGpuDeviceLike<
      { readonly code: string },
      { readonly id: number },
      { readonly id: number },
      { destroy(): void },
      { mapAsync(): Promise<void>; getMappedRange(): ArrayBuffer; unmap(): void; destroy(): void },
      { readonly id: number }
    > = {
      queue: { submit() {}, async onSubmittedWorkDone() {} },
      createShaderModule: ({ code }) => ({ code }),
      createComputePipelineAsync: async () => ({ id: 1 }),
      createCommandEncoder: () => ({
        beginComputePass: () => ({ setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, end() {} }),
        finish: () => ({ id: 1 }),
      }),
    };
    await expect(
      tuneComputeKernel(mockDev, WGSL, missingItemsSpace, () => ({ id: 1 }), 1024),
    ).rejects.toThrow(/itemsEntryPoint/);
  });
});
