#!/usr/bin/env node
// Zero-dependency CLI for `hull-ntc` (100% pure-.hull PBR-to-HNTC neural texture compressor).
//
// Usage:
//   node libs/hull-ntc/cli.mjs bake <pbr-dir|model.glb> [--out path.hntc|out-dir]
//     [--mode int4|int8] [--steps 1500]
//     [--albedo file.png] [--normal file.png] [--roughness file.png]
//     [--metallic file.png] [--ao file.png] [--orm file.png]
//     [--preview out.png]
//   node libs/hull-ntc/cli.mjs inspect <file.hntc> [--decode-dir out-dir] [--gpu]

import { mkdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { basename, dirname, extname, join, resolve } from "node:path";
import {
  bakeDirectoryToHntc,
  bakeGlbToHntc,
  bakePbrToHntc,
  decodeHntcGpu,
  renderComparisonPreviewPng,
} from "./baker.mjs";
import {
  decodeNtcMaterial,
  encodePng,
  evaluateNtcGridCpu,
  inspectNtcMaterial,
  NTC_DEFAULT_RES,
} from "./codec.mjs";

const USAGE = `hull-ntc — 100% pure-.hull PBR-to-HNTC v1 neural texture compressor

Usage:
  node libs/hull-ntc/cli.mjs bake <pbr-dir|model.glb> [options]
  node libs/hull-ntc/cli.mjs bake --albedo a.png [--normal n.png ...] [--out mat.hntc]
  node libs/hull-ntc/cli.mjs inspect <file.hntc> [--decode-dir out-dir] [--gpu]

Bake options:
  --out <path>         Output .hntc file (for folder/explicit maps) or output directory (for .glb)
  --mode <int4|int8>   Quantization mode: int4 (52,688 B, default) or int8 (101,840 B)
  --steps <N>          Training steps (positive integer, default: 1500)
  --albedo <png>       Explicit albedo/baseColor PNG map override (not valid with .glb)
  --normal <png>       Explicit tangent-space normal PNG map override (not valid with .glb)
  --roughness <png>    Explicit roughness PNG map override (not valid with .glb)
  --metallic <png>     Explicit metallic PNG map override (not valid with .glb)
  --ao <png>           Explicit ambient occlusion PNG map override (not valid with .glb)
  --orm <png>          Explicit packed ORM/ARM PNG map override (R=AO, G=Rough, B=Metal)
  --preview <png>      Write side-by-side GT vs HNTC comparison PNG preview (per-material suffix for multi-mat .glb)

Inspect options:
  --decode-dir <dir>   Decode HNTC blob into albedo.png, normal.png, orm.png
  --gpu                Use Dawn WebGPU ntc_eval.hull for --decode-dir (default: CPU evaluator)
`;

const BAKE_VALUE_FLAGS = new Set([
  "out",
  "mode",
  "steps",
  "albedo",
  "normal",
  "roughness",
  "metallic",
  "ao",
  "orm",
  "preview",
]);
const INSPECT_VALUE_FLAGS = new Set(["decode-dir"]);
const INSPECT_BOOL_FLAGS = new Set(["gpu"]);

function parseCliArgs(argv) {
  const positionals = [];
  const flags = {};
  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === "-h" || arg === "--help") {
      flags.help = true;
    } else if (arg === "--gpu") {
      flags.gpu = true;
    } else if (arg.startsWith("--")) {
      const eq = arg.indexOf("=");
      if (eq > 0) {
        const key = arg.slice(2, eq);
        flags[key] = arg.slice(eq + 1);
      } else {
        const key = arg.slice(2);
        const next = argv[i + 1];
        if (next === undefined || next.startsWith("--")) {
          throw new Error(`Missing value for flag --${key}`);
        }
        flags[key] = next;
        i += 1;
      }
    } else {
      positionals.push(arg);
    }
  }
  return { positionals, flags };
}

function assertAllowedFlags(flags, valueFlags, boolFlags, subcommand) {
  for (const key of Object.keys(flags)) {
    if (key === "help") continue;
    if (!valueFlags.has(key) && !boolFlags.has(key)) {
      throw new Error(`Unknown flag --${key} for "${subcommand}"`);
    }
  }
}

function parsePositiveIntStrict(raw, flagName) {
  if (!/^\d+$/.test(raw)) {
    throw new Error(`Invalid ${flagName} "${raw}" (expected positive base-10 integer)`);
  }
  const n = Number(raw);
  if (!Number.isSafeInteger(n) || n < 1) {
    throw new Error(`Invalid ${flagName} "${raw}" (expected positive base-10 integer)`);
  }
  return n;
}

async function cmdBake(positionals, flags) {
  assertAllowedFlags(flags, BAKE_VALUE_FLAGS, new Set(), "bake");
  if (positionals.length > 1) {
    throw new Error(`Unexpected extra positional arguments for bake: ${positionals.slice(1).join(" ")}`);
  }

  const target = positionals[0];
  const mode = flags.mode ?? "int4";
  if (mode !== "int4" && mode !== "int8") {
    throw new Error(`Invalid --mode "${mode}" (expected "int4" or "int8")`);
  }
  const steps = flags.steps !== undefined ? parsePositiveIntStrict(flags.steps, "--steps") : 1500;
  const overrides = {
    albedo: flags.albedo,
    normal: flags.normal,
    roughness: flags.roughness,
    metallic: flags.metallic,
    ao: flags.ao,
    orm: flags.orm,
  };
  const hasExplicitMaps = Object.values(overrides).some(Boolean);

  if (!target && !hasExplicitMaps) {
    throw new Error("bake requires <pbr-dir|model.glb> or explicit map flags (--albedo, --normal, ...)");
  }

  // Case 1: GLB input (multi-material, streamed with bounded host memory)
  if (target && extname(target).toLowerCase() === ".glb") {
    if (hasExplicitMaps) {
      throw new Error("Map override flags (--albedo/--normal/--roughness/--metallic/--ao/--orm) cannot be combined with .glb input");
    }
    const glbPath = resolve(target);
    const outDir = resolve(flags.out ?? join(dirname(glbPath), `${basename(glbPath, ".glb")}_hntc`));
    mkdirSync(outDir, { recursive: true });

    const previewBase = flags.preview ? resolve(flags.preview) : null;
    if (previewBase) mkdirSync(dirname(previewBase), { recursive: true });

    const summary = [];
    const batch = await bakeGlbToHntc(glbPath, {
      mode,
      steps,
      retainMaps: false,
      onMaterialComplete: (mat) => {
        const outPath = join(outDir, `${mat.name}.hntc`);
        writeFileSync(outPath, mat.blob);
        let previewFile = null;
        if (previewBase) {
          const ext = extname(previewBase) || ".png";
          const stem = basename(previewBase, ext);
          previewFile = join(dirname(previewBase), `${stem}_${mat.name}${ext}`);
          writeFileSync(previewFile, renderComparisonPreviewPng(mat.gtSlab, mat.decodedSlab, NTC_DEFAULT_RES));
        }
        summary.push({
          name: mat.name,
          file: outPath,
          preview: previewFile,
          bytes: mat.blob.byteLength,
          mode: mat.mode,
          steps: mat.steps,
          bakeMs: mat.bakeMs,
          metrics: mat.metrics,
        });
      },
    });
    console.log(
      JSON.stringify(
        {
          command: "bake",
          source: glbPath,
          outDir,
          mode,
          steps,
          totalBakeMs: batch.totalBakeMs,
          gpuLeaks: batch.gpuLeaks,
          materials: summary,
        },
        null,
        2,
      ),
    );
    return;
  }

  // Case 2: PBR directory OR explicit map flags
  let result;
  let defaultName = "material";
  let defaultDir = process.cwd();
  if (target) {
    const absTarget = resolve(target);
    const st = statSync(absTarget);
    if (!st.isDirectory()) {
      throw new Error(`Expected a PBR directory or .glb file, got "${absTarget}"`);
    }
    defaultName = basename(absTarget);
    defaultDir = dirname(absTarget);
    result = await bakeDirectoryToHntc(absTarget, { ...overrides, mode, steps });
  } else {
    result = await bakePbrToHntc({ ...overrides, mode, steps });
  }

  const outPath = resolve(flags.out ?? join(defaultDir, `${defaultName}.hntc`));
  mkdirSync(dirname(outPath), { recursive: true });
  writeFileSync(outPath, result.blob);

  let previewPath = null;
  if (flags.preview) {
    previewPath = resolve(flags.preview);
    mkdirSync(dirname(previewPath), { recursive: true });
    writeFileSync(previewPath, renderComparisonPreviewPng(result.gtSlab, result.decodedSlab, NTC_DEFAULT_RES));
  }

  console.log(
    JSON.stringify(
      {
        command: "bake",
        out: outPath,
        preview: previewPath,
        bytes: result.blob.byteLength,
        mode: result.mode,
        steps: result.steps,
        bakeMs: result.bakeMs,
        gpuLeaks: result.gpuLeaks,
        metrics: result.metrics,
        detectedMaps: result.detectedMaps ?? overrides,
      },
      null,
      2,
    ),
  );
}

async function cmdInspect(positionals, flags) {
  assertAllowedFlags(flags, INSPECT_VALUE_FLAGS, INSPECT_BOOL_FLAGS, "inspect");
  if (positionals.length !== 1) {
    throw new Error(positionals.length === 0 ? "inspect requires <file.hntc>" : `Unexpected extra arguments for inspect: ${positionals.slice(1).join(" ")}`);
  }
  const filePath = positionals[0];
  const absPath = resolve(filePath);
  const bytes = readFileSync(absPath);
  const info = inspectNtcMaterial(bytes);

  let decodedFiles = null;
  if (flags["decode-dir"]) {
    const decodeDir = resolve(flags["decode-dir"]);
    mkdirSync(decodeDir, { recursive: true });
    const decoded = flags.gpu
      ? await decodeHntcGpu(bytes, { res: NTC_DEFAULT_RES })
      : evaluateNtcGridCpu(decodeNtcMaterial(bytes), NTC_DEFAULT_RES, NTC_DEFAULT_RES);

    const albPath = join(decodeDir, "albedo.png");
    const nrmPath = join(decodeDir, "normal.png");
    const ormPath = join(decodeDir, "orm.png");
    writeFileSync(albPath, encodePng(NTC_DEFAULT_RES, NTC_DEFAULT_RES, decoded.albedoRgba, 4));
    writeFileSync(nrmPath, encodePng(NTC_DEFAULT_RES, NTC_DEFAULT_RES, decoded.normalRgba, 4));
    writeFileSync(ormPath, encodePng(NTC_DEFAULT_RES, NTC_DEFAULT_RES, decoded.ormRgba, 4));
    decodedFiles = { albedo: albPath, normal: nrmPath, orm: ormPath, backend: flags.gpu ? "gpu" : "cpu" };
  }

  console.log(
    JSON.stringify(
      {
        command: "inspect",
        file: absPath,
        ...info,
        decodedFiles,
      },
      null,
      2,
    ),
  );
}

async function main() {
  const { positionals, flags } = parseCliArgs(process.argv.slice(2));
  const sub = positionals[0];
  if (flags.help || !sub) {
    process.stdout.write(USAGE);
    process.exit(flags.help ? 0 : 1);
  }
  if (sub === "bake") {
    await cmdBake(positionals.slice(1), flags);
  } else if (sub === "inspect") {
    await cmdInspect(positionals.slice(1), flags);
  } else {
    throw new Error(`Unknown subcommand "${sub}" (expected "bake" or "inspect")`);
  }
}

main().catch((err) => {
  console.error(`hull-ntc error: ${err instanceof Error ? err.message : String(err)}`);
  process.exit(1);
});
