#!/usr/bin/env bun
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { runCli } from "../src/cli.ts";

const __dirname = dirname(fileURLToPath(import.meta.url));
const PLUGIN_DIR = resolve(__dirname, "..");

try {
  const code = await runCli(process.argv.slice(2), PLUGIN_DIR);
  process.exit(code);
} catch (err) {
  const msg = err instanceof Error ? err.message : String(err);
  console.error(`[hull-vite] ${msg}`);
  process.exit(1);
}
