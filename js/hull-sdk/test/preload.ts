import { mock } from "bun:test";
import { resolve } from "node:path";

// Under default node/bun export conditions, Solid 2 loads its SSR no-op server build.
// Point `solid-js` at its client browser runtime so `onSettled` lifecycle tests run faithfully.
const clientEntry = resolve(import.meta.dir, "../node_modules/solid-js/dist/solid.js");
const solidClient = await import(clientEntry);

mock.module("solid-js", () => solidClient);
