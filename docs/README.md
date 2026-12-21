# Hull Documentation

Interactive guides, visual WebGPU demos, and copy-pasteable agent prompts live at **[hull-lang.org/docs](https://hull-lang.org/docs)**.

## Repository References

| Resource | Purpose |
| :--- | :--- |
| [README.md](../README.md) | Ecosystem overview, CLI reference, 8 build targets, package DAG, and benchmarks |
| [AGENTS.md](../AGENTS.md) | Compiler invariants, Zig 0.16 layer boundaries, and contributor discipline |
| [docs/zig-0.16-guide.md](zig-0.16-guide.md) | Verified Zig 0.16 stdlib idioms (`std.Io`, unmanaged containers, `std.process.Init`) |
| [.agents/skills/hull-dev/SKILL.md](../.agents/skills/hull-dev/SKILL.md) | Locked `.hull` SoA syntax, `@shared fn`, `@hull-lang/vite`, `prog.simd`, and `@hull-lang/sdk` |
| [.agents/skills/hull-verify-gpu/SKILL.md](../.agents/skills/hull-verify-gpu/SKILL.md) | 3-tier fail-closed verification (`hull check --wgsl`, `hull vqa`, `hull-vite perf`) |
| [tests/fixtures/](../tests/fixtures/) | Verified `.hull` fixtures covering tables, state machines, views, GPU compute, charts, and media |

Install portable agent skills in any project:

```sh
npx skills add hull-lang/skills
```
