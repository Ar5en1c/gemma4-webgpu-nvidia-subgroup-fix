# Evidence

Raw JSON outputs from the validation runs referenced in the top-level README. All
Windows runs: RTX 5070 (Blackwell), Chrome 150, Windows 10/11 x64, D3D12 backend,
adapter `subgroupMinSize 32, subgroupMaxSize 128`. Mac runs: Apple M1 16 GB,
Chrome 149, Metal, fixed 32-wide subgroups. Driver version for the 5070 is recorded
in [environment.md](environment.md).

| File | What it shows |
|---|---|
| `5070-ab-mutation-lab.json` | The core result. The engine's own subgroup vs subgroup-free compiled kernels diffed pairwise on identical inputs on the 5070: 53 of 59 pairs exact, 6 divergent, all six QatMatMul with `N_ROWS = 2`. Per-pair mutation trials: `bfly` (butterfly reduce) fixes all, `hoist` (reductions above stores) fixes all, and the `ss` probe shows `subgroup_size = 32` inside the still-divergent kernel. |
| `5070-fix-end-to-end.json` | The guard running against the real model on the 5070: `patched-sg` mode, 17 modules patched, on-device self-test bare FAIL / butterfly PASS, coherent output, 217/213 tok/s decode, 0.64 s warm TTFT. |
| `5070-battery-11of11-sgfix.json` | 11-test task battery with the fix: 11 of 11 clean at 214 to 228 tok/s. Personal contact details (name, email, phone, location, LinkedIn URL) and company/employer names in four output previews are redacted with `[redacted]` markers in this public copy; the raw run extracted and produced them completely and correctly. |
| `5070-probe-stress-sgfix.json` | Long-context stress with the fix: ~1700-token input, 256-token generations, no repetition loops, deterministic tails across runs, 223 tok/s. |
| `m1-repro-null-control.json` | The standalone reproducer on Apple Silicon: all four variants pass 20/20 (control result; Metal is unaffected). |
| `5070-repro.json` | The standalone reproducer on the affected machine. |

Notes on reading the numbers:

- `maxRel` values around `1e-6` are float addition reassociation between two valid
  reduction orders, not corruption. Corruption looks like `maxRel` of 1.4 to 2.0.
- In the battery file, `sgGuardPatched: 0` in `meta` is a load-time reading taken
  before the engine lazily compiled its kernels; the end-to-end file shows the final
  count of 17.
