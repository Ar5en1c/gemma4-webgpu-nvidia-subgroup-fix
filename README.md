# Gemma 4 E2B WebGPU on NVIDIA/Windows: the subgroup bug, the root cause, and a fix

Xenova's in-browser Gemma 4 E2B QAT engine (the `webml-community/gemma-4-webgpu-kernels`
Hugging Face Space) is the fastest way to run a capable 2 GB LLM in a browser today. On
Apple Silicon it works beautifully. On NVIDIA GPUs under Windows it loads, runs fast,
and produces garbage: every generation degrades into repetitive gibberish like
`"Aula: Itch, the systems, the systems, the systems..."`.

This has been an open community issue since launch (Space discussions #1 and #8, where
igorls proposed disabling subgroups entirely as a workaround). This repo documents the
root cause at the kernel level, provides a standalone reproducer, and ships a fix that
keeps subgroups enabled at full speed. The fix has also been submitted upstream.

**Status: bug named, root-caused, fixed, and validated end to end on real hardware.
Upstream PR pending review.**

## TL;DR

| Config (RTX 5070, Chrome 150, Windows) | Decode speed | Output |
|---|---|---|
| Stock engine, subgroups on | 218 tok/s | corrupted |
| Community workaround (subgroups disabled) | 193 tok/s | correct |
| **This fix (subgroups on, patched reduce)** | **213 to 223 tok/s** | **correct** |
| M1 Mac (fix auto-disables itself) | 38 to 40 tok/s | correct, engine untouched |

## What breaks

- **Symptom:** the model loads and generates at full speed, but output is corrupted
  from the first token. Not a crash, not an error. Fast garbage.
- **Confirmed on:** NVIDIA RTX 5070 (Blackwell) on Windows 11, Chrome 149 and 150,
  Dawn D3D12 backend, NVIDIA driver 610.62, adapter reports
  `subgroupMinSize 32, subgroupMaxSize 128`. Chrome's shader path on this machine is
  Tint to HLSL 2021 to DXC (`use_dxc` and `d3d12_use_hlsl_2021` Dawn toggles active).
  Full environment matrix: [evidence/environment.md](evidence/environment.md).
  Community reports show the same failure on NVIDIA Ampere (discussion #1) and an
  RTX PRO 6000 (discussion #8), so it spans at least three NVIDIA generations.
- **Not affected:** Apple Silicon (Metal reports a fixed 32-wide subgroup).
- **Untested:** AMD and Intel GPUs on Windows, and Linux/Vulkan. The fix in this repo
  is gated by an on-device correctness test rather than vendor detection, so machines
  we have not tested get verified at load time instead of guessed at.

## Root cause

The engine compiles 111 WGSL kernel instantiations. We built a harness that loads the
model twice (subgroups on and off), captures both compiled kernel sets, runs every
matched pair on identical synthetic inputs on the same device, and diffs the outputs.
On the RTX 5070, 53 of 59 pairs match exactly. Six diverge, and all six are
instantiations of one kernel family: **QatMatMul**, the quantized matmul that does the
heavy lifting of prefill.

Drilling in:

1. Every other reduction in the engine is guarded: on adapters with a fixed 32-wide
   subgroup it uses the hardware `subgroupAdd`, and on ranged-width adapters (NVIDIA
   reports 32 to 128, AMD 32 to 64) it switches to a 32-lane `subgroupShuffleXor`
   butterfly. QatMatMul's `fn reduce` is the one family that emits a bare
   `subgroupAdd` unconditionally.
2. Only the `N_ROWS = 2` instantiations of QatMatMul corrupt (the shapes where one
   32-thread workgroup computes two output rows, which interleaves subgroup
   reductions with lane-divergent `if (tid == 0u)` stores). The `N_ROWS = 1` shapes
   are clean. The corrupted element is always the second row of the pair, and the
   corruption is deterministic: same wrong values on every run.
3. The obvious suspect, wave width, is innocent. We compiled a near-identical variant
   of the real kernel that exports `@builtin(subgroup_size)` from inside the running
   kernel. It reports **32** while the kernel still produces wrong sums. The
   workgroup has 32 invocations, the subgroup is 32 wide, and per the WGSL spec a
   `subgroupAdd` in uniform control flow must sum all 32 lanes. It does not.
4. Two independent modifications each fix all six instantiations completely:
   swapping the bare `subgroupAdd` for the engine's own butterfly, or hoisting all
   reductions above the divergent stores. What both changes have in common is that a
   wave-level reduction no longer executes immediately after lane-divergent control
   flow.

So the precise statement is: **a spec-valid `subgroupAdd` executed after a
lane-divergent store returns wrong sums on NVIDIA's D3D12 stack, and QatMatMul is the
one kernel family in the engine whose reduction pattern hits that path.** We have not
bisected which layer miscompiles (Tint's HLSL emission, DXC, or the NVIDIA driver);
the standalone reproducer below is designed so the Dawn and driver teams can do that
bisection directly. To be explicit: Xenova's WGSL is correct per spec. The platform
executes it wrong, and the fix routes around the platform.

## The fix

Two deliverables, same change:

**1. Upstream patch** ([upstream/](upstream/)): add the same `sgExact32` guard the
other 12 reduction sites already use to the 8 unguarded sites, so ranged-width
adapters get the butterfly. On exact-32 adapters (Apple) the rendered WGSL is
byte-identical to stock, so nothing changes where things already work. Submitted as a
PR to the Space.

**2. Drop-in runtime guard** ([gemma4-sg-guard.js](gemma4-sg-guard.js)) for anyone
running the current engine today, no engine edits required:

```js
import { gemma4SgGuard } from './gemma4-sg-guard.js';

const guard = await gemma4SgGuard();          // before Gemma4Mobile.load
const model = await Gemma4Mobile.load(null, { ...guard.loadOpts, onProgress });
```

It is deliberately not vendor-sniffing. The ladder:

- Adapter reports exactly 32-wide subgroups: do nothing. The engine is untouched.
- Ranged-width adapter: run a known-answer self-test on this device (a miniature
  kernel with the same reduction pattern, checked against a CPU reference), then
  install a `createShaderModule` wrapper that rewrites the bare reduce to the
  butterfly in any kernel that has it (17 modules end up patched).
- If even the patched self-test fails: fall back to disabling subgroup features
  entirely, which is the known-good community workaround.

Every machine proves itself at load time. A future driver fix, an AMD card we never
saw, an old NVIDIA laptop: all of them get the same treatment, verified behavior
instead of assumptions. The guard's `patched` counter fills in during the first
generation because the engine compiles kernels lazily.

## Before and after (same machine, same prompts)

RTX 5070, Chrome 150, Windows. Broken baseline vs this fix:

- Identity prompt ("explain photosynthesis"): gibberish before, clean markdown after.
- 11-test task battery (JSON extraction, scoring with reasoning, cover letter,
  refusal control, out-of-domain rejection): 11 of 11 clean at 214 to 228 tok/s.
- Long-context stress (roughly 1700-token input, 256-token outputs): no repetition
  loops, deterministic outputs across runs, 223 tok/s.
- Warm TTFT 0.64 s. Decode 213 to 223 tok/s vs 193 tok/s with subgroups disabled,
  so the fix recovers the roughly 12 percent the workaround costs.
- The on-device self-test itself: the bare reduce **fails** on the 5070
  (max relative error 1.8, which is total corruption) and **passes** with the
  butterfly. On an M1 Mac both pass and the guard does nothing.

Raw JSON outputs for all of these runs are in [evidence/](evidence/).

## Reproduce it yourself

[repro.html](repro.html) is standalone (no model download, runs in about two
seconds). It contains two roughly 60-line compute kernels that do nothing but
per-lane partial sums and the interleaved reduce-then-divergent-store tail, one
generic float version and one shaped like the affected production kernel. Each runs
20 trials with the bare `subgroupAdd` and with the butterfly, against a CPU
reference.

Serve the file from any static server (WebGPU needs a secure context, so
`localhost`), open it with `?auto=1`, and read the verdict.

Results so far:

- RTX 5070, Windows 11, Chrome 150: **both bare variants fail 20 of 20 trials**
  (the generic float kernel at max relative error 0.21, the engine-shaped one at
  1.68), both butterfly variants pass 20 of 20
  ([evidence/5070-repro.json](evidence/5070-repro.json)). The generic kernel
  contains no quantization and no engine code at all, which makes this a direct
  platform bug demonstration: spec-uniform `subgroupAdd` after a lane-divergent
  store returns wrong sums.
- Apple M1, Chrome 149: all four variants pass 20 of 20
  ([evidence/m1-repro-null-control.json](evidence/m1-repro-null-control.json)).

If you can run this on hardware we have not covered (AMD or Intel on Windows,
NVIDIA on Linux), please open an issue with the JSON, whichever way it comes out.

## Repo contents

| File | What it is |
|---|---|
| [gemma4-sg-guard.js](gemma4-sg-guard.js) | The drop-in runtime guard (MIT) |
| [repro.html](repro.html) | Standalone reproducer, no model needed |
| [demo.html](demo.html) | Full-model demo: guard plus engine fetched at runtime from the upstream Space |
| [upstream/](upstream/) | The patch submitted upstream, with validation notes |
| [evidence/](evidence/) | Raw JSON outputs from every validation run |

## Credits

- **Xenova** wrote the engine and kernels this work is built on. The kernels are
  excellent; the bug is the platform's.
- **Intellipedia** (Space discussion #1) first flagged the NVIDIA adapter behavior.
- **igorls** (discussion #8) confirmed the corruption on an RTX PRO 6000 and proposed
  the disable-subgroups workaround this fix supersedes. Discussions #6, #10, and #11
  report what looks like the same symptom.

## License

Code in this repo (the guard, the reproducer, the harness pages) is MIT. The Gemma 4
engine bundle itself is **not** included here: it belongs to Xenova and the
webml-community Space and carries no license grant at time of writing, so the demo
fetches it directly from the Space at runtime instead of redistributing it. Model
weights come from Google's `gemma-4-E2B-it-qat-mobile` release under its own terms.
