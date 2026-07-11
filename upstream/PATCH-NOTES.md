# Upstream patch: add the missing `sgExact32` guard to the 8 bare reduction sites

## What the patch does

`gemma-4-e2b.js` renders its WGSL kernels from inline jinja-style templates. Twelve
reduction helpers in the bundle already follow this pattern:

```
fn sg_sum(value: f32) -> f32 {
{% if sgExact32 %}
  return subgroupAdd(value);
{% else %}
  var x = value;
  x = x + subgroupShuffleXor(x, 1u);
  x = x + subgroupShuffleXor(x, 2u);
  x = x + subgroupShuffleXor(x, 4u);
  x = x + subgroupShuffleXor(x, 8u);
  x = x + subgroupShuffleXor(x, 16u);
  return x;
{% endif %}
}
```

Eight reduction sites (the QatMatMul family and its split-K siblings) skip the
`sgExact32` branch and emit the bare `subgroupAdd` whenever subgroups are enabled.
The patch wraps those eight sites in the exact same guard the other twelve use.
It changes nothing else: 551,802 bytes to 553,858 bytes, one mechanical edit
repeated eight times.

## Why

On NVIDIA D3D12 (adapter range 32 to 128), the bare-`subgroupAdd` QatMatMul
instantiations with `N_ROWS = 2` return corrupted sums, which is the root cause of
the long-standing Windows gibberish issue (Space discussions #1 and #8). The
corruption happens at a measured `subgroup_size` of 32, in spec-uniform control
flow, always on the reduction that follows a lane-divergent `if (tid == 0u)` store.
The WGSL is valid; the platform miscompiles it. The butterfly form does not trigger
the miscompile, and it is already the engine's own defensive answer for ranged-width
adapters everywhere else.

## Validation

- Apple M1 (exact-32 adapter): the patched templates render byte-identical WGSL to
  stock, and the patched bundle loads and generates coherently at unchanged speed
  (41.1 tok/s decode in our run). Zero behavior change where things already work.
- RTX 5070 (Blackwell, Chrome 150, Windows): the identical text transformation,
  applied at `createShaderModule` time to the running engine, was validated end to
  end: all 6 previously-divergent QatMatMul instantiations now match the
  subgroup-free reference exactly in a per-kernel A/B harness, the model produces
  coherent output, an 11-test task battery passes 11 of 11, and long-context stress
  shows no repetition loops. Decode runs at 213 to 223 tok/s, versus 193 tok/s with
  the disable-subgroups workaround and 218 tok/s (corrupted) stock.
- A standalone 2-second reproducer (no model) demonstrates the underlying platform
  bug and the fix: `repro.html` in the repo root.

## Files

- `gemma-4-e2b.sgexact32-guard.patch`: unified diff against the Space's
  `gemma-4-e2b.js` at commit `158f16ae`.
