# Investigations

Follow-up experiments that refine the trigger characterization of the main bug.

## Bonsai 27B linear-attention pattern (July 2026)

The Bonsai 27B WebGPU Space (webml-community) ships a different engine whose gated
delta-rule linear-attention kernel also interleaves `subgroupAdd` reductions with
lane-divergent `if (tid == 0u)` stores, inside a recurrent timestep loop.
`bonsai-lat-repro.html` is a faithful standalone miniature of that pattern (scalar
and vec2 reductions, reduction results feeding the recurrent state), run against an
f64 CPU reference, with the known-failing pattern from the main README as a
positive control.

Result on the same RTX 5070 / Chrome 150 / Windows 11 machine, same day
(`5070-bonsai-pattern-result.json`): the control still fails 20 of 20, while the
Bonsai-shaped pattern passes 20 of 20 in both bare and butterfly forms. The
Bonsai Space also produces coherent output end to end on this machine.

What this refines: the miscompile is not "any subgroup reduction after a
lane-divergent store." The failing shape is a straight-line, fully unrolled
reduction tail where the next reduction follows the divergent store immediately
and an earlier reduction result stays live across the divergent region. Wrapping
the same ingredients in a loop, with uniform all-lanes work between the store and
the next reduction, does not trigger it. This is consistent with the observation
in the main investigation that hoisting all reductions above the stores fixes the
corruption, and it narrows where compiler or driver engineers should look.

Apple M1 (Metal) null control: all three cases pass 20 of 20.
