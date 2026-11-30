# The Cortex-A76 embedded path

[tone-3000/embedded](https://github.com/tone-3000/embedded) is a pair of
dependency-free C engines for NAM A2, generated per target. Its Cortex-A76 half
is measured here as `t3k_embedded` — a third whole engine in the portable
line-up, beside `a2_fast` and `a2_planar`.

This page is the answer to one question: **is it faster than the C++ kernels
this project maintains, on the machine it was generated for?** It was measured
with the protocol in [BENCHMARKING.md](BENCHMARKING.md), on the capture every
published number was measured on, on the Pi 500.

The short answer: **yes, on both A2 submodels.** A2 standard runs 2.63x faster
than `a2_fast` and 1.21x faster than `a2_planar`; A2 nano runs 2.89x faster than
`a2_fast` and 1.21x faster than `a2_planar`. It is not bit-identical on A2
standard, and that is stated below rather than smoothed over.

## How it is measured

The engine is not a lab and has no kernel table. It ships as two generated
translation units — `engines/cortex-a76/a2lite/` and `.../a2full/` — with their
own weight packer, and the variant picks one from the capture's channel count.
`Sources/EmbeddedEngines/t3k_common.cpp` is the only glue NAMBench adds: a
`nam::DSP` that owns one engine instance, builds it from the same flat weight
stream the other variants consume, and forwards `process`.

It is built only on AArch64 Linux, and the flags are part of the number:

```sh
gcc -O3 -ffast-math -mcpu=cortex-a76 \
    -DNAM_A2LITE_BLOCK_HINT=64 -DNAM_A2FULL_BLOCK_HINT=64 \
    -DNAM_A2LITE_MAX_BUFFER_SIZE=64 -DNAM_A2FULL_MAX_BUFFER_SIZE=64
```

`-mcpu=cortex-a76` is why there is no macOS build: Apple's clang has no `-mcpu`
for arm64, and this driver would rather omit the subject than time a build for a
different core. The block hint is 64 to match the tracked series; the engine's
own default is 48. Any hint produces the same output — it selects tile shapes —
which is why changing it is not a change to what is measured, only to how it is
scheduled.

Two boundaries are visible in the result:

- **f32 inside a double protocol.** `NAM_SAMPLE` is `double` in these builds and
  the engine is `float`; the wrapper converts per block. Unlike the Rust shim,
  which converts outside the timed region, the wrapper's `process` is what the
  shim times, so the conversion is inside it. At A2-Full's roughly 2,000
  cycles/sample (the engine's own measurement) it is well under a percent, but
  it is not zero.
- **A2-Full does not reproduce `a2_fast` bit-for-bit.** The assembled tap loops
  contract differently; A2-Lite happens to match exactly.

## Parity

The driver's parity pass renders the whole file through each engine from the
same zero state and compares it against `a2_fast`:

| run | max\|diff\| | rms | below signal |
|---|---:|---:|---:|
| A2 standard | 2.384e-07 | 2.818e-08 | 136.6 dB |
| A2 nano | 0 | 0 | bit-identical |

The A2 standard figure is at float32 rounding level — 2.4e-7 absolute — and the
engine's own accuracy section reports the same order against
NeuralAmpModelerCore. It is not a tolerance the benchmark chose; it is what the
two implementations do.

## What was measured

Pi 500, BCM2712, four Cortex-A76 at 2.4 GHz, `performance` governor, pinned to
CPUs 0-3, 64-frame blocks, the Ampeg SVT capture. Ubuntu 26.04 LTS, GCC 15.2.0,
CMake 4.2.3, kernel `7.0.0-1017-raspi-realtime`. Commit
`b3ba0c01f64bdb6cb057c537d4dd89a0b91c8c34`.

The clock was held at 2.4 GHz throughout (frequency-residency diff: every
in-scope step stayed at `2400000 kHz`), the SoC moved from 41.9 °C to 43.0 °C,
and no subject was rejected. Spread across the accepted samples was 0.14–0.27%
— the machine was quiet for the run.

| | `a2_fast` | `a2_planar` | `t3k_embedded` | vs `a2_fast` | vs planar |
|---|---:|---:|---:|---:|---:|
| A2 standard (8 ch) | 10.691% of a core | 4.944% | **4.070%** | 2.63x | 1.21x |
| A2 nano (3 ch) | 2.506% | 1.048% | **0.868%** | 2.89x | 1.21x |

`core_percent` is the same measure Bencher tracks: the mean pass time over the
file's duration, as a share of one core. Wider is worse.

This is the run published to Bencher:

- report: <https://bencher.dev/perf/nambench/reports/01a229c2-4ae0-7355-82f5-5dbf792d9cde>
- series: `a2_standard/t3k_embedded` and `a2_nano/t3k_embedded`, testbed
  `pi500`, branch `main`.

It reproduces the control on the same machine: `a2_fast` at 10.691% against the
10.7% recorded when the Pi series began, and `a2_planar` at 4.944% against
5.02%. Those earlier runs were GCC 13 on Ubuntu 24.04; this one is GCC 15.2 on
Ubuntu 26.04. The compiler is part of the build configuration, so it is recorded
here even though Bencher's testbed dimension cannot carry it.

## What it says

**The generated kernels win on the machine they were generated for.** That is
the expected result and the point of measuring it: the engine was tuned for this
core by its author, and 2.6–2.9x over the reference is the same order the
engine's own README reports on an Orange Pi 5 (A76 at 2.3 GHz): 3.2x for
A2-Full and 2.9x for A2-Lite against NeuralAmpModelerCore's fast path. Our
A2-nano ratio matches; A2-Full is lower here (2.63x against 3.2x), which is a
difference of board, compiler, block size (64 here, 48 there) and a timed
f32/double conversion, not a different conclusion.

**It also beats the planar kernels, by about 20% on both submodels.** That is
the interesting comparison for this repository: `a2_planar` is the NEON work
proposed to Core and tuned on Apple silicon, and the same ratio on both
submodels says the gap is the kernel, not the machine's A2 profile. It does not
make the planar work redundant — the embedded engine is tuned for the A76 and is
not a portable proposal for Core's generic AArch64 build — but it is a real
second data point for what the A2 inner loop costs on this core.

**A2-Lite is exact; A2-Full is not.** The engine's A2-Lite translation unit
reproduces `a2_fast`'s arithmetic bit-for-bit on this capture, so its number is
a like-for-like comparison. The A2-Full one trades 136 dB of headroom for its
schedule; that is far below the noise floor of any audio path this project
measures, and it is the engine's own design, not an accident of the integration.
The driver reports both and never calls the full model a verbatim port.
