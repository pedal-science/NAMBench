# NAMBench

Compares NAM A2 WaveNet processing code, macOS and iOS.

| Variant | Repository | Code path |
|---|---|---|
| `a2_fast` | [sdatkinson/NeuralAmpModelerCore](https://github.com/sdatkinson/NeuralAmpModelerCore) | `a2_fast` (Eigen GEMM) — the reference |
| `a2_planar` | [Core PR #313](https://github.com/sdatkinson/NeuralAmpModelerCore/pull/313) | `a2_planar` (planar NEON, both submodels) |
| `slim:*` | this repo, `Sources/SlimEngines` | experimental kernels for the 3-channel submodel |
| `full:*` | this repo, `Sources/FullEngines` | experimental kernels for the 8-channel submodel |
| `a2_rs` | [fabiohl/NeuralAmpModeler-rs](https://github.com/fabiohl/NeuralAmpModeler-rs) | the pure-Rust engine, its static A2 kernels |
| `t3k_embedded` | [tone-3000/embedded](https://github.com/tone-3000/embedded) | generated C engines for Cortex-A76 |

All are measured in one process, against one in-RAM model and one in-RAM audio
file.

## Build and run

**First, supply a capture.** The `.nam` files are not committed — they are other
people's work and this repository has no right to redistribute them. Put one A2
capture in `nam-files/`; [`nam-files/README.md`](nam-files/README.md) names the
one every published number was measured on, with its checksum. The input DI is
committed, so that is the only missing piece.

```bash
./Scripts/fetch-vendor.sh && xcodegen generate
```

Then either open `NAMBench.xcodeproj` and run the **NAMBench** scheme, or use the CLI:

```bash
xcodebuild -project NAMBench.xcodeproj -scheme nambench-cli -configuration Release build
```

```bash
"$(xcodebuild -project NAMBench.xcodeproj -scheme nambench-cli -configuration Release -showBuildSettings | awk -F' = ' '/ BUILT_PRODUCTS_DIR =/{print $2; exit}')/nambench"
```

`nambench --help` lists the options. Reports are written as JSON and Markdown —
the Markdown is styled to drop straight into the fork's `benchmark_reports/`.

To run the slimmed-path kernel lab instead of the default A2 full comparison:

```bash
nambench --submodel narrowest --slim all
```

`nambench --list-slim` prints the kernel table; `--slim planar,widetile32`
selects a subset by name or index.

The full-path lab works the same way on the default (8-channel) submodel:

```bash
nambench --full all
```

`--list-full` prints its table, and `--full a2s8_h8,fu_s8_head` selects a subset.

An iOS **device** build needs a team: add
`CODE_SIGN_STYLE=Automatic DEVELOPMENT_TEAM=XXXXXXXXXX` to the `xcodebuild` call.
The Simulator builds unsigned, but its timings are meaningless — the report says
so when it detects one.

## The Rust engine

`a2_rs` is [NeuralAmpModeler-rs](https://github.com/fabiohl/NeuralAmpModeler-rs),
a pure-Rust NAM engine, measured by the protocol above against the same model
and audio as every C++ variant. It is not a second driver: `Sources/RsEngines/`
builds a cdylib that exports the same prefixed C API as the C++ shims, and the
portable build links it into `nam_benchmark`, so the Rust engine runs in the
same process, on the same buffers, under the same protocol.

It is opt-in, because it needs a Rust toolchain (1.99 or newer, the crate's
MSRV) and `vendor/nam-rs`, which `Scripts/fetch-vendor.sh` fetches at its pinned
commit with the other vendor trees:

```bash
./Scripts/fetch-vendor.sh
cmake -S . -B build-rs -DCMAKE_BUILD_TYPE=Release \
    -DNAMBENCH_BUILD_BENCHMARK=ON -DNAMBENCH_ALL_VARIANTS=ON -DNAMBENCH_BUILD_RS=ON
cmake --build build-rs --target nam_benchmark --parallel 4
```

If the default Rust toolchain is older than 1.99, name the right one in the
environment (`RUSTUP_TOOLCHAIN=1.99.0`); Cargo reads `Sources/RsEngines/.cargo/config.toml`,
which is where the crate's required `x86-64-v3` target flags and the cdylib's
relocatable install name live.

Two boundaries are visible in the result and are deliberate:

- **Mono, not dual-mono.** The crate's default feature makes L and R two
  independent inference instances. The benchmark measures one model, one pass,
  so the shim builds `dual_mono = false`.
- **The f64 conversion is outside the clock.** The driver's buffers are f64
  because NeuralAmpModelerCore is; the Rust engine is f32. The whole input is
  converted once before the timed region and the output after it, so the engine
  is not charged for the harness's choice of sample type.

The driver's parity check compares `a2_rs` against `a2_fast` like any other
variant. It is not bit-exact — it is an independent implementation — and reports
around 130 dB below signal on the committed capture.

[`RUST-PATH.md`](RUST-PATH.md) has the comparison on the machines this project
benchmarks, with the numbers. [`RUST-KERNELS.md`](RUST-KERNELS.md) is the
follow-up: what in its inner loop produces the difference, the C++ kernels built
on the same ideas (`s_outvec8_lazy2a`, `a2o8_lazy`), and what `a2_planar` could
and could not adopt from them.

## The Cortex-A76 embedded engine

`t3k_embedded` is [tone-3000/embedded](https://github.com/tone-3000/embedded),
a dependency-free C engine generated per target, of which the Cortex-A76 half is
measured here. It is not a fork of NeuralAmpModelerCore and shares no code with
it: two generated translation units — one for A2-Lite (3 channels, 1,871
weights), one for A2-Full (8 channels, 12,146) — with their own weight packer
and NEON tap loops. The tree is fetched into `vendor/t3k-embedded` at the v2.0.0
pin like every other vendor.

It is measured by the portable driver only, and only on AArch64 Linux. That is
not an accident of the build: the generated kernels are tuned for the A76
(`-mcpu=cortex-a76`, `-ffast-math`), which Apple's clang has no equivalent of,
and the Xcode CLI does not build it. The Pi 500 — a BCM2712 with four
Cortex-A76 cores — is the machine it exists for.

Two boundaries are stated rather than hidden:

- **float32 in a double protocol.** The engine is float throughout; NAM_SAMPLE
  in this build is double. The per-block conversion is a fraction of a percent
  of A2-Full's 1,981 cycles/sample, but it is inside the timed region and is
  not free. The Rust engine's shim deliberately converts outside it for the
  same reason.
- **A2-Full does not reproduce `a2_fast`'s arithmetic exactly.** It is within
  2.4e-7 of it — 136 dB below signal on the committed capture — because its
  scheduled tap loops contract differently. A2-Lite is bit-identical. The
  driver's parity pass reports both, and does not pretend the full model is a
  verbatim port.

[`T3K-PATH.md`](T3K-PATH.md) has the measurement, the parity, and what the
numbers say against `a2_fast` and `a2_planar` on the Pi.

## Conformance

There is a second, portable build that does not measure anything. It takes the
same engine sources to Linux, Windows, Android and iOS, and to x86_64 as well as
AArch64, under GCC, Clang, Apple Clang and MSVC, and checks that they still
compile and still compute the same audio — engine routing, cross-variant parity,
and bit-identity for the kernels that claim to be verbatim ports.

```bash
cmake -S . -B build-conformance -DCMAKE_BUILD_TYPE=Release
cmake --build build-conformance --parallel 4
ctest --test-dir build-conformance --output-on-failure
```

It needs no capture: it loads `example_models/A2.nam` from the pinned upstream
checkout. It runs free on GitHub's hosted runners on every push, and no timing
is ever read from it. See [CONFORMANCE.md](CONFORMANCE.md).

## Benchmarking off the Mac

The same build also produces `nam_benchmark`, a port of `BenchCore`'s protocol
that runs where Xcode does not — which currently means a Raspberry Pi:

```bash
cmake -S . -B build-benchmark -DCMAKE_BUILD_TYPE=Release -DNAMBENCH_BUILD_BENCHMARK=ON
cmake --build build-benchmark --target nam_benchmark --parallel 4
./Scripts/run-benchmark.sh --cpu-set 0-3
```

The default line-up is `a2_fast` against `a2_planar`, on both A2 submodels. On
AArch64 Linux the portable driver adds `t3k_embedded`, the generated
Cortex-A76 engines — the build refuses to compile them where `-mcpu=cortex-a76`
is not a meaningful flag, so the Xcode CLI's line-up is unchanged:

| | M2 Air | Pi 500 (Cortex-A76) |
|---|---|---|
| A2 standard (8 ch) | 2.47x | 2.13x |
| A2 nano (3 ch) | 2.00x | 2.94x |

The planar kernels are bit-identical to `a2_fast` in every case; `t3k_embedded`
is bit-identical on A2 nano and 136 dB below signal on A2 standard. On the Pi
500 it measures 4.07% and 0.87% of a core on the two submodels — 2.63x and
2.89x against `a2_fast`, and about 1.21x against `a2_planar`. Results are
tracked over time with Bencher, one testbed per machine. See
[BENCHMARKING.md](BENCHMARKING.md).

The same line-up is ported to 32-bit ARMv7 — the RK3288 in the HeadRush Core and
Prime — where the planar gate selects on NEON and FMA on 32-bit ARM too; see
[the ARMv7 kernel lab](#the-armv7-kernel-lab) below.

## How many models at once

`core_percent` is one instance, alone; `100 / core_percent` is the count that
would fit with no contention. The cache says that is not the capacity: an
A2-standard instance is ~569 KiB, a Cortex-A76 core's L2 is 512 KiB and the four
cores share 2 MiB of L3. `nam_multimodel` measures the real thing — the largest
number of instances whose every block meets the deadline on `k` cores, what warm
neighbours cost the audible instance, and what bringing one up at the last
moment costs it:

```bash
cmake --build build-benchmark --target nam_multimodel --parallel 4
sudo pedal-rt ./build-benchmark/nam_multimodel \
    --model nam-files/... --audio audio-input/input.wav \
    --submodel widest
```

The default CPU plan is the isolated render cores; a FIFO worker on a housekeeping core
would starve sshd and the network, so the tool refuses it.

On the Pi it must run in `pedal-rt.slice` (`sudo pedal-rt`): a login is confined
to the housekeeping cores. `Scripts/track-benchmark.sh --multimodel` builds,
measures and uploads it to the `nam-multimodel` Bencher project. The protocol,
the measures and the limits are in
[BENCHMARKING.md](BENCHMARKING.md#how-many-models-at-once); the measured numbers
are in [MULTIMODEL-PATH.md](MULTIMODEL-PATH.md).

## Impulse responses

A second subject, measured by the same protocol on the same machines:
impulse-response convolution in NeuralAmpModelerCore's `Linear` model.
Upstream's is measured against
[`linearplus`](https://github.com/rikkus/OptimisationWorkOnNeuralAmpModelerCore/tree/linearplus),
the same commit with the FFT path replaced. Both convolve the first taps
directly, which keeps latency at zero, and the rest by FFT. Upstream's
partitions double in size along the impulse response, so every so often one
callback runs a large transform. `linearplus` keeps every partition the same
size, and spreads their multiplies across the callbacks between transforms.

```bash
cmake --build build-benchmark --target nam_ir_benchmark --parallel 4
./Scripts/run-benchmark.sh --ir --build-dir build-benchmark \
    --taps 512,1024,2048,4096,8192 --blocks 16,32,64,128,256
```

The 99th-percentile callback at 8192 taps, which is 170 ms of impulse response
at 48 kHz, as a share of that callback's deadline:

| | frames | `linear` | `linearplus` |
|---|---:|---:|---:|
| M2 MacBook Air | 32 | 6.79% | **1.69%** |
| | 64 | 3.72% | **0.93%** |
| Raspberry Pi 500 | 32 | 16.69% | **3.33%** |
| | 64 | 8.70% | **1.86%** |

The average falls by more than half as well. At 64 frames it goes from 0.68% of
a core to 0.32% on the M2, and from 1.73% to 0.72% on the Pi 500.
[`ir-study/linearplus.html`](ir-study/linearplus.html) has every combination of
16 to 256 frames and 512 to 8192 taps on both machines. Up to 1024 taps both
convolve directly, with the same code, and measure the same; from 2048 taps
`linearplus` is lower at every callback size on both machines.

The benchmark reports a worst-case block alongside the average, which
`core_percent` cannot give: partitioned FFT convolution does a partition's
transforms in one callback, so an implementation can improve the average and
worsen the worst case, and a plugin that misses one callback clicks. See
[BENCHMARKING.md](BENCHMARKING.md#impulse-responses) for the protocol, and
[IR-PATH.md](IR-PATH.md) for the investigation that led here: the per-callback
traces, the half-spectrum change, the threshold, what trimming an IR would cost,
and what was left alone. Until September 2026 this benchmark compared
AudioDSPTools `main` with its `partitioned-ir` branch, where this convolver
started; BENCHMARKING.md keeps those results.

## What it measures, and why it is built this way

**Which submodel, chosen by shape not by position.** The `.nam` is a
`SlimmableContainer` holding a nano submodel (3 channels) and a full one
(8 channels). The shim picks by `max_value` — widest by default, narrowest for
`--submodel narrowest` — rather than by a fixed index, so a reordering in the
trainer cannot silently change which one is measured.

The full-path lab is dropped on the slimmed submodel, and the slim lab is
dropped on the full submodel: each lab's kernels are specialised for one
channel count and refuse the other. The channel count is read from the file,
not inferred from a flag.

**Each variant its own framework, not one binary.** Every variant is built
from its own pinned checkout into its own dynamic framework with
`-fvisibility=hidden`, exporting only a handful of prefixed C symbols. Apple's
two-level namespace keeps each framework bound to its own `nam::` internals.

**The slim lab is built from the same `vendor/upstream` tree as `a2_fast`,**
through the same target template with the same flags — the only differences are
`NB_ENABLE_SLIM_LAB` and the extra sources. That is what makes its kernel 0,
`baseline` (a verbatim port of `a2_fast`'s `Channels == 3` branch), a usable
control: it is bit-identical in output and lands within about 1% of `a2_fast`
in time, so anything a later kernel gains is the kernel and not the lab.

**The engine is asserted, never assumed.** Before anything is measured, the app
asks each build's own public shape detectors which engine the config will route
to, and refuses to run on a mismatch. This matters because a build falls
through to the *generic* engine for a shape it does not accept — a number that
was quietly generic would read as a catastrophic regression rather than a
harness bug.

**One shared Eigen.** `a2_fast` uses Eigen for its GEMM. Building `upstream`
and `planar` against different Eigen versions would put a dependency
difference straight into the measured result, so both compile against a single
`vendor/eigen` tree. The fetch script also asserts both repos pin the same
Eigen commit.

**Optimisation is forced on in Debug too.** A Debug build of the app still
compiles the engines at `-O3`, because a `-O0` benchmark is wrong in a way that
is easy not to notice.

## The protocol

1. **Parity check.** One full pass per variant, comparing the audio. A speed win
   paid for with a correctness regression is not a win.
2. **Warm up.** 5 seconds of full-file passes, discarded.
3. **Time.** 10 further seconds of passes, at least 8 samples.
4. **Accept or retry.** Take the tightest interval containing 70% of the
   samples. If it agrees to within 1%, report the mean of that interval and
   record what was discarded. Otherwise go back to step 2, up to 5 times, then
   report failure *with the samples* rather than a number nobody should trust.

**There is no idle gate.** An earlier version waited for the system to go quiet
before measuring. That does not work on macOS: Spotlight and other background
work are always running and cannot be paused, only disabled outright at the cost
of a full re-index afterwards — so the wait never ends. Interference is
therefore handled where it actually can be, in step 4, which discards the passes
it spoiled. Thermal state, Low Power Mode and system CPU are still *recorded* at
both ends of a run, so a rejected result can be explained after the fact.

### Why 70% and not 90%

Interference is *additive* — it can only ever make a pass slower — so the
contamination is one-sided. That is why the window is chosen by sliding a
fixed-width window over the sorted samples rather than trimming symmetric tails,
and it is why the fastest passes are the trustworthy ones.

90% was the right fraction while the benchmark waited for idle. Without that
wait, more than 10% of passes get hit. Measured on an M2 doing ordinary desktop
things, five consecutive attempts spread 1.4%, 1.2%, 4.5%, 9.4% and 27% at 90%,
but 0.38%, 0.46%, 0.47%, 1.0% and 13% at 70% — while the *fastest* pass in each
of those attempts varied by only 0.4% (412.5–414.1 ms). The signal is not noisy;
the tail is.

Keeping the fastest 70% therefore estimates the uncontended cost, and any
residual bias applies equally to both variants, so the ratio between them is
unaffected. Reports show the fastest pass next to the mean for the same reason.

`--accept-fraction` and `--accept-tolerance` adjust this. A run that fails is
telling you something real about the machine, so look at the recorded samples
before loosening either.

Runs on a `userInteractive` thread — at a lower QoS Apple silicon would schedule
it onto the efficiency cores, which would swamp everything being compared.
Model state is reset before every pass, always outside the timed region, and
denormals are flushed identically in both variants.

## Layout

```
Scripts/fetch-vendor.sh   pinned clones, shared Eigen, integrity checks
Scripts/eigen-order-probe/ what reduction order a2_fast's C=8 Eigen path uses
project.yml               XcodeGen spec — all build flags live here
Sources/Shim/             one C shim, compiled once per variant
Sources/SlimEngines/      experimental kernels for the 3-channel submodel
Sources/FullEngines/      experimental kernels for the 8-channel submodel
Sources/A32Engines/       experimental kernels for 32-bit ARMv7 (Cortex-A17)
Sources/RsEngines/        the NeuralAmpModeler-rs shim (Rust, built by Cargo)
Sources/BenchCore/        the protocol, shared by app and CLI
Sources/App/              SwiftUI, macOS + iOS
Sources/CLI/              headless macOS runner
charts/                   presentation graphics, and the script that builds them
ir-study/                 the tools and pages behind IR-PATH.md
benchmark-results/        the reports behind every published number
audio-input/              the input DI, bundled as a resource
nam-files/                where you put a capture — see its README
```

## The slimmed-path kernel lab

`a2_fast` runs the 3-channel submodel through a fully-unrolled *scalar* 3×3
GEMV. `Sources/SlimEngines/` holds candidate replacements, each measured by the
protocol above rather than by a throwaway harness. `benchmark-results/` has the
numbers and
[SLIMMED-PATH.md](SLIMMED-PATH.md) has the analysis: what won, what lost, and
why the ones that lost were worth writing.

Kernels are `nam::DSP` subclasses selected by index at runtime, sharing one
weight loader (`slim_common.h`) so the only thing that varies between two
measurements is the kernel. The planar family shares one templated
implementation (`slim_planar_kernel.h`) parameterised by an options struct, so
each candidate file reads as a diff against the lab's own `planar` kernel
(which is not the `a2_planar` variant — different thing, same idea).

## The full-path kernel lab

`Sources/FullEngines/` does the same job for the 8-channel submodel, where the
thing to beat is `a2_fast` itself. [FULL-PATH.md](FULL-PATH.md) has the
analysis: one question — can `a2_fast` at C=8 be beaten while staying
bit-identical to it — answered by the `a2*` family, which reproduces
`a2_fast`'s arithmetic and is **bit-identical to it**. That is possible because
`a2_fast`'s C=8 path, though it is Eigen, has a reduction order that is
knowable and reproducible — `Scripts/eigen-order-probe/` establishes exactly
which order, bit-for-bit, before any kernel was written.

Kernel 0 (`a2_baseline`) is a verbatim port of `a2_fast`'s `Channels == 8`
branch and has to land on `a2_fast`'s number — the control every other
full-lab kernel is validated against.

(An earlier phase of this lab also carried an `fu*` family reproducing the
arithmetic of a since-retired `fused` engine from a fork. That family, and
`fused` itself, have been removed from this repo — superseded by the planar
kernels now vendored as `vendor/planar` — so the full lab is scoped to the
`a2*` question alone. FULL-PATH.md keeps the historical numbers.)

## The ARMv7 kernel lab

`Sources/A32Engines/` asks the same question on a part none of the above can
reach: a 32-bit **ARMv7-A** core with NEON and VFPv4 — the RK3288, quad
Cortex-A17, which is the SoC in the HeadRush Core and Prime.

It is not a port of the other two labs' answers, because those answers do not
survive the trip. ARMv7 has 16 Q registers against AArch64's 32, no by-element
FMA, and a NEON datapath narrower than its own register width — so the tile
width that won on an M2 is roughly four times too wide here, and the switch that
mattered most there matters least.

One structural difference from the other labs, forced by the target:

- **Compiler flags are a correctness setting.** On this target `-mfpu` decides
  the *arithmetic*: without `neon-vfpv4`, Eigen silently picks non-fused
  `vmlaq_f32` and `a2_fast`'s own C=8 output changes. The armhf CI entry exists
  for that regression specifically, and `Scripts/a32-codegen-check.sh` fails any
  build where a kernel claiming exactness emits `vmla`.

## The microcontroller experiment (for fun)

`fpi/` and `docs/fpi/` are a side project with no bearing on the benchmarks
above: an RP2350A board — dual Cortex-M33 at 150 MHz, 520 kB of SRAM — and the
question of what a NAM A2-Lite kernel actually costs on one core of it.

**It was for fun, and it is not a plan.** There is no intention of running NAM on
a microcontroller in reality; a laptop, a phone or a pedal SoC is the right home
for it, and that is what the rest of this repository measures. Nothing here should
be read as a proposal, and the experiment's own answer is that an MCU at stock
clock is not close.

It is kept because the *method* transferred: the ARMv7 lab above exists because
the answers do not survive a change of target, and this one is the same lesson
taken to a part three tiers smaller. What it produced:

- a hand-written Q15 kernel with SMLAD over packed tap pairs at **6,362
  cycles/sample, 204% of one core** against a 3,125-cycle budget — about 1.5×
  better per cycle than the tuned `a2_fast` on the same silicon;
- a two-core layer split at 118% of real time, with the finding that the
  second core's ~11% cost is not reachable by moving data, moving code, or doing
  less work per core;
- two rules that transferred intact from the M2 lab — planning beats recomputing,
  and instructions are not the currency (memory traffic is) — plus one that is
  its own: fp32 state is 2.8x slower than fixed point here, because the M33
  retires two integer MACs per instruction and one float MAC;
- and a set of hardware facts worth having: RP2350's SRAM is single-cycle and
  cannot be beaten, cache-as-SRAM is real but 60% slower in practice, and the
  XIP cache is not a second memory, only a second port.

[kernel-progress.png](docs/fpi/kernel-progress.png) plots the whole progression
in measurement order. [docs/fpi/README.md](docs/fpi/README.md) is the analysis and
[TOOLCHAIN.md](docs/fpi/TOOLCHAIN.md) is what had to be installed to get there.
