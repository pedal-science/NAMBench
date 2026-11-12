# The Rust path

[NeuralAmpModeler-rs](https://github.com/fabiohl/NeuralAmpModeler-rs) is a
pure-Rust NAM engine: its own loader, its own SIMD kernels, `f32` throughout.
This page is the answer to one question — is it faster than the C++ kernels this
project maintains, on the machines it benchmarks? — measured with the protocol
in [BENCHMARKING.md](BENCHMARKING.md) and the model every published number was
measured on.

The short answer: **on A2 standard (8 channels) it is faster everywhere, by 4%
to 37%. On A2 nano (3 channels) it is slower everywhere, by 1.8x to 3.7x.** The
two submodels are different kernels and the results are not transferable between
them.

## How it is measured

`a2_rs` is a variant in `nam_benchmark`, not a second driver.
`Sources/RsEngines/` is a small Rust cdylib that exports the same prefixed C API
as the C++ shims (`nb_rs_probe`, `nb_rs_create`, …), links against the crate
fetched into `vendor/nam-rs` at a pinned commit, and is linked into the same
process as `a2_fast`, `a2_planar` and the labs. So it runs:

- against the same in-RAM `.nam` and the same in-RAM `input.wav`;
- with the same 64-frame blocks, warm-up, timing window, tightest-70% selection,
  spread test and retry rule — the code in `Tools/nb_protocol.h`;
- in one process, so the allocator, page cache and scheduler are common to every
  engine being compared;
- with its output compared against `a2_fast` by the driver's own parity check.

Three decisions are worth stating because they are part of the number:

- **Mono, not dual-mono.** The crate's default feature runs L and R as two
  independent inference instances. NAMBench measures one model, one pass, so the
  shim asks for `dual_mono = false`.
- **The f64 conversion is outside the clock.** The driver's buffers are `f64`
  because NeuralAmpModelerCore is; the Rust engine is `f32`. The input is
  converted once before the timed region and the output after it, so the engine
  is not charged for the harness's sample type. On the committed DI the
  conversion is exact (int16/32768 is dyadic), so this is about the type, not
  about rounding.
- **The static A2 kernels only.** The shim refuses a shape the crate would serve
  through its dynamic fallback; that is a different kernel, and naming it `a2_rs`
  would be the same mistake as measuring `a2_fast` twice.

Build and run:

```bash
./Scripts/fetch-vendor.sh
cmake -S . -B build-rs -DCMAKE_BUILD_TYPE=Release \
    -DNAMBENCH_BUILD_BENCHMARK=ON -DNAMBENCH_ALL_VARIANTS=ON -DNAMBENCH_BUILD_RS=ON
cmake --build build-rs --target nam_benchmark --parallel 4

./Scripts/run-benchmark.sh --build-dir build-rs -- --full all --slim all
```

It needs Rust 1.99 or newer (the crate's MSRV). `vendor/nam-rs` is
`cd33db00771d854973bc1e38f900cdd4a1dbf246` (2.0.0), fetched by
`Scripts/fetch-vendor.sh`; the crate builds with its own `dist` profile — fat
LTO, one codegen unit — through `Sources/RsEngines/Cargo.toml`.

## Parity

The driver's parity pass compares the whole rendered file against `a2_fast`:

| run | max\|diff\| | rms | below signal |
|---|---:|---:|---:|
| A2 standard | 4.17e-07 | 4.48e-08 | 132.6 dB |
| A2 nano | 3.28e-07 | 5.28e-08 | 131.2 dB |

It is an independent implementation, not a port, so it is not bit-identical —
and it does not need to be: the driver's tolerance is 1e-4 relative RMS (80 dB),
and the planar kernels, which are a port, come out at exactly zero.

## The numbers

All the tables are `%` of one core for one instance, measured at 64-frame blocks
on the Ampeg SVT capture (`nam-files/README.md`). Lower is better. "Best lab" is
the fastest kernel in the machine's own lab (`full`, `slim` or `x64`), and the
last two columns are the ratio of that best kernel to `a2_rs` — above 1.00 means
`a2_rs` is faster.

### A2 standard — 8 channels, 23 layers

| machine | `a2_fast` | `a2_planar` | best lab kernel | `a2_rs` | vs planar | vs best lab |
|---|---:|---:|---|---:|---:|---:|
| M2 MacBook Air | 3.700% | 1.472% | 1.473% (`full:a2s8_h8_lane`) | **1.414%** | 1.04x | 1.04x |
| Pi 5 `vip` | 10.667% | 4.921% | 4.931% (`full:a2s8_h8_lane`) | **4.535%** | 1.09x | 1.09x |
| i5-9500T `pro` | 7.328% | 2.768% | 2.850% (`x64:s_stacked8_linear`) | **2.016%** | 1.37x | 1.41x |

`a2_rs` is 2.6x (M2), 2.4x (vip) and 3.6x (pro) faster than the `a2_fast`
reference. On `pro` it is faster than every x64-lab kernel that serves 8
channels, and takes 27% less time than the AVX2 planar kernels.

### A2 nano — 3 channels, 23 layers

| machine | `a2_fast` | `a2_planar` | best lab kernel | `a2_rs` | vs planar | vs best lab |
|---|---:|---:|---|---:|---:|---:|
| M2 MacBook Air | 0.512% | 0.251% | 0.252% (`slim:stacked_linear`) | 0.570% | 0.44x | 0.44x |
| Pi 5 `vip` | 2.507% | 1.047% | **0.943%** (`slim:stacked16`) | 1.890% | 0.55x | 0.50x |
| i5-9500T `pro` | 2.063% | **0.382%** | **0.380%** (`x64:n_stacked32_linear`) | 1.403% | 0.27x | 0.27x |

Here the ordering is the other way round and by a wide margin. The crate's
3-channel kernel is a four-lane SIMD GEMV with three valid lanes per output
channel; the C++ 3-channel kernels tile **across frames**, so all lanes are
useful. On the Pi the gap is 1.8x, on the M2 2.3x, and on the i5 3.7x.

### What else the full line-up says

The whole lab was measured, not just its fastest member, because a comparison
against a cherry-picked kernel is not a comparison. The pattern holds on all
three machines:

- A2 standard: the `a2s*` frame-tiled kernels run 1.54-1.75% on the M2 and
  4.93-5.61% on the Pi, and the `a2p*` family runs 1.74-1.88% and 5.32-5.55%.
  The fastest was `a2s8_h8_lane` on both machines. `a2_rs` (1.414%, 4.535%) is
  ahead of the whole field. One subject, `full:a2s12_linear`, was rejected on
  the M2 — the machine could not give five consecutive quiet attempts — so the
  M2 table's "best lab" is the best of those that completed.
- A2 nano: the Pi's slim lab is the one place a lab kernel clearly beats the
  planar kernels — `stacked16` at 0.943% against `a2_planar` at 1.047%. On the
  M2 the two are tied (0.249% vs 0.251%). `a2_rs` is behind both on both
  machines.
- `pro`'s x64 lab and the AVX2 planar kernels are tied on A2 nano (0.380% vs
  0.382%) and planar wins A2 standard (2.768% vs 2.850%).

## The machines

| testbed | machine | driver | conditions |
|---|---|---|---|
| M2 Air | Mac14,15, Apple M2, macOS 27.0.1 | `nam_benchmark` | best of 3 runs, standard protocol; the Air was on battery and not idle, so each subject is the fastest of three |
| `vip` | Raspberry Pi 5 Model B Rev 1.1, Cortex-A76, Ubuntu 26.04.1, 4 cores | `nam_benchmark` | pinned to CPU 2 in `pedal-rt.slice`, governor `performance`, 2.4 GHz held for the whole run, 63.4 → 81.0 C, 30 min |
| `pro` | HP ProDesk 600 G5 Mini, i5-9500T, Ubuntu 26.04.1, 6 cores | `nam_benchmark` | pinned to CPU 1 in `pedal-rt.slice`, governor `performance`, 65 → 70 C package, 22 min |

`vip` and `pro` both run the pedal's cpuset configuration, which confines
`user.slice` and `system.slice` to the housekeeping core; the run was placed in
`pedal-rt.slice` (the engine's own slice) with a one-CPU allowance, under
`scripts/host-lock`. That is the only way to measure a render core on a Core
host without changing its device state, and it is why the `taskset` inside
`run-benchmark.sh` is passed `--cpu-set 2` / `--cpu-set 1` rather than a range.

The M2 numbers are the least clean of the three by nature: an Air running other
work cannot be made quiet, and macOS can move a thread between P and E cores
between subjects. That is why every subject there is the fastest of three
standard-protocol runs (the protocol's own argument: contamination is one-sided,
so the fastest passes are the trustworthy ones). Across the three runs the
values agreed to 0.4-0.9% on the 8-channel engines and to 0.5-2.6% on the
3-channel ones.

The portable driver is what was used on the Mac, not the Xcode `nambench`. The
cross-check that they agree is in [BENCHMARKING.md](BENCHMARKING.md); on this
machine the portable build reproduces the published `a2_fast` (3.69%) and
`a2_planar` (1.49%) figures to within 0.5% and 1.2% respectively.

## What this does and does not say

- It says the Rust engine's **A2 standard** path is the fastest A2 standard
  implementation measured here on all three machines, and by a large margin on
  x86_64.
- It says its **A2 nano** path is not competitive with the tuned 3-channel
  kernels, and the reason is structural (lane use), not a tuning detail.
- It says nothing about the crate's LSTM, ConvNet or Linear paths, its
  resampling, its oversampling or its real-time hardening. Those are different
  subjects and would need their own line-ups; NAMBench's IR benchmark is the
  place for the convolution one.
- It does not say the crate is a drop-in replacement. It has no C API of its
  own; this repository added one to measure it, and `namchain` would need a
  port, not a link.

Two full-line-up runs on the M2 read `a2_fast` about 1.9x slower than the three
repetitions, while every other engine on the same runs was unchanged (the
`a2_planar`, lab and `a2_rs` values agreed with the repetitions to better than
1%). Both readings are kept in the reports: the table uses the repetitions, and
the discrepancy is left visible rather than smoothed away. The most likely
cause is the two P-cores being shared with the Air's ordinary background work
for the duration of those two subjects; it is exactly the kind of steady
contamination the protocol's spread test cannot reject, and it is why the M2 is
the weakest of the three machines as an instrument.

Raw reports are in `benchmark-results/nam-rs/` (gitignored, as every report in
that directory is): `M2-rep1..3-*`, `vip-*`, `pro-*`, plus the full-line-up runs
on the M2 and Pi.

[RUST-KERNELS.md](RUST-KERNELS.md) takes the next step: it explains what in the
Rust inner loop produces the difference, and measures the C++ lab kernels built
on the same ideas against the planar and full/x64 candidates.
