# What the Rust kernels teach

[RUST-PATH.md](RUST-PATH.md) measured NeuralAmpModeler-rs against the C++ A2
kernels and found it 37% faster on A2 standard on the i5-9500T. This page is
the follow-up: what in its inner loop produces that, what a C++ kernel built on
the same ideas does on each machine, and whether `a2_planar` can adopt them.

Four new kernels came out of it, all regular NAMBench lab candidates:

| kernel | lab | what it is |
|---|---|---|
| `s_outvec8_lazy2a` | `x64` | output-major, tile 8, lazy pow2 ring, 2× input-channel unroll, aligned weight rows |
| `s_outvec8_eigen` | `x64` | the same axis and tiling, but the reference's per-tap-partial order |
| `a2o8_lazy` | `full` | output-major accumulators with vector history loads and lane-FMAs: the Rust AArch64 tile |
| `a2o8_eigen` | `full` | the same, keeping the reference's order; **bit-identical to `a2_fast`** |

## The difference, in one paragraph

Both kernels do the same FMAs. They differ in **which axis fills the vector**,
and therefore in what the second FMA operand costs.

The planar kernels put *frames* in the lanes: a vector holds T frames of one
channel. That makes the weight a broadcast — `fma(acc, input_vector,
broadcast(weight))` — so at C=8 a tap costs 64 input loads + 64 weight
broadcasts + 64 FMAs = **192 instructions**. The Rust kernel puts the *eight
output channels* in the lanes and a frame tile in the accumulator array: the
weight for one (tap, input) is eight contiguous floats, one vector load reused
across all T frames, and the history becomes the broadcast — 8 weight loads +
64 history broadcasts + 64 FMAs = **136 instructions** per tap, **29% fewer**.
That is the x86 win, and it exists because 8 channels is exactly one AVX2
register.

It comes with an arithmetic order. The Rust kernel accumulates each output in
one bias-seeded chain across taps and inputs; the reference sums a per-tap
partial into a running total, then adds the bias. Keeping that order forces a
second accumulator per lane group — 16 accumulators at tile 8 instead of 8 —
which is why the exact-order variant of the same kernel is slower, not faster.

## x86-64: `pro`, i5-9500T

Standard 30-second protocol, A2 standard, one core in `pedal-rt.slice`:

| kernel | % of one core | relative |
|---|---:|---|
| `a2_fast` | 7.24% | 3.64x slower than `a2_rs` |
| `a2_planar` (AVX2) | 2.759% | 1.39x slower than `a2_rs` |
| `x64:s_stacked8_linear` | 2.828% | 1.42x slower than `a2_rs` |
| `x64:s_outvec8_lazy2a` | **2.166%** | 1.09x slower than `a2_rs` |
| `a2_rs` | 1.991% | — |

The new kernel is **23% faster than the best C++ kernel** (`s_stacked8_linear`)
and **22% faster than `a2_planar`**, and 9% behind the Rust engine. The
sequence that got there, each step measured on the same machine:

| step | `%` of one core |
|---|---:|
| `s_stacked8_linear` (frame-planar, reference shape) | 2.828 |
| output-major axis, tile 8, linear ring | 2.248 |
| + lazy pow2 ring (no rewind copies) | 2.178 |
| + input-channel loop unrolled 2× | 2.102 |
| + 64-byte-aligned weight rows | 2.085 |

The first step is worth 21% of the 23%. The rest is the ring, the unroll and
alignment. The remaining gap to Rust is compiler scheduling: at 2× unroll GCC
holds two weight vectors and eight accumulators, while LLVM's generated loop
interleaves two channels and keeps four weights live; asking GCC for 4× or 8×
hoists every weight and spills, and is 40-50% *slower*. That is the one place
this kernel is not a port of the Rust one — it is a version of it GCC can
schedule.

The exact-order variant (`s_outvec8_eigen`) costs 3.38% here. On x86 that
exactness buys nothing anyway: Eigen's gebp order is not reproducible at C=8 on
AVX2 (the lab's own probe says so), so the x64 kernels are all held to the dB
floor rather than to bit-identity. **For the x64 branch the axis change is
free**, and that is the largest single lesson on this machine.

## AArch64: `vip` (Pi 5) and the M2

The same trick does *not* port as-is. Eight output channels are two NEON
registers, so the "one weight vector reused over the tile" becomes two, while
each frame's history still has to be broadcast per input channel. The
instruction counts of frame-planar and output-major converge at 160-176 per tap.

What Rust actually does on AArch64 is different, and it is in its own source: it
keeps output-major accumulators but loads the history as **vectors** (four
channels of a frame) and reaches the input channel through the **FMA lane
index** — `fma(acc, weight_vector, history_vector[lane])`. That replaces one
scalar load and one `dup` per (frame, input) with a single lane-FMA, and it
keeps only 16 accumulators live at tile 8 because the chain is single. The
planar kernel's exact order needs 32.

`a2o8_lazy` is that kernel, with two additions of our own: the pow2 lazy ring,
and loading the history in two halves (channels 0-3, then 4-7) so the 16
accumulators plus 8 history vectors fit the 32-register file. The half-split is
not cosmetic: with all 16 history vectors live, GCC spills accumulators and the
kernel is 11% *slower* than `a2_planar`; with the split it is faster.

| machine | `a2_planar` | `full:a2s8_h8_lane` | `full:a2o8_lazy` | `a2_rs` |
|---|---:|---:|---:|---:|
| M2 Air (mean of 2 runs) | 1.476% | 1.476% | **1.438%** | 1.428% |
| Pi 5 `vip` | 4.953% | 4.962% | **4.759%** | 4.552% |

So the kernel that learns from Rust **beats `full:a2s8_h8_lane`**: by 2.6% on
the M2 and 4.1% on the Pi, and by 3.9% over `a2_planar` on the Pi. It is within
1% of the Rust engine on the M2 and 4.5% on the Pi.

## Can `a2_planar` learn to be that fast?

For the x86 branch, yes, and cheaply: switch the axis. The x64 kernels do not
promise bit-identity (Eigen's order is not reproducible there), so there is
nothing to give up, and the 23% is almost all in the layout.

For the ARM branch, only partly:

- The **structure** can be adopted without giving anything up — the pow2 lazy
  ring and the split history loads are arithmetic-neutral and worth ~2-3%.
- The **lane-FMA with vector history** is also arithmetic-neutral *when the
  chain is kept*, but it recovers only a small part of the gap: `a2o8_eigen`,
  which is the whole output-major kernel keeping the reference order, is
  **bit-identical to `a2_fast`** and still 14% slower than `a2o8_lazy` on the M2
  and 18% slower on the Pi. The bit-identity check is the useful result here:
  it proves the axis swap can preserve Eigen's order exactly, so exactness is
  not what blocks the port.
- The part that is fast — the **single bias-seeded chain** — is the part that
  is *not* bit-identical (136.6 dB, the Rust engine's own figure). On ARM the
  single chain is worth more than everything else the Rust kernel does.

So the honest answer to "can `a2_planar` be that fast while staying
bit-exact?" is no on the machines measured: the exact-order output-major kernel
is slower than the existing planar kernel, and the single chain that beats it
gives up the bit-identity `a2_planar` exists to provide. If the pedal's engine
ever adopts a dB-floor kernel instead of a bit-identical one, this kernel is the
shape to adopt.

## Rebuilding the numbers

```bash
./Scripts/fetch-vendor.sh
cmake -S . -B build-rs -DCMAKE_BUILD_TYPE=Release \
    -DNAMBENCH_BUILD_BENCHMARK=ON -DNAMBENCH_ALL_VARIANTS=ON -DNAMBENCH_BUILD_RS=ON
cmake --build build-rs --target nam_benchmark --parallel 4

# x86
./Scripts/run-benchmark.sh --build-dir build-rs --submodels widest \
    -- --x64 s_stacked8_linear,s_outvec8_lazy2a,s_outvec8_eigen
# ARM
./Scripts/run-benchmark.sh --build-dir build-rs --submodels widest \
    -- --full a2s8_h8_lane,a2o8_lazy,a2o8_eigen
```

The full candidate list in the labs (`--list-full`, `--list-x64`) carries the
intermediate steps — `a2o8_dup`, `a2o4_eigen`, `s_outvec8_lazy`, `s_outvec4`,
`s_outvec8_lazy4` — which are what the tables above are reduced from. Raw
reports are in `benchmark-results/nam-rs/`.
