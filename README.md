# NAMBench

I wanted to know how much faster I could make Neural Amp Modeler's A2
WaveNet code and still get exactly the same samples out of it.

NAMBench runs the same DI through each implementation in turn, using
the same capture, and compares the output. I've since added tests for
[impulse responses](#impulse-responses) and for
[running several models at once](#how-many-models-can-i-run-at-once).

For example, these are the speed-ups I got with the planar NEON code
[`a2_planar`](https://github.com/sdatkinson/NeuralAmpModelerCore/pull/313)
over [NeuralAmpModelerCore](https://github.com/sdatkinson/NeuralAmpModelerCore)'s
`a2_fast`, using 64 sample blocks.

| A2 | M2 MacBook Air | Raspberry Pi 500 |
|---|---:|---:|
| Standard (8 channels) | 2.47x | 2.13x |
| Nano (3 channels) | 2.00x | 2.94x |

All four gave bit-for-bit identical output to `a2_fast`.

I've also tried [the Rust implementation](#the-rust-engine) and
[TONE3000's generated C code](#the-cortex-a76-embedded-engine).

See [BENCHMARKING.md](BENCHMARKING.md) for the figures, what I ran them
on and how to reproduce them. The [reports](benchmark-results/) include
the build details. I also keep track of the results in Bencher, separately
for each machine.

## Build and run

You'll need an A2 capture. Put it in `nam-files/`. I've included the
[DI](audio-input/input.wav) but the captures belong to other people so
you'll have to get your own copy. If you want to repeat the tests above,
[here's where to get the Ampeg SVT capture](nam-files/README.md), along
with its checksum.

Run this from the top of the checkout to fetch the dependencies into
`vendor/`.

```sh
./Scripts/fetch-vendor.sh
```

### Mac and iOS

Run `xcodegen generate`, open `NAMBench.xcodeproj` and run the NAMBench
scheme. For iOS, select your development team and run it on the device.
You can try the app in the simulator but you'll be timing your Mac.

If you prefer the command line, this builds and runs the Mac version
using the same Xcode project.

```sh
xcodebuild -project NAMBench.xcodeproj -scheme nambench-cli -configuration Release build
products=$(xcodebuild -project NAMBench.xcodeproj -scheme nambench-cli \
    -configuration Release -showBuildSettings | awk -F' = ' '/ BUILT_PRODUCTS_DIR =/{print $2; exit}')
"$products/nambench"
```

That runs the 8 channel model. To run the 3 channel one, add
`--submodel narrowest`. You can specify the capture with `--model`.
See `--help` for the rest. You'll get a JSON file and a Markdown report
in `benchmark-results/`.

### Raspberry Pi etc.

There's a CMake build. This is how I run both submodels on a Pi 500.

```sh
cmake -S . -B build-benchmark -DCMAKE_BUILD_TYPE=Release -DNAMBENCH_BUILD_BENCHMARK=ON
cmake --build build-benchmark --target nam_benchmark --parallel 4
./Scripts/run-benchmark.sh --cpu-set 0-3
```

Change or omit `--cpu-set` as appropriate. On Linux the script looks
after the CPU frequency governor and puts it back afterwards. If you
haven't got a capture handy the script will use Core's example A2 model.

### Conformance

If you just want to check that it builds and produces the right output
you can use the example A2 model which comes with Core. In this case you
only need to fetch the dependencies.

```sh
cmake -S . -B build-conformance -DCMAKE_BUILD_TYPE=Release
cmake --build build-conformance --parallel 4
ctest --test-dir build-conformance --output-on-failure
```

This is what I use GitHub Actions for. It checks which code ran, compares
the audio and checks for an exact match where appropriate. The timings
come from running on the machines themselves. See [CONFORMANCE.md](CONFORMANCE.md).

## How it works

It'd be quite easy to spend a lot of time comparing two copies of the
same code. For instance, if Core doesn't recognise the shape of a model
it can quite happily run it through the generic WaveNet implementation.
So NAMBench asks each build which code it'll use and checks the answer
before timing anything.

An A2 capture contains both sizes of model. `widest` and `narrowest`
pick them by `max_value` so it doesn't matter which order they're in.

Everything runs in the same process with the model and audio already
in memory. On the Mac each version of Core gets its own framework with
a small [C interface](Sources/Shim/), so each can have its own version
of the same C++ functions. Both use the same copy of Eigen. The engines
get compiled with `-O3` even if you build the app in Debug mode.
See [project.yml](project.yml) for the Xcode build settings.

### Timing

By default NAMBench compares the output for the whole file. It then
times each implementation separately.

1. It runs through the file repeatedly for 5 seconds to warm up.
2. It times passes for 30 seconds, extending this if necessary to try to
   get at least 15 passes. It resets the model before each pass, outside
   the time measured.
3. It sorts the times and finds the 70% which agree most closely. If the
   slowest of these is within 3% of the fastest it reports their mean.
4. Otherwise it starts again, including the warm-up. It gives up after 5
   attempts. You still get the individual timings.

I did try waiting for my Mac to go idle. This can take rather a long
time, particularly if Spotlight has something to do.

For example, in five successive attempts on the M2 the fastest pass
varied from 412.5 to 414.1 ms. If I wanted 90% of the passes to agree,
the spread on the worst attempt was 27%. Taking 70% gave spreads of
0.38%, 0.46%, 0.47%, 1.0% and 13%. With the current defaults only the
last of those would need another go.

You can change this with `--accept-fraction` and `--accept-tolerance`.
The Mac report includes CPU usage, thermal state and Low Power Mode at
the start and end. I use `userInteractive` QoS to reduce the likelihood
of timing the efficiency cores.

The code for this is in [BenchCore](Sources/BenchCore/) (app and Mac
command line) and [nb_protocol.h](Tools/nb_protocol.h) (CMake build).

## Trying different kernels

There are rather a lot of these. With the Mac command line build above
you can list them, run the lot or pick a few by name or number.

```sh
"$products/nambench" --list-slim
"$products/nambench" --submodel narrowest --slim all
"$products/nambench" --submodel narrowest --slim planar,widetile32

"$products/nambench" --list-full
"$products/nambench" --full all
"$products/nambench" --full a2s8_h8,a2s8_h8_lane
```

For the CMake build, configure with `-DNAMBENCH_ALL_VARIANTS=ON` to
include the experiments for your processor.

### 3 channels

`a2_fast` does a fully unrolled scalar 3x3 matrix by vector multiply.
I tried various replacements. Kernel 0 is a copy of the original so I
can check that just moving the code hasn't made any appreciable
difference (within about 1% in my tests). They all use the same code
to load the weights.

Confusingly, `slim:planar` is one of the experiments and `a2_planar` is
the version in the Core PR. See [the code](Sources/SlimEngines/) and
[my notes on what worked and what didn't](SLIMMED-PATH.md).

### 8 channels

Here Core uses Eigen. To get the same answers I needed to know in which
order Eigen was adding things up. There's a
[little program to find this out](Scripts/eigen-order-probe/).

Again, kernel 0 (`a2_baseline`) is a copy of the original. The
[experiments](Sources/FullEngines/) include the `a2*` kernels which do
the arithmetic in the same order. [FULL-PATH.md](FULL-PATH.md) also has
the results for some earlier versions (`fu*`) which I've since removed.

### Other processors

I was interested in the RK3288 (as used in the HeadRush Core and Prime).
It has four 32 bit Cortex-A17 cores. There are half as many NEON registers
as on AArch64 and the tile size which worked well on the M2 was about
four times too big here.

One thing to watch if you're trying this is `-mfpu=neon-vfpv4`. Without
it Eigen can use a non-fused multiply and add, which changes the output
of the very code you're comparing against.

See the [ARMv7 code](Sources/A32Engines/) and
[code generation check](Scripts/a32-codegen-check.sh). There are also
[experiments for x86-64](Sources/X64Engines/).

## The Rust engine

On the machines I tried, [NeuralAmpModeler-rs](https://github.com/fabiohl/NeuralAmpModeler-rs)
was quicker than `a2_planar` for the 8 channel model and slower for the
3 channel one.

To include it you'll need Rust 1.99 or later. If necessary set
`RUSTUP_TOOLCHAIN` to select it.

```sh
cmake -S . -B build-rs -DCMAKE_BUILD_TYPE=Release \
    -DNAMBENCH_BUILD_BENCHMARK=ON -DNAMBENCH_ALL_VARIANTS=ON -DNAMBENCH_BUILD_RS=ON
cmake --build build-rs --target nam_benchmark --parallel 4
./Scripts/run-benchmark.sh --build-dir build-rs
```

[The wrapper](Sources/RsEngines/) (`a2_rs` in the reports) calls the
static A2 kernels and turns off dual mono (otherwise we'd be timing
two instances). Core takes
doubles in this build and the Rust code takes floats. I convert the
input before timing and the output afterwards. The RMS difference from
`a2_fast` was about 130 dB below the signal.

See [the results](RUST-PATH.md) and [what I tried in C++ after looking
at the Rust code](RUST-KERNELS.md).

## The Cortex-A76 embedded engine

On 64 bit Linux on ARM the CMake build also includes the Cortex-A76
code from [tone-3000/embedded](https://github.com/tone-3000/embedded).
This generates separate C implementations for A2-Lite and A2-Full.
In this case the wrapper converts between floats and doubles a block at
a time, so the figures include the conversions.

On the Pi 500, with 64 sample blocks, I got the following percentages
of one core. I've included the other two timings from the same run as
I was using GCC 15.2 by then (GCC 13 for the first table).

| A2 | `a2_fast` | `a2_planar` | `t3k_embedded` |
|---|---:|---:|---:|
| Standard | 10.691% | 4.944% | 4.070% |
| Nano | 2.506% | 1.048% | 0.868% |

The nano output matched exactly. For standard the largest difference
was 2.4e-7 and the RMS difference was 136.6 dB below the signal.
See [T3K-PATH.md](T3K-PATH.md) for this run, including the compiler flags.

## How many models can I run at once?

If one instance takes 5% of a core it's tempting to assume you can run
20 of them. Unfortunately they all want to use the cache. On the Pi 500,
for example, one standard instance takes about 569 KiB, each core has
512 KiB of L2 and all four share 2 MiB of L3.

`nam_multimodel` tries increasing numbers of instances and checks
whether every block finishes in time. You can also find out how much
it costs to keep other models running in case you switch to them, or
to start one when you need it.

On my Pi setup the login shell is confined to the housekeeping cores.
I use `pedal-rt` to run this on the isolated audio cores. The program
refuses to run FIFO workers on the housekeeping cores as it's quite
possible to lose ssh access that way.

```sh
cmake --build build-benchmark --target nam_multimodel --parallel 4
sudo pedal-rt ./build-benchmark/nam_multimodel \
    --model "nam-files/Ampeg SVT - Gain 10 Ultra Lo and Hi MD 421.nam" \
    --audio audio-input/input.wav --submodel widest
```

See [how to run the tests](BENCHMARKING.md#how-many-models-at-once) and
[the results](MULTIMODEL-PATH.md). `Scripts/track-benchmark.sh --multimodel`
also uploads the results to the `nam-multimodel` project in Bencher.

## Impulse responses

At 48 kHz with 32 sample blocks you've got about 667 microseconds to
deal with each block. If you occasionally take longer than that you'll
hear about it, however good your average is.

Core's `Linear` convolver does the first few taps directly so you don't
have to wait for a block to fill up. It uses FFTs for the rest, doubling
the partition size as it goes along the IR. Every so often you have to
do a particularly big FFT.

In [`linearplus`](https://github.com/rikkus/OptimisationWorkOnNeuralAmpModelerCore/tree/010a0e53bee7ea8867d8c65917e5bdea3babf60f)
I tried keeping the partitions the same size and spreading the multiplies
over the intervening callbacks. Up to 1024 taps both versions do the whole
thing directly so you'd expect much the same timings.

Here are the 99th percentile callback times for an 8192 tap IR (about
171 ms at 48 kHz), as percentages of the time available. The reports
also give the average and the worst callback.

| Machine | Frames | Core | `linearplus` |
|---|---:|---:|---:|
| M2 MacBook Air | 32 | 6.86% | 1.71% |
| M2 MacBook Air | 64 | 3.83% | 0.93% |
| Raspberry Pi 500 | 32 | 16.70% | 3.56% |
| Raspberry Pi 500 | 64 | 8.70% | 1.97% |

To try it, having configured the CMake build above, run

```sh
cmake --build build-benchmark --target nam_ir_benchmark --parallel 4
./Scripts/run-benchmark.sh --ir --build-dir build-benchmark \
    --taps 512,1024,2048,4096,8192 --blocks 16,32,64,128,256
```

See [the comparison](ir-study/linearplus.html), [the data](ir-study/data/linearplus-summary.json)
and [how I measured it](BENCHMARKING.md#impulse-responses).
[IR-PATH.md](IR-PATH.md) includes the earlier experiments with AudioDSPTools.

## Can you run it on a microcontroller?

Just for fun I tried A2-Lite on an RP2350A. At 150 MHz and 48 kHz you
get 3125 cycles per sample. I got it down to 6362 using fixed point and
`SMLAD`. Splitting the layers between the two cores got it down to 3676.

So, nearly.

Most of the time went on getting the numbers into the right place to
multiply them. There are [rather a lot of notes about this](docs/fpi/README.md),
a [graph of the various attempts](docs/fpi/kernel-progress.png),
[the code](fpi/) and [instructions for building it](docs/fpi/TOOLCHAIN.md).
