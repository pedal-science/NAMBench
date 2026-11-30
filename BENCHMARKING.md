# Benchmarking on hardware you own

[CONFORMANCE.md](CONFORMANCE.md) covers the half that runs in the cloud and reads
no timing. This is the other half.

Everything here runs on physical machines, one at a time, and the numbers are
kept. Nothing in this document will ever run on a GitHub-hosted runner.

## The drivers

| | `nambench` | `nam_benchmark` | `nam_ir_benchmark` |
|---|---|---|---|
| built by | Xcode, from `project.yml` | CMake, `-DNAMBENCH_BUILD_BENCHMARK=ON` | the same |
| runs on | macOS, iOS | macOS, Linux, Android | the same |
| measures | WaveNet engines | WaveNet engines | impulse-response convolution |
| status | canonical — every published WaveNet number came from it | exists because the Pi cannot run the other one | the only driver for its subject |

The first two are the same measurement by two routes; the third is a different
subject measured the same way. All three run one protocol, which since the IR
work lives in `Tools/nb_protocol.h` and is shared source rather than a
description two files follow: the WAV loader, the warm-up, the timing window,
the tightest-70% selection, the spread test, the retry-and-reject, and what is
recorded about the machine. A driver supplies only what it means to run one
pass. That is what makes a WaveNet number and an IR number safe to put on the
same Bencher project.

`nam_benchmark` is a port of `BenchCore`'s protocol, not an approximation of it:
same warm-up, same timing window, same tightest-70% selection, same
`(max - min) / min` spread test, same retry-and-reject, same defaults. Measured
back to back on one M2, with everything else equal, when this cross-check was
first done (against the now-retired `fused` engine, superseded since by the
planar kernels — the numbers are kept because the validation they establish,
that the two drivers agree, is unaffected by which engine happened to be the
faster one at the time):

| | `nambench` | `nam_benchmark` |
|---|---|---|
| `a2_fast` | 413.96 ms (min 411.13) | 415.00 ms (min 412.15) |
| `fused` | 220.27 ms (min 218.91) | 218.85 ms (min 217.01) |
| ratio | 1.879x | 1.896x |

Within 0.25% on `a2_fast`, 0.6% on `fused`, 0.9% on the ratio — on a machine
that was not idle. Getting there needed one non-obvious thing: `BenchCore` runs
its measurement on a `QOS_CLASS_USER_INTERACTIVE` thread, and until the portable
driver did the same, macOS put it on the efficiency cores and the two disagreed
by 1.4% in opposite directions.

A fourth driver, `nam_multimodel`, is a different subject again: it measures how
many instances fit, what warm neighbours cost, and what an activation costs. It
shares the shims, the environment capture and the report conventions with the
WaveNet driver but has its own bar (every block within its deadline) and its own
Bencher project; "How many models at once" below is its protocol. It is the
portable, cross-engine counterpart of the macOS-only `NBContention` experiment
in the AUv3 host and of namchain's `namchain-warm-bench`.

Each testbed uses one WaveNet driver for life, so no history ever contains a
mixture. `nam_ir_benchmark` is the exception that proves the point: every
testbed uses it, including the Macs, because there is no Xcode equivalent — so
the IR series are the one set here measured by a single binary from a single
source on every machine.

The `driver:` field in `.github/workflows/benchmark.yml` names one of these two
*and* where it runs, which is why it has three values rather than two: `xcode`
is `nambench`; `portable` is `nam_benchmark`, built and measured on one machine;
and `cross` is the same `nam_benchmark`, built on one machine and measured on
another over ssh, which is the only way to reach a board that cannot compile it.

## Running one by hand

```bash
cmake -S . -B build-benchmark -DCMAKE_BUILD_TYPE=Release -DNAMBENCH_BUILD_BENCHMARK=ON
cmake --build build-benchmark --target nam_benchmark --parallel 4
./Scripts/run-benchmark.sh --cpu-set 0-3
```

`run-benchmark.sh` is a wrapper that puts the machine into a state worth
measuring, and puts it back afterwards — including after a Ctrl-C. It is not
optional on Linux:

- **CPU governor.** It sets `performance` and restores the previous setting on
  exit. `ondemand` ramps the clock *during* a pass, so a faster engine spends
  proportionally more of its pass at a low clock than a slower one. That
  compresses the exact ratio the benchmark exists to report, and it is a
  systematic bias, not noise the tightest-70% analysis can reject. If the
  governor cannot be set, the script **refuses to run** rather than quietly
  producing a biased number. `--no-governor` overrides that, deliberately.
- **Thermal.** Three sources are read either side of the run, because no one of
  them exists everywhere. The load-bearing one is **frequency residency**:
  cpufreq records how many jiffies were spent at each frequency, so diffing
  `time_in_state` across the run catches every excursion regardless of how brief
  it was. **Cooling state** names which thermal governor engaged, and
  **temperature** is logged for context. `vcgencmd get_throttled` is used in
  addition where it exists; the residency diff is the primary check.

  Sampling `scaling_cur_freq` on a timer is *not* good enough, and this is
  measured rather than assumed: a 15-second sampler can report a steady floor
  while residency records jiffies at a lower step — excursions the sampler never
  once observed.
- **Frequency cap.** `--max-freq KHZ` caps `scaling_max_freq` for the run and
  restores it afterwards. `performance` asks for the top frequency; it does not
  stop the *thermal* governor taking it away again, and on a passively cooled
  board the two interact badly — the part heats past its passive trip and
  cpufreq spends the run hunting between steps. The residency check then
  correctly voids the run, after the whole measurement has been spent. Capping
  to a frequency a soak has shown the board sustains turns that into a run that
  simply does not throttle. Find that frequency with a soak of your own, and
  record it in the report note so the history stays
  interpretable. A stable clock matters far more than a high one here: the
  benchmark reports a *ratio* between engines, so absolute frequency barely
  affects the result while a clock that moves mid-run biases it.
- **Pinning.** `--cpu-set` hands the run a fixed set of cores so the scheduler
  cannot migrate it mid-pass onto a cold cache.

Add `--bmf out.json` to also write Bencher Metric Format.

## The machines

| testbed | machine | driver | notes |
|---|---|---|---|
| `m2-air` | M2 MacBook Air 15" | xcode | on macOS 27 beta |
| `m1-air` | M1 MacBook Air | xcode | |
| `pi500` | Raspberry Pi 500, Cortex-A76 | portable | Ubuntu 24.04 aarch64 |
| `i5-9500t` | HP ProDesk 600 G5 Mini, Core i5-9500T | portable | bare metal, hostname `pro` |
| `i7-4770HQ-vbox` | Core i7-4770HQ in VirtualBox | portable | 4 vCPUs, hostname `mp` |

**The Pi's numbers are not comparable with the laptops', only with their own
history**: different ISA, different compiler, different clock behaviour.

**`i7-4770HQ-vbox` is that CPU, virtualized.** The guest's CPUID is a Core
i7-4770HQ; `-vbox` records that the run is in VirtualBox. The X64 lab ladder
on this guest picks the same kernels as the i5-9500T: tile 8 for A2 standard
and tile 32 for A2 nano, with ring-direct, skip-last, and the linear ring.
On the Ampeg capture, pinned to one vCPU, an 8-second window gives A2
standard 3.19× and A2 nano 7.56× against `a2_fast`. Pass-to-pass spread there
is about 5–16%, wider than the protocol's 3% agreement gate, so that run is
not uploaded. Neither Intel machine is a self-hosted runner, so both are
recorded with `track-benchmark.sh` rather than by
`.github/workflows/benchmark.yml`.

**The Pi is a Pi 500, not a Pi 5.** Same BCM2712 and the same Cortex-A76, so as
a *core* it is the Pi 5 datapoint — but the 500 is passively cooled inside a
keyboard, and a Pi 5 with a fan will hold a boost clock for longer under
sustained load. The testbed is named `pi500` rather than `pi5` so that nobody
later reads a thermal difference as a code change.

**The tracked series is at 64-frame blocks.** Block size is not part of
a benchmark name, so a run made with `-- --block-size 32` would land on top of
the 64-frame history as though it were comparable. `bencher-report.py` says so
and names the fix; take it, and convert that run by hand with
`--prefix 'block32/'`.

## What is measured

The line-up is `a2_fast` — the reference — against `a2_planar`, the
NEON kernels proposed to Core in
[PR #313](https://github.com/sdatkinson/NeuralAmpModelerCore/pull/313).

The portable driver can also carry `a2_rs`, NeuralAmpModeler-rs, when it was
built with `-DNAMBENCH_BUILD_RS=ON` (opt-in: it needs Rust 1.99+). It is a whole
engine, not a lab, so it has no kernel table and no flag — it is measured once
per submodel in the same process, against the same model and audio.
[README.md](README.md#the-rust-engine) has the build command and the two
boundaries that make the number mean what it says. The
planar checkout is pinned to the head of that draft PR rather than to a copy of
it, so the number and the proposal cannot drift apart.

On AArch64 Linux the line-up also carries `t3k_embedded`, the generated
Cortex-A76 engines from [tone-3000/embedded](https://github.com/tone-3000/embedded).
It is a third whole engine rather than a lab, with one translation unit per A2
submodel, and the portable driver builds it only where `-mcpu=cortex-a76` is a
meaningful flag. It is measured once per submodel in the same process, and its
parity against `a2_fast` is reported with the timing — the full model is
130 dB below signal, not bit-identical, because its scheduled tap loops contract
differently; the nano model is bit-identical. [README.md](README.md#the-cortex-a76-embedded-engine)
has the boundaries; [T3K-PATH.md](T3K-PATH.md) has the numbers.

`fused` has been retired from this repo entirely. The planar kernels
superseded it and cover the 3-channel submodel it never could — its detector
rejected any channel count that was not a multiple of four.

Both A2 submodels are measured on every run, as separate Bencher series:

| | channels | Bencher name |
|---|---|---|
| A2 standard | 8 | `a2_standard/a2_fast`, `a2_standard/a2_planar`, `a2_standard/t3k_embedded` |
| A2 nano | 3 | `a2_nano/a2_fast`, `a2_nano/a2_planar`, `a2_nano/t3k_embedded` |

The `t3k_embedded` series exist only on testbeds whose driver was built with
it — the Pi 500 is the one. A machine without the series does not have a zero
there; it has no such engine in its line-up.

They run inside one governor window and between one pair of thermal readings, so
the pair describes the same machine in the same state.

### Results

M2 MacBook Air, 64-frame blocks, against a real capture:

| | `a2_fast` | planar | |
|---|---:|---:|---:|
| A2 standard | 3.69% of a core | **1.49%** | 2.47x |
| A2 nano | 0.515% | **0.251%** | 2.00x |

which independently reproduces the PR's own table (2.43x and 2.01x) on different
audio, through a different harness.

Raspberry Pi 500, Cortex-A76, GCC 13:

| | `a2_fast` | planar | |
|---|---:|---:|---:|
| A2 standard | 10.7% of a core | **5.02%** | 2.13x |
| A2 nano | 2.56% | **0.87%** | 2.94x |

Bit-identical in every one of those runs — `max|diff|` exactly zero, not a
tolerance.

Since November 2026 the Pi 500 series also carries `t3k_embedded`, the generated
Cortex-A76 engines. Same machine, same capture, 64-frame blocks, GCC 15.2 on
Ubuntu 26.04:

| | `a2_fast` | `a2_planar` | `t3k_embedded` | |
|---|---:|---:|---:|---:|
| A2 standard | 10.69% | 4.94% | **4.07%** | 2.63x |
| A2 nano | 2.51% | 1.05% | **0.87%** | 2.89x |

`a2_fast` at 10.69% and `a2_planar` at 4.94% reproduce the GCC 13 / Ubuntu
24.04 numbers above (10.7% and 5.02%), which is the control that says the
compiler and OS upgrade did not fork the history — but the compiler is part of
the build configuration and Bencher's testbed dimension cannot carry it, so it
is recorded here. `t3k_embedded` is bit-identical to `a2_fast` on A2 nano and
136 dB below signal on A2 standard. [T3K-PATH.md](T3K-PATH.md) has the parity,
the flags and the comparison with the engine's own numbers.

The Pi's profile is not the Mac's. A2 nano wins far more there (2.94x against
2.00x) while A2 standard wins rather less (2.13x against 2.47x). Two different
machines, and only one of them was available to the person who wrote the
kernels.

The Pi is also a far quieter instrument than either Mac: spread across the
accepted samples was 0.04–0.17%, where the M2 routinely lands between 1% and 4%
and sometimes fails all five attempts. A dedicated machine with nothing else
running is worth more than a fast one.

## How many models at once

Every number above is one instance, alone. `core_percent` is a cost, and
`100 / core_percent` is the count that would fit if instances never interfered —
an upper bound, not a capacity. On a Cortex-A76 it is not a close one: an
A2-standard instance holds about 569 KiB, the core's L2 is 512 KiB and the four
cores share 2 MiB of L3, so one instance spills its L2 and three fill the shared
L3. The pedal's own D2 measurement says the same thing from the other side:
"first Full 6.6 % of a quantum, eighth 11.1 %".

`nam_multimodel` measures three things, in one process, against one in-RAM
capture and one in-RAM audio file, with the engine as the only variable:

- **capacity(k)** — `k` pinned cores, `n` instances each, every instance
  rendering the input block in turn, paced at the block deadline. `n` is
  bisected to the largest value whose every block finishes within the deadline
  (zero overruns). The headline is `k * n` and how it scales with `k`. The
  curve around the fit is reported so the marginal cost of the n-th instance is
  visible, not just the integer.
- **coexistence(w)** — the audible instance on its own core and `w` warm
  instances on the others, all paced. The audible instance's mean, p99 and max
  against running alone, the cost multiplier, and whether the warm ones keep
  up.
- **activation** — with the audible instance still playing, a warm core brings
  a model up cold (create + prewarm + catch up) and resident (catch up only).
  The time to ready, and the audible instance's p99/max during the burst.

The bar is deliberately different from the WaveNet protocol: no tightest-70 %
window, because the tail is the subject. A trial fits only when every block is
within its deadline. The cores are pinned and `SCHED_FIFO`-scheduled, and the
report records the **observed** affinity, policy and priority — a requested
pin that did not happen is an error, not a footnote. Parity against a solo
reference is part of every result: a capacity that rose because the model
stopped doing the work is a failure, not an improvement.

The counters are taken on a short **unpaced** pass after each paced window.
`nb::Counters` scales a count by `time_running / time_enabled`; bracketing a
paced window would divide every count by its duty cycle, not by multiplexing.
The pass has the same instances and runs immediately after the window, with
every worker's window ending on the same absolute deadline, so the passes
overlap.

Run it on the Pi through the render-core slice:

```bash
cmake -S . -B build-benchmark -DCMAKE_BUILD_TYPE=Release \
    -DNAMBENCH_BUILD_BENCHMARK=ON
cmake --build build-benchmark --target nam_multimodel --parallel 4

sudo pedal-rt ./build-benchmark/nam_multimodel \
    --model nam-files/Ampeg\ SVT\ -\ Gain\ 10\ Ultra\ Lo\ and\ Hi\ MD\ 421.nam \
    --audio audio-input/input.wav \
    --submodel widest --variants a2_fast,a2_planar,t3k_embedded \
    --timing-seconds 30 --counters default \
    --output benchmark-results/pi500-multimodel.json
```

The default CPU plan is the machine's **isolated** cores (`/sys/devices/system/cpu/isolated`,
`3,2` on piv), because those are the render cores. A FIFO worker on a housekeeping core
cannot be preempted by sshd, the network stack or systemd, so it does not measure the
machine — it makes it unreachable. The tool refuses `--priority 80` on a non-isolated CPU
and names the two ways forward: use the render cores, or measure the housekeeping ones
deliberately with `--priority 0`. The k=3,4 capacity points that need the housekeeping
cores are therefore a separate `--priority 0` diagnostic, labelled as such, not part of
the shipping series.

`--list-cpus` prints the online, affinity and isolated sets and the plan the
default would use, without measuring. A plain login on the Pi is confined to
CPUs 0-1 (`user.slice`'s `AllowedCPUs`), and `taskset -c 0-3` fails there; the
tool refuses to run with an affinity that excludes the requested CPUs and names
`sudo pedal-rt`, which is the only slice that may use the render cores. The same
applies to the older `--cpu-set 0-3` advice: from a login it cannot pin, so run
those measurements under `sudo pedal-rt` too.

`Scripts/track-benchmark.sh --multimodel` does the build, the measurement, the
Bencher Metric Format conversion and the upload, exactly as it does for the other
drivers. On the Pi, build as yourself and measure under the slice:

```bash
./Scripts/track-benchmark.sh --multimodel --check \
    --project nam-multimodel --branch main --hash "$(git rev-parse HEAD)"

sudo -n pedal-rt ./Scripts/track-benchmark.sh --multimodel --rt --no-build \
    --project nam-multimodel --testbed pi500 --branch main --hash <sha> \
    --submodels widest,narrowest --timing-seconds 30
```

The results go to a project of their own, `nam-multimodel`, because they are a
different subject measured the same way — the same reason impulse responses have
`nam-ir`. One benchmark per `(model, configuration, engine)`:
`a2_standard.2c/a2_planar` is two cores loaded, `a2_standard.w1/a2_planar` is one
warm neighbour, `a2_standard.cold/a2_planar` is a cold activation. The
configuration is in the model half so the existing plot grouping gives one chart
per configuration with the engines compared on it.

Bencher has no N axis: plots are date-time. The capacity curve is therefore a
family of series (`.1c` … `.4c`), each tracked over commits, and the curve
itself is read from the latest values and from
[`MULTIMODEL-PATH.md`](MULTIMODEL-PATH.md)'s table. The measures and their unit
commands are:

| measure | unit | what it is |
|---|---|---|
| `instances_per_core` | instances | the largest `n` whose every block fits |
| `instances_total` | instances | `k * n`, the box's capacity at that `k` |
| `core_percent_per_instance` | % of one core | the measured per-instance cost at the fit |
| `live_cost_multiplier` | x | audible cost with `w` warm, against solo |
| `live_p99_percent` | % of the block deadline | the audible p99, with warm and during activation |
| `ready_ms` | ms | cold or resident time to ready |

```bash
bencher measure update --units 'instances' nam-multimodel instances-per-core
bencher measure update --units 'instances' nam-multimodel instances-total
bencher measure update --units '% of one core' nam-multimodel core-percent-per-instance
bencher measure update --units 'x' nam-multimodel live-cost-multiplier
bencher measure update --units '% of the block deadline' nam-multimodel live-p99-percent
bencher measure update --units 'ms' nam-multimodel ready-ms
```

What it is not: a live render-path test. It is an offline, paced measurement of
CPU cost and deadline margin, like every other number here; the xrun rate and
the daemon's switch belong to namchain's soak. It copies one model, not a
pedal's bank of different ones, and it does not `mlockall` — the working-set
report says what it held. A warm-thread lag is a result, not a failure: the warm
work is allowed to fall a block behind.

## Impulse responses

A second subject, measured by the same protocol on the same machines:
impulse-response convolution, as Core does it. NeuralAmpModelerCore's `Linear`
model is a zero-latency convolver — a direct FIR head, which is what holds
latency at zero, and FFT convolution for the rest — and since Core 0.6 a
`.wav` IR loads as one.

`nam_ir_benchmark` measures one Core tree's `Linear` against another's, in one
process. The line-up is:

| Bencher name | what it is |
|---|---|
| `ir_<taps>/linear` | upstream Core, at the `upstream` pin. FFT in power-of-two tiers that grow along the IR |
| `ir_<taps>/linearplus` | the same commit with the FFT path replaced: uniform partitions, the multiplies spread across the callbacks between transforms |

Both choose direct or FFT convolution themselves, as they would in a plugin,
and both convolve directly up to 1024 taps, so at those lengths they run the
same code. `linearplus` is the proposal to Core; it was an AudioDSPTools branch
until the comparison in [IR-PATH.md](IR-PATH.md#against-nam-cores-linear-324)
showed Core already had the convolver to improve.

"Taps" is the IR's length in samples: at 48 kHz, 512 taps is about 11 ms of
impulse response and 8192 is 170 ms. The ladder stops at 8192 because that is
where AudioDSPTools truncates, so it is the longest IR the plugin's IR slot can
load today. Core itself does not truncate.

### Results

September 2026: `linear` at upstream `0b3d3c9` against `linearplus` at
`010a0e5`, 5 s of warm-up and 30 s timed per cell and implementation, every
point accepted on all three machines; a point rejected at first was rerun until
it passed. The Pi 500 and the i7 were pinned to CPU 3 with the `performance`
governor. [`ir-study/linearplus.html`](ir-study/linearplus.html) shows every
cell as `linearplus`'s p99 minus `linear`'s, in points of the deadline, drawn
from [`ir-study/data/linearplus-summary.json`](ir-study/data/linearplus-summary.json).

At 8192 taps, the 99th-percentile callback as a share of its deadline,
`linear` / `linearplus`:

| frames | deadline | M2 | Pi 500 | i7-4770HQ |
|---:|---:|---:|---:|---:|
| 16 | 333 µs | 5.75% / **3.23%** | 15.44% / **6.72%** | 19.14% / **6.20%** |
| 32 | 667 µs | 6.86% / **1.71%** | 16.70% / **3.56%** | 20.05% / **3.70%** |
| 64 | 1333 µs | 3.83% / **0.93%** | 8.70% / **1.97%** | 10.49% / **1.77%** |
| 128 | 2667 µs | 2.03% / **0.63%** | 4.69% / **1.19%** | 5.75% / **1.18%** |
| 256 | 5333 µs | 1.26% / **0.42%** | 2.98% / **0.79%** | 3.75% / **0.75%** |

- **Up to 1024 taps the two are the same.** Both convolve directly there, with
  the same code, and their p99s agree to within 0.05 points.
- **From 2048 taps `linearplus` is lower at every callback size on every
  machine**: by 0.3 to 5.2 points of p99 on the M2, 0.8 to 13.1 on the Pi 500
  and 1.3 to 16.3 on the i7, with a mean 46-58%, 52-57% and 68-73% lower.
- **At 16 frames the p99 flatters `linear`.** Its largest transform runs once
  every 2048 samples, which at 16-frame callbacks is fewer than 1% of them, so
  the 99th percentile misses it: on the Pi 500 its worst callback there took
  34.2% of the deadline against a p99 of 15.44%. `linearplus` transforms every
  512 samples and its worst was 7.7%.
- **Past 8192 taps** (1 to 60 s, in the same page and in
  [`ir-study/PR-LINEAR.md`](ir-study/PR-LINEAR.md)) `linear` misses deadlines on
  every machine and `linearplus` on none.

`Auto`'s threshold is upstream's, and was checked rather than inherited: forced
to FFT, `linearplus` has the lower mean from 513 taps, but at 16- and 32-frame
callbacks its transform callback costs more than direct convolution until well
past 1024 taps, on both machines.

**Beyond the ladder.** It stops where the plugin's IR slot does, but Core's
`Linear` also runs multi-second impulse responses. Measured separately with
Core's own `bench_linear` on the Pi 500 (the `linearplus` branch's
`tools/BENCHMARK_LINEAR.md` has the table), `linearplus` stays ahead on mean and
p99 up to 48,000 taps. Beyond that its worst callback stays bounded where
`linear`'s largest transforms overrun the deadline, but its mean grows with the
number of partitions: 1.2x `linear`'s at 240,000 taps, 2.8x at 1,200,000.


### The line-up

`--variants` sets it, baseline first: every other subject is checked against the
baseline's output before anything is timed, and compared with its time after.
The default is `linear,linearplus`. Three variants are built in:

| variant | built from |
|---|---|
| `linear` | `vendor/upstream`, Core's `Linear` |
| `linearplus` | `vendor/linearplus`, the fork's `linearplus` branch, cut from the same commit |
| `adt_upstream` | `vendor/adt-upstream`, AudioDSPTools' `ImpulseResponse`: the direct FIR the plugin's IR slot runs today |

A suffix forces a convolution — `linearplus:fft`, `linear:direct` — which is how
`Auto`'s threshold was chosen; left bare, a variant chooses for itself.
`adt_upstream` has one convolution only and refuses a suffix rather than
measuring direct convolution under an FFT label. Adding a variant is one more
Core tree in `vendor/`, one `nb_add_linear_library` line in `CMakeLists.txt` and
one entry in the driver's table.

Two FFT paths are not bit-identical to each other or to a direct convolution —
they are different orders of arithmetic. `linearplus` lands around 137 dB below
the signal against `linear`, which is checked as an accuracy floor before
anything is timed, and a point that fails it is not reported at all. Where both
convolve directly they are identical.

### Two measures

`core_percent` alone would be misleading here in a way it is not for the
WaveNet engines. Partitioned FFT convolution is bursty by construction: a whole
partition's transform lands in one callback, so the work is spread unevenly
across blocks in a way a direct convolution's never is. An implementation can
lower the average and raise the worst case, and a plugin that misses one
callback clicks however good its average was.

So the IR benchmark also reports **`block_p99_percent`**: the 99th-percentile
block, as a percentage of that block's own real-time budget. 100% is a callback
that used its entire deadline. The shim reads the clock at every block boundary,
so the per-block times and the total they are compared against come from the
same reads and cannot disagree, and the pooled blocks are exactly the blocks of
the passes the window accepted.

A p99 rather than a maximum. A maximum over a million blocks is a measurement of
the operating system — one preemption or one page fault and the number stops
being about the code. The maximum is in the JSON for diagnosis; the p99 is what
Bencher tracks.

### The impulse response is generated

There is no IR asset in this repository. What a convolution costs is set by how
many taps it has and not by what is in them — every implementation here touches
every tap of every block regardless of their values — so the shims generate one
(`Sources/Shim/nb_ir_generate.h`) from an integer LCG and a multiplicative
decay. No libm call, so every platform produces the same floats; no file, so
nothing can differ between two runs being compared; and nobody's cabinet
measurement is being redistributed. AudioDSPTools applies a fixed -18 dB to
whatever it loads and Core applies nothing, so the AudioDSPTools shim divides
that gain out first: all three convolve the same impulse response, and their
outputs can be compared sample for sample.

### Running one

```bash
Scripts/track-benchmark.sh --ir
```

or, without uploading:

```bash
cmake -S . -B build-benchmark -DCMAKE_BUILD_TYPE=Release -DNAMBENCH_BUILD_BENCHMARK=ON
cmake --build build-benchmark --target nam_ir_benchmark --parallel 4
Scripts/run-benchmark.sh --ir --build-dir build-benchmark \
    --taps 512,1024,2048,4096,8192 --blocks 16,32,64,128,256
```

`--variants` passes a line-up through, e.g. `--variants linear,linearplus,adt_upstream`.
`Scripts/ir-report.py` turns the reports into the page linked above, one table
per machine, and keeps a small summary it can be rebuilt from.

### A rejected point is a gap, not a number

An IR run is one independent series per length and variant. If the protocol
rejects one of them — the machine was too noisy to measure a pass to within
3% — that point is omitted from the upload, named on stderr with its reason, and
the others are uploaded. Its series gets a gap where a run that could not be
trusted would otherwise have left something that could not be trusted either.

This is deliberately *not* what the WaveNet run does. There the line-up is two
variants and what is wanted from it is the ratio between them, so half of it is
worth little and one rejection still refuses the whole upload.

Both refuse everything if the residency check says the clock moved during the
run. That is not one subject being hard to measure; it is every number in the
run describing a machine that was not one machine.

`--taps` sets the ladder (default `256,512,1024,2048,4096,8192`) and `--blocks`
the block sizes. Each block size gets its own report, because block size is not
part of a Bencher benchmark name and two of them in one upload would overwrite
each other; `--bmf` with more than one is refused up front rather than after
the measurement has been spent.

### Earlier: the AudioDSPTools branch

Until the move to Core, this benchmark measured AudioDSPTools `main` against
the `partitioned-ir` branch, which is the same convolver `linearplus` now puts
into Core. Those numbers are kept here because the decisions recorded in
[IR-PATH.md](IR-PATH.md) rest on them.

64-frame blocks, mono IR, all eighteen points accepted on every machine, with
the branch at `b505422`. `core%` is the average cost of keeping up with real
time; `p99` is the 99th-percentile block against its own deadline.

**M2 MacBook Air** (spread 0.3-2.0%)

| taps | ms of IR | shipping | | partitioned FFT | | |
|---:|---:|---:|---:|---:|---:|---:|
| | | core% | p99 | core% | p99 | |
| 256 | 5.3 | **0.087%** | 0.12% | 0.090% | 0.12% | 0.96x |
| 512 | 10.7 | 0.201% | 0.29% | **0.156%** | 0.36% | 1.29x |
| 1024 | 21.3 | 0.439% | 0.60% | **0.167%** | 0.36% | 2.63x |
| 2048 | 42.7 | 0.989% | 1.37% | **0.187%** | 0.35% | 5.30x |
| 4096 | 85.3 | 2.079% | 2.67% | **0.331%** | 0.97% | 6.29x |
| 8192 | 170.7 | 4.308% | 5.82% | **0.378%** | 0.99% | **11.39x** |

**Raspberry Pi 500, Cortex-A76** (spread 0.01-0.28%)

| taps | ms of IR | shipping | | partitioned FFT | | |
|---:|---:|---:|---:|---:|---:|---:|
| | | core% | p99 | core% | p99 | |
| 256 | 5.3 | **0.189%** | 0.20% | 0.196% | 0.21% | 0.97x |
| 512 | 10.7 | **0.355%** | 0.39% | 0.366% | 0.86% | 0.97x |
| 1024 | 21.3 | 0.688% | 0.73% | **0.387%** | 0.86% | 1.78x |
| 2048 | 42.7 | 1.359% | 1.50% | **0.432%** | 0.86% | 3.14x |
| 4096 | 85.3 | 2.720% | 2.88% | **0.627%** | 1.86% | 4.34x |
| 8192 | 170.7 | 6.645% | 6.91% | **0.712%** | 1.87% | **9.34x** |

The branch's own direct path, measured alongside and not shown above, is
bit-identical to upstream at every length on every machine, and within about
3% of it in time. The FFT path lands 136-138 dB below the signal.

At 8192 taps the FFT path is both cheaper on average *and* calmer in its worst
block everywhere. Below
that, the burstiness that `block_p99_percent` exists to catch is real: a
partition's transform lands in one callback, so the FFT path's
p99 is *worse* than shipping's at 512 taps on every machine, and at 1024 on the
Pi 500, even where its average is far better. Spreading the partition
multiplies across the quiet callbacks (`b505422`) roughly halved that spike on
the boards; see [IR-PATH.md](IR-PATH.md#spreading-the-multiplies-b505422).

**The 256-tap row is not measuring FFT.** At exactly 256 taps the whole impulse
response fits inside the direct head, so no transform runs and the subject is a
plain FIR — which is why it comes out bit-identical to upstream there, and
3-4% slower on every machine. The driver says so on the
line it prints, and the report said so. `Auto` never picks the
FFT path at this length: it sends only IRs above 512 taps there, and those
always have at least one partition. So this row is what forcing FFT on a short
IR costs, kept so the ladder starts in the same place on every machine.

**The crossover depends on the machine, and `Auto` is set for the boards.** On
the M2 FFT wins from just above 256 taps. On the Pi 500 it wins from
between 512 and 1024: at 512 taps it cost 10% more than direct, with a p99 about
two and a half times shipping's. So since `e2dc6bc` the branch's
`kAutoDirectMaxTaps` is 512, up from
256: `Auto` runs direct up to 512 taps and FFT above, giving up the M2's 1.25x at
that one length to stop the loss on the board where CPU is scarcest. The
tables force each path, so that change does not move any number in them. Since
`b505422` the picture at 512 has shifted: FFT now costs 3% more than direct on
the Pi 500, though its p99 is still worse, and the threshold has not been
revisited.

**Only half of each spectrum is multiplied.** Audio and impulse responses are
real, so every spectrum the FFT path forms is conjugate-symmetric: bin
`N - k` is the conjugate of bin `k`, and the real-output inverse transform
only reads bins `0..N/2`. Until `a09e360` the branch multiplied all `N` bins for
every partition anyway. Stopping at `N/2` changes no output bit and makes the
transform callback cheaper, which is why it shows most in the p99: at 8192
taps, 2.26% to 1.61% on the M2 and 4.48% to 3.22% on the Pi 500. No length got
slower on either machine.

[IR-PATH.md](IR-PATH.md) records the investigation around these numbers, and
the decisions it led to.

## AUv3 wrapper overhead

Everything above times the kernel alone. `NAMBenchAUHost` times the same
`a2_planar` kernel bare, as an in-process AU, and as an AUv3 extension in and
out of process, on macOS and on an iOS device. It is a one-off measurement and
is not tracked on Bencher: what it measures belongs to the OS more than to this
code. [AUV3-PATH.md](AUV3-PATH.md) has the results, the method and how to
rerun it. In short: the AU API costs about 0.1 µs per render call, and the
process boundary about 3 µs, fixed per call. Under a real IO thread (arm F) the
boundary costs 2–21 µs per cycle. The kernel runs no slower in the extension
than in the host. Nothing missed a deadline except standard at 32 frames on the
iPhone, where the IO thread itself sometimes woke about 1 ms late, in and out of
process alike. But the kernel itself runs 1.2–8× slower than the published
back-to-back numbers, because of the cores and clocks the IO thread gets.

## The planar gate

`a2_planar.h` defines `NAM_A2_PLANAR` wherever `__aarch64__` is defined, and on
32-bit ARM that also has `__ARM_NEON` and `__ARM_FEATURE_FMA`. The FMA half is
not belt-and-braces: without it Eigen computes `a2_fast`'s own 8-channel path
with non-fused `vmlaq_f32`, so the reference the kernels are compared against is
no longer the reference — which is the same trap the `-mfpu` note above
describes, reached from the other side.

Everywhere else the translation unit compiles to an object with no symbols and
the variant is plain `a2_fast` — which the driver reports honestly, and then
**refuses to run**, because measuring the reference against itself would land
within noise and read as the kernels achieving nothing:

```
error: the planar variant routed to a2_fast, not to the planar kernels.
```

The gate was `__APPLE__ && __aarch64__` when the kernels were first proposed,
and NAMBench carried a `NAMBENCH_FORCE_A2_PLANAR` option to open it. Both are
gone: the gate was widened on the evidence that option was added to collect.
Nothing needs forcing, and the Pi needs no special build.

`__aarch64__` specifically, rather than a spelling that would also catch MSVC's
`_M_ARM64`. That is the one part of the old gate worth keeping — MSVC at
`/fp:precise` does not contract `a*b+c` into an FMA, so the reference branch it
would be compared against computes something else and bit-identity would not
hold. clang-cl on ARM64 defines `__aarch64__` and is unaffected.

Conformance holds `a2_planar` to exact bit-identity with `a2_fast`, so the claim
keeps being tested rather than remembered — on Apple Silicon, on the Pi, and on
GitHub's free Linux arm64 runners under both GCC and Clang on every push.

The tile widths remain M2 measurements. They affect speed only, never output,
and the Cortex-A76's rather different profile suggests re-tuning them per part
would be worth someone's afternoon.

## Continuous tracking with Bencher

[`.github/workflows/benchmark.yml`](.github/workflows/benchmark.yml) runs on
`workflow_dispatch` only — these runners are somebody's laptop — with a global
`concurrency` group so two runs can never share a machine.

Each machine is its own Bencher testbed, so its history is only ever compared
with itself. An M2 and a Cortex-A76 are not two samples of one population.

One measure is reported per variant: **`core_percent`** — what a single NAM
instance costs, as a percentage of one CPU core, while keeping up with real-time
audio.

```
core_percent = (meanMs / 1000) / audioSeconds x 100
```

Real-time audio is constrained by how much work the CPU can do inside each
callback, so that fraction is the number worth tracking. The whole-file render
time it is derived from is not: the test file's length is arbitrary, so a
duration in milliseconds says as much about the signal as about the engine.
Dividing it out leaves a figure invariant to the length of the input and to the
sample rate.

Of one **core**, not of the whole CPU package. `process()` is single-threaded,
so an instance can never use more than one core; dividing by the core count
would give a smaller number that hides how close the audio thread is to its
deadline, and on a heterogeneous part like an M2 it would pretend four
efficiency cores are interchangeable with four performance cores. Keeping the
denominator at one core also keeps the useful inverse honest — `100 /
core_percent` is how many instances fit on one core, under ideal conditions with
no contention, no thermal limit and no headroom.

Two things it does not tell you. It is a mean, so it says nothing about whether a
block misses its deadline — that depends on the worst case, and the protocol
deliberately discards slow outliers as interference. And it is specific to the
block size the run used, since smaller blocks cost more per sample; the
converter warns if a run used anything other than 64 frames, because block size
is not part of the benchmark name.

`latency` and `throughput` were reported until this became the measure. They
were the same information in less useful forms — a render time that depended on
the test file, and a real-time factor that is exactly `100 / core_percent`. Both
were also being fed in the wrong units: Bencher's built-in `latency` is
nanoseconds and its `throughput` is operations per second, so the dashboard was
labelling milliseconds as nanoseconds.

### Hardware counters

`--counters default` brackets **each timed pass** with PMU counters and puts the
results in the report next to the timings; `--list-counters` prints what this
machine's PMU offers. This is not `perf stat`, and not only because Ubuntu ships
no perf binary for 32-bit ARM: `perf stat` counts a whole process, and most of
this process is model loading, wav decoding, parity rendering and warm-up. The
counters are reduced over the passes the tightest-70% window accepted, using the
same median, so they describe the same work `core_percent` does.

Two caveats the tool reports rather than hides. A PMU has a fixed number of
programmable counters — six on the Cortex-A17, and `--list-counters` probes for
the number — and asking for more makes the kernel time-slice them, so every
value becomes an estimate scaled up from part of each pass. And sysfs advertises
the generic architectural event set rather than what the core implements: on
Cortex-A17, `ld_retired` and `st_retired` open successfully and count nothing,
so `mem_access` is the substitute. An event that reads zero on every pass is
flagged as such.

Counters need `kernel.perf_event_paranoid` at 1 or lower. Where it is higher the
run continues without them and says why.

A variant that failed its agreement threshold is **omitted entirely**, never
reported as zero. `Scripts/bencher-report.py` refuses to emit an empty run for
the same reason: an empty result set uploads as "nothing regressed".

### What a series is

A benchmark name is `<model>/<kernel>` — `a2_standard/a2_planar`,
`a2_nano/a2_fast` — because Bencher gives a series exactly one free-text
dimension and there are two things to say with it. The machine is deliberately
not in the name: that is the *testbed* dimension, and keeping it separate is
what stops an M2's history being averaged with a Pi's.

So the four names are an independent series on every testbed. Both halves
are spelled the way the Core code path spells them, underscores and all, so a
label on the dashboard and a symbol in the source are the same word.

The IR benchmark keeps the same shape with the impulse-response length where
the model goes — `ir_8192/linearplus`. Length belongs in the name for
the same reason a submodel does: it is the independent variable of that
benchmark, and two lengths are no more comparable to each other than A2
standard is to A2 nano.

### Thresholds, plots, and `bencher-sync.py`

`bencher run` uploads metrics and nothing else. A chart has to be pinned before
anyone can see it, and a threshold has to exist before a regression can raise an
alert — and both are per-dimension, so the newest kernel or the newest machine
is otherwise the one thing nobody is watching.

[`Scripts/bencher-sync.py`](Scripts/bencher-sync.py) derives both from what is
in the project, and runs after every upload from both paths. It is idempotent
and it deletes nothing.

```bash
BENCHER_PROJECT=nambench Scripts/bencher-sync.py --dry-run
```

**Thresholds** — one per (branch, testbed, measure). That is the whole of
Bencher's threshold scope; it is not per benchmark, and does not need to be. One
model per machine is evaluated against each benchmark on that machine
separately, so a single t-test alerts on `a2_nano/a2_planar` regressing while
`a2_standard/a2_fast` holds. Per kernel, per model, per testbed — with one model
to maintain rather than twelve.

The model is a t-test over a rolling 64-sample window, with **both** boundaries
at 0.98 and nothing alerting until there are ten samples to compare against.
Slower is the regression anyone expects. The lower boundary catches the more
dangerous case: a result that is suddenly and impossibly *fast* usually means
the kernel stopped doing the work — a model that failed to load, a routing
change that fell through to a smaller path, a loop the compiler found dead — and
without it that arrives as a win and gets defended.

There are two measures, so two thresholds per testbed. `block_p99_percent` gets
the same t-test one boundary wider, at 0.99. A tail statistic drawn from
millions of blocks moves with a scheduling decision in a way a mean over the
same passes does not, and the protocol's window selection throws out a noisy
*pass* but cannot throw out a noisy block inside an accepted one. A threshold
that cries wolf gets muted, which is worse than not having one.

Thresholds are installed for every testbed as soon as it exists, rather than
being carried along by `bencher run --threshold-*`. Those flags come with
`--thresholds-reset`, so two upload paths differing by one argument take turns
redefining the model and the one that alerts is whichever ran last. That is why
neither the workflow nor `track-benchmark.sh` passes them any more, while both
still pass `--error-on-alert`.

**Plots** — one per (measure, testbed, model), carrying every kernel of that
model.

A pinned plot is a fixed list of UUIDs and cannot follow new data by itself,
which is the reason for the sync rather than a one-off. Grouping this way puts
`a2_fast` and `a2_planar` on one axis at one scale, which is the comparison this
project exists to make. Machines stay apart because the faster one would flatten
the other against the baseline, and `a2_standard` stays away from `a2_nano`
because they differ by roughly seven times. A `core_percent` plot draws the
error bars — the min and max of the accepted set, so you can see how noisy the
machine was before believing a step in the line. A `block_p99_percent` plot does
not: a percentile has no interval around it to draw, and the median below it and
the maximum above it are different statistics rather than uncertainty in this
one. No plot draws the boundary limits: Bencher marks those with a warning
triangle at every point, which reads as a problem when it is only where the
threshold sits.

A plot is recognised by its measure, testbed and model, not its title, so one
renamed on the dashboard keeps its name and is still updated in place. Indices
are one shared 0..64 space across every measure, which is why the sync assigns
them all in one pass and in a fixed measure order: sorting by name would have
put `block_p99_percent` ahead of `core_percent` and shifted every existing plot
by one the first time it ran.

Plots follow `main` only. They are project-wide and capped at 64, so a set per
branch would fill the dashboard with charts nobody asked for and nobody deletes;
branch data is still there to be plotted ad hoc. Thresholds do follow the
branch, so a run on one is still checked.

### By hand, without a runner

`Scripts/track-benchmark.sh` does everything the workflow does except the
runner: it picks the same driver and the same testbed name, so runs made this
way and runs made later by a self-hosted runner form **one continuous history**
rather than two forked ones. It measures this machine.

```bash
export BENCHER_API_KEY="$(op read 'op://Developer/f2x4p5ymikp25e4hlocah2zexe/credential')"
export BENCHER_PROJECT=nambench
```

Or put them in a **`.env` beside the checkout**, which is what the machines that
upload regularly do — the Pi is driven over ssh, and an export forgotten in a
non-interactive shell used to be discovered at the end of a ten-minute
measurement rather than the start of one:

```
BENCHER_API_KEY=bencher_user_...
BENCHER_PROJECT=nambench
```

Both `track-benchmark.sh` and `bencher-sync.py` read it, from the working
directory and from the checkout. It is parsed rather than sourced, and only
`BENCHER_*` is taken from it: sourcing runs whatever is in the file as shell,
and a stray `PATH` or `LD_PRELOAD` left in a file nobody reads any more would
not fail here, it would quietly produce a number. Anything already exported
wins. `.env` is gitignored.

### Check before you measure

```bash
./Scripts/track-benchmark.sh --check
```

Resolves the testbed, the branch and the credential, then makes one real read
against the Bencher API — `bencher project view` — and stops. Measures nothing,
uploads nothing.

```
==> detected testbed: pi500
==> bencher: nambench readable (public)
==> check passed
  testbed  pi500
  project  nambench
  branch   main @ 75660a59201d
  key      /home/rik/NAMBench/.env
  driver   nam_benchmark (portable)
```

A normal run does the same check first, before the build. A run is minutes of a
machine held deliberately quiet, and an expired key, a renamed project or a
missing CLI found at the upload throws all of it away; one GET beforehand costs
nothing. `.github/workflows/benchmark.yml` checks the same way, before its
build, for the same reason. `--dry-run` skips it — that is the one mode meant to
work with no credential at all.

The CLI installs itself into `~/.cargo/bin`, which a non-interactive ssh shell
does not have on `PATH`. The script appends that directory if `bencher` is not
otherwise found — appended, never prepended, because putting a cargo bin
directory ahead of the system one could substitute a different compiler into the
build of the thing being timed.

**`BENCHER_API_KEY`, not `BENCHER_API_TOKEN`.** The CLI reserves `--token` for
JWTs and refuses an API key given to it:

```
error: invalid value (redacted) for '--token <TOKEN>': You supplied a Bencher
API key to `--token`/`BENCHER_API_TOKEN`. Use `--key`/`BENCHER_API_KEY` instead.
```

The script accepts either variable and translates, but it also *unsets* the old
one before calling `bencher` — the CLI reads that variable itself, so a stale
`BENCHER_API_TOKEN` still exported in your shell would sink the run whatever
flag the script passed.

Then, on the M2 Air:

```bash
./Scripts/track-benchmark.sh
```

and on the Pi:

```bash
ssh piv "cd ~/NAMBench && ./Scripts/track-benchmark.sh --cpu-set 0-3 \
    --branch '$(git rev-parse --abbrev-ref HEAD)' \
    --hash '$(git rev-parse HEAD)'"
```

No `BENCHER_API_KEY` and no `PATH` here any more: the key comes from the Pi's own
`.env`, and the script finds `~/.cargo/bin` itself. Passing the key through an
ssh command line put it in the process table of both machines for the duration
of the run, which was the one thing everything else about it was arranged to
avoid. Check first, from here:

```bash
ssh piv "cd ~/NAMBench && ./Scripts/track-benchmark.sh --check"
```

**Pass `--branch` and `--hash` on the Pi.** Its copy is rsync'd without `.git`,
so it cannot read either, and would otherwise record against `main` with no
commit — while the laptop records against whatever branch it is really on. The
two machines' results would then sit in different Bencher branches and stop
being comparable, which is the one thing this arrangement exists to prevent. The
script warns when it has to guess.

The script works out which machine it is on — `m2-air`, `m1-air`, `pi500`,
`i5-9500t`, `i7-4770HQ-vbox` — and refuses to guess if it cannot. That matters
more than it looks: a wrong testbed name is not an error, because Bencher
creates testbeds on demand, so it quietly starts a *second* history for one
machine. `i5-9500t` is the bare-metal part. `i7-4770HQ-vbox` is that CPU when
systemd reports VirtualBox.

Useful flags:

| | |
|---|---|
| `--check` | check this machine can reach Bencher, then stop |
| `--dry-run` | measure and convert, print the BMF, upload nothing |
| `--fail-on-alert` | exit non-zero when Bencher raises one |
| `--no-sync` | skip the threshold and plot sync after uploading |
| `--submodel narrowest` | measure the 3-channel path instead |
| `--timing-seconds N` | shorter window while you are setting things up |

Run `--dry-run` first. It exercises the whole path bar the upload.

There is no `--thresholds` flag any more, and nothing to remember to add once a
machine has a history: the sync installs the model straight away, and its
minimum sample size of ten means it sits inert until there are ten runs for the
t-test to describe.

**Commit before recording anything you care about.** A result is attributed to a
commit, and the script warns if the working tree does not match it — an
attribution that is wrong survives in the history long after the working copy is
gone.

The token is read into the process environment and never passed as an argument:
process arguments are readable by every other process on the machine for as long
as the command runs. Set `BENCHER_OP_REF` to the `op://` reference instead of
exporting the key, and the script will read it from 1Password itself.

### Setup, once

The Bencher CLI is needed on each machine:

```bash
curl --proto '=https' --tlsv1.2 -sSfL https://bencher.dev/download/install-cli.sh | sh
```

It installs to `~/.cargo/bin`, which is not on a non-interactive ssh session's
PATH — hence the explicit `PATH=` in the Pi command above.

The project slug is whatever you want; `bencher run` creates the project if it
does not exist. To use one that already does:

```bash
bencher organization list --format json | jq -r '.[].slug'
bencher project list --format json | jq -r '.[].slug'
```

### For the GitHub workflow

The API key is yours to install — I have not touched it, and it should not
pass through a terminal, a file in the repo, or a chat window. With the
1Password CLI, it never becomes visible at all:

```bash
op read "op://Developer/f2x4p5ymikp25e4hlocah2zexe/credential" | gh secret set BENCHER_API_KEY --repo pedal-science/NAMBench
```

If the field is not called `credential`, this lists the item's fields without
printing their values:

```bash
op item get f2x4p5ymikp25e4hlocah2zexe --vault y6stxkiynyni73l5xoygigzswi --format json | jq '.fields[].label'
```

Once the first upload has created the measure, give it units — Bencher will
otherwise label the axis with nothing, and the whole point of the name is that
nobody reads it as a share of the whole chip:

```bash
bencher measure update --units '% of one core' "$BENCHER_PROJECT" core-percent
```

Then the project slug, which is not a secret:

```bash
gh variable set BENCHER_PROJECT --repo pedal-science/NAMBench --body "your-bencher-project-slug"
```

For running by hand on the Pi, put it in the environment rather than in a file:

```bash
export BENCHER_API_KEY="$(op read 'op://Developer/f2x4p5ymikp25e4hlocah2zexe/credential')"
```

### Registering a runner

On each machine, from **Settings → Actions → Runners → New self-hosted runner**
in the repository, following GitHub's generated commands. When it asks for
labels, add the one this workflow expects — `nambench-m2air`, `nambench-m1air`
or `nambench-pi500` — alongside the defaults it fills in for you.

The Pi wants two more things:

```bash
sudo apt-get install -y cmake util-linux
```

and passwordless sudo for the governor, which it already has. Without it,
`run-benchmark.sh` refuses to run rather than producing a biased number.

The armhf cross toolchain is only needed to build the ARMv7 conformance arm,
which runs under qemu in CI:

```bash
sudo apt-get install -y g++-arm-linux-gnueabihf
```

Install the runner as a service so it survives a reboot:

```bash
sudo ./svc.sh install && sudo ./svc.sh start
```

## What is not automated yet

**The iPhones.** An iOS *device* build needs a development team and signing, and
the results come back through the app's Documents directory rather than stdout.
The `NAMBench` app already writes the same report format and already exposes it
via the Files app, so the path is: run the app on the device, retrieve the JSON,
then

```bash
python3 Scripts/bencher-report.py <report>.json --output bmf.json
bencher run --project "$BENCHER_PROJECT" --testbed iphone-17 --adapter json --file bmf.json
```

which puts a hand-collected iPhone run into the same history as the automated
ones. Automating it needs a Mac runner driving `xcodebuild test` against a
tethered device, which is a bigger piece of work than the rest of this document
combined.

**Android.** Cross-compiles today (see CONFORMANCE.md) but is not measured.
`nam_benchmark` is a static command-line binary, so `adb push` and run works on a
rooted device with locked clocks; on an unrooted one the clocks are not yours to
control and the numbers would not be worth keeping.

**The 2015 Intel MacBook Pro.** Deliberately left alone. The planar kernels
gate on AArch64 (and on 32-bit ARM with NEON and FMA), so an Intel Mac can only
measure `a2_fast` against the generic engine — which CI already does, on
x86_64, for free, without touching a machine that has music-production work on
it.
