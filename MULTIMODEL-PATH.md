# MULTIMODEL-PATH

30 November 2026. I measured this on `piv`, a Raspberry Pi 500 with a Cortex-A76.
The runs are pinned to `6b93cab`, except the A2-nano one-core re-run, which is the
tree at `3a3ec7b`; Bencher recorded that one as the earlier, unre-signed
`3e916a7`, which has the same tree and is kept as the tag `unsigned-3e916a7`.
The series are published under
[nam-multimodel](https://bencher.dev/perf/nam-multimodel) on testbed `pi500`.

## Introduction

`nam_multimodel` is the NAMBench driver that answers a different question from
the rest of the suite: how many models the machine can keep running at once, not
what one model costs. The published NAMBench numbers measure one instance alone,
so they don't answer that. A rig has several chains, a warm set renders beside
the audible one, and a footswitch brings another model in at short notice, so the
pedal needs the multi-model answer. `100 / core_percent` is the count that would
fit if instances never interfered, so it's an upper bound rather than a capacity.

The cache size is why the upper bound and the capacity diverge. A Core
A2-standard instance holds 507–524 KiB; the Cortex-A76 has 512 KiB of L2 per
core and 2 MiB of L3 shared by all four cores. One instance is already at the
edge of its L2, and four fill the shared L3. On the A2 nano the instance is
119–192 KiB, so the working set matters less, and the nano fits more instances
per core.

The driver measures the capacity directly, along with two related costs: what
keeping a model warm does to the one you're hearing and what bringing one up at
short notice costs it.

## Method

The benchmark runs in one process, using one in-RAM capture and
`audio-input/input.wav`, with the engine as the only variable.

- In `capacity(k)`, I load `k` pinned cores with `n` instances each. Every
  instance renders the input block in turn, paced to the 1333.33 µs deadline
  that 64 frames at 48 kHz gives. I bisect `n` to the largest value where every
  block in a 30 s window finishes within its deadline, which is D7's
  zero-overrun bar. A 3 s probe ladder finds the cliff first, the 30 s window
  confirms the fit, and I report the curve around the fit at probe length so you
  can see what the nth instance costs.
- In `coexistence(w)`, the audible instance runs on its own core with `w` warm
  instances on the others, all paced. I compare the audible mean, p99 and max
  with the solo run and report the cost multiplier and whether the warm
  instances keep up.
- In `activation`, I run cold and resident bursts while the audible instance
  plays. Cold means `create`, a 100 ms prewarm with zeros and a 50 ms catch-up;
  resident means the catch-up alone. I report the time to ready and the audible
  p99 and max during each burst.

I pin the threads and run them at `SCHED_FIFO` 80 in `pedal-rt.slice`. I recorded
what I observed (`sched_getcpu`, `sched_getscheduler`, affinity, cgroup), not
what I asked for. The default CPU plan is the kernel's isolated cores (`3,2`
on piv). A FIFO worker on a housekeeping core starves sshd and the network, so
the tool refuses it, and the 3- and 4-core points aren't in this series.

The counters come from a short unpaced pass after each paced window.
`nb::Counters` scales by `time_running / time_enabled`, and the sleeps in a paced
window would turn that into a duty cycle. I check parity against the solo
reference for every published point.

I made one measurement for the widest run and one for the first nano run. The
nano's one-core capacity needed a second run after I fixed the confirmation
clause, which had reported zeros when the probe ladder reached its top. That
series is at the tree of `3a3ec7b` (uploaded as `3e916a7`); the rest are at
`6b93cab`.

## Capacity on the A2 standard

I reproduced the published solo costs to within 3 %: `a2_fast` 10.70 %,
`a2_planar` 5.05 % and `t3k_embedded` 4.19 % of one core. The capacity is in the
table below.

| engine | instance | solo | 100 / solo | fit n, 1 core | total | per instance at fit | p99 / max | fit n, 2 cores | total | per instance | p99 / max | 2-core / 1-core total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `a2_fast` | 523.9 KiB | 10.70 % | 9.3 | 6 | 6 | 11.51 % | 73.4 / 90.6 % | 5 | 10 | 12.38 % | 72.1 / 87.4 % | 1.67× |
| `a2_planar` | 507.2 KiB | 5.05 % | 19.8 | 7 | 7 | 7.89 % | 70.1 / 99.1 % | 4 | 8 | 8.14 % | 47.8 / 80.7 % | 1.14× |
| `t3k_embedded` | 341.4 KiB | 4.19 % | 23.9 | 6 | 6 | 5.51 % | 42.8 / 69.8 % | 5 | 10 | 7.61 % | 45.8 / 78.1 % | 1.67× |

The `max` column is the worst block in the accepted 30 s window. With the 3 s
probes, the cliff is one or two above the confirmed fit: on one `a2_fast` core,
n=8 reaches 99.5 % with 18 overruns; for `a2_planar`, n=9 reaches 105.6 % with
48. Under the strict 30 s bar, the fit is the last n whose tail still fits.

- The 100 / solo bound is an overestimate, and the gap grows with the
  engine's solo speed. `a2_planar` is 2.1× faster alone but fits 7 instances per
  core against 6 for `a2_fast`, a 17 % gain rather than a doubling. Its
  per-instance cost at the fit is 1.56× its solo cost, while `a2_fast`'s is
  1.08×. It issues fewer instructions and makes fewer memory accesses per block,
  but more of them miss the caches; at the fit `a2_planar` streams the same
  working set faster and the misses cost more.
- A second core adds much less than one core's worth. The two-core totals are
  10, 8 and 10 against 6, 7 and 6 at one core. `a2_planar` gains one instance
  from the second core; `a2_fast` and `t3k_embedded` gain four. The `a2_planar`
  two-core total is the worst of the three despite its best solo number, because
  its fewer instructions come with more L1 and L2 refills and both cores share
  the L3 and DRAM.
- The smallest instance does best at two cores. `t3k_embedded` at 341 KiB
  matches `a2_fast`'s one-core capacity of 6 at half the per-instance cost, and
  it keeps 10 at two cores at 7.61 % each, the lowest per-instance cost of the
  three. The second core is competing for the same L3 and DRAM, so the engine
  with the smallest state keeps the most instances.

### Cache counters

I took the counters on the unpaced pass at the fit, per instance per 64-frame
block. The scaling is 1.0, so nothing is multiplexed.

| engine | cores | n | cycles | instructions | IPC | L1D refills | L2D refills | mem accesses |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `a2_fast` | 1 | 6 | 364,982 | 860,970 | 2.36 | 2,450 | 1,454 | 265,815 |
| `a2_fast` | 2 | 5 | 394,541 | 860,931 | 2.18 | 2,554 | 1,539 | 265,838 |
| `a2_planar` | 1 | 7 | 246,551 | 340,608 | 1.38 | 3,439 | 2,362 | 103,497 |
| `a2_planar` | 2 | 4 | 242,529 | 340,610 | 1.40 | 3,438 | 2,147 | 103,518 |
| `t3k_embedded` | 1 | 6 | 165,550 | 331,210 | 2.00 | 3,386 | 2,666 | 91,482 |
| `t3k_embedded` | 2 | 5 | 218,420 | 331,211 | 1.52 | 3,397 | 2,553 | 91,519 |

The planar kernel issues 2.5× fewer instructions per block than `a2_fast` and
still needs 246k cycles at its fit, at 1.4 IPC and with 62 % more L2 refills than
`a2_fast`'s fit. That extra cycle count is most of the difference between its
solo cost and its per-instance cost at the fit. `t3k_embedded` issues about the
same instruction count as `a2_planar` and needs two thirds of the cycles; its
kernel handles the misses better, and its smaller state produces fewer of them.

I can't tell from these counters whether the refills go to L2, L3 or DRAM. The
`a2_planar` and `a2_fast` fits are at different n, so their rows aren't a
like-for-like comparison either; I use the curve and the 3 s probes to compare
the kernels at a common n.

## Capacity on the A2 nano

The nano's solo costs are `a2_fast` 2.51 %, `a2_planar` 1.05 % and
`t3k_embedded` 0.88 % of one core. Its instance is 119–192 KiB, so the mean cost
is far below the deadline and the fit becomes tail-limited rather than
cost-limited: the p99 at the fit is only 21–67 % of the deadline, and one late
block in the 30 s window rejects the next n. The fit is the safe zero-overrun
count rather than the mean-cost capacity; you can read the mean headroom from
the p99 at the fit.

| engine | instance | solo | 100 / solo | fit n, 1 core | total | per instance | p99 / max | fit n, 2 cores | total | per instance | p99 / max | 2-core / 1-core total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `a2_fast` | 191.8 KiB | 2.51 % | 39.9 | 19 | 19 | 3.18 % | 67.3 / 99.1 % | 13 | 26 | 4.17 % | 67.8 / 99.3 % | 1.37× |
| `a2_planar` | 185.4 KiB | 1.05 % | 95.0 | 12 | 12 | 1.33 % | 21.1 / 57.8 % | 11 | 22 | 2.62 % | 60.9 / 94.2 % | 1.83× |
| `t3k_embedded` | 118.9 KiB | 0.88 % | 114.0 | 16 | 16 | 1.14 % | 34.4 / 75.8 % | 17 | 34 | 2.41 % | 53.9 / 97.7 % | 2.13× |

The two-core totals are 26, 22 and 34, which is 1.4×, 1.8× and 2.1× the one-core
totals. `a2_planar`'s one-core fit of 12 with a 21 % p99 is the clearest case:
looking only at the mean suggests many more would fit; under the strict bar, the
fit is 12 because of the tail. `t3k_embedded` has the best two-core total, 34
instances on the two render cores at 2.41 % each.

The nano counters at the fits are in the table below.

| engine | cores | n | cycles | instructions | IPC | L2D refills |
|---|---:|---:|---:|---:|---:|---:|
| `a2_fast` | 1 | 19 | 100,326 | 147,644 | 1.47 | 540 |
| `a2_planar` | 1 | 12 | 40,501 | 73,226 | 1.81 | 648 |
| `t3k_embedded` | 1 | 16 | 33,333 | 71,369 | 2.14 | 843 |

## Coexistence

I ran one warm instance on the other render core while the audible instance
played on its own.

| engine | A2 standard multiplier | audible p99 | warm lag | A2 nano multiplier | audible p99 | warm lag |
|---|---:|---:|---:|---:|---:|---:|
| `a2_fast` | 1.013 | 11.49 % | 1 block | 1.003 | 2.63 % | 0 |
| `a2_planar` | 1.037 | 6.73 % | 1 block | 1.007 | 1.26 % | 0 |
| `t3k_embedded` | 1.018 | 5.25 % | 0 | 0.998 | 1.01 % | 0 |

One warm model on the other core costs the audible one 1–4 % on the A2 standard
and under 1 % on the nano. There were no overruns, and the warm thread fell at
most one block behind.

The pedal's vip table uses 1.25 for one warm document and 1.4 for two. That
measures a warm rig, including its input publication and its IR, on a board with
one faster engine, so the numbers aren't directly comparable. You can run
this benchmark for a given engine and board to get the factor the cost table's
coexistence rows need.

## Activation

I ran five cold and five resident bursts during a 15 s audible run, on the other
render core.

| engine | A2 standard cold | resident | audible p99 during | A2 nano cold | resident | audible p99 during |
|---|---:|---:|---:|---:|---:|---:|
| `a2_fast` | 22.1 ms | 5.4 ms | 11.10 % (11.38 % baseline) | 9.66 ms | 1.27 ms | 2.76 % (2.62 %) |
| `a2_planar` | 13.5 ms | 2.5 ms | 5.88 % (6.13 %) | 7.50 ms | 0.53 ms | 1.46 % (1.26 %) |
| `t3k_embedded` | 12.1 ms | 2.0 ms | 5.17 % (4.94 %) | 7.12 ms | 0.44 ms | 1.15 % (1.01 %) |

Both paths are well inside D10's 50 ms on this board, and the audible p99 during
the burst stays at its baseline. The allocation and the replay on the other core
don't move the audible core's tail. The cold path is mostly `create` and the
100 ms zero prewarm; the resident path is the 50 ms catch-up.

## Bencher project

The results are in `nam-multimodel`, a project of its own because this is a
different subject measured the same way; impulse responses have `nam-ir` for the
same reason. I published three runs:

- [A2 standard](https://bencher.dev/perf/nam-multimodel/reports/01a22ce2-f940-714c-967d-cba2f82b0a5f)
- [A2 nano](https://bencher.dev/perf/nam-multimodel/reports/01a22cf6-f2ec-727a-9bbd-6f4e5c91f9e3)
- [Nano one-core re-run](https://bencher.dev/perf/nam-multimodel/reports/01a22d07-ce17-74e6-8893-fe9e68f5569e)

Benchmarks are named `<model>.<configuration>/<engine>`, for example
`a2_standard.1c/a2_planar`, `a2_standard.2c/a2_planar`,
`a2_standard.w1/a2_planar`, `a2_standard.cold/a2_planar` and
`a2_standard.resident/a2_planar`; the nano uses the same names with `a2_nano`.

The project has six measures:

| measure | unit |
|---|---|
| `instances_per_core` | instances |
| `instances_total` | instances |
| `core_percent_per_instance` | % of one core |
| `live_cost_multiplier` | x |
| `live_p99_percent` | % of the block deadline |
| `ready_ms` | ms |

Their units are set on the project, and the project's t-test thresholds are
installed per measure, so each configuration is watched on its own rather than
averaged.

Bencher has no N axis, and plots are date-time. The capacity curve is a family of
series (`.1c`, `.2c` and so on), each a regression signal over commits; you read
the curve from the latest values and the table in this report. The plots are
grouped by configuration, with the engines compared on each, so
`pi500 : a2_standard.2c` is the two-core capacity for the three engines.

`Scripts/bencher-sync.py --multimodel` owns the thresholds and plots. It's
idempotent, so it's safe to run after every upload.

## Implications for the pedal

- The cost table's `n` should be the strict fit, not `100 / core_percent`. On
  this board the A2 standard fits 6–7 per core and 8–10 across the two render
  cores; the nano fits 12–19 per core and 22–34 across two. The 0.8 headroom is
  a further reduction.
- The planar kernel's lower solo cost doesn't produce a proportional capacity.
  It's the right engine for one model, but it isn't obviously right for a dense
  rig on this board: at two cores the generated A76 `t3k_embedded` engines hold
  more A2-standard instances (10 against 8) at a lower per-instance cost.
- A warm model is cheap on this board: 1–4 % on the audible A2-standard instance
  and under 1 % on the nano. That doesn't contradict the pedal's 1.25, because
  the benchmark measures a narrower thing; the method is the part to repeat.
- Activation is well inside D10's budget across the two submodels: 7–22 ms cold
  and 0.4–5.4 ms resident, with no audible tail cost.

## Limitations

- Every instance is a copy of the same capture. A real rig's chains are different
  models with their own footprints; the instance sizes and the counter rates are
  the transferable part.
- The strict bar is conservative, and on the nano it's tail-limited. If one
  block in the 30 s window goes over the line, I reject an n that would
  otherwise fit. You can read the mean headroom from the p99 at the fit, and the
  fit is the safe count. A repeat run would move the nano's one-core fit by a
  few n; the widest fits are cost-limited and more stable.
- This series uses two render cores, not four. piv's kernel reserves 2-3 and
  confines the login to 0-1; a FIFO worker on 0-1 starves the network, and it
  wedged the board on the first attempt. The 3- and 4-core points would need
  `--priority 0`, which is a different policy, so they aren't part of this series.
  The same method can run on vip's three-render-core layout.
- This is an offline, paced measurement. There's no ALSA, no xrun and no daemon;
  the live deadline check is namchain's soak. The activation time excludes file
  I/O, since the bytes are in RAM, and it excludes the crossfade.
- I measured on one board, one clock, one capture and one block size. The clock
  held 2.4 GHz (2,400,000 kHz min and max) at 32.5 to 35.3 °C, with 64 frames at
  48 kHz. Other blocks and boards need their own runs.
- I uploaded the widest and first nano runs before the p50 reduction fix, so
  their `blockP50Us` is zero. The p99 and max are the reported distribution.

## Reproducing

Run these from `piv` as your normal user. The synced tree there has no `.git`, so
name the commit you built.

```bash
# check the project and key
./Scripts/track-benchmark.sh --multimodel --check \
    --project nam-multimodel --branch main --hash 3a3ec7b

# the A2 standard run (the default CPU plan is the isolated 3,2)
sudo -n pedal-rt ./Scripts/track-benchmark.sh --multimodel --rt --no-build \
    --project nam-multimodel --testbed pi500 --branch main --hash 6b93cab \
    --submodels widest --timing-seconds 30 -- --counters default

# the A2 nano run and the one-core re-run with the confirmation fix
sudo -n pedal-rt ./Scripts/track-benchmark.sh --multimodel --rt --no-build \
    --project nam-multimodel --testbed pi500 --branch main --hash 6b93cab \
    --submodels narrowest --timing-seconds 30 -- --counters default
sudo -n pedal-rt ./Scripts/track-benchmark.sh --multimodel --rt --no-build \
    --project nam-multimodel --testbed pi500 --branch main --hash 3a3ec7b \
    --submodels narrowest --timing-seconds 30 -- \
    --cpus 3 --only capacity --counters default
```

The reports are `benchmark-results/piv-20261130T141921Z-multimodel-widest.json`,
`benchmark-results/piv-20261130T143750Z-multimodel-narrowest.json` and
`benchmark-results/piv-20261130T150031Z-multimodel-narrowest.json`, with the
three matching `track-pi500-*.bmf.json` uploads. The directory is gitignored, so
the files stay local and on piv; Bencher holds the durable record.
[BENCHMARKING.md](BENCHMARKING.md) has the protocol and the run instructions.

I re-signed `3e916a7` and `54a36be` after the fact. The old objects are tagged
`unsigned-3e916a7` and `unsigned-54a36be`, and the trees are unchanged.
