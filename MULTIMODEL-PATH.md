# MULTIMODEL-PATH

**Written:** 2026-11-30. The numbers are from `piv` (Raspberry Pi 500, Cortex-A76),
from the tree of `3a3ec7b` for the A2-nano one-core re-run and `6b93cab` for
everything else. The Bencher nano one-core run was uploaded from the earlier,
unre-signed `3e916a7`, which has the same tree and is kept as the tag
`unsigned-3e916a7`; `3a3ec7b` is the signed commit of that tree. The old doc
commit (`54a36be`) is kept as `unsigned-54a36be` for the same reason.
The published series are
[nam-multimodel](https://bencher.dev/perf/nam-multimodel), on testbed `pi500`.

## The question

The published numbers are one instance, alone. `core_percent` is a cost, and
`100 / core_percent` is how many would fit if instances never interfered — an
upper bound, not a capacity. The pedal does not run one model either: a rig has
several chains, a warm set renders beside the audible one, and a footswitch
brings another model in at short notice. The question is how many *actually*
fit, what keeping them warm costs the one being heard, and what an activation
costs it.

The cache says the bound is not close. On the A2 standard the two Core engines'
instances hold 507–524 KiB and the generated A76 engine's 341 KiB; the
Cortex-A76's L2 is 512 KiB per core and its L3 is 2 MiB shared by all four
cores. One instance is already at the edge of its own L2, and four are at the
shared L3 (a2_fast's four just over, a2_planar's just under). On the A2 nano the
instance is 119–192 KiB, so the working set is not the binding constraint in the
same way — and the results below say so.

## The method

`Tools/nam_multimodel.cpp` runs in one process, against one in-RAM capture and
`audio-input/input.wav`, with the engine as the only variable. Three
experiments:

- **capacity(k)** — `k` cores, `n` instances each, every instance rendering the
  input block in turn, paced to the 1333.33 µs (64-frame, 48 kHz) deadline. `n`
  is bisected to the largest value whose **every block** finishes within its
  deadline over the full 30 s window — D7's bar, zero overruns. A short 3 s
  probe ladder locates the cliff, the 30 s window confirms the fit, and the
  curve around the fit is reported at probe length so the marginal cost of the
  n-th instance is visible.
- **coexistence(w)** — the audible instance on its own core and `w` warm
  instances on the others, all paced. The audible mean/p99/max against running
  alone, the cost multiplier, and whether the warm ones keep up.
- **activation** — with the audible instance still playing, a warm core brings
  a model up cold (`create` + 100 ms prewarm with zeros + 50 ms catch-up) and
  resident (the 50 ms catch-up); the time to ready and the audible instance's
  p99/max during each burst.

The cores are pinned and `SCHED_FIFO` 80 in `pedal-rt.slice`; the report records
what was **observed** (`sched_getcpu`, `sched_getscheduler`, affinity, cgroup),
not what was asked for. The default CPU plan is the kernel's isolated cores
(`3,2` on piv) — a FIFO worker on a housekeeping core would starve sshd and the
network, so the tool refuses it and the 3/4-core points are not in this series.

The counters come from a short unpaced pass after each paced window, not from
the window itself: `nb::Counters` scales by `time_running / time_enabled`, and a
paced window's sleeps would turn that into a duty cycle. Parity against the solo
reference is checked for every published point.

The widest run and the first nano run are one measurement each; the nano's
one-core capacity was re-run after the confirmation clause was fixed (it had
reported zeros when the probe ladder reached its top), so that one series is at
the tree of `3a3ec7b` (uploaded as `3e916a7`) and the rest at `6b93cab`.

## A2 standard (8 channels)

Reference, one instance alone on one core: `a2_fast` 10.70 %, `a2_planar`
5.05 %, `t3k_embedded` 4.19 % of one core — the published `core_percent`
numbers, reproduced by the new harness to within 2 %.

| engine | instance | solo | 100 / solo | fit n, 1 core | total | per instance at fit | p99 / max | fit n, 2 cores | total | per instance | p99 / max | total₂ / total₁ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `a2_fast` | 523.9 KiB | 10.70 % | 9.3 | **6** | 6 | 11.51 % | 73.4 / 90.6 % | **5** | 10 | 12.38 % | 72.1 / 87.4 % | 1.67× |
| `a2_planar` | 507.2 KiB | 5.05 % | 19.8 | **7** | 7 | 7.89 % | 70.1 / 99.1 % | **4** | 8 | 8.14 % | 47.8 / 80.7 % | 1.14× |
| `t3k_embedded` | 341.4 KiB | 4.19 % | 23.9 | **6** | 6 | 5.51 % | 42.8 / 69.8 % | **5** | 10 | 7.61 % | 45.8 / 78.1 % | 1.67× |

The fit's `max` is the worst block in the accepted 30 s window. The curve around
the fit (3 s probes) puts the cliff at one or two above the confirmed fit: for
`a2_fast` one core, n=8 is 99.5 % with 18 overruns; for `a2_planar`, n=9 is
105.6 % with 48. The strict 30 s bar takes the last n whose tail still fits.

What it says:

- **The 100 / solo bound is not the capacity.** `a2_planar` is 2.1× faster than
  `a2_fast` alone, but its one-core capacity is 7 against 6 — 17 % more, not
  110 %. The per-instance cost at its fit is 1.56× its solo cost; at `a2_fast`'s
  fit it is 1.08×. The kernel is not doing fewer memory accesses per block; it
  finishes the same working set sooner, and the cache charges it at the fit.
- **A second core buys much less than a second core's worth.** The totals are
  10, 8 and 10 at two cores against 6, 7 and 6 at one. `a2_planar` gains one
  instance from the second core (8 versus 7); `a2_fast` and `t3k_embedded` gain
  four. The `a2_planar`'s two-core total is the *worst* of the three despite its
  best solo number: its fewer instructions per block come with more L1/L2
  refills, and two cores share the same L3 and DRAM.
- **The smallest instance scales best.** `t3k_embedded` at 341 KiB has the same
  one-core capacity as `a2_fast` (6) with half the per-instance cost, and it
  keeps 10 total at two cores with 7.61 % per instance. The working set is what
  the second core competes for.

### The cache, measured

Counters are per instance per 64-frame block at the fit (unpaced pass, scaling
1.0, no multiplexing):

| engine | cores | n | cycles | instructions | IPC | L1D refills | L2D refills | mem accesses |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `a2_fast` | 1 | 6 | 364,982 | 860,970 | 2.36 | 2,450 | 1,454 | 265,815 |
| `a2_fast` | 2 | 5 | 394,541 | 860,931 | 2.18 | 2,554 | 1,539 | 265,838 |
| `a2_planar` | 1 | 7 | 246,551 | 340,608 | 1.38 | 3,439 | 2,362 | 103,497 |
| `a2_planar` | 2 | 4 | 242,529 | 340,610 | 1.40 | 3,438 | 2,147 | 103,518 |
| `t3k_embedded` | 1 | 6 | 165,550 | 331,210 | 2.00 | 3,386 | 2,666 | 91,482 |
| `t3k_embedded` | 2 | 5 | 218,420 | 331,211 | 1.52 | 3,397 | 2,553 | 91,519 |

The planar kernel issues 2.5× fewer instructions per block than `a2_fast` and
still takes 246k cycles at its fit — 1.4 IPC, with 62 % more L2 refills than
`a2_fast`'s fit. The extra cycles over its solo cost are where the capacity
goes. `t3k_embedded` issues about the same instruction count as `a2_planar` and
takes two thirds of the cycles; its kernel hides the memory better, and its
smaller state has less to hide.

The counters separate the explanations at the level of magnitude, not proof:
they show the per-instance cost rising with n, the IPC staying low, and L2
refills per instance in the thousands. They do not partition L2 versus L3
versus DRAM, and the `a2_planar` and `a2_fast` fits are at different n, so their
counter rows are not a like-for-like kernel comparison — the curve and the 3 s
probes are what compare the kernels at a common n.

## A2 nano (3 channels)

Reference: `a2_fast` 2.51 %, `a2_planar` 1.05 %, `t3k_embedded` 0.88 % of one
core. The instance is 119–192 KiB, so the mean cost is far below the deadline
and the strict bar is **tail-limited**, not cost-limited: the per-instance
p99 at the fit is only 21–67 % of the deadline, and the next n is rejected by a
single block over the line in the 30 s window rather than by the mean. The fit
is therefore the safe zero-overrun count, and it is sensitive to the machine's
tail; the p99 column says how much mean-cost headroom is left.

| engine | instance | solo | 100 / solo | fit n, 1 core | total | per instance | p99 / max | fit n, 2 cores | total | per instance | p99 / max | total₂ / total₁ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `a2_fast` | 191.8 KiB | 2.51 % | 39.9 | **19** | 19 | 3.18 % | 67.3 / 99.1 % | **13** | 26 | 4.17 % | 67.8 / 99.3 % | 1.37× |
| `a2_planar` | 185.4 KiB | 1.05 % | 95.0 | **12** | 12 | 1.33 % | 21.1 / 57.8 % | **11** | 22 | 2.62 % | 60.9 / 94.2 % | 1.83× |
| `t3k_embedded` | 118.9 KiB | 0.88 % | 114.0 | **16** | 16 | 1.14 % | 34.4 / 75.8 % | **17** | 34 | 2.41 % | 53.9 / 97.7 % | 2.13× |

The two-core totals (26, 22, 34) are 1.4×, 1.8× and 2.1× the one-core ones.
`a2_planar`'s one-core fit of 12 with a 21 % p99 is the clearest illustration of
the tail effect: the mean says many more would fit, and the strict bar says a
30 s window with no block over the line stops at 12. `t3k_embedded` again has
the best two-core total — 34 instances on the box's two render cores at
2.41 % each.

The nano counters at the fits (per instance per block):

| engine | cores | n | cycles | instructions | IPC | L2D refills |
|---|---:|---:|---:|---:|---:|---:|
| `a2_fast` | 1 | 19 | 100,326 | 147,644 | 1.47 | 540 |
| `a2_planar` | 1 | 12 | 40,501 | 73,226 | 1.81 | 648 |
| `t3k_embedded` | 1 | 16 | 33,333 | 71,369 | 2.14 | 843 |

## Coexistence: what a warm neighbour costs

One warm instance on the other render core, the audible one on its own:

| engine | A2 standard multiplier | audible p99 | warm lag | A2 nano multiplier | audible p99 | warm lag |
|---|---:|---:|---:|---:|---:|---:|
| `a2_fast` | 1.013 | 11.49 % | 1 block | 1.003 | 2.63 % | 0 |
| `a2_planar` | 1.037 | 6.73 % | 1 block | 1.007 | 1.26 % | 0 |
| `t3k_embedded` | 1.018 | 5.25 % | 0 | 0.998 | 1.01 % | 0 |

One warm model on the other core costs the audible one 1–4 % on the A2 standard
and under 1 % on the nano; no overruns, and the warm thread lags at most one
block. The pedal's vip table uses 1.25 for one warm document and 1.4 for two;
that is a different measurement — a warm *rig* including its input publication
and its IR, on a board with one faster engine — so the numbers are not directly
comparable. What transfers is the method: the benchmark can produce the factor
for a given engine on a given board, which is what the cost table's coexistence
rows need.

## Activation: bringing one up while another plays

Five cold and five resident bursts during a 15 s audible run, on the other
render core:

| engine | A2 standard cold | resident | audible p99 during | A2 nano cold | resident | audible p99 during |
|---|---:|---:|---:|---:|---:|---:|
| `a2_fast` | 22.1 ms | 5.4 ms | 11.10 % (11.38 % baseline) | 9.66 ms | 1.27 ms | 2.76 % (2.62 %) |
| `a2_planar` | 13.5 ms | 2.5 ms | 5.88 % (6.13 %) | 7.50 ms | 0.53 ms | 1.46 % (1.26 %) |
| `t3k_embedded` | 12.1 ms | 2.0 ms | 5.17 % (4.94 %) | 7.12 ms | 0.44 ms | 1.15 % (1.01 %) |

Both paths are well inside D10's 50 ms on this board, and the audible instance's
p99 during the burst is at its baseline: the allocation and the replay on the
other core do not move the audible core's tail. The cold path is dominated by
`create` and the 100 ms zero prewarm; the resident path is the 50 ms catch-up.

## On Bencher

A project of its own, `nam-multimodel`, because this is a different subject
measured the same way (the same reason impulse responses have `nam-ir`):

- Report: [the A2 standard run](https://bencher.dev/perf/nam-multimodel/reports/01a22ce2-f940-714c-967d-cba2f82b0a5f),
  [the A2 nano run](https://bencher.dev/perf/nam-multimodel/reports/01a22cf6-f2ec-727a-9bbd-6f4e5c91f9e3),
  [the nano one-core re-run](https://bencher.dev/perf/nam-multimodel/reports/01a22d07-ce17-74e6-8893-fe9e68f5569e).
- Benchmarks are `<model>.<configuration>/<engine>`: `a2_standard.1c/a2_planar`,
  `a2_standard.2c/a2_planar`, `a2_standard.w1/a2_planar`,
  `a2_standard.cold/a2_planar`, `a2_standard.resident/a2_planar`, and the same
  for `a2_nano`.
- Six measures: `instances_per_core` and `instances_total` (instances),
  `core_percent_per_instance` (% of one core), `live_cost_multiplier` (x),
  `live_p99_percent` (% of the block deadline), `ready_ms` (ms). Their units
  are set on the project; thresholds are the project's t-test, installed per
  measure, so each configuration is watched on its own rather than averaged.
- Bencher has no N axis: plots are date-time. The capacity curve is a family of
  series (`.1c`, `.2c`, …), each a regression signal over commits, and the
  curve itself is the table above and the latest values on the dashboard. The
  plots group by configuration, with the engines compared on each, so
  `pi500 : a2_standard.2c` is the two-core capacity for the three engines.

`Scripts/bencher-sync.py --multimodel` owns the thresholds and plots; it is
idempotent and safe after every upload.

## What it means for the pedal

- The cost table's `n` is the strict fit, not `100 / core_percent`. On this
  board, A2 standard: 6–7 per core, 8–10 across the two render cores; A2 nano:
  12–19 per core, 22–34 across two. The 0.8 headroom is a further reduction.
- The planar kernel's solo win does not become capacity. It is the right engine
  for one model; it is not obviously the right engine for a dense rig on this
  board, and at two cores the generated A76 `t3k_embedded` engines hold more
  A2-standard instances (10 versus 8) at lower per-instance cost.
- A warm model is cheap on this board: 1–4 % on the audible A2-standard
  instance, under 1 % on the nano. That does not contradict the pedal's 1.25;
  it is a narrower measurement, and the method is what should be repeated.
- Activation is inside D10's budget with a wide margin: 12–22 ms cold, 0.4–5.4
  ms resident, with no audible tail cost.

## Limits

- **One model, copied.** Every instance is the same capture; a real rig's chains
  are different models with their own footprints. The instance sizes and the
  counter rows are the transferable part.
- **The strict bar is conservative, and on the nano it is tail-limited.** The
  30 s zero-overrun window rejects a mean-cost-feasible n because of one late
  block; the p99 column is the mean headroom, and the fit is the safe count.
  A repeat run would move the nano's one-core fit by a few n; the widest fits
  are cost-limited and more stable.
- **Two render cores, not four.** piv's kernel reserves 2-3 and confines the
  login to 0-1; a FIFO worker on 0-1 starves the network (measured — it wedged
  the board on the first attempt). The 3/4-core points are a `--priority 0`
  diagnostic, not part of this render-policy series. The same method can run on
  vip's three-render-core layout.
- **Offline and paced.** No ALSA, no xruns, no daemon; the live deadline check
  is namchain's soak, not this. The activation time excludes file I/O (the
  bytes are in RAM) and the crossfade.
- **One board, one clock, one capture, one block size.** 2.4 GHz held
  (2,400,000 kHz min and max), 32.5 → 35.3 °C, 64 frames at 48 kHz. Other
  blocks and boards need their own runs.
- The published widest and first nano reports predate the p50 reduction fix, so
  their `blockP50Us` is zero; the p99 and max are the reported distribution.

## Reproducing

```bash
# on piv, as yourself
./Scripts/track-benchmark.sh --multimodel --check \
    --project nam-multimodel --branch main --hash "$(git rev-parse HEAD)"

# the A2 standard run (the default CPU plan is the isolated 3,2)
sudo -n pedal-rt ./Scripts/track-benchmark.sh --multimodel --rt --no-build \
    --project nam-multimodel --testbed pi500 --branch main --hash 6b93cab \
    --submodels widest --timing-seconds 30 -- --counters default

# the A2 nano run, and the one-core re-run with the confirmation fix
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
three matching `track-pi500-*.bmf.json` uploads. `BENCHMARKING.md` has the
protocol and the run instructions.
