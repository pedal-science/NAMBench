// Multi-model benchmark driver.
//
// Every other number this project publishes runs ONE instance, alone, and
// reports what it costs as a percentage of one core. That is a cost, not a
// capacity: 100 / core_percent is the number of instances that would fit if
// they never interfered with one another, and on a Cortex-A76 they plainly do.
// An A2-standard instance holds ~569 KiB, the core's L2 is 512 KiB and the
// four cores share 2 MiB of L3, so one instance already spills its core's L2
// and three fill the shared L3. The pedal does not run one model either: it
// keeps rigs warm beside the audible one and switches between them.
//
// This driver measures the three questions that follow, in one process,
// against one in-RAM capture and the same protocol primitives as
// Tools/nam_benchmark.cpp:
//
//   capacity(k)      k cores, n instances each, paced at the block deadline.
//                    Bisect n to the largest number whose every block fits.
//                    The headline is k * n and how it scales with k.
//
//   coexistence(w)   the audible instance on its own core, w warm instances on
//                    the others, all paced. What the audible one pays, and
//                    whether the warm ones keep up.
//
//   activation       with the audible one still playing, bring a model up on a
//                    warm core: cold (create + prewarm + catch up) and
//                    resident (catch up only). The time to ready, and what the
//                    burst costs the audible instance.
//
// What makes a number here mean something:
//
//   * The bar is D7's: every block within its deadline, zero overruns. The
//     existing tightest-70 % window is deliberately NOT used — the tail is the
//     subject, so nothing is trimmed.
//   * The cores are pinned and FIFO-scheduled, and the report records what was
//     OBSERVED (sched_getcpu, sched_getscheduler), not what was asked for.
//   * The counters are taken on a short unpaced pass after the paced window,
//     because nb::Counters scales a count by time_running/time_enabled and a
//     paced window's sleeps would make that a duty cycle, not multiplexing.
//   * Parity is checked against a solo reference: a capacity that got faster
//     because the model stopped doing the work is not a capacity.
//
// Run it under the pedal's measurement slice on a Pi:
//   sudo pedal-rt ./build-benchmark/nam_multimodel ...
// A plain login is confined to the housekeeping cores, and the tool says so
// rather than quietly measuring a different machine.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <map>
#include <condition_variable>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include <pthread.h>
#include <sched.h>
#include <time.h>
#include <unistd.h>

#if defined(__linux__)
  #include <malloc.h>
#endif

#include "nam_bench_shim.h"
#include "nb_counters.h"
#include "nb_protocol.h"

extern "C" {
NB_DECLARE_VARIANT(nb_upstream)
NB_DECLARE_VARIANT(nb_planar)
#if defined(NAMBENCH_HAVE_A3RT)
NB_DECLARE_VARIANT(nb_a3rt)
#endif
#if defined(NAMBENCH_HAVE_T3K)
NB_DECLARE_VARIANT(nb_t3k)
#endif
#if defined(NAMBENCH_HAVE_RS)
NB_DECLARE_VARIANT(nb_rs)
#endif
}

namespace
{

namespace fs = std::filesystem;
using namespace nbp;

// ---------------------------------------------------------------------------
// Engines, exactly as nam_benchmark.cpp assembles them.
//
// The line-up is the whole-engine half only: the capacity question is about
// the pedal's engines, not about which kernel of a lab is fastest. The planar
// gate is a deliberate copy of the one in Tools/nam_benchmark.cpp and in
// a2_planar.h; the runtime check below (the model must REPORT the engine, not
// just be labelled with it) is what keeps a build-flag drift from silently
// measuring a2_fast twice.
// ---------------------------------------------------------------------------

struct EngineApi
{
  const char* name = nullptr;
  const char* repository = nullptr;
  const char* codePath = nullptr;

  int (*probe)(const uint8_t*, size_t, NbSubmodel, int32_t, NbProbe*, char*, size_t) = nullptr;
  NbModel* (*create)(const uint8_t*, size_t, NbSubmodel, int32_t, int32_t, char*, size_t) = nullptr;
  void (*destroy)(NbModel*) = nullptr;
  NbEngine (*engine)(const NbModel*) = nullptr;
  int32_t (*channels)(const NbModel*) = nullptr;
  double (*sample_rate)(const NbModel*) = nullptr;
  void (*reset)(NbModel*, double, int32_t) = nullptr;
  uint64_t (*process)(NbModel*, const double*, size_t, double*, double*) = nullptr;
};

#define NB_FILL_BASE(api, P)                                                                       \
  do                                                                                               \
  {                                                                                                \
    (api).probe = &P##_probe;                                                                      \
    (api).create = &P##_create;                                                                    \
    (api).destroy = &P##_destroy;                                                                  \
    (api).engine = &P##_engine;                                                                    \
    (api).channels = &P##_channels;                                                                \
    (api).sample_rate = &P##_sample_rate;                                                          \
    (api).reset = &P##_reset;                                                                      \
    (api).process = &P##_process;                                                                  \
  } while (0)

struct Subject
{
  std::string name;
  const EngineApi* api = nullptr;
  /// The engine the model must report once built. A mismatch is a routing
  /// failure, not a slower kernel.
  NbEngine expected = NbEngineUnknown;
  size_t instanceBytes = 0;
};

const char* engine_name(NbEngine engine)
{
  switch (engine)
  {
    case NbEngineGeneric: return "generic";
    case NbEngineA2Fast: return "a2_fast";
    case NbEngineSlim: return "slim";
    case NbEngineFull: return "full";
    case NbEnginePlanar: return "a2_planar";
    case NbEngineA32: return "a32";
    case NbEngineX64: return "x64";
    case NbEngineRs: return "a2_rs";
    case NbEngineT3k: return "t3k_embedded";
    case NbEngineA3rt: return "a3rt";
    case NbEngineUnknown: break;
  }
  return "unknown";
}

// ---------------------------------------------------------------------------
// Small platform helpers
// ---------------------------------------------------------------------------

std::uint64_t now_ns()
{
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return static_cast<std::uint64_t>(ts.tv_sec) * 1000000000ull
         + static_cast<std::uint64_t>(ts.tv_nsec);
}

void sleep_until_ns(std::uint64_t when)
{
#if defined(__linux__)
  struct timespec ts;
  ts.tv_sec = static_cast<time_t>(when / 1000000000ull);
  ts.tv_nsec = static_cast<long>(when % 1000000000ull);
  while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, nullptr) == EINTR)
  {
  }
#else
  const std::uint64_t now = now_ns();
  if (when > now)
    std::this_thread::sleep_for(std::chrono::nanoseconds(when - now));
#endif
}

double quantile(std::vector<double> v, double q)
{
  if (v.empty())
    return 0.0;
  std::sort(v.begin(), v.end());
  const double pos = q * static_cast<double>(v.size() - 1);
  const size_t lo = static_cast<size_t>(std::floor(pos));
  const size_t hi = std::min(lo + 1, v.size() - 1);
  return v[lo] + (v[hi] - v[lo]) * (pos - static_cast<double>(lo));
}

std::string read_text_file(const std::string& path)
{
  std::ifstream file(path);
  if (!file)
    return {};
  std::string text((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
  return trimmed(text);
}

int read_int_file(const std::string& path)
{
  const std::string text = read_text_file(path);
  if (text.empty())
    return 0;
  return static_cast<int>(std::strtol(text.c_str(), nullptr, 10));
}

std::vector<int> parse_int_list(const std::string& spec)
{
  std::vector<int> out;
  size_t pos = 0;
  while (pos <= spec.size())
  {
    const size_t comma = spec.find(',', pos);
    std::string piece = spec.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
    piece = trimmed(piece);
    if (!piece.empty())
    {
      const size_t dash = piece.find('-');
      if (dash != std::string::npos && dash > 0 && dash + 1 < piece.size())
      {
        const int first = static_cast<int>(std::strtol(piece.substr(0, dash).c_str(), nullptr, 10));
        const int last =
          static_cast<int>(std::strtol(piece.substr(dash + 1).c_str(), nullptr, 10));
        if (first <= last)
          for (int value = first; value <= last; value++)
            out.push_back(value);
        else
          for (int value = first; value >= last; value--)
            out.push_back(value);
      }
      else
      {
        out.push_back(static_cast<int>(std::strtol(piece.c_str(), nullptr, 10)));
      }
    }
    if (comma == std::string::npos)
      break;
    pos = comma + 1;
  }
  return out;
}

std::vector<int> current_affinity()
{
#if defined(__linux__)
  cpu_set_t set;
  CPU_ZERO(&set);
  if (sched_getaffinity(0, sizeof(set), &set) != 0)
    return {};
  std::vector<int> cpus;
  for (int cpu = 0; cpu < CPU_SETSIZE; cpu++)
    if (CPU_ISSET(cpu, &set))
      cpus.push_back(cpu);
  return cpus;
#else
  return {};
#endif
}

std::string join_ints(const std::vector<int>& values)
{
  std::string out;
  for (size_t i = 0; i < values.size(); i++)
  {
    if (i)
      out += ",";
    out += std::to_string(values[i]);
  }
  return out;
}

std::string affinity_string()
{
  return join_ints(current_affinity());
}

std::string isolated_cpus()
{
  return read_text_file("/sys/devices/system/cpu/isolated");
}

std::string cgroup_of_self()
{
  const std::string text = read_text_file("/proc/self/cgroup");
  const size_t newline = text.find('\n');
  return newline == std::string::npos ? text : text.substr(0, newline);
}

int cpu_freq_khz(int cpu)
{
  return read_int_file("/sys/devices/system/cpu/cpu" + std::to_string(cpu) +
                       "/cpufreq/scaling_cur_freq");
}

size_t malloc_in_use()
{
#if defined(__linux__)
  struct mallinfo2 info = mallinfo2();
  return info.uordblks;
#else
  return 0;
#endif
}

void die(const std::string& message)
{
  std::fprintf(stderr, "error: %s\n", message.c_str());
  std::exit(2);
}

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

struct Config
{
  std::string modelPath;
  std::string audioPath;
  fs::path outputPath = "multimodel.json";
  std::string note;
  NbSubmodel submodel = NbSubmodelWidest;
  int blockSize = 64;

  double warmupSeconds = 2.0;
  double probeSeconds = 3.0;
  double timingSeconds = 30.0;
  double paritySeconds = 2.0;
  double coexistenceSeconds = 10.0;
  double activationSeconds = 15.0;
  int maxInstances = 32;
  int counterBlocks = 512;

  std::string cpusSpec;
  std::vector<int> cpus;
  int activeCpu = -1;
  std::string variantsSpec;
  std::string warmSpec = "1,2,3";
  std::vector<int> warmInstances;

  int activationReps = 5;
  int prewarmMs = 100;
  int catchupMs = 50;
  int priority = 80;

  bool quiet = false;
  bool listCpus = false;
  std::set<std::string> only;
  std::vector<std::string> counterEvents;
  bool countersRequested = false;
};

bool wanted(const Config& config, const std::string& experiment)
{
  return config.only.empty() || config.only.count(experiment) != 0;
}

// ---------------------------------------------------------------------------
// Results
// ---------------------------------------------------------------------------

struct CounterRate
{
  std::string name;
  double perInstanceBlock = 0.0;
  double scaling = 0.0;
};

struct TrialStats
{
  bool ok = false;
  std::string failure;
  int cpu = -1;
  int observedCpu = -1;
  int instances = 0;
  std::size_t blocks = 0;
  double periodNs = 0.0;

  double meanNs = 0.0;
  double p50Ns = 0.0;
  double p99Ns = 0.0;
  double maxNs = 0.0;
  double blockP99Percent = 0.0;
  double totalCorePercent = 0.0;

  std::vector<double> slotMeansNs;
  double corePercentPerInstance = 0.0;
  double perInstanceMin = 0.0;
  double perInstanceMax = 0.0;

  std::size_t overruns = 0;
  std::size_t lateBlocks = 0;

  std::vector<double> paritySamples;
  bool parity = true;
  std::size_t mismatchedSamples = 0;
  double maxAbsDiff = 0.0;

  std::vector<CounterRate> counters;
  std::vector<int> observedCpus;
  double freqMinKhz = 0.0;
  double freqMaxKhz = 0.0;
  std::size_t instanceBytes = 0;

  std::vector<double> blockWallNs;
  std::vector<std::uint64_t> blockStarts;
  std::vector<std::uint64_t> blockEnds;
};

struct CapacityPoint
{
  int instances = 0;
  bool fits = false;
  double corePercentPerInstance = 0.0;
  double blockP99Percent = 0.0;
  double blockP99Us = 0.0;
  std::size_t overruns = 0;
};

struct CapacityResult
{
  std::string variant;
  std::string engine;
  int channels = 0;
  int cores = 0;
  std::vector<int> cpus;
  int fitInstances = 0;
  long long totalInstances = 0;
  TrialStats fit;
  std::vector<CapacityPoint> curve;
  int attempts = 0;
  std::string failure;
};

struct CoexistenceResult
{
  std::string variant;
  std::string engine;
  int channels = 0;
  int activeCpu = -1;
  int observedActiveCpu = -1;
  std::vector<int> warmCpus;
  int warmInstances = 0;
  double activeMeanUs = 0.0;
  double activeP99Us = 0.0;
  double activeMaxUs = 0.0;
  double activeP99Percent = 0.0;
  std::size_t overruns = 0;
  double costMultiplier = 0.0;
  long long warmLagBlocks = 0;
  std::size_t warmOverruns = 0;
  bool ok = false;
  std::string failure;
};

struct ActivationResult
{
  std::string variant;
  std::string engine;
  int channels = 0;
  std::string kind;
  int warmCpu = -1;
  int observedActiveCpu = -1;
  int reps = 0;
  double readyMedianMs = 0.0;
  double readyMinMs = 0.0;
  double readyMaxMs = 0.0;
  double activeP99PercentDuring = 0.0;
  double activeMaxUsDuring = 0.0;
  std::size_t overrunsDuring = 0;
  double activeP99Percent = 0.0;
  bool ok = false;
  std::string failure;
};

struct SoloResult
{
  std::string variant;
  std::string engine;
  int channels = 0;
  double meanUs = 0.0;
  double p99Us = 0.0;
  double corePercent = 0.0;
  bool ok = false;
  std::string failure;
};

// ---------------------------------------------------------------------------
// Shared start state
// ---------------------------------------------------------------------------

/// The start gate, and the only place a worker is allowed to wait.
///
/// A spin-wait here is not a micro-optimisation, it is a deadlock: the workers
/// run SCHED_FIFO at the render priority, so a worker pinned to a housekeeping
/// core that spins before GO cannot be preempted by the main thread that is
/// trying to set GO. Blocking on the condition variable releases the CPU.
struct Shared
{
  std::mutex mutex;
  std::condition_variable cv;
  int ready = 0;
  bool go = false;
  std::uint64_t startAt = 0;
  bool hardFail = false;
  std::string hardFailMessage;
};

void set_hard_failure(Shared& shared, const std::string& message)
{
  std::lock_guard<std::mutex> lock(shared.mutex);
  if (shared.hardFailMessage.empty())
    shared.hardFailMessage = message;
  shared.hardFail = true;
}

/// Announce this worker and wait for GO. Returns the shared start time.
std::uint64_t worker_ready(Shared& shared)
{
  std::unique_lock<std::mutex> lock(shared.mutex);
  shared.ready++;
  shared.cv.notify_all();
  shared.cv.wait(lock, [&shared] { return shared.go; });
  return shared.startAt;
}

/// A worker that cannot run at all (bad affinity, wrong engine, ...): count it,
/// wake the main, and record why. Must not be called holding the mutex.
void worker_hard_failed(Shared& shared, const std::string& message)
{
  {
    std::lock_guard<std::mutex> lock(shared.mutex);
    shared.ready++;
    shared.cv.notify_all();
  }
  set_hard_failure(shared, message);
}

/// A worker that failed for a reason a retry at a different n can survive
/// (a create that did not fit): count it and wake the main, but do not poison
/// the whole run.
void worker_failed(Shared& shared)
{
  std::lock_guard<std::mutex> lock(shared.mutex);
  shared.ready++;
  shared.cv.notify_all();
}

void start_gate(Shared& shared, int expected)
{
  std::unique_lock<std::mutex> lock(shared.mutex);
  shared.cv.wait_for(lock, std::chrono::seconds(180),
                     [&shared, expected] { return shared.ready >= expected; });
  shared.startAt = now_ns() + 100ull * 1000000ull;
  shared.go = true;
  shared.cv.notify_all();
}

bool pin_and_schedule(int cpu, int priority, std::string& failure)
{
#if defined(__linux__)
  cpu_set_t set;
  CPU_ZERO(&set);
  CPU_SET(cpu, &set);
  if (pthread_setaffinity_np(pthread_self(), sizeof(set), &set) != 0)
  {
    failure = "pthread_setaffinity_np(cpu " + std::to_string(cpu) + ") failed";
    return false;
  }
  if (sched_getcpu() != cpu)
  {
    failure = "asked for cpu " + std::to_string(cpu) + " but ran on "
              + std::to_string(sched_getcpu());
    return false;
  }
  if (priority > 0)
  {
    struct sched_param param;
    std::memset(&param, 0, sizeof(param));
    param.sched_priority = priority;
    if (sched_setscheduler(0, SCHED_FIFO, &param) != 0)
    {
      failure = "sched_setscheduler(SCHED_FIFO, " + std::to_string(priority) + ") failed";
      return false;
    }
    if (sched_getscheduler(0) != SCHED_FIFO)
    {
      failure = "sched_setscheduler did not stick";
      return false;
    }
  }
  return true;
#else
  (void)cpu;
  (void)priority;
  failure = "nam_multimodel pins and FIFO-schedules; it is Linux-only";
  return priority == 0;
#endif
}

void sample_frequency(TrialStats& stats, int cpu)
{
  const int khz = cpu_freq_khz(cpu);
  if (khz <= 0)
    return;
  if (stats.freqMinKhz <= 0.0 || khz < stats.freqMinKhz)
    stats.freqMinKhz = khz;
  if (stats.freqMaxKhz <= 0.0 || khz > stats.freqMaxKhz)
    stats.freqMaxKhz = khz;
}

void finalize_stats(TrialStats& stats, bool keepBlocks)
{
  if (!stats.blockWallNs.empty())
  {
    stats.meanNs = mean_of(stats.blockWallNs);
    stats.p50Ns = quantile(stats.blockWallNs, 0.50);
    stats.p99Ns = quantile(stats.blockWallNs, 0.99);
    stats.maxNs = *std::max_element(stats.blockWallNs.begin(), stats.blockWallNs.end());
  }
  if (stats.periodNs > 0.0)
  {
    stats.blockP99Percent = stats.p99Ns / stats.periodNs * 100.0;
    stats.totalCorePercent = stats.meanNs / stats.periodNs * 100.0;
  }
  if (!stats.slotMeansNs.empty() && stats.periodNs > 0.0)
  {
    stats.corePercentPerInstance = mean_of(stats.slotMeansNs) / stats.periodNs * 100.0;
    stats.perInstanceMin =
      *std::min_element(stats.slotMeansNs.begin(), stats.slotMeansNs.end()) / stats.periodNs * 100.0;
    stats.perInstanceMax =
      *std::max_element(stats.slotMeansNs.begin(), stats.slotMeansNs.end()) / stats.periodNs * 100.0;
  }
  if (!keepBlocks)
  {
    stats.blockWallNs.clear();
    stats.blockStarts.clear();
    stats.blockEnds.clear();
  }
}

// ---------------------------------------------------------------------------
// One measurement worker
// ---------------------------------------------------------------------------

struct WorkerSpec
{
  int cpu = -1;
  int instances = 1;
  double seconds = 1.0;
  bool captureParity = true;
  bool keepBlocks = false;
  bool runCounters = false;
  int parityBlocks = 0;
  const Subject* subject = nullptr;
};

struct WorkerContext
{
  const Config* config = nullptr;
  const WorkerSpec* spec = nullptr;
  const std::vector<uint8_t>* nam = nullptr;
  const Audio* audio = nullptr;
  double periodNs = 0.0;
  std::size_t blocks = 0;
  Shared* shared = nullptr;
  const std::vector<std::string>* counterEvents = nullptr;
  TrialStats stats;
};

void run_worker(WorkerContext* context)
{
#if defined(__APPLE__)
  // The worker is a new pthread; inherit the intent explicitly rather than
  // letting it land on an efficiency core.
  pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
  const WorkerSpec& spec = *context->spec;
  const Subject& subject = *spec.subject;
  TrialStats& stats = context->stats;
  stats.cpu = spec.cpu;
  stats.observedCpu = spec.cpu;
  stats.instances = spec.instances;
  stats.periodNs = context->periodNs;
  stats.blocks = context->blocks;
  Shared& shared = *context->shared;

  std::string scheduleFailure;
  if (!pin_and_schedule(spec.cpu, context->config->priority, scheduleFailure))
  {
    const std::string message =
      scheduleFailure + " — run under sudo pedal-rt (the login slice is confined to the "
                        "housekeeping cores), or pass --priority 0 deliberately";
    stats.failure = scheduleFailure;
    worker_hard_failed(shared, message);
    return;
  }

  const int count = spec.instances;
  std::vector<NbModel*> models(static_cast<size_t>(count), nullptr);
  char err[512] = {0};
  for (int i = 0; i < count; i++)
  {
    models[i] = subject.api->create(context->nam->data(), context->nam->size(),
                                    context->config->submodel, 0, context->config->blockSize, err,
                                    sizeof(err));
    if (models[i] == nullptr)
    {
      stats.failure = std::string("create: ") + err;
      for (int j = 0; j < i; j++)
        subject.api->destroy(models[j]);
      worker_failed(shared);
      return;
    }
    if (i == 0)
    {
      const NbEngine actual = subject.api->engine(models[i]);
      if (actual != subject.expected)
      {
        set_hard_failure(shared, std::string("subject ") + subject.name + " built "
                                   + engine_name(actual) + ", expected "
                                   + engine_name(subject.expected));
        stats.failure = "engine mismatch";
        for (NbModel* model : models)
          if (model)
            subject.api->destroy(model);
        worker_hard_failed(shared, std::string("subject ") + subject.name + " built the wrong engine");
        return;
      }
    }
    subject.api->reset(models[i], context->audio->sampleRate, context->config->blockSize);
  }

  const std::vector<double>& input = context->audio->samples;
  const std::size_t blockSize = static_cast<std::size_t>(context->config->blockSize);
  const std::size_t usable = input.size() - (input.size() % blockSize);
  std::vector<double> out(blockSize, 0.0);

  const std::size_t parityBlocks =
    std::min(context->blocks, static_cast<std::size_t>(spec.parityBlocks));
  if (spec.captureParity && parityBlocks > 0)
    stats.paritySamples.assign(parityBlocks * blockSize, 0.0);
  std::vector<double> slotSum(static_cast<size_t>(count), 0.0);

  auto offset_of = [&](std::size_t block) {
    return (block * blockSize) % (usable == 0 ? 1 : usable);
  };

  auto process_all = [&](std::size_t block, bool capture) {
    for (int i = 0; i < count; i++)
    {
      // Rotate the start slot each block so slot 0 is not always the first call
      // and the per-slot means are not a schedule artefact.
      const int slot = static_cast<int>((static_cast<std::size_t>(i) + block)
                                        % static_cast<std::size_t>(count));
      if (slot == 0)
      {
        const std::uint64_t ns = subject.api->process(models[0], input.data() + offset_of(block),
                                                     blockSize, out.data(), nullptr);
        slotSum[0] += static_cast<double>(ns);
        if (capture && block < parityBlocks)
          std::memcpy(&stats.paritySamples[block * blockSize], out.data(),
                      blockSize * sizeof(double));
      }
      else
      {
        const std::uint64_t ns = subject.api->process(models[slot], input.data() + offset_of(block),
                                                     blockSize, nullptr, nullptr);
        slotSum[static_cast<size_t>(slot)] += static_cast<double>(ns);
      }
    }
  };

  // --- Warm up flat out -----------------------------------------------------
  {
    const std::uint64_t end =
      now_ns() + static_cast<std::uint64_t>(context->config->warmupSeconds * 1e9);
    std::size_t block = 0;
    do
    {
      process_all(block, false);
      block++;
    } while (now_ns() < end);
  }
  for (int i = 0; i < count; i++)
    subject.api->reset(models[i], context->audio->sampleRate, context->config->blockSize);
  for (double& sum : slotSum)
    sum = 0.0;

  nb::Counters counters;
  bool countersOpen = false;
  if (spec.runCounters && context->counterEvents != nullptr && !context->counterEvents->empty())
  {
    if (counters.open(*context->counterEvents))
      countersOpen = true;
    else
      std::fprintf(stderr, "warning: counters unavailable (%s); continuing without them\n",
                   counters.reason().c_str());
  }

  // --- The paced window -----------------------------------------------------
  const std::uint64_t startAt = worker_ready(shared);

  sample_frequency(stats, spec.cpu);
  stats.blockWallNs.reserve(context->blocks);
  if (spec.keepBlocks)
  {
    stats.blockStarts.reserve(context->blocks);
    stats.blockEnds.reserve(context->blocks);
  }

  for (std::size_t block = 0; block < context->blocks; block++)
  {
    const std::uint64_t begin = now_ns();
    process_all(block, true);
    const std::uint64_t end = now_ns();
    const double wall = static_cast<double>(end - begin);
    stats.blockWallNs.push_back(wall);
    if (spec.keepBlocks)
    {
      stats.blockStarts.push_back(begin);
      stats.blockEnds.push_back(end);
    }
    if (wall > context->periodNs)
      stats.overruns++;
    const std::uint64_t deadline =
      startAt + static_cast<std::uint64_t>((block + 1) * context->periodNs);
    if (end > deadline)
      stats.lateBlocks++;
    if ((block & 2047u) == 0)
      sample_frequency(stats, spec.cpu);
    if (end < deadline)
      sleep_until_ns(deadline);
  }
  sample_frequency(stats, spec.cpu);

  for (size_t slot = 0; slot < slotSum.size(); slot++)
    stats.slotMeansNs.push_back(context->blocks > 0
                                  ? slotSum[slot] / static_cast<double>(context->blocks)
                                  : 0.0);

  // --- The unpaced counter pass --------------------------------------------
  //
  // Bracketing the paced window would divide every count by the duty cycle,
  // because nb::Counters scales by time_running/time_enabled and a thread that
  // sleeps between blocks is enabled far longer than it runs. The counters get
  // their own short, unpaced pass with the same instances, immediately after
  // the window. Every worker's window ends on the same absolute deadline, so
  // the passes overlap without needing a second barrier.
  if (countersOpen && context->config->counterBlocks > 0)
  {
    counters.begin();
    for (int block = 0; block < context->config->counterBlocks; block++)
      process_all(context->blocks + static_cast<std::size_t>(block), false);
    nb::CounterSample sample;
    counters.end(sample);
    const double divisor =
      static_cast<double>(context->config->counterBlocks) * static_cast<double>(count);
    for (size_t i = 0; i < counters.names().size() && i < sample.values.size(); i++)
    {
      CounterRate rate;
      rate.name = counters.names()[i];
      rate.perInstanceBlock = divisor > 0.0 ? static_cast<double>(sample.values[i]) / divisor : 0.0;
      rate.scaling = i < sample.scaling.size() ? sample.scaling[i] : 0.0;
      stats.counters.push_back(rate);
    }
    counters.close();
  }

  for (int i = 0; i < count; i++)
  {
    if (models[i] != nullptr)
      subject.api->destroy(models[i]);
  }
  stats.ok = stats.failure.empty();
  finalize_stats(stats, spec.keepBlocks);
}

// ---------------------------------------------------------------------------
// The runner: one subject, many trials
// ---------------------------------------------------------------------------

struct Runner
{
  const Config& config;
  const Subject& subject;
  const std::vector<uint8_t>& nam;
  const Audio& audio;
  const std::vector<std::string>& counterEvents;
  double periodNs = 0.0;
  int parityBlocks = 0;
  std::vector<double> referenceParity;
  bool hardFailure = false;
  std::string hardMessage;

  Runner(const Config& configIn, const Subject& subjectIn, const std::vector<uint8_t>& namIn,
         const Audio& audioIn, const std::vector<std::string>& counterEventsIn)
      : config(configIn), subject(subjectIn), nam(namIn), audio(audioIn),
        counterEvents(counterEventsIn)
  {
    periodNs = static_cast<double>(config.blockSize) / audio.sampleRate * 1e9;
    parityBlocks = static_cast<int>(std::ceil(config.paritySeconds * 1e9 / periodNs));
  }

  std::size_t blocks_for(double seconds) const
  {
    const long long blocks = static_cast<long long>(std::llround(seconds * 1e9 / periodNs));
    return static_cast<std::size_t>(std::max<long long>(1, blocks));
  }

  std::vector<TrialStats> run_workers(const std::vector<WorkerSpec>& specs)
  {
    Shared shared;
    std::vector<WorkerContext> contexts(specs.size());
    std::vector<std::thread> threads;
    threads.reserve(specs.size());

    for (size_t i = 0; i < specs.size(); i++)
    {
      contexts[i].config = &config;
      contexts[i].spec = &specs[i];
      contexts[i].nam = &nam;
      contexts[i].audio = &audio;
      contexts[i].periodNs = periodNs;
      contexts[i].blocks = blocks_for(specs[i].seconds);
      contexts[i].shared = &shared;
      contexts[i].counterEvents = &counterEvents;
      threads.emplace_back([&contexts, i] { run_worker(&contexts[i]); });
    }

    // Wait for every worker at the gate, then release them together. A worker
    // that failed during creation still counts as ready, so a bad trial cannot
    // hang the start.
    start_gate(shared, static_cast<int>(specs.size()));
    for (std::thread& thread : threads)
      thread.join();

    if (shared.hardFail)
    {
      hardFailure = true;
      hardMessage = shared.hardFailMessage;
    }

    std::vector<TrialStats> results;
    results.reserve(contexts.size());
    for (WorkerContext& context : contexts)
      results.push_back(std::move(context.stats));
    return results;
  }

  /// Compare one result's captured output against the solo reference. Used by
  /// the combined capacity results and by the single-worker coexistence and
  /// activation results, so every published number carries the same proof that
  /// the model was actually running.
  bool check_parity(TrialStats& stats) const
  {
    if (referenceParity.empty() || stats.paritySamples.empty())
      return true;
    stats.mismatchedSamples = 0;
    stats.maxAbsDiff = 0.0;
    const size_t samples = std::min(referenceParity.size(), stats.paritySamples.size());
    for (size_t i = 0; i < samples; i++)
    {
      const double diff = std::fabs(referenceParity[i] - stats.paritySamples[i]);
      if (diff != 0.0)
        stats.mismatchedSamples++;
      stats.maxAbsDiff = std::max(stats.maxAbsDiff, diff);
    }
    stats.parity = stats.mismatchedSamples == 0;
    return stats.parity;
  }

  TrialStats combine(const std::vector<TrialStats>& workers)
  {
    TrialStats total;
    if (workers.empty())
    {
      total.failure = "no workers";
      return total;
    }
    total.ok = true;
    total.periodNs = workers.front().periodNs;
    total.blocks = workers.front().blocks;
    total.instances = workers.front().instances;
    total.paritySamples = workers.front().paritySamples;

    double meanSum = 0.0;
    double coreSum = 0.0;
    double minInstance = 1e30;
    double maxInstance = 0.0;
    double freqMin = 0.0;
    double freqMax = 0.0;
    std::map<std::string, std::pair<double, double>> counterSum; // name -> (rate sum, worst scaling)

    for (const TrialStats& worker : workers)
    {
      total.observedCpus.push_back(worker.observedCpu);
      if (!worker.ok && total.failure.empty())
        total.failure = worker.failure;
      total.ok = total.ok && worker.ok && worker.failure.empty();
      total.overruns += worker.overruns;
      total.lateBlocks += worker.lateBlocks;
      meanSum += worker.meanNs;
      coreSum += worker.corePercentPerInstance;
      total.p50Ns = std::max(total.p50Ns, worker.p50Ns);
      total.p99Ns = std::max(total.p99Ns, worker.p99Ns);
      total.maxNs = std::max(total.maxNs, worker.maxNs);
      minInstance = std::min(minInstance, worker.perInstanceMin);
      maxInstance = std::max(maxInstance, worker.perInstanceMax);
      if (worker.freqMinKhz > 0.0 && (freqMin <= 0.0 || worker.freqMinKhz < freqMin))
        freqMin = worker.freqMinKhz;
      if (worker.freqMaxKhz > freqMax)
        freqMax = worker.freqMaxKhz;
      for (const CounterRate& rate : worker.counters)
      {
        auto& entry = counterSum[rate.name];
        entry.first += rate.perInstanceBlock;
        entry.second = entry.second == 0.0 ? rate.scaling : std::min(entry.second, rate.scaling);
      }
    }

    const double count = static_cast<double>(workers.size());
    total.meanNs = meanSum / count;
    total.corePercentPerInstance = coreSum / count;
    total.perInstanceMin = minInstance == 1e30 ? 0.0 : minInstance;
    total.perInstanceMax = maxInstance;
    total.freqMinKhz = freqMin;
    total.freqMaxKhz = freqMax;
    if (total.periodNs > 0.0)
    {
      total.blockP99Percent = total.p99Ns / total.periodNs * 100.0;
      total.totalCorePercent = total.meanNs / total.periodNs * 100.0;
    }
    for (const auto& [name, sum] : counterSum)
    {
      CounterRate rate;
      rate.name = name;
      rate.perInstanceBlock = sum.first / count;
      rate.scaling = sum.second;
      total.counters.push_back(rate);
    }

    check_parity(total);
    return total;
  }

  TrialStats trial(int k, int instances, double seconds, bool keepBlocks = false,
                   bool runCounters = false)
  {
    std::vector<WorkerSpec> specs;
    for (int i = 0; i < k && i < static_cast<int>(config.cpus.size()); i++)
    {
      WorkerSpec spec;
      spec.cpu = config.cpus[static_cast<size_t>(i)];
      spec.instances = instances;
      spec.seconds = seconds;
      spec.captureParity = true;
      spec.keepBlocks = keepBlocks;
      spec.runCounters = runCounters;
      spec.parityBlocks = parityBlocks;
      spec.subject = &subject;
      specs.push_back(spec);
    }
    if (specs.empty())
    {
      TrialStats stats;
      stats.failure = "no cpus";
      return stats;
    }
    return combine(run_workers(specs));
  }

  TrialStats reference()
  {
    TrialStats stats = trial(1, 1, config.paritySeconds, false, false);
    if (stats.ok)
      referenceParity = stats.paritySamples;
    stats.parity = true;
    return stats;
  }
};

// ---------------------------------------------------------------------------
// capacity(k)
// ---------------------------------------------------------------------------

/// One probe, retried once. A single OS preemption is not the engine's
/// capacity, and the protocol's retry-and-reject exists for exactly this; the
/// accepted attempt still has to clear the strict zero-overrun bar.
TrialStats run_probe(Runner& runner, int k, int n, double seconds)
{
  TrialStats last;
  for (int attempt = 0; attempt < 2; attempt++)
  {
    last = runner.trial(k, n, seconds);
    if (runner.hardFailure)
      return last;
    if (last.ok && last.overruns == 0)
      return last;
    if (!last.failure.empty())
      return last; // a create/engine failure will not improve on a retry
  }
  return last;
}

CapacityResult measure_capacity(Runner& runner, int k)
{
  const Config& config = runner.config;
  CapacityResult result;
  result.variant = runner.subject.name;
  result.engine = engine_name(runner.subject.expected);
  result.cores = k;
  for (int i = 0; i < k && i < static_cast<int>(config.cpus.size()); i++)
    result.cpus.push_back(config.cpus[static_cast<size_t>(i)]);

  // Probe ladder: 1, 2, 4, ... then bisect between the last fit and the first
  // failure. A probe is short; the fit is confirmed with the full window.
  int best = 0;
  int firstFailure = 0;
  for (int n = 1; n <= config.maxInstances; n *= 2)
  {
    TrialStats trial = run_probe(runner, k, n, config.probeSeconds);
    if (runner.hardFailure)
    {
      result.failure = runner.hardMessage;
      return result;
    }
    if (!trial.ok || trial.overruns > 0)
    {
      firstFailure = n;
      if (!config.quiet)
        std::printf("    probe n=%d: FAIL p99 %.1f%% max %.1f%% overruns %zu%s\n", n,
                    trial.blockP99Percent, trial.maxNs / trial.periodNs * 100.0, trial.overruns,
                    trial.failure.empty() ? "" : (" — " + trial.failure).c_str());
      if (!trial.failure.empty() && best == 0)
      {
        result.failure = trial.failure;
        return result;
      }
      break;
    }
    best = n;
    if (!config.quiet)
      std::printf("    probe n=%d: fits p99 %.1f%% max %.1f%% overruns %zu\n", n,
                  trial.blockP99Percent, trial.maxNs / trial.periodNs * 100.0, trial.overruns);
  }
  if (best == 0)
  {
    result.failure = "no instance count fits, starting at 1";
    return result;
  }
  if (firstFailure > best + 1)
  {
    int low = best;
    int high = firstFailure;
    while (high - low > 1)
    {
      const int middle = (low + high) / 2;
      TrialStats trial = run_probe(runner, k, middle, config.probeSeconds);
      if (runner.hardFailure)
      {
        result.failure = runner.hardMessage;
        return result;
      }
      if (trial.ok && trial.overruns == 0)
        low = middle;
      else
        high = middle;
    }
    best = low;
  }

  // Confirm at the full window, stepping down if the probe flattered it.
  // The 30 s window at the cliff is where the tail shows. The short probes are
  // optimistic by a few n, so the confirmation first steps down one n at a
  // time; if four steps are not enough (the probes found the top of the ladder
  // rather than the cliff), it bisects the full window between 1 and the
  // ladder's best. A fit that only exists on paper stops here rather than being
  // published.
  int fit = -1;
  bool confirmed = false;
  for (int step = 0; step < 4 && best - step >= 1; step++)
  {
    const int n = best - step;
    result.attempts++;
    TrialStats trial = runner.trial(k, n, config.timingSeconds, false, true);
    if (runner.hardFailure)
    {
      result.failure = runner.hardMessage;
      return result;
    }
    if (!config.quiet)
      std::printf("    confirm n=%d: %s p99 %.1f%% max %.1f%% overruns %zu\n", n,
                  (trial.ok && trial.overruns == 0) ? "fits" : "FAIL", trial.blockP99Percent,
                  trial.maxNs / trial.periodNs * 100.0, trial.overruns);
    if (trial.ok && trial.overruns == 0)
    {
      result.fit = trial;
      fit = n;
      confirmed = true;
      break;
    }
  }
  if (!confirmed)
  {
    int low = 0;
    int high = best;
    while (high - low > 1)
    {
      const int middle = (low + high) / 2;
      result.attempts++;
      TrialStats trial = runner.trial(k, middle, config.timingSeconds, false, true);
      if (runner.hardFailure)
      {
        result.failure = runner.hardMessage;
        return result;
      }
      const bool passes = trial.ok && trial.overruns == 0;
      if (!config.quiet)
        std::printf("    bisect n=%d: %s p99 %.1f%% max %.1f%% overruns %zu\n", middle,
                    passes ? "fits" : "FAIL", trial.blockP99Percent,
                    trial.maxNs / trial.periodNs * 100.0, trial.overruns);
      if (passes)
      {
        low = middle;
        result.fit = trial;
      }
      else
      {
        high = middle;
      }
    }
    if (low >= 1)
    {
      fit = low;
      confirmed = true;
    }
  }
  if (!confirmed || fit < 1)
  {
    result.failure = "the full-window confirmation did not fit";
    return result;
  }

  result.fitInstances = fit;
  result.totalInstances = static_cast<long long>(fit) * static_cast<long long>(k);
  result.fit.instanceBytes = runner.subject.instanceBytes;

  // The curve around the fit, at probe length, including the point that fails.
  const int low = std::max(1, fit - 2);
  const int high = std::min(config.maxInstances, fit + 2);
  for (int n = low; n <= high; n++)
  {
    if (n == fit)
    {
      CapacityPoint point;
      point.instances = n;
      point.fits = true;
      point.corePercentPerInstance = result.fit.corePercentPerInstance;
      point.blockP99Percent = result.fit.blockP99Percent;
      point.blockP99Us = result.fit.p99Ns / 1e3;
      point.overruns = result.fit.overruns;
      result.curve.push_back(point);
      continue;
    }
    TrialStats trial = run_probe(runner, k, n, config.probeSeconds);
    CapacityPoint point;
    point.instances = n;
    point.fits = trial.ok && trial.overruns == 0;
    point.corePercentPerInstance = trial.corePercentPerInstance;
    point.blockP99Percent = trial.blockP99Percent;
    point.blockP99Us = trial.p99Ns / 1e3;
    point.overruns = trial.overruns;
    result.curve.push_back(point);
  }

  if (!config.quiet)
  {
    std::printf("  %-14s k=%d  fits %2d per core (%3lld total)  %.2f%% each  p99 %.1f%%\n",
                result.variant.c_str(), k, fit, result.totalInstances,
                result.fit.corePercentPerInstance, result.fit.blockP99Percent);
  }
  return result;
}

// ---------------------------------------------------------------------------
// coexistence(w)
// ---------------------------------------------------------------------------

std::vector<int> warm_cpus_for(const Config& config)
{
  std::vector<int> warm;
  for (int cpu : config.cpus)
    if (cpu != config.activeCpu)
      warm.push_back(cpu);
  return warm;
}

CoexistenceResult measure_coexistence(Runner& runner, int warmInstances, TrialStats baseline)
{
  const Config& config = runner.config;
  CoexistenceResult result;
  result.variant = runner.subject.name;
  result.engine = engine_name(runner.subject.expected);
  result.warmInstances = warmInstances;
  result.activeCpu = config.activeCpu;
  const std::vector<int> warm = warm_cpus_for(config);
  for (int i = 0; i < warmInstances && i < static_cast<int>(warm.size()); i++)
    result.warmCpus.push_back(warm[static_cast<size_t>(i)]);
  result.warmInstances = static_cast<int>(result.warmCpus.size());

  if (result.warmInstances != warmInstances)
  {
    result.failure = "not enough warm cpus";
    return result;
  }

  std::vector<WorkerSpec> specs;
  WorkerSpec active;
  active.cpu = config.activeCpu;
  active.instances = 1;
  active.seconds = config.coexistenceSeconds;
  active.captureParity = true;
  active.keepBlocks = true;
  active.parityBlocks = runner.parityBlocks;
  active.subject = &runner.subject;
  specs.push_back(active);
  for (int cpu : result.warmCpus)
  {
    WorkerSpec warmSpec;
    warmSpec.cpu = cpu;
    warmSpec.instances = 1;
    warmSpec.seconds = config.coexistenceSeconds;
    warmSpec.captureParity = false;
    warmSpec.keepBlocks = true;
    warmSpec.subject = &runner.subject;
    specs.push_back(warmSpec);
  }

  std::vector<TrialStats> stats = runner.run_workers(specs);
  if (runner.hardFailure)
  {
    result.failure = runner.hardMessage;
    return result;
  }
  TrialStats& activeStats = stats.front();
  result.observedActiveCpu = activeStats.observedCpu;
  if (!activeStats.ok)
  {
    result.failure = activeStats.failure;
    return result;
  }
  if (!runner.check_parity(activeStats))
  {
    result.failure = "the audible instance's output differs from the solo reference";
    return result;
  }

  result.activeMeanUs = activeStats.meanNs / 1e3;
  result.activeP99Us = activeStats.p99Ns / 1e3;
  result.activeMaxUs = activeStats.maxNs / 1e3;
  result.activeP99Percent = activeStats.blockP99Percent;
  result.overruns = activeStats.overruns;
  result.costMultiplier = baseline.meanNs > 0.0 ? activeStats.meanNs / baseline.meanNs : 0.0;

  // How many blocks behind the warm threads were when the audible one finished
  // its last block. Their windows end at the same absolute time, but a warm
  // core that cannot keep up takes longer to render the same blocks.
  if (!activeStats.blockEnds.empty())
  {
    const std::uint64_t activeLast = activeStats.blockEnds.back();
    for (size_t i = 1; i < stats.size(); i++)
    {
      const TrialStats& warmStats = stats[i];
      size_t completed = 0;
      for (std::uint64_t end : warmStats.blockEnds)
        if (end <= activeLast)
          completed++;
      const long long lag = static_cast<long long>(activeStats.blocks) -
                            static_cast<long long>(completed);
      result.warmLagBlocks = std::max(result.warmLagBlocks, lag);
      result.warmOverruns += warmStats.overruns;
    }
  }

  result.ok = true;
  if (!config.quiet)
  {
    std::printf("  %-14s w=%d  live x%.2f  p99 %.1f%%  warm lag %lld blocks\n",
                result.variant.c_str(), warmInstances, result.costMultiplier,
                result.activeP99Percent, static_cast<long long>(result.warmLagBlocks));
  }
  return result;
}

// ---------------------------------------------------------------------------
// activation: cold and resident, while the audible instance plays
// ---------------------------------------------------------------------------

struct RepRecord
{
  bool cold = false;
  double readyMs = 0.0;
  double createMs = 0.0;
  double prewarmMs = 0.0;
  double replayMs = 0.0;
  std::uint64_t startNs = 0;
  std::uint64_t endNs = 0;
};

struct ActivationContext
{
  const Config* config = nullptr;
  const Subject* subject = nullptr;
  const std::vector<uint8_t>* nam = nullptr;
  const Audio* audio = nullptr;
  double periodNs = 0.0;
  std::size_t blocks = 0;
  Shared* shared = nullptr;
  int warmCpu = -1;
  std::vector<RepRecord> reps;
  std::string failure;
};

void run_activation_thread(ActivationContext* context)
{
#if defined(__APPLE__)
  pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
  const Config& config = *context->config;
  const Subject& subject = *context->subject;
  Shared& shared = *context->shared;

  std::string scheduleFailure;
  if (!pin_and_schedule(context->warmCpu, config.priority, scheduleFailure))
  {
    context->failure = scheduleFailure;
    worker_hard_failed(shared, scheduleFailure);
    return;
  }

  const std::size_t blockSize = static_cast<std::size_t>(config.blockSize);
  const std::vector<double>& input = context->audio->samples;
  const std::size_t usable = input.size() - (input.size() % blockSize);
  std::vector<double> scratch(blockSize, 0.0);
  std::vector<double> zeros(blockSize, 0.0);
  const std::size_t catchupBlocks =
    static_cast<std::size_t>(std::max(1L, std::lround(config.catchupMs * 1e6 / context->periodNs)));
  const std::size_t prewarmBlocks =
    static_cast<std::size_t>(std::max(1L, std::lround(config.prewarmMs * 1e6 / context->periodNs)));
  auto offset_of = [&](std::size_t block) {
    return (block * blockSize) % (usable == 0 ? 1 : usable);
  };

  char err[512] = {0};
  NbModel* resident =
    subject.api->create(context->nam->data(), context->nam->size(), config.submodel, 0,
                        config.blockSize, err, sizeof(err));
  if (resident == nullptr)
  {
    context->failure = std::string("resident create: ") + err;
    worker_failed(shared);
    return;
  }
  subject.api->reset(resident, context->audio->sampleRate, config.blockSize);
  // A real pre-roll, so the resident instance starts warm and current rather
  // than silent.
  for (std::size_t block = 0; block < std::max<std::size_t>(1, 48000 / blockSize); block++)
    subject.api->process(resident, input.data() + offset_of(block), blockSize, nullptr, nullptr);

  const int totalReps = config.activationReps * 2;
  const double interval = config.activationSeconds * 1e9 / static_cast<double>(std::max(1, totalReps));
  int repIndex = 0;

  auto do_rep = [&](bool cold, std::size_t currentBlock) {
    RepRecord record;
    record.cold = cold;
    record.startNs = now_ns();
    const double start = static_cast<double>(record.startNs);
    if (cold)
    {
      char createErr[512] = {0};
      const std::uint64_t createStart = now_ns();
      NbModel* model = subject.api->create(context->nam->data(), context->nam->size(),
                                           config.submodel, 0, config.blockSize, createErr,
                                           sizeof(createErr));
      record.createMs = (now_ns() - createStart) / 1e6;
      if (model == nullptr)
      {
        context->failure = std::string("cold create: ") + createErr;
        return;
      }
      subject.api->reset(model, context->audio->sampleRate, config.blockSize);
      const std::uint64_t prewarmStart = now_ns();
      for (std::size_t block = 0; block < prewarmBlocks; block++)
        subject.api->process(model, zeros.data(), blockSize, nullptr, nullptr);
      record.prewarmMs = (now_ns() - prewarmStart) / 1e6;
      const std::uint64_t replayStart = now_ns();
      for (std::size_t block = 0; block < catchupBlocks; block++)
      {
        const std::size_t startBlock =
          currentBlock >= catchupBlocks ? currentBlock - catchupBlocks : 0;
        const std::size_t at = startBlock + block;
        subject.api->process(model, input.data() + offset_of(at), blockSize, nullptr, nullptr);
      }
      record.replayMs = (now_ns() - replayStart) / 1e6;
      subject.api->destroy(model);
    }
    else
    {
      const std::uint64_t replayStart = now_ns();
      for (std::size_t block = 0; block < catchupBlocks; block++)
      {
        const std::size_t startBlock =
          currentBlock >= catchupBlocks ? currentBlock - catchupBlocks : 0;
        const std::size_t at = startBlock + block;
        subject.api->process(resident, input.data() + offset_of(at), blockSize, nullptr, nullptr);
      }
      record.replayMs = (now_ns() - replayStart) / 1e6;
    }
    record.endNs = now_ns();
    record.readyMs = (static_cast<double>(record.endNs) - start) / 1e6;
    context->reps.push_back(record);
  };

  const std::uint64_t startAt = worker_ready(shared);

  for (std::size_t block = 0; block < context->blocks; block++)
  {
    const std::uint64_t begin = now_ns();
    subject.api->process(resident, input.data() + offset_of(block), blockSize, scratch.data(),
                         nullptr);
    const std::uint64_t end = now_ns();
    const std::uint64_t deadline =
      startAt + static_cast<std::uint64_t>((block + 1) * context->periodNs);
    if (end < deadline)
      sleep_until_ns(deadline);
    while (repIndex < totalReps && now_ns() >= startAt + static_cast<std::uint64_t>(repIndex * interval)
                                          + static_cast<std::uint64_t>(interval))
    {
      do_rep((repIndex % 2) == 0, block);
      repIndex++;
    }
    (void)begin;
  }
  while (repIndex < totalReps)
  {
    do_rep((repIndex % 2) == 0, context->blocks > 0 ? context->blocks - 1 : 0);
    repIndex++;
  }

  subject.api->destroy(resident);
}

struct ActivationPair
{
  ActivationResult cold;
  ActivationResult resident;
  TrialStats active;
  std::string failure;
};

ActivationPair measure_activation(Runner& runner, int channels)
{
  const Config& config = runner.config;
  ActivationPair pair;
  const std::vector<int> warm = warm_cpus_for(config);
  if (warm.empty())
  {
    pair.failure = "no warm cpu";
    return pair;
  }

  Shared shared;
  WorkerSpec activeSpec;
  activeSpec.cpu = config.activeCpu;
  activeSpec.instances = 1;
  activeSpec.seconds = config.activationSeconds;
  activeSpec.captureParity = true;
  activeSpec.keepBlocks = true;
  activeSpec.parityBlocks = runner.parityBlocks;
  activeSpec.subject = &runner.subject;

  WorkerContext activeContext;
  activeContext.config = &config;
  activeContext.spec = &activeSpec;
  activeContext.nam = &runner.nam;
  activeContext.audio = &runner.audio;
  activeContext.periodNs = runner.periodNs;
  activeContext.blocks = runner.blocks_for(config.activationSeconds);
  activeContext.shared = &shared;
  activeContext.counterEvents = &runner.counterEvents;

  ActivationContext activation;
  activation.config = &config;
  activation.subject = &runner.subject;
  activation.nam = &runner.nam;
  activation.audio = &runner.audio;
  activation.periodNs = runner.periodNs;
  activation.blocks = activeContext.blocks;
  activation.shared = &shared;
  activation.warmCpu = warm.front();

  std::thread activeThread([&activeContext] { run_worker(&activeContext); });
  std::thread warmThread([&activation] { run_activation_thread(&activation); });

  start_gate(shared, 2);
  activeThread.join();
  warmThread.join();

  if (shared.hardFail)
  {
    pair.failure = shared.hardFailMessage;
    return pair;
  }
  pair.active = activeContext.stats;
  if (!pair.active.ok)
  {
    pair.failure = pair.active.failure;
    return pair;
  }
  if (!runner.check_parity(pair.active))
  {
    pair.failure = "the audible instance's output differs from the solo reference";
    return pair;
  }
  if (!activation.failure.empty())
  {
    pair.failure = activation.failure;
    return pair;
  }

  const double period = runner.periodNs;
  auto fill = [&](bool cold, ActivationResult& result) {
    result.variant = runner.subject.name;
    result.engine = engine_name(runner.subject.expected);
    result.channels = channels;
    result.kind = cold ? "cold" : "resident";
    result.warmCpu = activation.warmCpu;
    result.observedActiveCpu = pair.active.observedCpu;
    std::vector<double> ready;
    std::vector<double> activeWalls;
    std::vector<std::uint64_t> activeStarts;
    std::vector<std::uint64_t> activeEnds;
    for (const RepRecord& rep : activation.reps)
    {
      if (rep.cold != cold)
        continue;
      ready.push_back(rep.readyMs);
      for (size_t i = 0; i < pair.active.blockStarts.size(); i++)
      {
        const std::uint64_t bStart = pair.active.blockStarts[i];
        const std::uint64_t bEnd = pair.active.blockEnds[i];
        if (bStart <= rep.endNs && bEnd >= rep.startNs)
        {
          activeWalls.push_back(pair.active.blockWallNs[i]);
          activeStarts.push_back(bStart);
          activeEnds.push_back(bEnd);
        }
      }
    }
    result.reps = static_cast<int>(ready.size());
    if (!ready.empty())
    {
      result.readyMedianMs = quantile(ready, 0.5);
      result.readyMinMs = *std::min_element(ready.begin(), ready.end());
      result.readyMaxMs = *std::max_element(ready.begin(), ready.end());
    }
    if (!activeWalls.empty())
    {
      result.activeP99PercentDuring = quantile(activeWalls, 0.99) / period * 100.0;
      result.activeMaxUsDuring = *std::max_element(activeWalls.begin(), activeWalls.end()) / 1e3;
      for (double wall : activeWalls)
        if (wall > period)
          result.overrunsDuring++;
    }
    result.activeP99Percent = pair.active.blockP99Percent;
    result.ok = result.reps > 0;
    (void)activeStarts;
    (void)activeEnds;
  };
  fill(true, pair.cold);
  fill(false, pair.resident);
  return pair;
}

// ---------------------------------------------------------------------------
// Line-up
// ---------------------------------------------------------------------------

std::vector<Subject> build_lineup(NbProbe probe, const Config& config)
{
  // Static, not stack-local: the returned Subjects point at these EngineApis
  // and outlive this function. (nam_benchmark.cpp keeps them in main instead.)
  static EngineApi upstreamApi;
  upstreamApi.name = "a2_fast";
  upstreamApi.repository = "sdatkinson/NeuralAmpModelerCore";
  upstreamApi.codePath = "a2_fast";
  NB_FILL_BASE(upstreamApi, nb_upstream);

  static EngineApi planarApi;
  planarApi.name = "a2_planar";
  planarApi.repository = "rikkus/OptimisationWorkOnNeuralAmpModelerCore@apple-silicon-a2-planar";
  planarApi.codePath = "a2_planar (Core PR #313)";
  NB_FILL_BASE(planarApi, nb_planar);

#if defined(NAMBENCH_HAVE_T3K)
  static EngineApi t3kApi;
  t3kApi.name = "t3k_embedded";
  t3kApi.repository = "https://github.com/tone-3000/embedded";
  t3kApi.codePath = "engines/cortex-a76 (fetched into vendor/t3k-embedded)";
  NB_FILL_BASE(t3kApi, nb_t3k);
#endif

#if defined(NAMBENCH_HAVE_RS)
  static EngineApi rsApi;
  rsApi.name = "a2_rs";
  rsApi.repository = "https://github.com/fabiohl/NeuralAmpModeler-rs";
  rsApi.codePath = "Sources/RsEngines (the crate is fetched into vendor/nam-rs)";
  NB_FILL_BASE(rsApi, nb_rs);
#endif

  std::vector<Subject> all;
#if defined(NAMBENCH_HAVE_A3RT)
  // An a3rt file is readable only by a3rt, and a3rt reads nothing else.
  static EngineApi a3rtApi;
  a3rtApi.name = "a3rt";
  a3rtApi.repository = "hayai (runtime/, a3rt)";
  a3rtApi.codePath = "Sources/A3Engines/a3rt_shim.cpp + hayai runtime/";
  NB_FILL_BASE(a3rtApi, nb_a3rt);
  if (probe.engine == NbEngineA3rt)
  {
    all.push_back({"a3rt", &a3rtApi, NbEngineA3rt, 0});
    return all;
  }
#endif
  all.push_back({"a2_fast", &upstreamApi, NbEngineA2Fast, 0});

  constexpr bool kPlanarBuildable =
#if defined(__aarch64__) || (defined(__arm__) && defined(__ARM_NEON) && defined(__ARM_FEATURE_FMA))   || (defined(__AVX2__) && defined(__FMA__))
    true;
#else
    false;
#endif
  if (kPlanarBuildable && (probe.channels == 3 || probe.channels == 8))
    all.push_back({"a2_planar", &planarApi, NbEnginePlanar, 0});
  else if (!config.quiet)
    std::printf("a2_planar excluded: the kernels cover AArch64 / ARMv7+FMA / x86_64 AVX2+FMA, "
                "and 3 or 8 channels; this build or submodel is neither\n");

#if defined(NAMBENCH_HAVE_T3K)
  if (probe.channels == 3 || probe.channels == 8)
    all.push_back({"t3k_embedded", &t3kApi, NbEngineT3k, 0});
  else if (!config.quiet)
    std::printf("t3k_embedded excluded: the generated engines cover 3 and 8 channels\n");
#endif

#if defined(NAMBENCH_HAVE_RS)
  all.push_back({"a2_rs", &rsApi, NbEngineRs, 0});
#endif

  if (config.variantsSpec.empty())
    return all;

  std::set<std::string> wantedNames;
  std::string spec = config.variantsSpec;
  size_t pos = 0;
  while (pos <= spec.size())
  {
    const size_t comma = spec.find(',', pos);
    std::string piece =
      trimmed(spec.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos));
    if (!piece.empty())
      wantedNames.insert(piece);
    if (comma == std::string::npos)
      break;
    pos = comma + 1;
  }

  std::vector<Subject> chosen;
  for (const Subject& subject : all)
    if (wantedNames.count(subject.name) != 0)
      chosen.push_back(subject);
  std::string unknown;
  for (const std::string& name : wantedNames)
  {
    bool found = false;
    for (const Subject& subject : all)
      if (subject.name == name)
        found = true;
    if (!found)
    {
      if (!unknown.empty())
        unknown += ", ";
      unknown += name;
    }
  }
  if (!unknown.empty())
    die("unknown variant(s): " + unknown);
  if (chosen.empty())
    die("no variants selected");
  return chosen;
}

// ---------------------------------------------------------------------------
// Report
// ---------------------------------------------------------------------------

std::string json_escape(const std::string& text)
{
  std::string out;
  out.reserve(text.size() + 8);
  for (char ch : text)
  {
    switch (ch)
    {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (static_cast<unsigned char>(ch) < 0x20)
        {
          char buffer[8];
          std::snprintf(buffer, sizeof(buffer), "\\u%04x", static_cast<unsigned char>(ch));
          out += buffer;
        }
        else
          out += ch;
    }
  }
  return out;
}

void append_counters(std::string& json, const std::vector<CounterRate>& counters)
{
  json += "{";
  for (size_t i = 0; i < counters.size(); i++)
  {
    char buffer[256];
    std::snprintf(buffer, sizeof(buffer),
                  "%s\"%s\": {\"perInstanceBlock\": %.3f, \"scaling\": %.4f}",
                  i ? ", " : "", json_escape(counters[i].name).c_str(),
                  counters[i].perInstanceBlock, counters[i].scaling);
    json += buffer;
  }
  json += "}";
}

} // namespace

int main(int argc, char** argv)
{
#if defined(__APPLE__)
  // The same reason Tools/nam_benchmark.cpp does it: a lower-QoS thread is put
  // on the efficiency cores on Apple silicon, and an E-core capacity is not the
  // machine's capacity. Harmless on the Pi, where this benchmark normally runs.
  pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif

  Config config;
  std::string countersSpec = "default";
  std::string onlySpec;

  auto usage = []() {
    std::printf(
      "nam_multimodel — how many NAM instances fit, and what the neighbours cost\n"
      "\n"
      "  --model, -m <path>        .nam capture (required)\n"
      "  --audio, -a <path>        input .wav (required)\n"
      "  --output, -o <path>       JSON report to write (default: multimodel.json)\n"
      "  --submodel <which>        widest (default) | narrowest\n"
      "  --block-size <n>          frames per process() call (default 64)\n"
      "\n"
      "  --variants <list>         whole engines to measure (default: all built)\n"
      "  --cpus <list>             cpus to use, highest first (default: all online,\n"
      "                            descending; e.g. 3,2,1,0 on a 4-core Pi)\n"
      "  --active-cpu <n>          the audible core for coexistence/activation\n"
      "                            (default: the first of --cpus)\n"
      "  --warm-instances <list>   warm-instance counts to measure (default 1,2,3)\n"
      "\n"
      "  --warmup-seconds <s>      discarded warm-up (default 2)\n"
      "  --probe-seconds <s>       short window for the ladder (default 3)\n"
      "  --timing-seconds <s>      full window for the confirmed fit (default 30)\n"
      "  --parity-seconds <s>      output compared against the solo reference (2)\n"
      "  --coexistence-seconds <s> window for live + warm (default 10)\n"
      "  --activation-seconds <s>  window for cold/resident activation (default 15)\n"
      "  --max-instances <n>       top of the ladder (default 32)\n"
      "  --counter-blocks <n>      unpaced blocks for the counters (default 512)\n"
      "  --activation-reps <n>     cold reps (and resident reps) (default 5)\n"
      "  --prewarm-ms <n>          cold prewarm with zeros (default 100)\n"
      "  --catchup-ms <n>          replay length for a switch (default 50)\n"
      "  --priority <n>            SCHED_FIFO priority (default 80; 0 = SCHED_OTHER)\n"
      "  --counters <list>         default | none | comma-separated PMU events\n"
      "  --only <list>             capacity,coexistence,activation (default all)\n"
      "  --list-cpus               print the CPU plan and exit\n"
      "  --note <text>             free text recorded in the report\n"
      "  --quiet, -q               summary only\n");
  };

  for (int i = 1; i < argc; i++)
  {
    const std::string arg = argv[i];
    const bool has = (i + 1 < argc);
    if ((arg == "--model" || arg == "-m") && has)
      config.modelPath = argv[++i];
    else if ((arg == "--audio" || arg == "-a") && has)
      config.audioPath = argv[++i];
    else if ((arg == "--output" || arg == "-o") && has)
      config.outputPath = argv[++i];
    else if (arg == "--submodel" && has)
    {
      const std::string value = argv[++i];
      config.submodel = (value == "narrowest" || value == "slim" || value == "nano")
                          ? NbSubmodelNarrowest
                          : NbSubmodelWidest;
    }
    else if (arg == "--block-size" && has)
      config.blockSize = static_cast<int>(std::strtol(argv[++i], nullptr, 10));
    else if (arg == "--variants" && has)
      config.variantsSpec = argv[++i];
    else if (arg == "--cpus" && has)
      config.cpusSpec = argv[++i];
    else if (arg == "--active-cpu" && has)
      config.activeCpu = static_cast<int>(std::strtol(argv[++i], nullptr, 10));
    else if (arg == "--warm-instances" && has)
      config.warmSpec = argv[++i];
    else if (arg == "--warmup-seconds" && has)
      config.warmupSeconds = std::strtod(argv[++i], nullptr);
    else if (arg == "--probe-seconds" && has)
      config.probeSeconds = std::strtod(argv[++i], nullptr);
    else if (arg == "--timing-seconds" && has)
      config.timingSeconds = std::strtod(argv[++i], nullptr);
    else if (arg == "--parity-seconds" && has)
      config.paritySeconds = std::strtod(argv[++i], nullptr);
    else if (arg == "--coexistence-seconds" && has)
      config.coexistenceSeconds = std::strtod(argv[++i], nullptr);
    else if (arg == "--activation-seconds" && has)
      config.activationSeconds = std::strtod(argv[++i], nullptr);
    else if (arg == "--max-instances" && has)
      config.maxInstances = static_cast<int>(std::strtol(argv[++i], nullptr, 10));
    else if (arg == "--counter-blocks" && has)
      config.counterBlocks = static_cast<int>(std::strtol(argv[++i], nullptr, 10));
    else if (arg == "--activation-reps" && has)
      config.activationReps = static_cast<int>(std::strtol(argv[++i], nullptr, 10));
    else if (arg == "--prewarm-ms" && has)
      config.prewarmMs = static_cast<int>(std::strtol(argv[++i], nullptr, 10));
    else if (arg == "--catchup-ms" && has)
      config.catchupMs = static_cast<int>(std::strtol(argv[++i], nullptr, 10));
    else if (arg == "--priority" && has)
      config.priority = static_cast<int>(std::strtol(argv[++i], nullptr, 10));
    else if (arg == "--counters" && has)
      countersSpec = argv[++i];
    else if (arg == "--only" && has)
      onlySpec = argv[++i];
    else if (arg == "--note" && has)
      config.note = argv[++i];
    else if (arg == "--list-cpus")
      config.listCpus = true;
    else if (arg == "--quiet" || arg == "-q")
      config.quiet = true;
    else if (arg == "--help" || arg == "-h")
    {
      usage();
      return 0;
    }
    else
    {
      std::fprintf(stderr, "unknown or incomplete option: %s\n", arg.c_str());
      return 2;
    }
  }

  if (config.listCpus)
  {
    long online = sysconf(_SC_NPROCESSORS_ONLN);
    std::printf("online cpus: %ld\n", online);
    std::printf("affinity:    %s\n", affinity_string().c_str());
    std::printf("isolated:    %s\n", isolated_cpus().c_str());
    std::printf("default plan: ");
    for (long cpu = online - 1; cpu >= 0; cpu--)
      std::printf("%s%ld", cpu == online - 1 ? "" : ",", cpu);
    std::printf("\n");
    return 0;
  }

  if (config.modelPath.empty() || config.audioPath.empty())
  {
    std::fprintf(stderr, "error: --model and --audio are both required\n\n");
    usage();
    return 2;
  }
  if (config.blockSize <= 0)
    die("--block-size must be positive");
  if (config.maxInstances < 1)
    die("--max-instances must be at least 1");

  if (!onlySpec.empty())
  {
    size_t pos = 0;
    while (pos <= onlySpec.size())
    {
      const size_t comma = onlySpec.find(',', pos);
      std::string piece =
        trimmed(onlySpec.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos));
      if (!piece.empty())
      {
        if (piece != "capacity" && piece != "coexistence" && piece != "activation")
          die("--only takes capacity, coexistence and/or activation");
        config.only.insert(piece);
      }
      if (comma == std::string::npos)
        break;
      pos = comma + 1;
    }
  }

  // --- Counters, cpus, warm list ------------------------------------------
  config.countersRequested = countersSpec != "none";
  if (countersSpec == "default")
    config.counterEvents = nb::Counters::default_events();
  else if (countersSpec != "none")
  {
    std::string spec = countersSpec;
    size_t pos = 0;
    while (pos <= spec.size())
    {
      const size_t comma = spec.find(',', pos);
      std::string piece = trimmed(spec.substr(pos, comma == std::string::npos ? std::string::npos
                                                                             : comma - pos));
      if (!piece.empty())
        config.counterEvents.push_back(piece);
      if (comma == std::string::npos)
        break;
      pos = comma + 1;
    }
  }

  if (!config.cpusSpec.empty())
    config.cpus = parse_int_list(config.cpusSpec);
  else
  {
    // Default to the machine's isolated cores when it declares any: those are
    // the render cores, and they are the only ones a FIFO worker can occupy
    // without starving the OS. A machine with no isolation gets every online
    // CPU, descending.
    const std::vector<int> isolated = parse_int_list(isolated_cpus());
    if (!isolated.empty())
    {
      config.cpus = isolated;
      std::sort(config.cpus.begin(), config.cpus.end(), std::greater<int>());
    }
    else
    {
      const long online = sysconf(_SC_NPROCESSORS_ONLN);
      for (long cpu = online - 1; cpu >= 0; cpu--)
        config.cpus.push_back(static_cast<int>(cpu));
    }
  }
  if (config.cpus.empty())
    die("no cpus");

  // A FIFO worker on a housekeeping core is not a measurement, it is a way to
  // make the machine unreachable: it cannot be preempted by sshd, the network
  // stack or systemd. When the kernel names its isolated cores, those are the
  // only ones a FIFO worker may use; the rest is a --priority 0 diagnostic.
  if (config.priority > 0)
  {
    const std::vector<int> isolated = parse_int_list(isolated_cpus());
    if (!isolated.empty())
    {
      std::string bad;
      for (int cpu : config.cpus)
        if (std::find(isolated.begin(), isolated.end(), cpu) == isolated.end())
        {
          if (!bad.empty())
            bad += ",";
          bad += std::to_string(cpu);
        }
      if (!bad.empty())
        die("cpu(s) " + bad + " are not isolated (isolated: " + isolated_cpus()
            + "). A FIFO worker there starves sshd and the network.\n"
              "  Use the render cores:  --cpus " + join_ints(isolated) + "\n"
              "  or measure the housekeeping cores deliberately with --priority 0.");
    }
  }
  {
    const std::vector<int> affinity = current_affinity();
    if (!affinity.empty())
    {
      bool ok = true;
      std::vector<int> missing;
      for (int cpu : config.cpus)
        if (std::find(affinity.begin(), affinity.end(), cpu) == affinity.end())
        {
          ok = false;
          missing.push_back(cpu);
        }
      if (!ok)
        die("this process may not run on cpu(s) " + join_ints(missing)
            + "; it is confined to " + affinity_string()
            + ". Run under sudo pedal-rt, which is the only slice that may use the render cores.");
    }
  }
  if (config.activeCpu < 0)
    config.activeCpu = config.cpus.front();
  if (std::find(config.cpus.begin(), config.cpus.end(), config.activeCpu) == config.cpus.end())
    die("--active-cpu must be one of --cpus");

  config.warmInstances = parse_int_list(config.warmSpec);
  std::sort(config.warmInstances.begin(), config.warmInstances.end());
  config.warmInstances.erase(std::unique(config.warmInstances.begin(), config.warmInstances.end()),
                             config.warmInstances.end());
  config.warmInstances.erase(
    std::remove_if(config.warmInstances.begin(), config.warmInstances.end(),
                   [](int value) { return value < 1; }),
    config.warmInstances.end());

  // --- Load ------------------------------------------------------------------
  const std::vector<uint8_t> nam = read_file(config.modelPath);
  if (nam.empty())
    die("could not read " + config.modelPath);
  Audio audio;
  std::string audioError;
  if (!load_wav(config.audioPath, audio, audioError))
    die(audioError);
  if (audio.sampleRate <= 0.0)
    die("the audio has no sample rate");

  char err[512] = {0};
  NbProbe probe{};
  {
    EngineApi upstream;
    upstream.name = "a2_fast";
    NB_FILL_BASE(upstream, nb_upstream);
#if defined(NAMBENCH_HAVE_A3RT)
    // An a3rt export (hayai's flat JSON) rather than a .nam: only a3rt can probe it.
    const std::string head(nam.begin(), nam.begin() + std::min<size_t>(nam.size(), 64));
    if (head.find("\"format\": \"a3rt\"") != std::string::npos)
      NB_FILL_BASE(upstream, nb_a3rt);
#endif
    if (upstream.probe(nam.data(), nam.size(), config.submodel, 0, &probe, err, sizeof(err)) != 0)
      die(std::string("probe failed: ") + err);
  }
  if (probe.sampleRate > 0.0 && probe.sampleRate != audio.sampleRate)
    die("the model expects " + std::to_string(static_cast<int>(probe.sampleRate))
        + " Hz but the audio is " + std::to_string(static_cast<int>(audio.sampleRate)) + " Hz");

  const Environment environment = capture_environment();
  const std::string governor = cpu_governor();
  const double temperatureStart = soc_temperature_c();
  if (!governor.empty() && governor != "performance")
    std::fprintf(stderr, "warning: CPU governor is '%s', not 'performance'; these numbers are not "
                         "comparable with any other run\n", governor.c_str());

  std::vector<Subject> subjects = build_lineup(probe, config);

  if (!config.quiet)
  {
    std::printf("%s — %s, %d cores, %s\n", environment.deviceModel.c_str(), environment.cpu.c_str(),
                environment.totalCores, environment.osVersion.c_str());
    std::printf("%zu frames, %.0f Hz, %.2f s; cpus %s; active %d; isolated '%s'\n",
                audio.samples.size(), audio.sampleRate, audio.durationSeconds(),
                join_ints(config.cpus).c_str(), config.activeCpu, isolated_cpus().c_str());
  }

  const double periodNs = static_cast<double>(config.blockSize) / audio.sampleRate * 1e9;
  if (!config.quiet)
    std::printf("block %.0f us; bar: every block <= the deadline, zero overruns\n", periodNs / 1e3);

  // --- Instance memory, once per subject ------------------------------------
  for (Subject& subject : subjects)
  {
    char createErr[512] = {0};
    const size_t before = malloc_in_use();
    NbModel* model = subject.api->create(nam.data(), nam.size(), config.submodel, 0,
                                        config.blockSize, createErr, sizeof(createErr));
    if (model != nullptr)
    {
      subject.instanceBytes = malloc_in_use() - before;
      if (subject.instanceBytes > 1u << 30)
        subject.instanceBytes = 0;
      subject.api->destroy(model);
    }
  }

  // --- Run ------------------------------------------------------------------
  std::vector<SoloResult> solos;
  std::vector<CapacityResult> capacities;
  std::vector<CoexistenceResult> coexistences;
  std::vector<ActivationResult> activations;

  for (const Subject& subject : subjects)
  {
    Runner runner(config, subject, nam, audio, config.counterEvents);
    if (!config.quiet)
      std::printf("\n%s (%s, %d ch, %.0f KiB/instance)\n", subject.name.c_str(),
                  engine_name(subject.expected), probe.channels,
                  static_cast<double>(subject.instanceBytes) / 1024.0);

    TrialStats solo = runner.reference();
    {
      SoloResult result;
      result.variant = subject.name;
      result.engine = engine_name(subject.expected);
      result.channels = probe.channels;
      result.ok = solo.ok;
      result.failure = solo.failure;
      result.meanUs = solo.meanNs / 1e3;
      result.p99Us = solo.p99Ns / 1e3;
      result.corePercent = solo.corePercentPerInstance;
      solos.push_back(result);
    }
    if (!solo.ok)
    {
      std::fprintf(stderr, "warning: %s has no usable solo reference: %s\n", subject.name.c_str(),
                   solo.failure.c_str());
      continue;
    }

    if (wanted(config, "capacity"))
    {
      for (int k = 1; k <= static_cast<int>(config.cpus.size()); k++)
      {
        CapacityResult result = measure_capacity(runner, k);
        if (!result.failure.empty())
        {
          std::fprintf(stderr, "warning: %s k=%d capacity failed: %s\n", subject.name.c_str(), k,
                       result.failure.c_str());
          if (runner.hardFailure)
          {
            std::fprintf(stderr, "error: %s\n", runner.hardMessage.c_str());
            return 2;
          }
        }
        capacities.push_back(result);
      }
    }

    if (wanted(config, "coexistence"))
    {
      const std::vector<int> warm = warm_cpus_for(config);
      if (!warm.empty())
      {
        std::vector<WorkerSpec> baselineSpecs;
        WorkerSpec active;
        active.cpu = config.activeCpu;
        active.instances = 1;
        active.seconds = config.coexistenceSeconds;
        active.captureParity = false;
        active.subject = &subject;
        baselineSpecs.push_back(active);
        std::vector<TrialStats> baselineStats = runner.run_workers(baselineSpecs);
        if (runner.hardFailure)
        {
          std::fprintf(stderr, "error: %s\n", runner.hardMessage.c_str());
          return 2;
        }
        for (int warmCount : config.warmInstances)
        {
          CoexistenceResult result = measure_coexistence(runner, warmCount, baselineStats.front());
          if (!result.failure.empty())
          {
            std::fprintf(stderr, "warning: %s w=%d coexistence failed: %s\n", subject.name.c_str(),
                         warmCount, result.failure.c_str());
            continue;
          }
          coexistences.push_back(result);
        }
      }
    }

    if (wanted(config, "activation"))
    {
      ActivationPair pair = measure_activation(runner, probe.channels);
      if (!pair.failure.empty())
        std::fprintf(stderr, "warning: %s activation failed: %s\n", subject.name.c_str(),
                     pair.failure.c_str());
      else
      {
        activations.push_back(pair.cold);
        activations.push_back(pair.resident);
      }
    }

    if (runner.hardFailure)
    {
      std::fprintf(stderr, "error: %s\n", runner.hardMessage.c_str());
      return 2;
    }
  }

  const double temperatureEnd = soc_temperature_c();

  // --- Report ---------------------------------------------------------------
  std::string json;
  json.reserve(1 << 18);
  char buffer[4096];
#if defined(__GNUC__)
  #pragma GCC diagnostic push
  #pragma GCC diagnostic ignored "-Wformat-security"
#endif
  auto append = [&](const char* format, auto... args) {
    std::snprintf(buffer, sizeof(buffer), format, args...);
    json += buffer;
  };

  json += "{\n";
  append("  \"schemaVersion\": 1,\n  \"producer\": \"nam_multimodel\",\n");
  append("  \"environment\": {\"deviceModel\": \"%s\", \"cpu\": \"%s\", \"platform\": \"%s\", "
         "\"architecture\": \"%s\", \"fpu\": \"%s\", \"osVersion\": \"%s\", \"totalCores\": %d, "
         "\"cpuGovernor\": \"%s\", \"isolatedCpus\": \"%s\", \"affinity\": \"%s\", "
         "\"cgroup\": \"%s\", \"workerPolicy\": \"%s\", \"workerPriority\": %d},\n",
         json_escape(environment.deviceModel).c_str(), json_escape(environment.cpu).c_str(),
         json_escape(environment.platform).c_str(), json_escape(environment.architecture).c_str(),
         json_escape(environment.fpu).c_str(), json_escape(environment.osVersion).c_str(),
         environment.totalCores, json_escape(governor).c_str(), json_escape(isolated_cpus()).c_str(),
         json_escape(affinity_string()).c_str(), json_escape(cgroup_of_self()).c_str(),
         config.priority > 0 ? "SCHED_FIFO" : "SCHED_OTHER", config.priority);
  append("  \"note\": \"%s\",\n", json_escape(config.note).c_str());
  append("  \"socTemperatureStartC\": %.1f,\n  \"socTemperatureEndC\": %.1f,\n",
         temperatureStart, temperatureEnd);
  append("  \"config\": {\"blockSize\": %d, \"blockPeriodUs\": %.3f, \"submodel\": \"%s\", "
         "\"warmupSeconds\": %.1f, \"probeSeconds\": %.1f, \"timingSeconds\": %.1f, "
         "\"paritySeconds\": %.1f, \"coexistenceSeconds\": %.1f, \"activationSeconds\": %.1f, "
         "\"maxInstances\": %d, \"counterBlocks\": %d, \"activationReps\": %d, "
         "\"prewarmMs\": %d, \"catchupMs\": %d, \"priority\": %d, \"cpus\": [",
         config.blockSize, periodNs / 1e3,
         config.submodel == NbSubmodelNarrowest ? "narrowest" : "widest", config.warmupSeconds,
         config.probeSeconds, config.timingSeconds, config.paritySeconds,
         config.coexistenceSeconds, config.activationSeconds, config.maxInstances,
         config.counterBlocks, config.activationReps, config.prewarmMs, config.catchupMs,
         config.priority);
  for (size_t i = 0; i < config.cpus.size(); i++)
    append("%s%d", i ? "," : "", config.cpus[i]);
  append("], \"activeCpu\": %d, \"warmInstances\": [", config.activeCpu);
  for (size_t i = 0; i < config.warmInstances.size(); i++)
    append("%s%d", i ? "," : "", config.warmInstances[i]);
  json += "]},\n";
  {
    json += "  \"counters\": {\"requested\": [";
    for (size_t i = 0; i < config.counterEvents.size(); i++)
      append("%s\"%s\"", i ? "," : "", json_escape(config.counterEvents[i]).c_str());
    append("], \"counterBlocks\": %d, \"budget\": %d},\n", config.counterBlocks,
           config.countersRequested ? nb::Counters::counter_budget() : 0);
  }
  append("  \"model\": {\"fileName\": \"%s\", \"channels\": %d, \"sampleRate\": %.1f},\n",
         json_escape(fs::path(config.modelPath).filename().string()).c_str(), probe.channels,
         probe.sampleRate);
  append("  \"audio\": {\"fileName\": \"%s\", \"frameCount\": %zu, \"sampleRate\": %.1f, "
         "\"durationSeconds\": %.6f},\n",
         json_escape(fs::path(config.audioPath).filename().string()).c_str(), audio.samples.size(),
         audio.sampleRate, audio.durationSeconds());

  json += "  \"solos\": [\n";
  for (size_t i = 0; i < solos.size(); i++)
  {
    const SoloResult& solo = solos[i];
    append("    {\"variant\": \"%s\", \"engine\": \"%s\", \"channels\": %d, \"ok\": %s, "
           "\"meanUs\": %.3f, \"p99Us\": %.3f, \"corePercent\": %.6f%s%s}",
           json_escape(solo.variant).c_str(), solo.engine.c_str(), solo.channels,
           solo.ok ? "true" : "false", solo.meanUs, solo.p99Us, solo.corePercent,
           solo.failure.empty() ? "" : ", \"failure\": \"",
           solo.failure.empty() ? "" : json_escape(solo.failure).c_str());
    if (!solo.failure.empty())
      json += "\"";
    json += (i + 1 < solos.size()) ? ",\n" : "\n";
  }
  json += "  ],\n";

  json += "  \"capacity\": [\n";
  for (size_t i = 0; i < capacities.size(); i++)
  {
    const CapacityResult& result = capacities[i];
    append("    {\"variant\": \"%s\", \"engine\": \"%s\", \"channels\": %d, \"cores\": %d, "
           "\"cpus\": [",
           json_escape(result.variant).c_str(), result.engine.c_str(), probe.channels,
           result.cores);
    for (size_t c = 0; c < result.cpus.size(); c++)
      append("%s%d", c ? "," : "", result.cpus[c]);
    append("], \"observedCpus\": [");
    for (size_t c = 0; c < result.fit.observedCpus.size(); c++)
      append("%s%d", c ? "," : "", result.fit.observedCpus[c]);
    append("], \"instancesPerCore\": %d, \"totalInstances\": %lld, \"fits\": %s, "
           "\"corePercentPerInstance\": %.4f, \"perInstanceMin\": %.4f, \"perInstanceMax\": %.4f, "
           "\"blockP50Us\": %.3f, \"blockP99Us\": %.3f, \"blockMaxUs\": %.3f, "
           "\"blockP99Percent\": %.4f, \"overruns\": %zu, \"lateBlocks\": %zu, "
           "\"blocks\": %zu, \"attempts\": %d, \"instanceBytes\": %zu, "
           "\"freqMinKhz\": %.0f, \"freqMaxKhz\": %.0f, \"parity\": %s, "
           "\"mismatchedSamples\": %zu, \"maxAbsDiff\": %.3e",
           result.fitInstances, result.totalInstances, result.fitInstances > 0 ? "true" : "false",
           result.fit.corePercentPerInstance, result.fit.perInstanceMin,
           result.fit.perInstanceMax, result.fit.p50Ns / 1e3, result.fit.p99Ns / 1e3,
           result.fit.maxNs / 1e3, result.fit.blockP99Percent, result.fit.overruns,
           result.fit.lateBlocks, result.fit.blocks, result.attempts,
           result.fit.instanceBytes, result.fit.freqMinKhz, result.fit.freqMaxKhz,
           result.fit.parity ? "true" : "false", result.fit.mismatchedSamples,
           result.fit.maxAbsDiff);
    if (!result.fit.counters.empty())
    {
      json += ", \"counters\": ";
      append_counters(json, result.fit.counters);
    }
    if (!result.failure.empty())
      append(", \"failure\": \"%s\"", json_escape(result.failure).c_str());
    json += ", \"curve\": [";
    for (size_t c = 0; c < result.curve.size(); c++)
    {
      const CapacityPoint& point = result.curve[c];
      append("%s{\"n\": %d, \"fits\": %s, \"corePercentPerInstance\": %.4f, "
             "\"blockP99Percent\": %.4f, \"blockP99Us\": %.3f, \"overruns\": %zu}",
             c ? ", " : "", point.instances, point.fits ? "true" : "false",
             point.corePercentPerInstance, point.blockP99Percent, point.blockP99Us,
             point.overruns);
    }
    json += "]}";
    json += (i + 1 < capacities.size()) ? ",\n" : "\n";
  }
  json += "  ],\n";

  json += "  \"coexistence\": [\n";
  for (size_t i = 0; i < coexistences.size(); i++)
  {
    const CoexistenceResult& result = coexistences[i];
    append("    {\"variant\": \"%s\", \"engine\": \"%s\", \"channels\": %d, \"activeCpu\": %d, "
           "\"observedActiveCpu\": %d, \"warmCpus\": [",
           json_escape(result.variant).c_str(), result.engine.c_str(), probe.channels,
           result.activeCpu, result.observedActiveCpu);
    for (size_t c = 0; c < result.warmCpus.size(); c++)
      append("%s%d", c ? "," : "", result.warmCpus[c]);
    append("], \"warmInstances\": %d, \"activeMeanUs\": %.3f, \"activeP99Us\": %.3f, "
           "\"activeMaxUs\": %.3f, \"activeP99Percent\": %.4f, \"overruns\": %zu, "
           "\"costMultiplier\": %.4f, \"warmLagBlocks\": %lld, \"warmOverruns\": %zu, "
           "\"ok\": %s%s}",
           result.warmInstances, result.activeMeanUs, result.activeP99Us, result.activeMaxUs,
           result.activeP99Percent, result.overruns, result.costMultiplier, result.warmLagBlocks,
           result.warmOverruns, result.ok ? "true" : "false",
           result.failure.empty() ? "" : ", \"failure\": \"");
    if (!result.failure.empty())
      json += json_escape(result.failure) + "\"";
    json += (i + 1 < coexistences.size()) ? ",\n" : "\n";
  }
  json += "  ],\n";

  json += "  \"activation\": [\n";
  for (size_t i = 0; i < activations.size(); i++)
  {
    const ActivationResult& result = activations[i];
    append("    {\"variant\": \"%s\", \"engine\": \"%s\", \"channels\": %d, \"kind\": \"%s\", "
           "\"warmCpu\": %d, \"observedActiveCpu\": %d, \"reps\": %d, "
           "\"readyMsMedian\": %.3f, \"readyMsMin\": %.3f, "
           "\"readyMsMax\": %.3f, \"activeP99PercentDuring\": %.4f, "
           "\"activeMaxUsDuring\": %.3f, \"overrunsDuring\": %zu, "
           "\"activeP99Percent\": %.4f, \"ok\": %s}",
           json_escape(result.variant).c_str(), result.engine.c_str(), probe.channels,
           result.kind.c_str(), result.warmCpu, result.observedActiveCpu, result.reps,
           result.readyMedianMs,
           result.readyMinMs, result.readyMaxMs, result.activeP99PercentDuring,
           result.activeMaxUsDuring, result.overrunsDuring, result.activeP99Percent,
           result.ok ? "true" : "false");
    json += (i + 1 < activations.size()) ? ",\n" : "\n";
  }
  json += "  ]\n}\n";
#if defined(__GNUC__)
  #pragma GCC diagnostic pop
#endif

  std::FILE* file = std::fopen(config.outputPath.string().c_str(), "wb");
  if (file == nullptr)
  {
    std::fprintf(stderr, "error: could not write %s\n", config.outputPath.string().c_str());
    return 1;
  }
  std::fwrite(json.data(), 1, json.size(), file);
  std::fclose(file);
  std::printf("\n  %s\n", config.outputPath.string().c_str());

  return 0;
}
