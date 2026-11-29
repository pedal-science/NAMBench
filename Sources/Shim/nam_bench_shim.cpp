// One implementation, compiled once per variant framework.
//
// The variant is selected entirely by build settings:
//   NB_PREFIX          symbol prefix, e.g. nb_upstream
//   NB_VARIANT_NAME    display name, e.g. "upstream"
//
// Everything else — sources, flags, include paths (including one shared Eigen
// tree) — is identical between the frameworks. That is the whole point: any
// measured difference has to come from the engine, not the build.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <string>
#include <vector>

#include <time.h>

#include "NAM/dsp.h"
#include "NAM/get_dsp.h"
#include "NAM/wavenet/a2_fast.h"

// Defined only for the build made from vendor/planar. Including the header is
// what makes NAM_A2_PLANAR visible here, and NAM_A2_PLANAR is what says whether
// this target actually got the kernels — the checkout alone does not, because
// the header gates itself on __aarch64__.
#if defined(NB_VENDOR_HAS_PLANAR)
  #include "NAM/wavenet/a2_planar.h"
#endif

#if defined(NB_ENABLE_SLIM_LAB)
  #include "slim_common.h"
#endif

#if defined(NB_ENABLE_FULL_LAB)
  #include "full_common.h"
#endif

#if defined(NB_ENABLE_A32_LAB)
  #include "a32_common.h"
#endif

#if defined(NB_ENABLE_X64_LAB)
  #include "x64_common.h"
#endif

#if defined(NB_ENABLE_T3K)
  #include "t3k_common.h"
#endif

#include "nam_bench_shim.h"
#include "nb_shim_timing.h"

#if !defined(NB_PREFIX)
  #error "NB_PREFIX must be defined (e.g. -DNB_PREFIX=nb_upstream)"
#endif
#if !defined(NB_VARIANT_NAME)
  #error "NB_VARIANT_NAME must be defined (e.g. -DNB_VARIANT_NAME=upstream, unquoted)"
#endif

// a2_fast is the upstream variant's whole subject, so its absence is a build
// error, not a silent fallback to the generic engine.
#if !defined(NAM_ENABLE_A2_FAST)
  #error "NAM_ENABLE_A2_FAST must be defined for every variant"
#endif

#define NB_CAT_(a, b) a##b
#define NB_CAT(a, b) NB_CAT_(a, b)
#define NB_FN(suffix) NB_CAT(NB_PREFIX, suffix)

// Stringized here rather than passed pre-quoted, so no escaped quotes have to
// survive the trip through Xcode build settings.
#define NB_STRINGIFY_(x) #x
#define NB_STRINGIFY(x) NB_STRINGIFY_(x)

// Denormal flushing and the benchmark clock live in nb_shim_timing.h, shared
// with the IR shim so both time a process loop the same way.

namespace
{

void set_error(char* err, size_t errLen, const std::string& message)
{
  if (err == nullptr || errLen == 0)
    return;
  std::snprintf(err, errLen, "%s", message.c_str());
}

/// Which submodel of a .nam we are going to run.
struct Selection
{
  const nlohmann::json* model = nullptr;
  int32_t index = -1;
  int32_t count = 0;
  double maxValue = 0.0;
};

/// Pick one submodel out of a .nam.
///
/// A2 captures ship as a SlimmableContainer holding a nano submodel
/// (channels 3, max_value 0.5) and a full submodel (channels 8, max_value 1.0).
/// `Widest`/`Narrowest` select by max_value rather than by position, so
/// ordering changes in the trainer cannot silently switch which one is
/// measured; `Index` is the escape hatch for containers with more than two.
///
/// The chosen submodel's "model" object has exactly the same key set as a
/// top-level .nam (version/metadata/architecture/config/weights/sample_rate),
/// so it can be handed straight to get_dsp. Its layers carry no "slimmable"
/// object, so create_config routes it to the engine detectors rather than back
/// into the slimmable path.
bool select_submodel(const nlohmann::json& root, NbSubmodel mode, int32_t index, Selection& out,
                     std::string& error)
{
  const auto configIt = root.find("config");
  if (configIt != root.end() && configIt->is_object())
  {
    const auto submodelsIt = configIt->find("submodels");
    if (submodelsIt != configIt->end() && submodelsIt->is_array() && !submodelsIt->empty())
    {
      const int32_t count = static_cast<int32_t>(submodelsIt->size());
      int32_t chosen = -1;
      double chosenValue = 0.0;

      if (mode == NbSubmodelIndex)
      {
        if (index < 0 || index >= count)
        {
          error = "submodel index " + std::to_string(index) + " is out of range (container has "
                  + std::to_string(count) + ")";
          return false;
        }
        const auto& submodel = (*submodelsIt)[static_cast<size_t>(index)];
        if (!submodel.is_object() || submodel.find("model") == submodel.end())
        {
          error = "submodel " + std::to_string(index) + " has no \"model\" object";
          return false;
        }
        chosen = index;
        chosenValue = submodel.value("max_value", 0.0);
      }
      else
      {
        const bool widest = (mode != NbSubmodelNarrowest);
        double best = widest ? -std::numeric_limits<double>::infinity()
                             : std::numeric_limits<double>::infinity();
        for (size_t i = 0; i < submodelsIt->size(); i++)
        {
          const auto& submodel = (*submodelsIt)[i];
          if (!submodel.is_object() || submodel.find("model") == submodel.end())
            continue;
          const double value =
            submodel.value("max_value", widest ? -std::numeric_limits<double>::infinity()
                                               : std::numeric_limits<double>::infinity());
          if (widest ? (value > best) : (value < best))
          {
            best = value;
            chosen = static_cast<int32_t>(i);
          }
        }

        if (chosen < 0)
        {
          error = "container has a submodels array but no entry with a \"model\" object";
          return false;
        }
        chosenValue = best;
      }

      out.model = &(*submodelsIt)[static_cast<size_t>(chosen)]["model"];
      out.index = chosen;
      out.count = count;
      out.maxValue = chosenValue;
      return true;
    }
  }

  // A plain, non-container .nam. Any mode gives the same single model, but an
  // explicit index other than 0 is a caller mistake worth reporting.
  if (mode == NbSubmodelIndex && index > 0)
  {
    error = "this .nam is not a container, so submodel index " + std::to_string(index)
            + " does not exist";
    return false;
  }
  out.model = &root;
  out.index = -1;
  out.count = 0;
  out.maxValue = 0.0;
  return true;
}

#if defined(NB_ENABLE_SLIM_LAB)
/// Which experimental kernel _create will build. Negative means "none chosen
/// yet", in which case this build behaves exactly like `upstream`.
int g_slim_kernel = -1;
#endif

#if defined(NB_ENABLE_FULL_LAB)
/// The same, for the full-path lab. Negative means "none chosen yet", in which
/// case this build behaves exactly like `upstream` — a2_fast is this lab's
/// reference, and the one its control kernel is validated against.
int g_full_kernel = -1;
#endif

#if defined(NB_ENABLE_A32_LAB)
/// The same, for the 32-bit ARM lab. Negative means "none chosen yet", in which
/// case this build behaves exactly like `upstream` — a2_fast is this lab's only
/// reference, at both channel counts.
int g_a32_kernel = -1;
#endif

#if defined(NB_ENABLE_X64_LAB)
/// The same, for the x86_64 AVX2 lab. Negative means "none chosen yet".
int g_x64_kernel = -1;
#endif

/// Report which engine this build will actually route `modelConfig` to.
///
/// This mirrors wavenet::create_config rather than trusting the build flags,
/// so the caller can compare this against what it expects and refuse to run
/// on a mismatch rather than silently measuring the wrong thing.
NbEngine detect_engine(const nlohmann::json& modelConfig, int32_t* channels)
{
  // is_a2_shape is the only detector that yields a channel count, and it is
  // compiled into both variants, so use it for reporting either way.
  int a2Channels = 0;
  const bool isA2 = nam::wavenet::a2_fast::is_a2_shape(modelConfig, &a2Channels);
  if (channels != nullptr)
    *channels = isA2 ? static_cast<int32_t>(a2Channels) : 0;

#if defined(NB_ENABLE_FULL_LAB)
  // Until a kernel is selected this falls through and reports a2_fast, exactly
  // as the plain `upstream` build does — the full lab is built from
  // vendor/upstream, and a2_fast is the reference its candidates are measured
  // against.
  if (g_full_kernel >= 0 && isA2 && a2Channels == fulllab::kChannels)
    return NbEngineFull;
#endif

#if defined(NB_VENDOR_HAS_PLANAR) && defined(NAM_A2_PLANAR)
  // Mirrors A2FastConfig::create on the planar branch, which does:
  //
  //     if (auto planar = create_a2_planar_model(channels, weights, rate))
  //       return planar;
  //     return create_a2_fast_reference_model(channels, ...);
  //
  // and create_a2_planar_model returns nullptr for any channel count other than
  // 3 or 8. Restating the dispatcher rather than trusting the build flag matters
  // here for the same reason it does elsewhere in this function: this is a
  // fallthrough, and a silent one.
  if (isA2 && (a2Channels == 3 || a2Channels == 8))
    return NbEnginePlanar;
  return isA2 ? NbEngineA2Fast : NbEngineGeneric;
#elif defined(NB_ENABLE_SLIM_LAB)
  // _create bypasses get_dsp entirely once a kernel has been chosen, so report
  // what will actually run rather than what create_config would have picked.
  if (g_slim_kernel >= 0 && isA2 && a2Channels == slimlab::kChannels)
    return NbEngineSlim;
  return isA2 ? NbEngineA2Fast : NbEngineGeneric;
#elif defined(NB_ENABLE_A32_LAB)
  // Same rule as the slim lab, with one extra condition. This lab carries
  // kernels for both channel counts, so the selected kernel's own channel count
  // is what has to match — not a lab-wide constant. Asking a 3-channel kernel to
  // run the 8-channel submodel then reports a2_fast, which the driver's engine
  // assertion rejects, rather than silently building something else.
  if (g_a32_kernel >= 0 && isA2 && a2Channels == a32lab::kernel_channels(g_a32_kernel))
    return NbEngineA32;
  return isA2 ? NbEngineA2Fast : NbEngineGeneric;
#elif defined(NB_ENABLE_X64_LAB)
  if (g_x64_kernel >= 0 && isA2 && a2Channels == x64lab::kernel_channels(g_x64_kernel))
    return NbEngineX64;
  return isA2 ? NbEngineA2Fast : NbEngineGeneric;
#elif defined(NB_ENABLE_T3K)
  // A whole engine, not a lab: the generated A2-Lite and A2-Full translation
  // units are what this variant exists to measure, at the only channel counts
  // they were generated for. Anything else is refused by _create below rather
  // than falling through to a2_fast, which is a different engine.
  if (isA2 && (a2Channels == 3 || a2Channels == 8))
    return NbEngineT3k;
  return isA2 ? NbEngineA2Fast : NbEngineGeneric;
#else
  return isA2 ? NbEngineA2Fast : NbEngineGeneric;
#endif
}

} // namespace

// --- Model handle ------------------------------------------------------------

struct NbModel
{
  std::unique_ptr<nam::DSP> dsp;
  NbEngine engine = NbEngineUnknown;
  int32_t channels = 0;
  double sampleRate = 0.0;
  int32_t blockSize = 64;
  std::vector<NAM_SAMPLE> scratch;
  // Input side of _process_block's float -> NAM_SAMPLE conversion. Sized with
  // scratch, so a block never allocates.
  std::vector<NAM_SAMPLE> inScratch;
};

// --- Exported API ------------------------------------------------------------

extern "C" {

NB_EXPORT const char* NB_FN(_variant_name)(void)
{
  return NB_STRINGIFY(NB_VARIANT_NAME);
}

NB_EXPORT int NB_FN(_has_fused)(void)
{
  // The fused engine has been retired from every variant; this always answers
  // false now. Kept only because it is generated once, here, for every
  // variant prefix by the shared NB_DECLARE_VARIANT macro.
  return 0;
}

NB_EXPORT int NB_FN(_probe)(const uint8_t* namBytes, size_t len, NbSubmodel mode, int32_t index, NbProbe* out,
                            char* err, size_t errLen)
{
  if (namBytes == nullptr || len == 0 || out == nullptr)
  {
    set_error(err, errLen, "probe: null or empty input");
    return 1;
  }

  try
  {
    const auto root = nlohmann::json::parse(namBytes, namBytes + len);

    Selection selection;
    std::string selectionError;
    if (!select_submodel(root, mode, index, selection, selectionError))
    {
      set_error(err, errLen, selectionError);
      return 1;
    }

    const nlohmann::json& model = *selection.model;
    const auto configIt = model.find("config");
    if (configIt == model.end() || !configIt->is_object())
    {
      set_error(err, errLen, "selected model has no \"config\" object");
      return 1;
    }

    int32_t channels = 0;
    out->engine = detect_engine(*configIt, &channels);
    out->channels = channels;
    out->sampleRate = nam::get_sample_rate_from_nam_file(model);
    out->submodelIndex = selection.index;
    out->submodelCount = selection.count;
    out->submodelMaxValue = selection.maxValue;
    return 0;
  }
  catch (const std::exception& e)
  {
    set_error(err, errLen, std::string("probe failed: ") + e.what());
    return 1;
  }
}

NB_EXPORT NbModel* NB_FN(_create)(const uint8_t* namBytes, size_t len, NbSubmodel mode, int32_t index,
                                  int32_t blockSize, char* err, size_t errLen)
{
  if (namBytes == nullptr || len == 0)
  {
    set_error(err, errLen, "create: null or empty input");
    return nullptr;
  }
  if (blockSize <= 0)
  {
    set_error(err, errLen, "create: blockSize must be positive");
    return nullptr;
  }

  try
  {
    const auto root = nlohmann::json::parse(namBytes, namBytes + len);

    Selection selection;
    std::string selectionError;
    if (!select_submodel(root, mode, index, selection, selectionError))
    {
      set_error(err, errLen, selectionError);
      return nullptr;
    }

    const nlohmann::json& model = *selection.model;
    const auto configIt = model.find("config");
    if (configIt == model.end() || !configIt->is_object())
    {
      set_error(err, errLen, "selected model has no \"config\" object");
      return nullptr;
    }

    int32_t channels = 0;
    const NbEngine engine = detect_engine(*configIt, &channels);

#if defined(NB_ENABLE_SLIM_LAB) || defined(NB_ENABLE_FULL_LAB) || defined(NB_ENABLE_A32_LAB) \
  || defined(NB_ENABLE_X64_LAB) || defined(NB_ENABLE_T3K)
    // Lab kernels and whole alternative engines are not reachable through
    // create_config — that is the point of a lab — so one is built directly
    // from the same weight stream get_dsp would have handed to the engine it
    // stands in for.
    const auto lab_weights = [&](std::vector<float>& out) -> bool {
      const auto weightsIt = model.find("weights");
      if (weightsIt == model.end() || !weightsIt->is_array())
      {
        set_error(err, errLen, "selected model has no \"weights\" array");
        return false;
      }
      out = weightsIt->get<std::vector<float>>();
      return true;
    };
#endif

    std::unique_ptr<nam::DSP> dsp;
    bool built = false;

#if defined(NB_ENABLE_FULL_LAB)
    if (engine == NbEngineFull)
    {
      std::vector<float> lab_w;
      if (!lab_weights(lab_w))
        return nullptr;
      dsp = fulllab::create(g_full_kernel, *configIt, std::move(lab_w),
                            nam::get_sample_rate_from_nam_file(model));
      built = true;
    }
#endif

#if defined(NB_ENABLE_SLIM_LAB)
    if (!built && engine == NbEngineSlim)
    {
      std::vector<float> lab_w;
      if (!lab_weights(lab_w))
        return nullptr;
      dsp = slimlab::create(g_slim_kernel, *configIt, std::move(lab_w),
                            nam::get_sample_rate_from_nam_file(model));
      built = true;
    }
#endif

#if defined(NB_ENABLE_A32_LAB)
    if (!built && engine == NbEngineA32)
    {
      std::vector<float> lab_w;
      if (!lab_weights(lab_w))
        return nullptr;
      dsp = a32lab::create(g_a32_kernel, *configIt, std::move(lab_w),
                           nam::get_sample_rate_from_nam_file(model));
      built = true;
    }
#endif

#if defined(NB_ENABLE_X64_LAB)
    if (!built && engine == NbEngineX64)
    {
      std::vector<float> lab_w;
      if (!lab_weights(lab_w))
        return nullptr;
      dsp = x64lab::create(g_x64_kernel, *configIt, std::move(lab_w),
                           nam::get_sample_rate_from_nam_file(model));
      built = true;
    }
#endif

#if defined(NB_ENABLE_T3K)
    if (!built && engine == NbEngineT3k)
    {
      std::vector<float> t3k_w;
      if (!lab_weights(t3k_w))
        return nullptr;
      dsp = t3klab::create(t3k_w, channels, nam::get_sample_rate_from_nam_file(model), blockSize);
      built = true;
    }
    if (!built)
    {
      // Unlike the labs, this variant has no second engine to fall back to: the
      // fetched tree is a pair of generated A2 kernels, not a full NAM
      // implementation. Reaching here means the model is not the A2 shape this
      // variant is built for, and building a2_fast instead would put the
      // reference's number under `t3k_embedded`.
      set_error(err, errLen,
                "t3k_embedded serves the A2 shape at 3 or 8 channels only; this capture is "
                + std::to_string(channels) + " channels");
      return nullptr;
    }
#endif

    if (!built)
    {
      // Skip the load-time prewarm; the benchmark's own warm-up loop runs the
      // whole file repeatedly, which settles far more than prewarm() does.
      nam::DspLoadOptions options;
      options.prewarm = false;
      dsp = nam::get_dsp(model, options);
    }

    if (!dsp)
    {
      set_error(err, errLen, "get_dsp returned null");
      return nullptr;
    }

    auto handle = std::make_unique<NbModel>();
    handle->dsp = std::move(dsp);
    handle->engine = engine;
    handle->channels = channels;
    handle->sampleRate = handle->dsp->GetExpectedSampleRate();
    if (handle->sampleRate <= 0.0)
      handle->sampleRate = 48000.0;
    handle->blockSize = blockSize;
    handle->scratch.assign(static_cast<size_t>(blockSize), NAM_SAMPLE(0));
    handle->inScratch.assign(static_cast<size_t>(blockSize), NAM_SAMPLE(0));

    handle->dsp->SetPrewarmOnReset(false);
    handle->dsp->Reset(handle->sampleRate, blockSize);

    return handle.release();
  }
  catch (const std::exception& e)
  {
    set_error(err, errLen, std::string("create failed: ") + e.what());
    return nullptr;
  }
}

NB_EXPORT void NB_FN(_destroy)(NbModel* model)
{
  delete model;
}

NB_EXPORT NbEngine NB_FN(_engine)(const NbModel* model)
{
  return model != nullptr ? model->engine : NbEngineUnknown;
}

NB_EXPORT int32_t NB_FN(_channels)(const NbModel* model)
{
  return model != nullptr ? model->channels : 0;
}

NB_EXPORT double NB_FN(_sample_rate)(const NbModel* model)
{
  return model != nullptr ? model->sampleRate : 0.0;
}

NB_EXPORT void NB_FN(_reset)(NbModel* model, double sampleRate, int32_t blockSize)
{
  if (model == nullptr || !model->dsp || blockSize <= 0)
    return;

  model->blockSize = blockSize;
  if (model->scratch.size() != static_cast<size_t>(blockSize))
    model->scratch.assign(static_cast<size_t>(blockSize), NAM_SAMPLE(0));
  if (model->inScratch.size() != static_cast<size_t>(blockSize))
    model->inScratch.assign(static_cast<size_t>(blockSize), NAM_SAMPLE(0));

  // SetPrewarmOnReset(false) was set at construction, so this only rewinds
  // state and buffer sizes — no prewarm cost, and callers keep it outside the
  // timed region regardless.
  model->dsp->Reset(sampleRate > 0.0 ? sampleRate : model->sampleRate, blockSize);
}

NB_EXPORT uint64_t NB_FN(_process)(NbModel* model, const double* in, size_t frames, double* out,
                                   double* outChecksum)
{
  if (model == nullptr || !model->dsp || in == nullptr || frames == 0)
    return 0;

  const size_t blockSize = static_cast<size_t>(model->blockSize);
  const bool wantChecksum = outChecksum != nullptr;
  double checksum = 0.0;

  const uint64_t previousFpcr = denormals_disable();
  const uint64_t start = now_ns();

  for (size_t offset = 0; offset < frames;)
  {
    const size_t count = std::min(blockSize, frames - offset);

    // process() takes input[channel][frame]; this model is mono in, mono out,
    // so each "channel array" is a single pointer into the shared buffers.
    NAM_SAMPLE* inputChannel = const_cast<NAM_SAMPLE*>(in + offset);
    NAM_SAMPLE* outputChannel = (out != nullptr) ? (out + offset) : model->scratch.data();
    NAM_SAMPLE* input[1] = {inputChannel};
    NAM_SAMPLE* output[1] = {outputChannel};

    model->dsp->process(input, output, static_cast<int>(count));

    // Only summed when the caller asks. Timed passes pass null so the measured
    // region is process() and nothing else; the work still cannot be elided,
    // because process() is a virtual call across a dylib boundary.
    if (wantChecksum)
    {
      for (size_t i = 0; i < count; i++)
        checksum += static_cast<double>(outputChannel[i]);
    }

    offset += count;
  }

  const uint64_t elapsed = now_ns() - start;
  denormals_restore(previousFpcr);

  if (wantChecksum)
    *outChecksum = checksum;

  return elapsed;
}

NB_EXPORT int NB_FN(_process_block)(NbModel* model, const float* in, float* out, int32_t frames)
{
  if (model == nullptr || !model->dsp || in == nullptr || out == nullptr || frames <= 0 ||
      frames > model->blockSize)
    return -1;

  const size_t count = static_cast<size_t>(frames);
  NAM_SAMPLE* inputChannel = model->inScratch.data();
  NAM_SAMPLE* outputChannel = model->scratch.data();
  for (size_t i = 0; i < count; i++)
    inputChannel[i] = static_cast<NAM_SAMPLE>(in[i]);

  NAM_SAMPLE* input[1] = {inputChannel};
  NAM_SAMPLE* output[1] = {outputChannel};
  model->dsp->process(input, output, frames);

  for (size_t i = 0; i < count; i++)
    out[i] = static_cast<float>(outputChannel[i]);
  return 0;
}

#if defined(NB_ENABLE_SLIM_LAB)

NB_EXPORT int NB_FN(_kernel_count)(void)
{
  return slimlab::kernel_count();
}

NB_EXPORT const char* NB_FN(_kernel_name)(int index)
{
  return slimlab::kernel_name(index);
}

NB_EXPORT int NB_FN(_select_kernel)(int index)
{
  if (index < 0 || index >= slimlab::kernel_count())
    return 1;
  g_slim_kernel = index;
  return 0;
}

NB_EXPORT int NB_FN(_kernel_channels)(int index)
{
  if (index < 0 || index >= slimlab::kernel_count())
    return -1;
  return slimlab::kChannels;
}

NB_EXPORT int NB_FN(_kernel_exact)(int index)
{
  // Only the verbatim port claims exactness here; every other slim candidate
  // reassociates deliberately and is held to the dB floor. This restates the
  // rule Scripts/compare-conformance.py has always applied by name, so that the
  // two labs answer the same question the same way.
  const char* name = slimlab::kernel_name(index);
  if (name == nullptr)
    return -1;
  const std::string n(name);
  return (n.size() >= 8 && n.compare(n.size() - 8, 8, "baseline") == 0) ? 1 : 0;
}

#endif // NB_ENABLE_SLIM_LAB

#if defined(NB_ENABLE_FULL_LAB)

NB_EXPORT int NB_FN(_kernel_count)(void)
{
  return fulllab::kernel_count();
}

NB_EXPORT const char* NB_FN(_kernel_name)(int index)
{
  return fulllab::kernel_name(index);
}

NB_EXPORT int NB_FN(_select_kernel)(int index)
{
  if (index < 0 || index >= fulllab::kernel_count())
    return 1;
  g_full_kernel = index;
  return 0;
}

NB_EXPORT int NB_FN(_kernel_channels)(int index)
{
  if (index < 0 || index >= fulllab::kernel_count())
    return -1;
  return fulllab::kChannels;
}

NB_EXPORT int NB_FN(_kernel_exact)(int index)
{
  // As in the slim lab: the verbatim port (a2_baseline) claims exactness,
  // everything else is held to the dB floor — except the output-major
  // *_eigen candidates, which keep the reference's per-tap-partial order on
  // purpose and are checked bit-identical by the driver's parity pass.
  const char* name = fulllab::kernel_name(index);
  if (name == nullptr)
    return -1;
  const std::string n(name);
  if (n.size() >= 8 && n.compare(n.size() - 8, 8, "baseline") == 0)
    return 1;
  if (n.size() >= 6 && n.compare(n.size() - 6, 6, "_eigen") == 0)
    return 1;
  return 0;
}

#endif // NB_ENABLE_FULL_LAB

#if defined(NB_ENABLE_A32_LAB)

NB_EXPORT int NB_FN(_kernel_count)(void)
{
  return a32lab::kernel_count();
}

NB_EXPORT const char* NB_FN(_kernel_name)(int index)
{
  return a32lab::kernel_name(index);
}

NB_EXPORT int NB_FN(_select_kernel)(int index)
{
  if (index < 0 || index >= a32lab::kernel_count())
    return 1;
  g_a32_kernel = index;
  return 0;
}

NB_EXPORT int NB_FN(_kernel_channels)(int index)
{
  return a32lab::kernel_channels(index);
}

NB_EXPORT int NB_FN(_kernel_exact)(int index)
{
  return a32lab::kernel_exact(index);
}

#endif // NB_ENABLE_A32_LAB

#if defined(NB_ENABLE_X64_LAB)

NB_EXPORT int NB_FN(_kernel_count)(void)
{
  return x64lab::kernel_count();
}

NB_EXPORT const char* NB_FN(_kernel_name)(int index)
{
  return x64lab::kernel_name(index);
}

NB_EXPORT int NB_FN(_select_kernel)(int index)
{
  if (index < 0 || index >= x64lab::kernel_count())
    return 1;
  g_x64_kernel = index;
  return 0;
}

NB_EXPORT int NB_FN(_kernel_channels)(int index)
{
  return x64lab::kernel_channels(index);
}

NB_EXPORT int NB_FN(_kernel_exact)(int index)
{
  return x64lab::kernel_exact(index);
}

#endif // NB_ENABLE_X64_LAB

} // extern "C"
