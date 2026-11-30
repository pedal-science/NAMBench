// nb_a3rt: the hayai A3 runtime (a3rt) behind NAMBench's engine shim.
//
// a3rt runs A3Net graphs: A2's dilated conv layers plus the multirate far-field layer of the
// C3 candidate. A2 itself is one such graph, so the same engine can run an A2 capture and an
// A3 student of it, which is the comparison this engine exists for.
//
// It does not read .nam files. Its input is the flat "a3rt" JSON that hayai's exporter writes
// (`python -I -m a3.export.rt model.nam out.a3rt.json`), because an A3 layer needs data a .nam
// does not carry (the multirate layer's minimum-phase filter taps). For an A2 capture the
// export takes the Full submodel. The submodel selector is therefore refused unless it is the
// default: a "narrowest" request cannot be honoured by a file that holds one model.
//
// Like every engine here it works in float32 internally and converts at the block boundary,
// which is the conversion the shipping plugin pays too.
#include "nam_bench_shim.h"
#include "nb_shim_timing.h"

#include "a3rt.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

extern "C"
{
NB_DECLARE_VARIANT(nb_a3rt)
}

struct NbModel
{
  std::unique_ptr<a3rt::Engine> engine;
  int32_t channels = 0;
  int32_t blockSize = 64;
  std::vector<float> in, out;
};

namespace
{

void set_error(char* err, size_t len, const std::string& message)
{
  if (err != nullptr && len > 0)
    std::snprintf(err, len, "%s", message.c_str());
}

bool parse(const uint8_t* bytes, size_t len, NbSubmodel mode, a3rt::ModelSpec& spec, char* err, size_t errLen)
{
  if (mode != NbSubmodelWidest)
  {
    set_error(err, errLen, "a3rt: an a3rt file holds one model; only the default submodel selection applies");
    return false;
  }
  try
  {
    spec = a3rt::parse_model(std::string(reinterpret_cast<const char*>(bytes), len));
    return true;
  }
  catch (const std::exception& e)
  {
    set_error(err, errLen, e.what());
    return false;
  }
}

} // namespace

extern "C"
{

NB_EXPORT const char* nb_a3rt_variant_name(void) { return "a3rt"; }
NB_EXPORT int nb_a3rt_has_fused(void) { return 0; }

NB_EXPORT int nb_a3rt_probe(const uint8_t* bytes, size_t len, NbSubmodel mode, int32_t, NbProbe* out, char* err,
                            size_t errLen)
{
  a3rt::ModelSpec spec;
  if (out == nullptr || !parse(bytes, len, mode, spec, err, errLen))
    return -1;
  // The block scratch is thread-local; touching it here keeps its one-off allocation out of
  // the driver's per-instance heap measurement, which brackets _create on this thread.
  a3rt::prepare_thread();
  *out = NbProbe{};
  out->engine = NbEngineA3rt;
  out->channels = spec.channels;
  out->sampleRate = 48000.0;
  return 0;
}

NB_EXPORT NbModel* nb_a3rt_create(const uint8_t* bytes, size_t len, NbSubmodel mode, int32_t, int32_t blockSize,
                                  char* err, size_t errLen)
{
  if (blockSize <= 0)
  {
    set_error(err, errLen, "create: blockSize must be positive");
    return nullptr;
  }
  a3rt::ModelSpec spec;
  if (!parse(bytes, len, mode, spec, err, errLen))
    return nullptr;
  try
  {
    a3rt::prepare_thread();
    auto model = std::make_unique<NbModel>();
    model->engine = a3rt::create(spec, blockSize);
    model->engine->clear(); // _create does not prewarm; the driver owns prewarm
    model->channels = spec.channels;
    model->blockSize = blockSize;
    model->in.assign(size_t(blockSize), 0.f);
    model->out.assign(size_t(blockSize), 0.f);
    return model.release();
  }
  catch (const std::exception& e)
  {
    set_error(err, errLen, e.what());
    return nullptr;
  }
}

NB_EXPORT void nb_a3rt_destroy(NbModel* model) { delete model; }
NB_EXPORT NbEngine nb_a3rt_engine(const NbModel* model) { return model ? NbEngineA3rt : NbEngineUnknown; }
NB_EXPORT int32_t nb_a3rt_channels(const NbModel* model) { return model ? model->channels : 0; }
NB_EXPORT double nb_a3rt_sample_rate(const NbModel*) { return 48000.0; }

NB_EXPORT void nb_a3rt_reset(NbModel* model, double, int32_t blockSize)
{
  if (model == nullptr || blockSize <= 0)
    return;
  if (blockSize != model->blockSize)
  {
    // a3rt accepts any block size up to the one it was created with; a larger one is an
    // allocation, which only a non-real-time reset may do.
    if (blockSize > model->engine->max_block())
      return;
    model->blockSize = blockSize;
  }
  model->engine->clear(); // "Never prewarms"
}

NB_EXPORT uint64_t nb_a3rt_process(NbModel* model, const double* in, size_t frames, double* out,
                                   double* outChecksum)
{
  if (model == nullptr || in == nullptr || frames == 0)
    return 0;
  const size_t blockSize = size_t(model->blockSize);
  const bool wantChecksum = outChecksum != nullptr;
  double checksum = 0.0;

  const uint64_t previousFpcr = denormals_disable();
  const uint64_t start = now_ns();
  for (size_t offset = 0; offset < frames;)
  {
    const size_t count = std::min(blockSize, frames - offset);
    for (size_t i = 0; i < count; i++)
      model->in[i] = static_cast<float>(in[offset + i]);
    model->engine->process(model->in.data(), model->out.data(), int(count));
    if (out != nullptr)
      for (size_t i = 0; i < count; i++)
        out[offset + i] = static_cast<double>(model->out[i]);
    if (wantChecksum)
      for (size_t i = 0; i < count; i++)
        checksum += static_cast<double>(model->out[i]);
    offset += count;
  }
  const uint64_t elapsed = now_ns() - start;
  denormals_restore(previousFpcr);
  if (wantChecksum)
    *outChecksum = checksum;
  return elapsed;
}

NB_EXPORT int nb_a3rt_process_block(NbModel* model, const float* in, float* out, int32_t frames)
{
  if (model == nullptr || in == nullptr || out == nullptr || frames <= 0 || frames > model->blockSize)
    return -1;
  model->engine->process(in, out, frames);
  return 0;
}

} // extern "C"
