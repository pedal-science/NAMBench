#include "t3k_common.h"

#if defined(NB_ENABLE_T3K)

  #include <stdexcept>
  #include <string>

// The generated headers have no extern "C" guards of their own.
extern "C"
{
  #include "nam_a2full.h"
  #include "nam_a2lite.h"
}

namespace t3klab
{

namespace
{

/// One engine instance and the memory it owns.
///
/// The engine keeps no state of its own: the weights, the running instance and
/// the ring buffers are all caller-owned, which is why they are members here
/// rather than part of the fetched `.c`. A2-Full's state alone is ~290 KB, so
/// the object is heap-allocated by `create` — never put one on the stack.
template <typename Weights, typename Instance, typename State> struct Engine
{
  Weights weights;
  Instance instance;
  State state;
};

struct LiteEngine
{
  using Storage = Engine<nam_a2lite_weights_t, nam_a2lite_t, nam_a2lite_state_t>;
};

struct FullEngine
{
  using Storage = Engine<nam_a2full_weights_t, nam_a2full_t, nam_a2full_state_t>;
};

/// A `nam::DSP` over one instance of the generated engine.
///
/// The benchmark protocol is double (NAM_SAMPLE), the engine is float32. The
/// per-block conversion is the only thing this class adds to the measured
/// path; see the note in t3k_common.h.
class T3kModel : public nam::DSP
{
public:
  T3kModel(const std::vector<float>& weights, int channels, double sampleRate)
  : nam::DSP(1, 1, sampleRate)
  , _channels(channels)
  {
    const int count = static_cast<int>(weights.size());

    if (_channels == 3)
    {
      if (count != 1871)
        throw std::runtime_error("t3k_embedded: A2-Lite takes 1871 weights, got "
                                 + std::to_string(count));
      _lite = std::make_unique<LiteEngine::Storage>();
      if (nam_a2lite_load_weights(&_lite->weights, weights.data(), count) != 0)
        throw std::runtime_error("t3k_embedded: the A2-Lite weight loader rejected the stream");
      nam_a2lite_init(&_lite->instance, &_lite->weights, &_lite->state);
    }
    else if (_channels == 8)
    {
      if (count != 12146)
        throw std::runtime_error("t3k_embedded: A2-Full takes 12146 weights, got "
                                 + std::to_string(count));
      _full = std::make_unique<FullEngine::Storage>();
      if (nam_a2full_load_weights(&_full->weights, weights.data(), count) != 0)
        throw std::runtime_error("t3k_embedded: the A2-Full weight loader rejected the stream");
      nam_a2full_init(&_full->instance, &_full->weights, &_full->state);
    }
    else
    {
      throw std::runtime_error("t3k_embedded: no engine for " + std::to_string(_channels)
                               + " channels (the generated engines are A2-Lite, 3, and A2-Full, 8)");
    }
  }

  void process(NAM_SAMPLE** input, NAM_SAMPLE** output, const int num_frames) override
  {
    // create() has already refused a block size the engine was not compiled
    // for, and the driver never splits a pass into larger blocks than that.
    // Returning rather than writing past the ring buffers keeps a future bug
    // audible in the parity check instead of silent memory corruption.
    if (num_frames <= 0 || num_frames > kMaxBufferSize)
      return;

    const NAM_SAMPLE* in = input[0];
    NAM_SAMPLE* out = output[0];
    for (int i = 0; i < num_frames; i++)
      _in[i] = static_cast<float>(in[i]);

    const float* inChannels[1] = {_in};
    float* outChannels[1] = {_out};
    if (_channels == 3)
      nam_a2lite_process(&_lite->instance, inChannels, outChannels, num_frames);
    else
      nam_a2full_process(&_full->instance, inChannels, outChannels, num_frames);

    for (int i = 0; i < num_frames; i++)
      out[i] = static_cast<NAM_SAMPLE>(_out[i]);
  }

  void Reset(const double sampleRate, const int maxBufferSize) override
  {
    nam::DSP::Reset(sampleRate, maxBufferSize);
    // Clearing the signal state is what the engine calls reset. Prewarm is the
    // caller's business: the shim clears state without it, exactly as it does
    // for every other variant, and the protocol's own warm-up settles the
    // engine afterwards.
    if (_channels == 3)
      nam_a2lite_reset(&_lite->instance);
    else
      nam_a2full_reset(&_full->instance);
  }

  int GetPrewarmSamples() override
  {
    return _channels == 3 ? NAM_A2LITE_PREWARM_SAMPLES : NAM_A2FULL_PREWARM_SAMPLES;
  }

private:
  int _channels = 0;
  std::unique_ptr<LiteEngine::Storage> _lite;
  std::unique_ptr<FullEngine::Storage> _full;
  float _in[kMaxBufferSize] = {};
  float _out[kMaxBufferSize] = {};
};

} // namespace

std::unique_ptr<nam::DSP> create(const std::vector<float>& weights, int channels, double sampleRate,
                                 int blockSize)
{
  if (blockSize <= 0 || blockSize > kMaxBufferSize)
    throw std::runtime_error("t3k_embedded: the engine is compiled for 1.."
                             + std::to_string(kMaxBufferSize) + "-frame blocks, got "
                             + std::to_string(blockSize));

  // The generated engines are fixed at 48 kHz. A capture at another rate would
  // be run with the wrong convolution delays, so refuse rather than produce a
  // plausible-looking wrong number.
  if (sampleRate != 48000.0)
    throw std::runtime_error("t3k_embedded: the engine is fixed at 48 kHz, got "
                             + std::to_string(sampleRate));

  return std::make_unique<T3kModel>(weights, channels, sampleRate);
}

} // namespace t3klab

#endif // NB_ENABLE_T3K
