// The tone-3000/embedded Cortex-A76 engine, measured as `t3k_embedded`.
//
// The engine itself is not ours and is not in this repository: it is fetched
// into vendor/t3k-embedded at a pinned commit (v2.0.0), like the other
// vendors. This header is the only glue NAMBench adds — a `nam::DSP` that owns
// one engine instance and converts the protocol's double samples to the
// engine's float, so the driver can measure it exactly like every other
// variant.
//
// Two things about it are worth knowing when reading a number.
//
//   * It is one engine, not a lab: it has no kernel table and no selection
//     flag. The A2-Lite and A2-Full engines are separate generated translation
//     units and the wrapper picks one from the channel count.
//   * It is float32 all the way through, while NAM_SAMPLE is double in these
//     builds. The conversion is two per sample and lands inside the timed
//     region — the same boundary the Rust engine's shim deliberately avoids by
//     converting outside it. It is stated here, and in README.md, rather than
//     hidden: at 1,981 cycles/sample for A2-Full it is well under a percent,
//     but it is not zero.

#pragma once

#if defined(NB_ENABLE_T3K)

  #include <memory>
  #include <vector>

  #include "NAM/dsp.h"

namespace t3klab
{

/// Largest block the engine is compiled for. `nam_a2*_process` writes past its
/// ring buffers when asked for more, so this is a hard limit, not a hint.
constexpr int kMaxBufferSize = 64;

/// Build the engine for `channels` (3 = A2-Lite, 8 = A2-Full) from the flat
/// weight stream in the order NeuralAmpModelerCore's set_weights_ consumes.
///
/// Throws std::runtime_error with a readable message on a wrong weight count, a
/// channel count the engine does not cover, a sample rate other than the
/// engine's fixed 48 kHz, or a block size above kMaxBufferSize.
std::unique_ptr<nam::DSP> create(const std::vector<float>& weights, int channels, double sampleRate,
                                 int blockSize);

} // namespace t3klab

#endif // NB_ENABLE_T3K
