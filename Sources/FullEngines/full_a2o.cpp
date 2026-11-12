// Output-major C=8 candidates: the NeuralAmpModeler-rs vector axis.
//
// Two questions, several candidates:
//
//   kExact=false  one bias-seeded chain across the taps, two NEON vectors per
//                 frame — 16 accumulators at tile 8, so it fits. This is the
//                 Rust engine's shape and the one that answers whether the axis
//                 change plus the single chain is worth anything on this core.
//   kExact=true   the reference's per-tap partial plus running total, 32
//                 accumulators at tile 8 and 16 at tile 4. This is what a
//                 planar rewrite would have to keep if it is to stay
//                 bit-identical to a2_fast, so it prices the exactness. It is
//                 checked: both tile widths come out bit-identical to a2_fast.
//
// The tile widths and ring strategies answer how much of the remaining gap is
// weight-load amortisation versus the rewind copies a linear ring pays on every
// long-lookback layer.

#if defined(NB_ENABLE_FULL_LAB)

  #include "full_outvec_kernel.h"

namespace fulllab
{
namespace
{

struct OV8 : OutVecOptions
{
  static constexpr int kTile = 8;
  static constexpr bool kExact = false;
};

struct OV4 : OutVecOptions
{
  static constexpr int kTile = 4;
  static constexpr bool kExact = false;
};

struct OV8E : OutVecOptions
{
  static constexpr int kTile = 8;
  static constexpr bool kExact = true;
};

struct OV4E : OutVecOptions
{
  static constexpr int kTile = 4;
  static constexpr bool kExact = true;
};

/// The same kernel with one scalar broadcast per (frame, input) instead of the
/// vector-history lane form, so the two structures can be priced separately.
struct OV8Dup : OV8
{
  static constexpr bool kLaneHistory = false;
};

/// The winner under the mirroring ring strategies, which is the one place this
/// kernel was not copied from the Rust engine.
struct OV8Lazy : OV8
{
  static constexpr RingKind kRing = RingKind::Pow2Lazy;
};

struct OV8Eager : OV8
{
  static constexpr RingKind kRing = RingKind::Pow2Eager;
};

} // namespace

  #define NB_FULL_A2O(fn, opts)                                                                    \
    std::unique_ptr<nam::DSP> fn(const std::vector<float>& weights, double sampleRate)             \
    {                                                                                              \
      return std::make_unique<OutVecModel<opts>>(weights, sampleRate);                             \
    }

NB_FULL_A2O(make_a2o8, OV8)
NB_FULL_A2O(make_a2o4, OV4)
NB_FULL_A2O(make_a2o8_eigen, OV8E)
NB_FULL_A2O(make_a2o4_eigen, OV4E)
NB_FULL_A2O(make_a2o8_dup, OV8Dup)
NB_FULL_A2O(make_a2o8_lazy, OV8Lazy)
NB_FULL_A2O(make_a2o8_eager, OV8Eager)

  #undef NB_FULL_A2O

} // namespace fulllab

#endif // NB_ENABLE_FULL_LAB
