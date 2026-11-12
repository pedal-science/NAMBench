// Output-major C=8 kernels: the NeuralAmpModeler-rs vector axis, in C++.
//
// Four candidates answer two separate questions:
//
//   tile  4 vs 8    one vector per frame vs two accumulator sets per tap. The
//                   exact order needs a partial and a running total per frame,
//                   so tile 8 puts 16 of the 16 YMM registers into accumulators
//                   before weights or broadcasts; tile 4 leaves room.
//   order chain     kExact=false is the Rust engine's single bias-seeded chain
//                   (not bit-identical to any reference), and kExact=true is the
//                   reference's per-tap partial order — the one an output-major
//                   rewrite of a2_planar would have to keep.
//
// See x64_outvec_kernel.h for why the axis matters.

#if defined(NB_ENABLE_X64_LAB)

  #include "x64_outvec_kernel.h"

namespace x64lab
{
namespace
{

/// The Rust engine's shape: one chain, eight frames.
struct OV8 : OutVecOptions
{
  static constexpr int kTile = 8;
  static constexpr bool kExact = false;
};

/// The same with a narrower tile, to price the weight-load amortisation.
struct OV4 : OutVecOptions
{
  static constexpr int kTile = 4;
  static constexpr bool kExact = false;
};

/// Per-tap-partial order, four frames: fits the register file.
struct OV4E : OutVecOptions
{
  static constexpr int kTile = 4;
  static constexpr bool kExact = true;
};

/// Per-tap-partial order, eight frames: the register-pressure question.
struct OV8E : OutVecOptions
{
  static constexpr int kTile = 8;
  static constexpr bool kExact = true;
};

/// The Rust shape under the other two ring strategies, because the ring is the
/// one part of this kernel that was not copied from the Rust engine.
struct OV8Lazy : OV8
{
  static constexpr RingKind kRing = RingKind::Pow2Lazy;
};

struct OV8Eager : OV8
{
  static constexpr RingKind kRing = RingKind::Pow2Eager;
};

/// The best ring with the input-channel loop unrolled 2x and 4x.
struct OV8Lazy2 : OV8Lazy
{
  static constexpr int kUnrollJ = 2;
};

struct OV8Lazy4 : OV8Lazy
{
  static constexpr int kUnrollJ = 4;
};

/// The best composition with the weight rows in 64-byte-aligned storage.
struct OV8Lazy2A : OV8Lazy2
{
  static constexpr bool kAlignedConv = true;
};

} // namespace

  #define NB_X64_OUTVEC(fn, opts)                                                                  \
    std::unique_ptr<nam::DSP> fn(const std::vector<float>& weights, double sampleRate)             \
    {                                                                                              \
      return std::make_unique<OutVecModel<opts>>(weights, sampleRate);                             \
    }

NB_X64_OUTVEC(make_std_outvec8, OV8)
NB_X64_OUTVEC(make_std_outvec4, OV4)
NB_X64_OUTVEC(make_std_outvec4_eigen, OV4E)
NB_X64_OUTVEC(make_std_outvec8_eigen, OV8E)
NB_X64_OUTVEC(make_std_outvec8_lazy, OV8Lazy)
NB_X64_OUTVEC(make_std_outvec8_eager, OV8Eager)
NB_X64_OUTVEC(make_std_outvec8_lazy2, OV8Lazy2)
NB_X64_OUTVEC(make_std_outvec8_lazy4, OV8Lazy4)
NB_X64_OUTVEC(make_std_outvec8_lazy2a, OV8Lazy2A)

  #undef NB_X64_OUTVEC

} // namespace x64lab

#endif // NB_ENABLE_X64_LAB
