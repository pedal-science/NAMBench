// Output-major A2 C=8 kernel for AArch64: the NeuralAmpModeler-rs vector axis.
//
// The existing planar kernels put frames in the lanes; this one puts the eight
// output channels there. One NEON vector is four outputs, so a frame is two
// vectors, and the conv loads each tap's eight contiguous weights once and
// reuses them across every frame in the tile while broadcasting the history
// scalar per frame.
//
// Why that is worth doing on NEON is a register question rather than an
// instruction-count one. Per frame per tap both layouts are the same number of
// FMAs; the difference is what has to be live. The reference's order needs a
// per-tap partial *and* a running total for every lane group. Frame-planar at
// tile 8 needs 2 × 8 channels × 2 vectors = 32 accumulators before any input or
// weight, which is every one of the 32 registers and then some; the output-major
// single chain needs one running total per frame and nothing else — 16 at tile
// 8. The exact-order variant is kept here to price the difference: it needs the
// partials too, so it is the one that cannot fit.
//
// The ring is frame-major (all eight channels of a frame adjacent), because that
// makes the broadcast operand one scalar load, exactly as in the Rust engine.

#pragma once

#if defined(NB_ENABLE_FULL_LAB)

  #include <algorithm>
  #include <array>
  #include <cstring>
  #include <vector>

  #include <arm_neon.h>

  #include "full_common.h"
  #include "full_ring.h"

namespace fulllab
{

struct OutVecOptions
{
  /// Frames per conv tile. Two vector accumulators per frame (non-exact) or four
  /// with the per-tap partials (exact).
  static constexpr int kTile = 8;
  /// Reference order: a per-tap partial summed afterwards, then the bias, and a
  /// two-rounding mixin. True reproduces a2_fast's order; false is the Rust
  /// engine's single bias-seeded chain.
  static constexpr bool kExact = false;
  static constexpr RingKind kRing = RingKind::LinearRewind;
  static constexpr bool kSkipLastL1x1 = true;
  /// Load the history as vectors and broadcast the *input channel* as an FMA
  /// lane (the Rust engine's AArch64 tile), instead of broadcasting one scalar
  /// per (frame, input). Both are the same FMAs in the same order; the lane form
  /// replaces eight scalar loads-and-dups per input channel with one vector load
  /// per frame, which is 23% fewer instructions in the tap loop on NEON.
  static constexpr bool kLaneHistory = true;
};

namespace outvec
{

constexpr int kC = 8;

inline int next_pow2(int v)
{
  int p = 1;
  while (p < v)
    p <<= 1;
  return p;
}

/// Frame-major history: one column per frame, eight channels inside it.
///
/// LinearRewind writes forward and memmoves the lookback back when it runs out.
/// That copy is per layer per rewind, and on a Core-class core it is a real
/// share of a pass: the far-dilation rings hold a thousand frames and the copy
/// comes round every few dozen blocks. The pow2 modes instead mirror the first
/// `max_buffer` columns past the end and mask the read index, so the steady
/// state copies nothing; Lazy mirrors only when a read actually wraps.
template <RingKind Kind>
struct FrameRing
{
  std::vector<float> data;
  int cap = 0;
  int mask = 0;
  int wpos = 0;
  int mbs = 0;
  int lookback = 0;

  void reset(int max_lookback, int max_buffer)
  {
    mbs = max_buffer;
    lookback = max_lookback;
    if constexpr (Kind == RingKind::LinearRewind)
    {
      cap = 2 * max_lookback + max_buffer;
      mask = cap - 1;
      data.assign(static_cast<size_t>(cap) * kC, 0.0f);
    }
    else
    {
      cap = next_pow2(max_lookback + max_buffer + 1);
      mask = cap - 1;
      data.assign(static_cast<size_t>(cap + max_buffer) * kC, 0.0f);
    }
    wpos = max_lookback;
  }

  int wrap(int v) const
  {
    if constexpr (Kind == RingKind::LinearRewind)
      return v;
    else
      return v & mask;
  }

  void prepare(int n)
  {
    if constexpr (Kind == RingKind::LinearRewind)
    {
      if (wpos + n > cap)
      {
        std::memmove(data.data(), data.data() + static_cast<size_t>(wpos - lookback) * kC,
                     static_cast<size_t>(lookback) * kC * sizeof(float));
        wpos = lookback;
      }
    }
    else
    {
      (void)n;
    }
  }

  float* write_ptr() { return data.data() + static_cast<size_t>(wpos) * kC; }

  void commit(int n)
  {
    if constexpr (Kind == RingKind::LinearRewind)
    {
      wpos += n;
    }
    else
    {
      const int overflow = wpos + n - cap;
      if (overflow > 0)
        std::memcpy(data.data(), data.data() + static_cast<size_t>(cap) * kC,
                    static_cast<size_t>(overflow) * kC * sizeof(float));
      if constexpr (Kind == RingKind::Pow2Eager)
        std::memcpy(data.data() + static_cast<size_t>(cap) * kC, data.data(),
                    static_cast<size_t>(mbs) * kC * sizeof(float));
      wpos = wrap(wpos + n);
    }
  }

  const float* tap(int lookback_frames, int n)
  {
    const int base = wrap(wpos - n - lookback_frames);
    if constexpr (Kind == RingKind::Pow2Lazy)
    {
      const int overflow = base + n - cap;
      if (overflow > 0)
        std::memcpy(data.data() + static_cast<size_t>(cap) * kC, data.data(),
                    static_cast<size_t>(overflow) * kC * sizeof(float));
    }
    return data.data() + static_cast<size_t>(base) * kC;
  }
};

/// In-place 4×4 transpose: four rows in, four columns out.
inline void transpose4(float32x4_t& a0, float32x4_t& a1, float32x4_t& a2, float32x4_t& a3)
{
  const float32x4x2_t t01 = vtrnq_f32(a0, a1);
  const float32x4x2_t t23 = vtrnq_f32(a2, a3);
  a0 = vcombine_f32(vget_low_f32(t01.val[0]), vget_low_f32(t23.val[0]));
  a1 = vcombine_f32(vget_low_f32(t01.val[1]), vget_low_f32(t23.val[1]));
  a2 = vcombine_f32(vget_high_f32(t01.val[0]), vget_high_f32(t23.val[0]));
  a3 = vcombine_f32(vget_high_f32(t01.val[1]), vget_high_f32(t23.val[1]));
}

} // namespace outvec

template <class Opt>
class OutVecModel : public FullModel
{
  static constexpr int C = outvec::kC;
  static constexpr int T = Opt::kTile;
  static constexpr int kHeadVecs = 2;

  using Ring = outvec::FrameRing<Opt::kRing>;
  using HeadRing = PlanarRing<RingKind::LinearRewind>;

public:
  using FullModel::FullModel;

  void process(NAM_SAMPLE** input, NAM_SAMPLE** output, int num_frames) override
  {
    if (num_frames > GetMaxBufferSize())
      SetMaxBufferSize(num_frames);
    const int N = num_frames;

    const NAM_SAMPLE* in0 = input[0];
    NAM_SAMPLE* out0 = output[0];

    float* cond = _cond.data();
    for (int f = 0; f < N; f++)
      cond[f] = static_cast<float>(in0[f]);

    // Rechannel straight into layer 0's ring, one frame at a time: two vector
    // multiplies and stores.
    _rings[0].prepare(N);
    {
      float* r = _rings[0].write_ptr();
      const float32x4_t wlo = vld1q_f32(_w.rechannel_w.data());
      const float32x4_t whi = vld1q_f32(_w.rechannel_w.data() + 4);
      for (int f = 0; f < N; f++)
      {
        const float32x4_t x = vdupq_n_f32(cond[f]);
        vst1q_f32(r + static_cast<size_t>(f) * C, vmulq_f32(wlo, x));
        vst1q_f32(r + static_cast<size_t>(f) * C + 4, vmulq_f32(whi, x));
      }
    }
    _rings[0].commit(N);

    for (int li = 0; li < kNumLayers; li++)
      dispatch_layer(li, N);

    head_forward(N);

    for (int f = 0; f < N; f++)
      out0[f] = static_cast<NAM_SAMPLE>(_head_out[f]);
  }

protected:
  void SetMaxBufferSize(int maxBufferSize) override
  {
    nam::DSP::SetMaxBufferSize(maxBufferSize);

    _cond.assign(static_cast<size_t>(maxBufferSize), 0.0f);
    _head_fm.assign(static_cast<size_t>(maxBufferSize) * C, 0.0f);
    _z.assign(static_cast<size_t>(maxBufferSize) * C, 0.0f);
    _head_out.assign(static_cast<size_t>(maxBufferSize), 0.0f);

    for (int li = 0; li < kNumLayers; li++)
      _rings[li].reset(_w.layers[li].max_lookback, maxBufferSize);
    _head_ring.reset(kHeadKernelSize - 1, maxBufferSize);
  }

private:
  static float32x4_t leaky(float32x4_t v, float32x4_t slope, float32x4_t zero)
  {
    return vbslq_f32(vcltq_f32(v, zero), vmulq_f32(v, slope), v);
  }

  void dispatch_layer(int li, int N)
  {
    const bool first = (li == 0);
    const bool last = (li == kNumLayers - 1);
    const bool do_l1x1 = !(last && Opt::kSkipLastL1x1);

    if (_w.layers[li].kernel_size == 6)
    {
      if (first)
        layer_forward<6, true, true>(li, N);
      else if (do_l1x1)
        layer_forward<6, false, true>(li, N);
      else
        layer_forward<6, false, false>(li, N);
    }
    else
    {
      if (first)
        layer_forward<15, true, true>(li, N);
      else if (do_l1x1)
        layer_forward<15, false, true>(li, N);
      else
        layer_forward<15, false, false>(li, N);
    }
  }

  template <int K, bool StoreHead, bool DoL1x1>
  void layer_forward(int li, int N)
  {
    Ring& R = _rings[li];
    const LayerWeights& L = _w.layers[li];

    const float* h[K];
    for (int k = 0; k < K; k++)
      h[k] = R.tap((K - 1 - k) * L.dilation, N);

    Ring* next = nullptr;
    float* d = nullptr;
    if (li + 1 < kNumLayers)
    {
      next = &_rings[li + 1];
      next->prepare(N);
      d = next->write_ptr();
    }

    int f = 0;
    if constexpr (T > 1)
    {
      for (; f + T <= N; f += T)
        tile<K, T, StoreHead, DoL1x1>(L, h, f, d);
    }
    for (; f < N; f++)
      tile<K, 1, StoreHead, DoL1x1>(L, h, f, d);

    if (next != nullptr)
      next->commit(N);
  }

  /// K taps, NT frames, eight outputs in two vectors.
  template <int K, int NT, bool StoreHead, bool DoL1x1>
  void tile(const LayerWeights& L, const float* const* h, int f0, float* d)
  {
    using namespace outvec;

    const float32x4_t bias_lo = vld1q_f32(L.conv_b.data());
    const float32x4_t bias_hi = vld1q_f32(L.conv_b.data() + 4);
    const float32x4_t zero = vdupq_n_f32(0.0f);

    float32x4_t zlo[NT], zhi[NT];
    if constexpr (Opt::kExact)
    {
      for (int f = 0; f < NT; f++)
        zlo[f] = zhi[f] = zero;
    }
    else
    {
      for (int f = 0; f < NT; f++)
      {
        zlo[f] = bias_lo;
        zhi[f] = bias_hi;
      }
    }

    for (int k = 0; k < K; k++)
    {
      const float* wk = &L.conv_w[static_cast<size_t>(k) * C * C];
      const float* hk = h[k] + static_cast<size_t>(f0) * C;

      if constexpr (Opt::kLaneHistory)
      {
        // One vector load per frame covering four channels; the input channel
        // then reaches the FMA as a lane index, so it costs no extra
        // instruction. Same FMA order as the scalar-broadcast form.
        //
        // Four channels at a time, not eight: sixteen accumulators plus eight
        // history vectors plus the weights is 26 registers and fits; all
        // sixteen history vectors at once is 34 and spills. The Rust engine
        // loads low then high for the same reason, and GCC reproduces the spill
        // if the two halves are live together.
        float32x4_t tlo[NT], thi[NT];
        if constexpr (Opt::kExact)
          for (int f = 0; f < NT; f++)
            tlo[f] = thi[f] = zero;

        const auto run_half = [&]<int BASE>() {
          float32x4_t hist[NT];
          for (int f = 0; f < NT; f++)
            hist[f] = vld1q_f32(hk + static_cast<size_t>(f) * C + (BASE == 0 ? 0 : 4));

          const auto do_cp = [&]<int LANE>() {
            constexpr int CP = BASE + LANE;
            const float32x4_t wlo = vld1q_f32(wk + CP * C);
            const float32x4_t whi = vld1q_f32(wk + CP * C + 4);
            for (int f = 0; f < NT; f++)
            {
              if constexpr (Opt::kExact)
              {
                if constexpr (CP == 0)
                {
                  tlo[f] = vmulq_laneq_f32(wlo, hist[f], LANE);
                  thi[f] = vmulq_laneq_f32(whi, hist[f], LANE);
                }
                else
                {
                  tlo[f] = vfmaq_laneq_f32(tlo[f], wlo, hist[f], LANE);
                  thi[f] = vfmaq_laneq_f32(thi[f], whi, hist[f], LANE);
                }
              }
              else
              {
                zlo[f] = vfmaq_laneq_f32(zlo[f], wlo, hist[f], LANE);
                zhi[f] = vfmaq_laneq_f32(zhi[f], whi, hist[f], LANE);
              }
            }
          };
          [&]<int... Lanes>(std::integer_sequence<int, Lanes...>) {
            (do_cp.template operator()<Lanes>(), ...);
          }(std::make_integer_sequence<int, 4>{});
        };

        run_half.template operator()<0>();
        run_half.template operator()<4>();

        if constexpr (Opt::kExact)
          for (int f = 0; f < NT; f++)
          {
            zlo[f] = vaddq_f32(zlo[f], tlo[f]);
            zhi[f] = vaddq_f32(zhi[f], thi[f]);
          }
      }
      else if constexpr (Opt::kExact)
      {
        float32x4_t tlo[NT], thi[NT];
        for (int j = 0; j < C; j++)
        {
          const float32x4_t wlo = vld1q_f32(wk + j * C);
          const float32x4_t whi = vld1q_f32(wk + j * C + 4);
          for (int f = 0; f < NT; f++)
          {
            const float32x4_t hv = vdupq_n_f32(hk[static_cast<size_t>(f) * C + j]);
            if (j == 0)
            {
              tlo[f] = vmulq_f32(wlo, hv);
              thi[f] = vmulq_f32(whi, hv);
            }
            else
            {
              tlo[f] = vfmaq_f32(tlo[f], wlo, hv);
              thi[f] = vfmaq_f32(thi[f], whi, hv);
            }
          }
        }
        for (int f = 0; f < NT; f++)
        {
          zlo[f] = vaddq_f32(zlo[f], tlo[f]);
          zhi[f] = vaddq_f32(zhi[f], thi[f]);
        }
      }
      else
      {
        for (int j = 0; j < C; j++)
        {
          const float32x4_t wlo = vld1q_f32(wk + j * C);
          const float32x4_t whi = vld1q_f32(wk + j * C + 4);
          for (int f = 0; f < NT; f++)
          {
            const float32x4_t hv = vdupq_n_f32(hk[static_cast<size_t>(f) * C + j]);
            zlo[f] = vfmaq_f32(zlo[f], wlo, hv);
            zhi[f] = vfmaq_f32(zhi[f], whi, hv);
          }
        }
      }
    }

    if constexpr (Opt::kExact)
    {
      for (int f = 0; f < NT; f++)
      {
        zlo[f] = vaddq_f32(zlo[f], bias_lo);
        zhi[f] = vaddq_f32(zhi[f], bias_hi);
      }
    }

    const float32x4_t slope = vdupq_n_f32(kLeakySlope);
    const float32x4_t mix_lo = vld1q_f32(L.mixin_w.data());
    const float32x4_t mix_hi = vld1q_f32(L.mixin_w.data() + 4);

    for (int f = 0; f < NT; f++)
    {
      const float32x4_t c = vdupq_n_f32(_cond[f0 + f]);
      if constexpr (Opt::kExact)
      {
        zlo[f] = vaddq_f32(zlo[f], vmulq_f32(mix_lo, c));
        zhi[f] = vaddq_f32(zhi[f], vmulq_f32(mix_hi, c));
      }
      else
      {
        zlo[f] = vfmaq_f32(zlo[f], mix_lo, c);
        zhi[f] = vfmaq_f32(zhi[f], mix_hi, c);
      }
      zlo[f] = leaky(zlo[f], slope, zero);
      zhi[f] = leaky(zhi[f], slope, zero);

      const size_t off = static_cast<size_t>(f0 + f) * C;
      float32x4_t a;
      float32x4_t b;
      if constexpr (StoreHead)
      {
        a = zlo[f];
        b = zhi[f];
      }
      else
      {
        a = vaddq_f32(vld1q_f32(_head_fm.data() + off), zlo[f]);
        b = vaddq_f32(vld1q_f32(_head_fm.data() + off + 4), zhi[f]);
      }
      vst1q_f32(_head_fm.data() + off, a);
      vst1q_f32(_head_fm.data() + off + 4, b);
      vst1q_f32(_z.data() + off, zlo[f]);
      vst1q_f32(_z.data() + off + 4, zhi[f]);
    }

    if constexpr (!DoL1x1)
      return;

    const float32x4_t l1b_lo = vld1q_f32(L.l1x1_b.data());
    const float32x4_t l1b_hi = vld1q_f32(L.l1x1_b.data() + 4);
    for (int f = 0; f < NT; f++)
    {
      // u_i = sum_j L(i, j) * z_j, in the reference's order; lane j of z is one
      // scalar and the eight weights feeding it are contiguous.
      float32x4_t ulo = Opt::kExact ? zero : l1b_lo;
      float32x4_t uhi = Opt::kExact ? zero : l1b_hi;
      for (int j = 0; j < C; j++)
      {
        const float zj = _z[static_cast<size_t>(f0 + f) * C + j];
        const float32x4_t wlo = vld1q_f32(&L.l1x1_w[static_cast<size_t>(j) * C]);
        const float32x4_t whi = vld1q_f32(&L.l1x1_w[static_cast<size_t>(j) * C] + 4);
        const float32x4_t s = vdupq_n_f32(zj);
        ulo = vfmaq_f32(ulo, wlo, s);
        uhi = vfmaq_f32(uhi, whi, s);
      }

      // The residual is added to *this* layer's input — the offset-0 tap — not
      // to whatever the next ring still holds.
      const size_t off = static_cast<size_t>(f0 + f) * C;
      const float* in = h[K - 1] + off;
      float32x4_t rlo = vaddq_f32(vld1q_f32(in), ulo);
      float32x4_t rhi = vaddq_f32(vld1q_f32(in + 4), uhi);
      if constexpr (Opt::kExact)
      {
        rlo = vaddq_f32(rlo, l1b_lo);
        rhi = vaddq_f32(rhi, l1b_hi);
      }
      vst1q_f32(d + off, rlo);
      vst1q_f32(d + off + 4, rhi);
    }
  }

  /// Head rechannel, frame-vectorised. The layer loop accumulates head_sum
  /// frame-major; four frames are transposed into the planar head ring at a
  /// time, which is eight 4×4 transposes per sixteen frames.
  void head_forward(int N)
  {
    _head_ring.prepare(N);
    int f = 0;
    for (; f + 4 <= N; f += 4)
    {
      float32x4_t r[8];
      for (int u = 0; u < 4; u++)
      {
        r[u * 2] = vld1q_f32(_head_fm.data() + static_cast<size_t>(f + u) * C);
        r[u * 2 + 1] = vld1q_f32(_head_fm.data() + static_cast<size_t>(f + u) * C + 4);
      }
      float32x4_t a0 = r[0], a1 = r[2], a2 = r[4], a3 = r[6];
      outvec::transpose4(a0, a1, a2, a3);
      vst1q_f32(_head_ring.write_ptr(0) + f, a0);
      vst1q_f32(_head_ring.write_ptr(1) + f, a1);
      vst1q_f32(_head_ring.write_ptr(2) + f, a2);
      vst1q_f32(_head_ring.write_ptr(3) + f, a3);

      float32x4_t b0 = r[1], b1 = r[3], b2 = r[5], b3 = r[7];
      outvec::transpose4(b0, b1, b2, b3);
      vst1q_f32(_head_ring.write_ptr(4) + f, b0);
      vst1q_f32(_head_ring.write_ptr(5) + f, b1);
      vst1q_f32(_head_ring.write_ptr(6) + f, b2);
      vst1q_f32(_head_ring.write_ptr(7) + f, b3);
    }
    for (; f < N; f++)
      for (int c = 0; c < C; c++)
        _head_ring.write_ptr(c)[f] = _head_fm[static_cast<size_t>(f) * C + c];
    _head_ring.commit(N);

    int hb[kHeadKernelSize];
    for (int k = 0; k < kHeadKernelSize; k++)
      hb[k] = _head_ring.tap(kHeadKernelSize - 1 - k, N);

    const float* p[C];
    for (int c = 0; c < C; c++)
      p[c] = _head_ring.plane(c);

    const float scale = _w.head_scale;
    const float32x4_t bias = vdupq_n_f32(_w.head_b);
    float* out = _head_out.data();

    // f reached N in the transpose above; the head pass starts over.
    f = 0;
    for (; f + 4 * kHeadVecs <= N; f += 4 * kHeadVecs)
    {
      float32x4_t y[kHeadVecs];
      for (int u = 0; u < kHeadVecs; u++)
        y[u] = bias;
      for (int k = 0; k < kHeadKernelSize; k++)
      {
        const float32x4_t wa = vld1q_f32(_w.head_w[k].data());
        const float32x4_t wb = vld1q_f32(_w.head_w[k].data() + 4);
        const int base = hb[k] + f;
        for (int u = 0; u < kHeadVecs; u++)
        {
          const int o = base + 4 * u;
          y[u] = vfmaq_laneq_f32(y[u], vld1q_f32(p[0] + o), wa, 0);
          y[u] = vfmaq_laneq_f32(y[u], vld1q_f32(p[1] + o), wa, 1);
          y[u] = vfmaq_laneq_f32(y[u], vld1q_f32(p[2] + o), wa, 2);
          y[u] = vfmaq_laneq_f32(y[u], vld1q_f32(p[3] + o), wa, 3);
          y[u] = vfmaq_laneq_f32(y[u], vld1q_f32(p[4] + o), wb, 0);
          y[u] = vfmaq_laneq_f32(y[u], vld1q_f32(p[5] + o), wb, 1);
          y[u] = vfmaq_laneq_f32(y[u], vld1q_f32(p[6] + o), wb, 2);
          y[u] = vfmaq_laneq_f32(y[u], vld1q_f32(p[7] + o), wb, 3);
        }
      }
      for (int u = 0; u < kHeadVecs; u++)
        vst1q_f32(out + f + 4 * u, vmulq_n_f32(y[u], scale));
    }
    for (; f + 4 <= N; f += 4)
    {
      float32x4_t y = bias;
      for (int k = 0; k < kHeadKernelSize; k++)
      {
        const float32x4_t wa = vld1q_f32(_w.head_w[k].data());
        const float32x4_t wb = vld1q_f32(_w.head_w[k].data() + 4);
        const int o = hb[k] + f;
        y = vfmaq_laneq_f32(y, vld1q_f32(p[0] + o), wa, 0);
        y = vfmaq_laneq_f32(y, vld1q_f32(p[1] + o), wa, 1);
        y = vfmaq_laneq_f32(y, vld1q_f32(p[2] + o), wa, 2);
        y = vfmaq_laneq_f32(y, vld1q_f32(p[3] + o), wa, 3);
        y = vfmaq_laneq_f32(y, vld1q_f32(p[4] + o), wb, 0);
        y = vfmaq_laneq_f32(y, vld1q_f32(p[5] + o), wb, 1);
        y = vfmaq_laneq_f32(y, vld1q_f32(p[6] + o), wb, 2);
        y = vfmaq_laneq_f32(y, vld1q_f32(p[7] + o), wb, 3);
      }
      vst1q_f32(out + f, vmulq_n_f32(y, scale));
    }
    for (; f < N; f++)
    {
      float y = _w.head_b;
      for (int k = 0; k < kHeadKernelSize; k++)
        for (int j = 0; j < C; j++)
          y = __builtin_fmaf(_w.head_w[k][j], p[j][hb[k] + f], y);
      out[f] = y * scale;
    }
  }

  std::array<Ring, kNumLayers> _rings;
  HeadRing _head_ring;
  std::vector<float> _head_fm;
  std::vector<float> _z;
  std::vector<float> _cond;
  std::vector<float> _head_out;
};

} // namespace fulllab

#endif // NB_ENABLE_FULL_LAB
