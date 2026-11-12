// Output-major (channel-vectorised) A2 C=8 kernel, the shape
// NeuralAmpModeler-rs uses — and the x86 lab's answer to why that engine is
// faster here than the frame-planar kernels.
//
// The distinction is the vector axis, and it changes what a register holds:
//
//   planar (x64_planar_kernel.h)  a vector holds T frames of ONE channel.
//                                 Per (tap, input, frame): broadcast the weight,
//                                 load T input frames, T FMAs.
//                                 Weights are delivered by broadcast, so per tap
//                                 the weight operand is re-read once per FMA.
//
//   output-major (this file)      a vector holds ALL EIGHT output channels of
//                                 ONE frame. Per (tap, input): load one 8-float
//                                 weight row (8 outputs, contiguous in the
//                                 canonical layout) and reuse it across every
//                                 frame in the tile; broadcast the scalar history
//                                 value for each frame.
//
// On AVX2 the second is strictly cheaper per tap: 8 vector loads + 64 broadcasts
// + 64 FMAs, against 64 loads + 64 broadcasts + 64 FMAs for the planar shape.
// That is 136 instructions against 192, and it is why the Rust engine was 37%
// faster than s_stacked8_linear on the i5-9500T while only a few percent ahead
// on NEON, where 8 channels no longer fit one vector.
//
// Two arithmetic orders are carried:
//
//   kExact = false  one chain seeded with the bias, taps accumulated straight in
//                   (the Rust engine's order). Not bit-identical to anything,
//                   held to the dB floor by the driver's parity pass.
//   kExact = true   the reference's order: a per-tap partial from zero, summed
//                   after the taps, then the bias; mixin product-then-add. This
//                   is the same order the frame-planar kernel reproduces and the
//                   order an output-major rewrite of a2_planar would need to
//                   keep — which is the question this variant exists to answer.
//
// The history ring is frame-major (ChannelRing): the eight channel values of one
// frame are adjacent, which is what makes the broadcast operand a scalar load.

#pragma once

#if defined(NB_ENABLE_X64_LAB)

  #include <algorithm>
  #include <array>
  #include <cstdlib>
  #include <cstring>
  #include <vector>

  #include "x64_common.h"
  #include "x64_ring.h"

namespace x64lab
{

struct OutVecOptions
{
  /// Frames per conv tile. One vector per frame holds all 8 output channels,
  /// so the accumulator count is T (non-exact) or 2T (exact).
  static constexpr int kTile = 8;
  /// Reference order. False is the Rust engine's single chain; true is the
  /// per-tap-partial order the planar kernel reproduces.
  static constexpr bool kExact = false;
  static constexpr RingKind kRing = RingKind::LinearRewind;
  static constexpr bool kSkipLastL1x1 = true;
  /// Input channels per loop iteration. The Rust engine's LLVM build unrolls
  /// this loop; GCC's does not, and asking for all eight at once hoists eight
  /// weight vectors and spills. 2 and 4 are the middle ground worth measuring.
  static constexpr int kUnrollJ = 1;
  /// Keep the conv weights in 64-byte-aligned storage and load them with the
  /// aligned form. A std::vector<float> is 16-byte aligned, so a 32-byte weight
  /// row at a 16-byte offset splits a cache line every other load (there are
  /// eight per tap, and about 9,600 per block).
  static constexpr bool kAlignedConv = false;
};

/// A float buffer with a caller-chosen alignment, for the hot weight rows.
struct AlignedFloats
{
  float* data = nullptr;
  size_t count = 0;

  AlignedFloats() = default;
  AlignedFloats(const AlignedFloats&) = delete;
  AlignedFloats& operator=(const AlignedFloats&) = delete;
  ~AlignedFloats() { std::free(data); }

  void assign(const float* src, size_t n)
  {
    if (count < n)
    {
      std::free(data);
      void* p = nullptr;
      const size_t bytes = ((n * sizeof(float)) + 63u) & ~size_t(63u);
      if (posix_memalign(&p, 64, bytes) != 0)
      {
        data = nullptr;
        count = 0;
        return;
      }
      data = static_cast<float*>(p);
      count = n;
    }
    std::memcpy(data, src, n * sizeof(float));
  }
};

namespace outvec_detail
{

/// 8 frames × 8 channels → 8 channel vectors × 8 frames, in place.
/// `r[i]` is frame i's eight channel values on entry, channel i's eight frames
/// on exit.
inline void transpose8x8(__m256 (&r)[8])
{
  const __m256 t0 = _mm256_unpacklo_ps(r[0], r[1]);
  const __m256 t1 = _mm256_unpackhi_ps(r[0], r[1]);
  const __m256 t2 = _mm256_unpacklo_ps(r[2], r[3]);
  const __m256 t3 = _mm256_unpackhi_ps(r[2], r[3]);
  const __m256 t4 = _mm256_unpacklo_ps(r[4], r[5]);
  const __m256 t5 = _mm256_unpackhi_ps(r[4], r[5]);
  const __m256 t6 = _mm256_unpacklo_ps(r[6], r[7]);
  const __m256 t7 = _mm256_unpackhi_ps(r[6], r[7]);

  const __m256 s0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
  const __m256 s1 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
  const __m256 s2 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
  const __m256 s3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
  const __m256 s4 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(1, 0, 1, 0));
  const __m256 s5 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(3, 2, 3, 2));
  const __m256 s6 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(1, 0, 1, 0));
  const __m256 s7 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(3, 2, 3, 2));

  r[0] = _mm256_permute2f128_ps(s0, s4, 0x20);
  r[1] = _mm256_permute2f128_ps(s1, s5, 0x20);
  r[2] = _mm256_permute2f128_ps(s2, s6, 0x20);
  r[3] = _mm256_permute2f128_ps(s3, s7, 0x20);
  r[4] = _mm256_permute2f128_ps(s0, s4, 0x31);
  r[5] = _mm256_permute2f128_ps(s1, s5, 0x31);
  r[6] = _mm256_permute2f128_ps(s2, s6, 0x31);
  r[7] = _mm256_permute2f128_ps(s3, s7, 0x31);
}

} // namespace outvec_detail

template <class Opt>
class OutVecModel : public X64Model<8>
{
  static constexpr int C = 8;
  static constexpr int T = Opt::kTile;

  using Base = X64Model<C>;
  // Frame-major history: the eight channels of a frame are adjacent, so the
  // conv's broadcast operand is one scalar load.
  using Ring = ChannelRing<C, Opt::kRing>;
  using HeadRing = PlanarRing<C, Opt::kRing>;

public:
  using Base::Base;
  using Base::GetMaxBufferSize;

  OutVecModel(const std::vector<float>& weights, double sampleRate)
  : Base(weights, sampleRate)
  {
    if constexpr (Opt::kAlignedConv)
      for (int li = 0; li < kNumLayers; li++)
        _conv_w[li].assign(_w.layers[li].conv_w.data(), _w.layers[li].conv_w.size());
  }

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

    // Rechannel straight into layer 0's ring: one vector store per frame.
    _rings[0].prepare(N);
    {
      float* r = _rings[0].write_ptr();
      const __m256 rw = _mm256_loadu_ps(_w.rechannel_w.data());
      for (int f = 0; f < N; f++)
        _mm256_storeu_ps(r + static_cast<size_t>(f) * C,
                         _mm256_mul_ps(rw, _mm256_set1_ps(cond[f])));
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
  static __m256 leaky(__m256 v, __m256 slope)
  {
    const __m256 neg = _mm256_mul_ps(v, slope);
    return _mm256_blendv_ps(v, neg, _mm256_cmp_ps(v, _mm256_setzero_ps(), _CMP_LT_OQ));
  }

  void dispatch_layer(int li, int N)
  {
    const bool first = (li == 0);
    const bool last = (li == kNumLayers - 1);
    const bool do_l1x1 = !(last && Opt::kSkipLastL1x1);
    const bool store_head = first;

    if (_w.layers[li].kernel_size == 6)
    {
      if (store_head)
        layer_forward<6, true, true>(li, N);
      else if (do_l1x1)
        layer_forward<6, false, true>(li, N);
      else
        layer_forward<6, false, false>(li, N);
    }
    else
    {
      if (store_head)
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
    const LayerWeights<C>& L = _w.layers[li];

    const float* h[K];
    for (int k = 0; k < K; k++)
      h[k] = R.tap((K - 1 - k) * L.dilation, N);

    // The residual lands in the next layer's ring; on the last layer nothing
    // reads it, so it goes nowhere useful and is skipped under DoL1x1=false.
    const float* cw = Opt::kAlignedConv ? _conv_w[li].data : L.conv_w.data();

    Ring* next = nullptr;
    float* d = nullptr;
    if (li + 1 < kNumLayers)
    {
      next = &_rings[li + 1];
      next->prepare(N);
      d = next->write_ptr();
    }
    else
    {
      // Only reachable if a candidate keeps the last layer's l1x1; nothing
      // reads it, but the store still needs somewhere in bounds to go.
      d = _z.data();
    }

    int f = 0;
    if constexpr (T > 1)
    {
      for (; f + T <= N; f += T)
        tile<K, T, StoreHead, DoL1x1>(L, cw, h, f, d);
    }
    for (; f < N; f++)
      tile<K, 1, StoreHead, DoL1x1>(L, cw, h, f, d);

    if (next != nullptr)
      next->commit(N);
  }

  /// K taps, T frames, eight output channels per vector.
  template <int K, int NT, bool StoreHead, bool DoL1x1>
  void tile(const LayerWeights<C>& L, const float* cw, const float* const* h, int f0, float* d)
  {
    const __m256 bias = _mm256_loadu_ps(L.conv_b.data());
    __m256 z[NT];

    if constexpr (Opt::kExact)
    {
      for (int f = 0; f < NT; f++)
        z[f] = _mm256_setzero_ps();
    }
    else
    {
      for (int f = 0; f < NT; f++)
        z[f] = bias;
    }

    for (int k = 0; k < K; k++)
    {
      const float* wk = cw + static_cast<size_t>(k) * C * C;
      if constexpr (Opt::kExact)
      {
        // One partial per tap, from zero, summed afterwards: the reference's
        // order. The first product is a plain multiply — x + 0 is exact — which
        // is the same value fma would give and saves zeroing the partials.
        __m256 t[NT];
        for (int j = 0; j < C; j++)
        {
          const __m256 w = Opt::kAlignedConv ? _mm256_load_ps(wk + j * C) : _mm256_loadu_ps(wk + j * C);
          for (int f = 0; f < NT; f++)
          {
            const __m256 hv = _mm256_set1_ps(h[k][static_cast<size_t>(f0 + f) * C + j]);
            if (j == 0)
              t[f] = _mm256_mul_ps(w, hv);
            else
              t[f] = _mm256_fmadd_ps(w, hv, t[f]);
          }
        }
        for (int f = 0; f < NT; f++)
          z[f] = _mm256_add_ps(z[f], t[f]);
      }
      else if constexpr (Opt::kUnrollJ == 4)
      {
        for (int j = 0; j < C; j += 4)
        {
          const __m256 w0 = Opt::kAlignedConv ? _mm256_load_ps(wk + j * C) : _mm256_loadu_ps(wk + j * C);
          const __m256 w1 = Opt::kAlignedConv ? _mm256_load_ps(wk + (j + 1) * C)
                                              : _mm256_loadu_ps(wk + (j + 1) * C);
          const __m256 w2 = _mm256_loadu_ps(wk + (j + 2) * C);
          const __m256 w3 = _mm256_loadu_ps(wk + (j + 3) * C);
          for (int f = 0; f < NT; f++)
          {
            const size_t base = static_cast<size_t>(f0 + f) * C;
            z[f] = _mm256_fmadd_ps(w0, _mm256_set1_ps(h[k][base + j]), z[f]);
            z[f] = _mm256_fmadd_ps(w1, _mm256_set1_ps(h[k][base + j + 1]), z[f]);
            z[f] = _mm256_fmadd_ps(w2, _mm256_set1_ps(h[k][base + j + 2]), z[f]);
            z[f] = _mm256_fmadd_ps(w3, _mm256_set1_ps(h[k][base + j + 3]), z[f]);
          }
        }
      }
      else if constexpr (Opt::kUnrollJ == 2)
      {
        for (int j = 0; j < C; j += 2)
        {
          const __m256 w0 = Opt::kAlignedConv ? _mm256_load_ps(wk + j * C) : _mm256_loadu_ps(wk + j * C);
          const __m256 w1 = Opt::kAlignedConv ? _mm256_load_ps(wk + (j + 1) * C)
                                              : _mm256_loadu_ps(wk + (j + 1) * C);
          for (int f = 0; f < NT; f++)
          {
            const size_t base = static_cast<size_t>(f0 + f) * C;
            z[f] = _mm256_fmadd_ps(w0, _mm256_set1_ps(h[k][base + j]), z[f]);
            z[f] = _mm256_fmadd_ps(w1, _mm256_set1_ps(h[k][base + j + 1]), z[f]);
          }
        }
      }
      else
      {
        for (int j = 0; j < C; j++)
        {
          const __m256 w = Opt::kAlignedConv ? _mm256_load_ps(wk + j * C) : _mm256_loadu_ps(wk + j * C);
          for (int f = 0; f < NT; f++)
            z[f] = _mm256_fmadd_ps(
              w, _mm256_set1_ps(h[k][static_cast<size_t>(f0 + f) * C + j]), z[f]);
        }
      }
    }

    if constexpr (Opt::kExact)
    {
      for (int f = 0; f < NT; f++)
        z[f] = _mm256_add_ps(z[f], bias);
    }

    const __m256 slope = _mm256_set1_ps(kLeakySlope);
    const __m256 mixw = _mm256_loadu_ps(L.mixin_w.data());

    for (int f = 0; f < NT; f++)
    {
      const __m256 cf = _mm256_set1_ps(_cond[f0 + f]);
      if constexpr (Opt::kExact)
      {
        // Product, then add: two roundings, the reference's mixin.
        const __m256 m = _mm256_mul_ps(mixw, cf);
        z[f] = _mm256_add_ps(z[f], m);
      }
      else
      {
        z[f] = _mm256_fmadd_ps(mixw, cf, z[f]);
      }

      z[f] = leaky(z[f], slope);

      const size_t off = static_cast<size_t>(f0 + f) * C;
      const __m256 hs = _mm256_loadu_ps(_head_fm.data() + off);
      _mm256_storeu_ps(_head_fm.data() + off,
                       StoreHead ? z[f] : _mm256_add_ps(hs, z[f]));
      _mm256_storeu_ps(_z.data() + off, z[f]);
    }

    if constexpr (!DoL1x1)
      return;

    const __m256 l1b = _mm256_loadu_ps(L.l1x1_b.data());
    for (int f = 0; f < NT; f++)
    {
      const size_t off = static_cast<size_t>(f0 + f) * C;
      __m256 acc;
      if constexpr (Opt::kExact)
        acc = _mm256_setzero_ps();
      else
        acc = l1b;

      for (int j = 0; j < C; j++)
        acc = _mm256_fmadd_ps(_mm256_set1_ps(_z[off + j]),
                              _mm256_loadu_ps(&L.l1x1_w[static_cast<size_t>(j) * C]), acc);

      // The residual is added to *this* layer's input — the offset-0 tap — not
      // to whatever the next ring still holds.
      acc = _mm256_add_ps(_mm256_loadu_ps(h[K - 1] + off), acc);
      if constexpr (Opt::kExact)
        acc = _mm256_add_ps(acc, l1b);
      _mm256_storeu_ps(d + off, acc);
    }
  }

  /// Head rechannel: K=16, one output. Frame-vectorised like the planar kernel,
  /// because a head vector holds frames, not channels. The accumulator arrives
  /// frame-major from the layer loop, so it is transposed into the head ring
  /// once per block; that is 8x8 per eight frames, not per layer.
  void head_forward(int N)
  {
    _head_ring.prepare(N);
    int f = 0;
    for (; f + 8 <= N; f += 8)
    {
      __m256 r[8];
      for (int i = 0; i < 8; i++)
        r[i] = _mm256_loadu_ps(_head_fm.data() + static_cast<size_t>(f + i) * C);
      outvec_detail::transpose8x8(r);
      for (int c = 0; c < C; c++)
        _mm256_storeu_ps(_head_ring.write_ptr(c) + f, r[c]);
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
    float* out = _head_out.data();

    // f reached N in the transpose above; the head pass starts over.
    f = 0;
    for (; f + 8 <= N; f += 8)
      head_tile(p, hb, f, out, scale);
    for (; f < N; f++)
    {
      float y = _w.head_b;
      for (int k = 0; k < kHeadKernelSize; k++)
        for (int j = 0; j < C; j++)
          y = __builtin_fmaf(_w.head_w[k][j], p[j][hb[k] + f], y);
      out[f] = y * scale;
    }
  }

  void head_tile(const float* const* p, const int (&hb)[kHeadKernelSize], int f0, float* out,
                 float scale)
  {
    __m256 y = _mm256_set1_ps(_w.head_b);
    for (int k = 0; k < kHeadKernelSize; k++)
    {
      for (int j = 0; j < C; j++)
        y = _mm256_fmadd_ps(_mm256_broadcast_ss(&_w.head_w[k][j]),
                            _mm256_loadu_ps(p[j] + hb[k] + f0), y);
    }
    _mm256_storeu_ps(out + f0, _mm256_mul_ps(y, _mm256_set1_ps(scale)));
  }

  std::array<AlignedFloats, kNumLayers> _conv_w;
  std::array<Ring, kNumLayers> _rings;
  HeadRing _head_ring;
  std::vector<float> _head_fm;
  std::vector<float> _z;
  std::vector<float> _cond;
  std::vector<float> _head_out;
};

} // namespace x64lab

#endif // NB_ENABLE_X64_LAB
