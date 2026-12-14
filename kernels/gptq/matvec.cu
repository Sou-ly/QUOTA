// One warp decodes a row of GPTQ weights for B input vectors. The low
// two bits are shared by all formats. Only 3- and 4-bit rows read a second
// plane. The final store restores the original output order.
#include <torch/extension.h>
#include <cuda_fp16.h>
#include <c10/cuda/CUDAStream.h>

template <int B>
__global__ void mixmv_kernel(const half *__restrict__ x, half *__restrict__ out,
                             const int *__restrict__ lo, const int *__restrict__ hi1,
                             const int *__restrict__ hi2, const half *__restrict__ scales,
                             const unsigned char *__restrict__ zeros, const int *__restrict__ perm,
                             int K, int N, int N2, int N3, int Nout) {
  const int lane = threadIdx.x & 31;
  const int r = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
  if (r >= N)
    return;
  const int seg = (r < N2) ? 2 : ((r < N2 + N3) ? 3 : 4);
  const int KW = K >> 4, KG = K >> 7;
  const int *lor = lo + (size_t)r * KW;
  const int *h1r = (seg == 3) ? hi1 + (size_t)(r - N2) * (K >> 5) : nullptr;
  const int *h2r = (seg == 4) ? hi2 + (size_t)(r - N2 - N3) * KW : nullptr;
  const half *sr = scales + (size_t)r * KG;
  const unsigned char *zr = zeros + (size_t)r * KG;
  float acc[B];
#pragma unroll
  for (int bb = 0; bb < B; ++bb)
    acc[bb] = 0.f;
  for (int w = lane; w < KW; w += 32) {
    const unsigned int L = (unsigned int)__ldg(lor + w);
    unsigned int H = 0;
    if (seg == 3)
      H = ((unsigned int)__ldg(h1r + (w >> 1))) >> ((w & 1) * 16);
    else if (seg == 4)
      H = (unsigned int)__ldg(h2r + w);
    // Combine codes j and j+8 in a half2. At 1024 the fp16 spacing is 1,
    // so inserting the codes into the mantissas adds their integer values.
    // Subtract 1024 and the group zero point before applying the scale.
    const half2 s2 = __half2half2(sr[w >> 3]);
    const half2 off = __float2half2_rn(-(1024.f + (float)zr[w >> 3]));
    half2 wv2[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      unsigned int t = ((L >> (2 * j)) & 0x00030003u);
      if (seg == 3) {
        unsigned int h = (H >> j) & 0x101u;
        t |= ((h & 1u) << 2) | ((h & 0x100u) << 10);
      } else if (seg == 4)
        t |= ((H >> (2 * j)) & 0x00030003u) << 2;
      t |= 0x64006400u;
      wv2[j] = __hmul2(__hadd2(*reinterpret_cast<half2 *>(&t), off), s2);
    }
#pragma unroll
    for (int bb = 0; bb < B; ++bb) {
      const uint4 *xp = (const uint4 *)(x + (size_t)bb * K + 16 * w);
      uint4 a = __ldg(xp), c = __ldg(xp + 1);
      const half *ha = (const half *)&a;
      const half *hc = (const half *)&c;
      half2 p = __float2half2_rn(0.f);
#pragma unroll
      for (int j = 0; j < 8; ++j)
        p = __hadd2(__hmul2(wv2[j], __halves2half2(ha[j], hc[j])), p);
      float2 f = __half22float2(p);
      acc[bb] += f.x + f.y;
    }
  }
#pragma unroll
  for (int bb = 0; bb < B; ++bb) {
    float v = acc[bb];
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
      v += __shfl_xor_sync(0xffffffff, v, o);
    if (lane == 0)
      out[(size_t)bb * Nout + perm[r]] = __float2half(v);
  }
}

template <int B>
void launch(torch::Tensor x, torch::Tensor out, torch::Tensor lo, torch::Tensor hi1,
            torch::Tensor hi2, torch::Tensor scales, torch::Tensor zeros, torch::Tensor perm,
            int N2, int N3, int wpb) {
  const int K = x.size(1), N = perm.size(0);
  dim3 block(32 * wpb), grid((N + wpb - 1) / wpb);
  mixmv_kernel<B><<<grid, block, 0, c10::cuda::getCurrentCUDAStream()>>>(
      (const half *)x.data_ptr<at::Half>(), (half *)out.data_ptr<at::Half>(), lo.data_ptr<int>(),
      hi1.data_ptr<int>(), hi2.data_ptr<int>(), (const half *)scales.data_ptr<at::Half>(),
      zeros.data_ptr<unsigned char>(), perm.data_ptr<int>(), K, N, N2, N3, (int)out.size(1));
}

void mixmv(torch::Tensor x, torch::Tensor out, torch::Tensor lo, torch::Tensor hi1,
           torch::Tensor hi2, torch::Tensor scales, torch::Tensor zeros, torch::Tensor perm,
           int64_t N2, int64_t N3, int64_t wpb) {
  switch (x.size(0)) {
  case 1:
    launch<1>(x, out, lo, hi1, hi2, scales, zeros, perm, N2, N3, wpb);
    break;
  case 2:
    launch<2>(x, out, lo, hi1, hi2, scales, zeros, perm, N2, N3, wpb);
    break;
  case 4:
    launch<4>(x, out, lo, hi1, hi2, scales, zeros, perm, N2, N3, wpb);
    break;
  case 8:
    launch<8>(x, out, lo, hi1, hi2, scales, zeros, perm, N2, N3, wpb);
    break;
  case 16:
    launch<16>(x, out, lo, hi1, hi2, scales, zeros, perm, N2, N3, wpb);
    break;
  default:
    TORCH_CHECK(false, "batch must be 1,2,4,8,16");
  }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("mixmv", &mixmv); }
