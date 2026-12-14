// Mixed E8P matvec adapted from decode_matvec_e8p_kernel in
// third_party/quip-sharp/quiptools/quiptools_e8p_gemv.cu.
// Each tile covers 16 rows. All rows use E8P12 as the first stage.
// The 3-bit tiles add an E8 one-bit residual and the 4-bit tiles add
// another E8P12 stage. The output permutation skips padded rows (-1).
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#define FULL_MASK 0xffffffff
#define BASE_OFFSET 0xd080d080
#define XMASK 0x00f000f0
#define WMASK 0x50085008

__device__ static inline uint32_t m_add_as_half2(uint32_t x, uint32_t y) {
  uint32_t z;
  asm("add.f16x2 %0,%1,%2;" : "=r"(z) : "r"(x), "r"(y));
  return z;
}
__device__ static inline uint32_t m_mask_lop3(uint32_t x, uint32_t m0, uint32_t m1) {
  uint32_t y;
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(y) : "r"(x), "r"(m0), "r"(m1));
  return y;
}
__device__ static inline void m_mma(float (&z)[4], uint32_t a0, uint32_t a1, uint32_t a2,
                                    uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32"
      " { %0, %1, %2, %3 }, { %4, %5, %6, %7 }, { %8, %9 }, { %0, %1, %2, %3 };"
      : "+f"(z[0]), "+f"(z[1]), "+f"(z[2]), "+f"(z[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// decode one lane's uint2 (4 E8P vectors) into W[16] = w00..w03, w10..w13 (block01), w00..w13
// (block23)
__device__ static inline void decode_e8p(uint2 w_compr, const uint32_t *__restrict__ cb,
                                         uint32_t (&W)[16]) {
  uint32_t a = w_compr.x, b = w_compr.y;
  uint32_t s = b;
  s = s ^ (s >> 4);
  s = s ^ (s >> 8);
  s = s ^ (s >> 16);
  uint32_t sb = (s & 15);
  s = b ^ sb;
  sb = sb | (sb << 16);
  uint32_t x = cb[(a >> 0) & 255];
  x = x ^ ((s & 0x11111111) * 14);
  uint32_t o = BASE_OFFSET | ((sb & 0x00010001) << 4);
  W[0] = m_add_as_half2(m_mask_lop3(x << 4, XMASK, WMASK), o);
  W[1] = m_add_as_half2(m_mask_lop3(x << 0, XMASK, WMASK), o);
  W[2] = m_add_as_half2(m_mask_lop3(x >> 4, XMASK, WMASK), o);
  W[3] = m_add_as_half2(m_mask_lop3(x >> 8, XMASK, WMASK), o);
  x = cb[(a >> 8) & 255];
  x = x ^ ((s & 0x22222222) * 7);
  o = BASE_OFFSET | ((sb & 0x00020002) << 3);
  W[4] = m_add_as_half2(m_mask_lop3(x << 4, XMASK, WMASK), o);
  W[5] = m_add_as_half2(m_mask_lop3(x << 0, XMASK, WMASK), o);
  W[6] = m_add_as_half2(m_mask_lop3(x >> 4, XMASK, WMASK), o);
  W[7] = m_add_as_half2(m_mask_lop3(x >> 8, XMASK, WMASK), o);
  x = cb[(a >> 16) & 255];
  s = s >> 2;
  x = x ^ ((s & 0x11111111) * 14);
  o = BASE_OFFSET | ((sb & 0x00040004) << 2);
  W[8] = m_add_as_half2(m_mask_lop3(x << 4, XMASK, WMASK), o);
  W[9] = m_add_as_half2(m_mask_lop3(x << 0, XMASK, WMASK), o);
  W[10] = m_add_as_half2(m_mask_lop3(x >> 4, XMASK, WMASK), o);
  W[11] = m_add_as_half2(m_mask_lop3(x >> 8, XMASK, WMASK), o);
  x = cb[(a >> 24) & 255];
  x = x ^ ((s & 0x22222222) * 7);
  o = BASE_OFFSET | ((sb & 0x00080008) << 1);
  W[12] = m_add_as_half2(m_mask_lop3(x << 4, XMASK, WMASK), o);
  W[13] = m_add_as_half2(m_mask_lop3(x << 0, XMASK, WMASK), o);
  W[14] = m_add_as_half2(m_mask_lop3(x >> 4, XMASK, WMASK), o);
  W[15] = m_add_as_half2(m_mask_lop3(x >> 8, XMASK, WMASK), o);
}

__device__ static inline void mma4(float (&z)[4], const uint32_t (&W)[16],
                                   const uint32_t (&xin)[8]) {
  m_mma(z, W[0], W[4], W[1], W[5], xin[0], xin[1]);
  m_mma(z, W[2], W[6], W[3], W[7], xin[2], xin[3]);
  m_mma(z, W[8], W[12], W[9], W[13], xin[4], xin[5]);
  m_mma(z, W[10], W[14], W[11], W[15], xin[6], xin[7]);
}

__global__ static void
mix_matvec_e8p_kernel(float *__restrict__ out, const uint2 *__restrict__ input,
                      const uint2 *__restrict__ e1, const uint2 *__restrict__ e2,
                      const uint32_t *__restrict__ r3, const uint32_t *__restrict__ cb_abs,
                      const uint32_t *__restrict__ lut_g, const int *__restrict__ perm, int T2,
                      int T3, int T4, int K, float s2, float s3, float s4, float irs3, float irs4) {
  const int warpId = threadIdx.y, laneId = threadIdx.x;
  __shared__ uint32_t lut[256 * 4];
  __shared__ uint32_t cbs[256];
  for (int i = threadIdx.x + 32 * threadIdx.y; i < 1024; i += 1024)
    lut[i] = lut_g[i];
  for (int i = threadIdx.x + 32 * threadIdx.y; i < 256; i += 1024)
    cbs[i] = cb_abs[i];
  __syncthreads();
  const int KB = K >> 6, T = T2 + T3 + T4;
  for (int iin = blockIdx.x; iin < T; iin += gridDim.x) {
    const int typ = iin < T2 ? 2 : (iin < T2 + T3 ? 3 : 4);
    float z[4] = {0.f, 0.f, 0.f, 0.f}, zr[4] = {0.f, 0.f, 0.f, 0.f};
    for (int iik = warpId; iik < KB; iik += 32) {
      const uint32_t input_to_warp = ((const uint32_t *)(&input[16 * iik]))[laneId];
      const uint32_t sl = (laneId & 3) << 3;
      uint32_t xin[8];
#pragma unroll
      for (int j = 0; j < 8; ++j)
        xin[j] = __shfl_sync(FULL_MASK, input_to_warp, sl | j);
      uint32_t W[16];
      decode_e8p(e1[laneId + 32 * iik + 32 * KB * iin], cbs, W);
      mma4(z, W, xin);
      if (typ == 4) {
        decode_e8p(e2[laneId + 32 * iik + 32 * KB * (iin - T2 - T3)], cbs, W);
        mma4(zr, W, xin);
      } else if (typ == 3) {
        const uint32_t c = r3[laneId + 32 * iik + 32 * KB * (iin - T2)];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
          const uint32_t e = (c >> (8 * j)) & 255;
#pragma unroll
          for (int q = 0; q < 4; ++q)
            W[4 * j + q] = lut[e * 4 + q];
        }
        mma4(zr, W, xin);
      }
    }
    if ((laneId & 1) == 0) {
      const float v = (laneId & 2) ? z[2] : z[0];
      const float vr = (laneId & 2) ? zr[2] : zr[0];
      float val;
      if (typ == 2)
        val = s2 * v;
      else if (typ == 3)
        val = s3 * (v + vr * irs3);
      else
        val = s4 * (v + vr * irs4);
      const int o = perm[(iin << 4) + (laneId >> 1)];
      if (o >= 0)
        atomicAdd(out + o, val);
    }
  }
}

torch::Tensor mix_matvec_e8p(torch::Tensor x, torch::Tensor e1, torch::Tensor e2, torch::Tensor r3,
                             torch::Tensor cb_abs, torch::Tensor lut, torch::Tensor perm,
                             int64_t T2, int64_t T3, int64_t T4, int64_t Nout, double s2, double s3,
                             double s4, double rs3, double rs4) {
  TORCH_CHECK(x.dim() == 1 && x.scalar_type() == torch::kFloat16);
  const int K = x.size(0);
  TORCH_CHECK(K % 64 == 0);
  auto out = torch::zeros({Nout}, torch::TensorOptions().dtype(torch::kFloat32).device(x.device()));
  static int nsm = -1;
  if (nsm < 0) {
    cudaDeviceProp p;
    cudaGetDeviceProperties(&p, x.get_device());
    nsm = p.multiProcessorCount;
  }
  auto st = at::cuda::getCurrentCUDAStream();
  mix_matvec_e8p_kernel<<<nsm, dim3(32, 32), 0, st>>>(
      out.data_ptr<float>(), (const uint2 *)x.data_ptr<at::Half>(),
      (const uint2 *)e1.data_ptr<int64_t>(), (const uint2 *)e2.data_ptr<int64_t>(),
      (const uint32_t *)r3.data_ptr<int32_t>(), (const uint32_t *)cb_abs.data_ptr<int32_t>(),
      (const uint32_t *)lut.data_ptr<int32_t>(), perm.data_ptr<int32_t>(), (int)T2, (int)T3,
      (int)T4, K, (float)s2, (float)s3, (float)s4, (float)(1.0 / rs3), (float)(1.0 / rs4));
  return out;
}
