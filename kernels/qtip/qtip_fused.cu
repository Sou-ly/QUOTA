// Adapted from third_party/qtip/qtip-kernels/src/inference.cu.
// A block processes pairs of 16-row groups at the same rate R. Each
// pair uses the shared lookup table and writes directly to its original
// rows. Negative entries in the permutation mark padding.
// K is the input width. The Python wrapper calls the bit-width K.
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>
#include "inference.cu"

template <uint32_t R, uint32_t K>
__device__ __forceinline__ void
process_pair(float *__restrict__ out, const uint32_t *__restrict__ compressed,
             const half2 *__restrict__ x, uint32_t tileIdM, uint32_t sortedRow0,
             const int *__restrict__ perm, half2 *smem_codebook) {
  uint32_t laneId = threadIdx.x % WARP_SIZE, warpId = threadIdx.x / WARP_SIZE;
  constexpr uint32_t tileCountK = K / MMA_K;
  constexpr uint32_t warps_per_block = BLOCK_SIZE / WARP_SIZE;
  constexpr uint32_t k_per_block = tileCountK / (warps_per_block * 4) * 2;
  static_assert((tileCountK % (warps_per_block * 4)) % 4 == 0);
  uint32_t this_warp_k =
      (warpId < (tileCountK % (warps_per_block * 4)) / 4) ? k_per_block + 2 : k_per_block;
  constexpr uint32_t u16_per_compressed_tile = MMA_M * MMA_K * R / 16;
  constexpr uint32_t f16x2_per_x_tile = MMA_K / 2;
  constexpr uint32_t weight_block = 4;
  constexpr uint32_t u16_per_tile_block = u16_per_compressed_tile * weight_block;
  constexpr uint32_t weight_step = warps_per_block * u16_per_tile_block;
  constexpr uint32_t weight_row_step = tileCountK * u16_per_compressed_tile * 2;

  int weight_idx = tileIdM * weight_row_step + warpId * u16_per_tile_block * 2 +
                   laneId * (u16_per_tile_block / WARP_SIZE);
  uint4 reg_cs_next = {}, reg_cs2_next = {};
  load_reg_cs<R>((const uint16_t *)compressed, weight_idx, laneId, reg_cs_next, reg_cs2_next);
  uint4 reg_cs, reg_cs2;
  float4 reg_p[2] = {};
  uint32_t x_idx = warpId * f16x2_per_x_tile * 4 + laneId;
  uint32_t x_idx_step = warps_per_block * f16x2_per_x_tile * 4;
  __shared__ ditto2 x_buf[BLOCK_SIZE / WARP_SIZE][4][4];
#pragma unroll 4
  for (uint32_t ki = 0; ki < this_warp_k; ki += 1) {
    if (ki + 1 != this_warp_k && ki % 2 == 1)
      weight_idx += weight_step * 2;
    reg_cs = reg_cs_next;
    reg_cs2 = reg_cs2_next;
    load_reg_cs<R>((const uint16_t *)compressed, weight_idx + (1 - ki % 2) * u16_per_tile_block,
                   laneId, reg_cs_next, reg_cs2_next);
    if (ki % 2 == 0) {
      __syncwarp();
      x_buf[warpId][laneId / 8][laneId % 4].u32[(laneId % 8) / 4] =
          ld_x(reinterpret_cast<const uint32_t *>(x) + x_idx);
      __syncwarp();
      x_idx += x_idx_step;
    }
#pragma unroll 2
    for (uint32_t subki = 0; subki < 2; subki += 1) {
      ditto2 reg_a;
      if (laneId < 4)
        reg_a.u32x2 = x_buf[warpId][ki % 2 * 2 + subki][laneId].u32x2;
#pragma unroll 2
      for (uint32_t submi = 0; submi < 2; submi++) {
        uint32_t reg_c, reg_c2;
        if (submi == 0 && subki == 0) {
          reg_c = reg_cs.x;
          reg_c2 = reg_cs2.x;
        } else if (submi == 1 && subki == 0) {
          reg_c = reg_cs.y;
          reg_c2 = reg_cs2.y;
        } else if (submi == 0 && subki == 1) {
          reg_c = reg_cs.z;
          reg_c2 = reg_cs2.z;
        } else {
          reg_c = reg_cs.w;
          reg_c2 = reg_cs2.w;
        }
        ditto4 reg_w;
#pragma unroll
        for (uint32_t j = 0; j < 4; j += 1) {
          uint32_t idx;
          if constexpr (R == 2)
            idx = reg_c >> (4 * (4 - j));
          else if constexpr (R == 3)
            idx = (j < 3) ? (reg_c >> (6 * (2 - j) + 4)) : reg_c2;
          else
            idx = (j < 3) ? (reg_c >> (8 * (2 - j))) : reg_c2;
          idx = idx * (idx + 1);
          uint32_t masked_idx = ((idx & 0b0111111111000000) | (laneId << 1));
          reg_w.f16x2[j] = smem_codebook[masked_idx / 2];
          uint32_t selector = 0b00000000'00000000'10000000'00000000;
          reg_w.u32[j] = reg_w.u32[j] ^ (selector & idx);
        }
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32"
                     " {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                     : "+f"(reg_p[submi].x), "+f"(reg_p[submi].y), "+f"(reg_p[submi].z),
                       "+f"(reg_p[submi].w)
                     : "r"(reg_w.u32[0]), "r"(reg_w.u32[1]), "r"(reg_w.u32[2]), "r"(reg_w.u32[3]),
                       "r"(reg_a.u32[0]), "r"(reg_a.u32[1]));
      }
    }
    if (ki % 2 == 0)
      prefetch((uint32_t *)(x + x_idx + x_idx_step * 4));
  }
  __shared__ __align__(16 * 8 * 32) float reduce_gather[BLOCK_SIZE / WARP_SIZE][2][16];
  if (laneId % 4 == 0) {
    for (int pi = 0; pi < 2; pi++) {
      reduce_gather[warpId][pi][laneId / 4] = reg_p[pi].x;
      reduce_gather[warpId][pi][laneId / 4 + 8] = reg_p[pi].z;
    }
  }
  __syncthreads();
  if (warpId < 1) {
    float reduced = 0.0f;
    int pi = laneId / 16;
    for (int warpi = 0; warpi < BLOCK_SIZE / WARP_SIZE; warpi++)
      reduced += reduce_gather[warpi][pi][laneId % 16];
    int o = perm[sortedRow0 + laneId];
    if (o >= 0)
      out[o] = reduced;
  }
  __syncthreads();
}

template <uint32_t K>
__global__ static void __launch_bounds__(BLOCK_SIZE, 1)
    kernel_mixed_matvec(float *__restrict__ out, const uint32_t *__restrict__ c2,
                        const uint32_t *__restrict__ c3, const uint32_t *__restrict__ c4, int P2,
                        int P3, int P4, const int *__restrict__ perm, const half2 *__restrict__ x,
                        const half2 *__restrict__ codebook) {
  extern __shared__ __align__(1 << (5 + 1 + 1)) half2 smem_codebook[];
  {
    uint32_t my_cb_idx = threadIdx.x & 0x1ff;
    half2 e = codebook[my_cb_idx];
    for (uint32_t i = 0; i < 32; i += 2)
      smem_codebook[(my_cb_idx << 5) | (i ^ (threadIdx.x & 0x1f) ^ (threadIdx.x >> 9))] = e;
    __syncthreads();
  }
  const int P = P2 + P3 + P4;
  const int per = (P + gridDim.x - 1) / gridDim.x;
  for (int mi = 0; mi < per; ++mi) {
    int p = blockIdx.x * per + mi;
    if (p >= P)
      return;
    if (p < P2)
      process_pair<2, K>(out, c2, x, p, p * 32, perm, smem_codebook);
    else if (p < P2 + P3)
      process_pair<3, K>(out, c3, x, p - P2, p * 32, perm, smem_codebook);
    else
      process_pair<4, K>(out, c4, x, p - P2 - P3, p * 32, perm, smem_codebook);
  }
}

void mixed_matvec(torch::Tensor out, torch::Tensor c2, torch::Tensor c3, torch::Tensor c4,
                  int64_t P2, int64_t P3, int64_t P4, torch::Tensor perm, torch::Tensor x,
                  torch::Tensor codebook, int64_t grid_req) {
  const int K = x.size(0);
  auto st = at::cuda::getCurrentCUDAStream();
  constexpr uint32_t smem = 1 << (9 + 5 + 1 + 1);
  static int nsm = 0;
  if (!nsm) {
    cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, x.get_device());
  }
  int grid = grid_req > 0 ? (int)grid_req : nsm;
  {
    int P = P2 + P3 + P4;
    if (grid > P)
      grid = P;
  }
#define LAUNCH(KK)                                                                                 \
  {                                                                                                \
    cudaFuncSetAttribute(kernel_mixed_matvec<KK>, cudaFuncAttributeMaxDynamicSharedMemorySize,     \
                         smem);                                                                    \
    kernel_mixed_matvec<KK><<<grid, BLOCK_SIZE, smem, st>>>(                                       \
        out.data_ptr<float>(), (const uint32_t *)c2.data_ptr<int32_t>(),                           \
        (const uint32_t *)c3.data_ptr<int32_t>(), (const uint32_t *)c4.data_ptr<int32_t>(),        \
        (int)P2, (int)P3, (int)P4, perm.data_ptr<int>(), (const half2 *)x.data_ptr<c10::Half>(),   \
        (const half2 *)codebook.data_ptr<c10::Half>());                                            \
  }
  if (K == 4096)
    LAUNCH(4096)
    else if (K == 12288) LAUNCH(12288) else if (K == 5120)
        LAUNCH(5120) else TORCH_CHECK(false, "K");
#undef LAUNCH
}

// ---- fused randomized Hadamard transforms (one block per vector) ----
// in : xr = half( Hn^T( x * SU ) )  exactly QTIP's matmul_hadUt_cuda(x.float()*SU)  (Kh = 1 or 12)
// out: y  = half( matmul_hadU_cuda(y') * SV )
// hadK is the Kh x Kh matrix (already transposed for 'in'); FWHT over blocks of n/Kh, scale n^-0.5.
// Batched RHT. blockIdx.x = vector index v: src + v*src_stride (src_stride 0 = shared input),
// signs/dst + v*n. 16 elements/thread: 4 register + 5 shuffle stages (strides 1..256), then the
// remaining strides (512 .. b/2) in registers after one smem transpose, then Kh x Kh mixing (hadK
// in smem).
__global__ void __launch_bounds__(1024, 1)
    rht_kernel(const void *__restrict__ src0, bool src_half, long src_stride,
               const float *__restrict__ pre0, const float *__restrict__ post0,
               const float *__restrict__ hadK_g, int Kh, int n, half *__restrict__ dst0) {
  extern __shared__ float s[];
  __shared__ float hk[144];
  const int vec = blockIdx.x;
  const int t = threadIdx.x, lane = t & 31;
  const float *pre = pre0 ? pre0 + (long)vec * n : nullptr;
  const float *post = post0 ? post0 + (long)vec * n : nullptr;
  half *dst = dst0 + (long)vec * n;
  if (Kh > 1 && t < Kh * Kh)
    hk[t] = hadK_g[t];
  const int i0 = t * 16;
  float v[16];
  if (src_half) {
    const half *src = (const half *)src0 + vec * src_stride;
    const uint4 *p = reinterpret_cast<const uint4 *>(src + i0);
    uint4 a = p[0], b2 = p[1];
    const half2 *h = reinterpret_cast<const half2 *>(&a);
    const half2 *g = reinterpret_cast<const half2 *>(&b2);
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      float2 f = __half22float2(h[r]);
      v[2 * r] = f.x;
      v[2 * r + 1] = f.y;
    }
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      float2 f = __half22float2(g[r]);
      v[8 + 2 * r] = f.x;
      v[8 + 2 * r + 1] = f.y;
    }
  } else {
    const float *src = (const float *)src0 + vec * src_stride;
    const float4 *p = reinterpret_cast<const float4 *>(src + i0);
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      float4 f = p[r];
      v[4 * r] = f.x;
      v[4 * r + 1] = f.y;
      v[4 * r + 2] = f.z;
      v[4 * r + 3] = f.w;
    }
  }
  if (pre) {
    const float4 *q = reinterpret_cast<const float4 *>(pre + i0);
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      float4 f = q[r];
      v[4 * r] *= f.x;
      v[4 * r + 1] *= f.y;
      v[4 * r + 2] *= f.z;
      v[4 * r + 3] *= f.w;
    }
  }
#pragma unroll
  for (int h = 1; h < 16; h <<= 1) {
#pragma unroll
    for (int r = 0; r < 16; ++r)
      if (!(r & h)) {
        float a = v[r], c = v[r + h];
        v[r] = a + c;
        v[r + h] = a - c;
      }
  }
#pragma unroll
  for (int m = 1; m < 32; m <<= 1) {
#pragma unroll
    for (int r = 0; r < 16; ++r) {
      float o = __shfl_xor_sync(0xffffffffu, v[r], m);
      v[r] = (lane & m) ? (o - v[r]) : (v[r] + o);
    }
  }
  const int b = n / Kh; // 1024 or 4096 (power of 2, >= 512)
  const float sc = rsqrtf((float)n);
  if (b == 512 && Kh == 1) { // nothing left
#pragma unroll
    for (int r = 0; r < 16; ++r) {
      float x = v[r] * sc;
      if (post)
        x *= post[i0 + r];
      dst[i0 + r] = __float2half(x);
    }
    return;
  }
#pragma unroll
  for (int r = 0; r < 16; ++r)
    s[i0 + r] = v[r];
  __syncthreads();
  if (Kh == 1) {
    // b = n in {1024, 4096}: remaining strides 512..b/2 -> R = b/512 elements per column c in
    // [0,512)
    const int R = b / 512;  // 2 or 8
    const int per = 16 / R; // columns handled per thread: 8 (R=2) or 2 (R=8)
    for (int k = 0; k < per; ++k) {
      const int c = t * per + k; // 0..511
      float w[8];
#pragma unroll
      for (int r = 0; r < 8; ++r)
        if (r < R)
          w[r] = s[c + 512 * r];
      for (int h = 1; h < R; h <<= 1)
#pragma unroll
        for (int r = 0; r < 8; ++r)
          if (r < R && !(r & h)) {
            float a = w[r], d = w[r + h];
            w[r] = a + d;
            w[r + h] = a - d;
          }
#pragma unroll
      for (int r = 0; r < 8; ++r)
        if (r < R) {
          int i = c + 512 * r;
          float x = w[r] * sc;
          if (post)
            x *= post[i];
          dst[i] = __float2half(x);
        }
    }
  } else {
    // b = 1024, Kh = 12: column c in [0,512): pair (c, c+512) in each of the Kh blocks, then mix.
    for (int c = t; c < 512; c += blockDim.x) {
      float lo[12], hi[12];
#pragma unroll
      for (int r = 0; r < 12; ++r) {
        float a = s[r * b + c], d = s[r * b + c + 512];
        lo[r] = (a + d) * sc;
        hi[r] = (a - d) * sc;
      }
#pragma unroll
      for (int r = 0; r < 12; ++r) {
        float al = 0.f, ah = 0.f;
#pragma unroll
        for (int q = 0; q < 12; ++q) {
          float m = hk[r * 12 + q];
          al += m * lo[q];
          ah += m * hi[q];
        }
        int i = r * b + c, j = i + 512;
        if (post) {
          al *= post[i];
          ah *= post[j];
        }
        dst[i] = __float2half(al);
        dst[j] = __float2half(ah);
      }
    }
  }
}

// nvec vectors: src [n] shared (src_stride=0) or [nvec, n]; pre/post [nvec, n] or empty; dst [nvec,
// n]
void rht(torch::Tensor src, torch::Tensor sgn_pre, torch::Tensor sgn_post, torch::Tensor hadK,
         int64_t Kh, torch::Tensor dst) {
  const int n = dst.size(-1);
  const int nvec = dst.numel() / n;
  const long src_stride = (src.numel() == n) ? 0 : n;
  TORCH_CHECK(n % 512 == 0 && (n / Kh) >= 512 && (Kh == 1 || Kh == 12));
  auto st = at::cuda::getCurrentCUDAStream();
  int smem = n * 4;
  cudaFuncSetAttribute(rht_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  rht_kernel<<<nvec, n / 16, smem, st>>>(src.data_ptr(), src.scalar_type() == torch::kFloat16,
                                         src_stride,
                                         sgn_pre.numel() ? sgn_pre.data_ptr<float>() : nullptr,
                                         sgn_post.numel() ? sgn_post.data_ptr<float>() : nullptr,
                                         hadK.numel() ? hadK.data_ptr<float>() : nullptr, (int)Kh,
                                         n, (half *)dst.data_ptr<c10::Half>());
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("mixed_matvec", &mixed_matvec);
  m.def("rht", &rht);
}
