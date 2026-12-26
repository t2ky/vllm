// 複数 LoRA の shrink（x·Aᵀ）と expand（+= t·Bᵀ）を 1 回の起動にまとめた、decode（少ない行数）専用のカーネル。
//
// vLLM の punica は 1 つの線形層につき [0 埋め → shrink → expand] の 3 回を起動する。行数が少ないときは
// 読む量がわずかで、起動の床と、空の (LoRA, 行の塊) の CTA が時間の大半になる。ここでは
//   段 1: (K の 1,024 列の切れ, 16 行のタイル) ごとに tensor core（mma.m16n8k8、sm_75 以上）で部分和を出し、自分の場所に書く（atomic の足し込みをしないので決定的）
// （B の PTX prefetch.global.L2 での先読みは試したが vLLM 全体で 13.75 → 13.89ms と悪化したので入れていない）
//   待ち: 段 1 の CTA が全部書き終わるのを device スコープの release / acquire で待つ
//   段 2: 出力の列を CTA で分け、部分和を足し合わせてから B を掛けて y に足す
// を同じ CTA が続けて行う。待ち合わせは全 CTA が同時に載っていることが前提なので、CTA の数を SM の数以下にする。
// mode=1 は待ち合わせなしの 2 回起動（比較用・安全側）。
#include <torch/extension.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_fp16.h>
#include <cuda/atomic>

namespace lf {

constexpr int W = 16;          // CTA のワープ数
constexpr int NT = W * 32;
constexpr int R = 16;          // rank（vLLM の max_lora_rank。小さい rank のアダプタは 0 で埋まっている）
constexpr int KB = W * 64;     // 段 1 の 1 切れの K の列数（1 ワープ 64 列）
constexpr int MAX_S = 3;       // スライス（qkv = 3、gate_up = 2）
constexpr int MAX_M = 128;
constexpr int MAX_T = 16;      // 16 行のタイルの数の上限（128 行・LoRA 8 種で最大 8 + 8 = 16）
constexpr int MAX_PARTS = 48;
constexpr int UB = 3;          // 段 2 で先にまとめて読む単位の数

struct Args {
  const half* x;
  half* y;
  const half* A[MAX_S];  // [slot, R, K]
  const half* B[MAX_S];  // [slot, N_s, R]
  const int* order;      // LoRA の順に並べた行番号
  const int* cnt;        // 組ごとの行数
  const int* start;      // 組ごとの始まり
  const int* ids;        // 組の LoRA の枠（-1 = なし）
  float* part;           // [切れ][タイル][16 行][R]
  int* sem;              // [0] 段 1 を終えた CTA、[1] 待ちを抜けた CTA
  int M, K, ldx, ldy, G, S;
  int kparts;            // 1 スライスの K の切れの数
  int nparts;            // S * kparts
  int off[MAX_S + 1];    // y の列の始まり
  int cta0[MAX_S + 1];   // 段 2 でスライス s を受け持つ最初の CTA
  int nc;                // 段 2 の 1 CTA の列数（32 の倍数）
  int J;
  float scale;
};

// d[4] = C の断片 (行 g, 列 2t), (g, 2t+1), (g+8, 2t), (g+8, 2t+1)。g = lane/4, t = lane%4
// a0 = A[g][k = 2t, 2t+1]、a1 = A[g+8][同じ]、b = B[k = 2t, 2t+1][n = g]
__device__ __forceinline__ void mma1688(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t b) {
  asm("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a0), "r"(a1), "r"(b));
}
__device__ __forceinline__ uint32_t pack(float a, float b) {
  const half2 h = __floats2half2_rn(a, b);
  return *reinterpret_cast<const uint32_t*>(&h);
}

struct Tiles {
  int slot[MAX_T];
  int row[MAX_T][16];  // -1 = 空き
};

// 同じ LoRA の行を 16 行ずつのタイルにする。タイルの数を返す
__device__ __forceinline__ int make_tiles(const Args& a, Tiles& t) {
  int n = 0;
  for (int g = 0; g < a.G; ++g) {
    const int id = a.ids[g];
    if (id < 0) continue;
    const int c = a.cnt[g], s = a.start[g];
    for (int b = 0; b < c && n < MAX_T; b += 16, ++n) {
      const int me = (int)threadIdx.x - n * 16;  // スレッドごとに別のタイルの行を受け持ち、読みを重ねる
      if (me >= 0 && me < 16) {
        t.row[n][me] = b + me < c ? a.order[s + b + me] : -1;
        if (me == 0) t.slot[n] = id;
      }
    }
  }
  return n;
}

// 段 1: 単位 = (切れ, タイル)。T = X[16 行, 1024 列] · Aᵀ。K の並びは和なので入れ替えてよい:
// 32 列の塊の中で、t 番のレーンが連続する 8 列（16B）を持ち、4 回の k8 に 2 列ずつ使う
__device__ __forceinline__ void phase1(const Args& a, int part, int ti, const Tiles& T, float (*sm)[16][R]) {
  const int w = threadIdx.x >> 5, g = (threadIdx.x & 31) >> 2, t = threadIdx.x & 3;
  const int s = part / a.kparts, k0 = (part % a.kparts) * KB + w * 64 + t * 8;
  const int r0 = T.row[ti][g], r1 = T.row[ti][g + 8];
  const half* ap = a.A[s] + (size_t)T.slot[ti] * R * a.K;
  const uint4 Z = make_uint4(0, 0, 0, 0);
  uint4 x0[2], x1[2], a0[2], a1[2];
#pragma unroll
  for (int c = 0; c < 2; ++c) {
    const int k = k0 + c * 32;
    const bool ok = k < a.K;
    x0[c] = ok && r0 >= 0 ? *reinterpret_cast<const uint4*>(a.x + (size_t)r0 * a.ldx + k) : Z;
    x1[c] = ok && r1 >= 0 ? *reinterpret_cast<const uint4*>(a.x + (size_t)r1 * a.ldx + k) : Z;
    a0[c] = ok ? *reinterpret_cast<const uint4*>(ap + (size_t)g * a.K + k) : Z;
    a1[c] = ok ? *reinterpret_cast<const uint4*>(ap + (size_t)(g + 8) * a.K + k) : Z;
  }
  float d0[4] = {0, 0, 0, 0}, d1[4] = {0, 0, 0, 0};
#pragma unroll
  for (int c = 0; c < 2; ++c) {
    mma1688(d0, x0[c].x, x1[c].x, a0[c].x); mma1688(d1, x0[c].x, x1[c].x, a1[c].x);
    mma1688(d0, x0[c].y, x1[c].y, a0[c].y); mma1688(d1, x0[c].y, x1[c].y, a1[c].y);
    mma1688(d0, x0[c].z, x1[c].z, a0[c].z); mma1688(d1, x0[c].z, x1[c].z, a1[c].z);
    mma1688(d0, x0[c].w, x1[c].w, a0[c].w); mma1688(d1, x0[c].w, x1[c].w, a1[c].w);
  }
  *reinterpret_cast<float2*>(&sm[w][g][2 * t]) = make_float2(d0[0], d0[1]);
  *reinterpret_cast<float2*>(&sm[w][g + 8][2 * t]) = make_float2(d0[2], d0[3]);
  *reinterpret_cast<float2*>(&sm[w][g][8 + 2 * t]) = make_float2(d1[0], d1[1]);
  *reinterpret_cast<float2*>(&sm[w][g + 8][8 + 2 * t]) = make_float2(d1[2], d1[3]);
  __syncthreads();
  if (threadIdx.x < 64) {  // 16 行 × 16 rank を float4 ずつ
    const int row = threadIdx.x >> 2, q = threadIdx.x & 3;
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
    for (int i = 0; i < W; ++i) {
      const float4 u = *reinterpret_cast<const float4*>(&sm[i][row][q * 4]);
      v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w;
    }
    *reinterpret_cast<float4*>(a.part + (((size_t)part * MAX_T + ti) * 16 + row) * R + q * 4) = v;
  }
}

// 段 2: 単位 = (タイル, 32 列)。Y[16 行, 32 列] += T · Bᵀ。
// rank の並べ替え: t 番のレーンが rank 4t..4t+3（8B）を持ち、2 回の k8 に 2 つずつ使う（A 側も同じ並び）
// 列の並べ替え: 塊 q の n 番 = 列 8*(n/2) + 2q + (n&1) → C の断片が 1 行で連続 8 列（16B）になる
__device__ __forceinline__ void phase2(const Args& a, int cta, int nt, const Tiles& T, half (*smt)[16][R]) {
  if (cta >= a.cta0[a.S]) return;
  int s = 0;
  while (s + 1 < a.S && cta >= a.cta0[s + 1]) ++s;
  const int Ns = a.off[s + 1] - a.off[s];
  const int n0 = (cta - a.cta0[s]) * a.nc, n1 = min(n0 + a.nc, Ns);
  for (int i = threadIdx.x; i < nt * 64; i += NT) {
    const int ti = i >> 6, row = (i >> 2) & 15, q = i & 3;
    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
    const float* p0 = a.part + (((size_t)s * a.kparts * MAX_T + ti) * 16 + row) * R + q * 4;
    for (int p = 0; p < a.kparts; p += 4) {
      float4 u[4];
#pragma unroll
      for (int j = 0; j < 4; ++j)
        u[j] = p + j < a.kparts ? *reinterpret_cast<const float4*>(p0 + (size_t)(p + j) * MAX_T * 16 * R)
                                : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int j = 0; j < 4; ++j) { v.x += u[j].x; v.y += u[j].y; v.z += u[j].z; v.w += u[j].w; }
    }
    uint2 o;
    o.x = pack(v.x * a.scale, v.y * a.scale);
    o.y = pack(v.z * a.scale, v.w * a.scale);
    *reinterpret_cast<uint2*>(&smt[ti][row][q * 4]) = o;
  }
  __syncthreads();
  const int w = threadIdx.x >> 5, g = (threadIdx.x & 31) >> 2, t = threadIdx.x & 3;
  const int nb = (n1 - n0) / 32, units = nb * nt;
  half* y0 = a.y + a.off[s] + n0;
  const half* b0 = a.B[s] + (size_t)n0 * R;
  for (int u0 = w; u0 < units; u0 += W * UB) {
    uint2 bf[UB][4], ta[UB], tb[UB];
    uint4 ya[UB], yb[UB];
    half *pa[UB], *pb[UB];
#pragma unroll
    for (int j = 0; j < UB; ++j) {
      const int u = u0 + j * W;
      pa[j] = pb[j] = nullptr;
      if (u < units) {
        const int ti = u % nt, c = (u / nt) * 32;
        const half* bp = b0 + ((size_t)T.slot[ti] * Ns + c + 8 * (g >> 1) + (g & 1)) * R + 4 * t;
#pragma unroll
        for (int q = 0; q < 4; ++q) bf[j][q] = *reinterpret_cast<const uint2*>(bp + 2 * q * R);
        const int r0 = T.row[ti][g], r1 = T.row[ti][g + 8];
        if (r0 >= 0) { pa[j] = y0 + (size_t)r0 * a.ldy + c + 8 * t; ya[j] = *reinterpret_cast<const uint4*>(pa[j]); }
        if (r1 >= 0) { pb[j] = y0 + (size_t)r1 * a.ldy + c + 8 * t; yb[j] = *reinterpret_cast<const uint4*>(pb[j]); }
        ta[j] = *reinterpret_cast<const uint2*>(&smt[ti][g][4 * t]);
        tb[j] = *reinterpret_cast<const uint2*>(&smt[ti][g + 8][4 * t]);
      }
    }
#pragma unroll
    for (int j = 0; j < UB; ++j) {
      if (u0 + j * W >= units) break;
      float d[4][4];
#pragma unroll
      for (int q = 0; q < 4; ++q) {
        d[q][0] = d[q][1] = d[q][2] = d[q][3] = 0.f;
        mma1688(d[q], ta[j].x, tb[j].x, bf[j][q].x);
        mma1688(d[q], ta[j].y, tb[j].y, bf[j][q].y);
      }
      // 塊 q の C の列 2t, 2t+1 は実際の列 8t + 2q, 8t + 2q + 1
      auto add = [&](half* p, uint4 v, int o) {
        uint32_t* z = reinterpret_cast<uint32_t*>(&v);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
          const float2 f = __half22float2(*reinterpret_cast<const half2*>(&z[q]));
          z[q] = pack(f.x + d[q][o], f.y + d[q][o + 1]);
        }
        *reinterpret_cast<uint4*>(p) = v;
      };
      if (pa[j]) add(pa[j], ya[j], 0);
      if (pb[j]) add(pb[j], yb[j], 2);
    }
  }
}

template <int MODE>  // 0 = 融合、1 = 段 1 だけ、2 = 段 2 だけ
__global__ void __launch_bounds__(NT) kern(const Args a) {
  __shared__ Tiles T;
  __shared__ union alignas(16) {
    float red[W][16][R];
    half t[MAX_T][16][R];
  } sm;
  const int cta = blockIdx.x;
  const int nt = make_tiles(a, T);
  __syncthreads();
  if constexpr (MODE != 2) {
    for (int u = cta; u < a.nparts * nt; u += a.J) {
      phase1(a, u / nt, u % nt, T, sm.red);
      __syncthreads();
    }
  }
  if constexpr (MODE == 0) {
    if (threadIdx.x < 64) __threadfence();  // 部分和を書いたスレッドの書き込みを先に見えるようにする
    __syncthreads();
    if (threadIdx.x == 0) {
      cuda::atomic_ref<int, cuda::thread_scope_device> arrive(a.sem[0]), leave(a.sem[1]);
      arrive.fetch_add(1, cuda::memory_order_acq_rel);
      while (arrive.load(cuda::memory_order_acquire) < a.J) {
      }
      // 全員が待ちを抜けてから最後の 1 つが数え札を戻す（次の起動は同じストリームの後ろなので重ならない）
      if (leave.fetch_add(1, cuda::memory_order_acq_rel) == a.J - 1) {
        leave.store(0, cuda::memory_order_relaxed);
        arrive.store(0, cuda::memory_order_release);
      }
    }
    __syncthreads();
  }
  if constexpr (MODE != 1) {
    if (nt > 0) phase2(a, cta, nt, T, sm.t);
  }
}

struct Scratch {
  at::Tensor part, sem;
  int sms = 0;
};
Scratch& scratch(const at::Tensor& like) {
  static Scratch s[16];
  const int d = like.get_device();
  if (!s[d].part.defined()) {
    s[d].part = at::zeros({(int64_t)MAX_PARTS * MAX_T * 16 * R}, like.options().dtype(at::kFloat));
    s[d].sem = at::zeros({2}, like.options().dtype(at::kInt));
    cudaDeviceGetAttribute(&s[d].sms, cudaDevAttrMultiProcessorCount, d);
  }
  return s[d];
}

void launch(Args& a, int mode, cudaStream_t st) {
  if (mode == 0) {
    kern<0><<<a.J, NT, 0, st>>>(a);
  } else {
    kern<1><<<a.J, NT, 0, st>>>(a);
    kern<2><<<a.cta0[a.S], NT, 0, st>>>(a);
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace lf

// 使えない形なら false（呼ぶ側は元の Triton に落ちる）。起動前に scratch を確保しておくため、warm() を CUDA グラフの外で呼ぶこと
bool can_run(int64_t M, int64_t K, int64_t R, int64_t S) {
  return M > 0 && M <= lf::MAX_M && R == lf::R && S >= 1 && S <= lf::MAX_S && K % 64 == 0 &&
         ((K + lf::KB - 1) / lf::KB) * S <= lf::MAX_PARTS;
}

void warm(const at::Tensor& like) { lf::scratch(like); }

void run(at::Tensor y, const at::Tensor& x, const std::vector<at::Tensor>& A, const std::vector<at::Tensor>& B,
         const at::Tensor& order, const at::Tensor& cnt, const at::Tensor& start, const at::Tensor& ids, double scale,
         int64_t offset, int64_t mode, int64_t min_nc, int64_t max_cta) {
  const int S = A.size(), M = x.size(0), K = x.size(1), R = B[0].size(-1);
  TORCH_CHECK(can_run(M, K, R, S) && B.size() == A.size(), "lora_fused: 対応していない形");
  TORCH_CHECK(x.scalar_type() == at::kHalf && y.scalar_type() == at::kHalf && x.stride(1) == 1 && y.stride(1) == 1 &&
              x.stride(0) % 8 == 0 && y.size(0) == M);
  const c10::cuda::CUDAGuard guard(x.device());
  lf::Scratch& sc = lf::scratch(x);
  lf::Args a{};
  a.x = (const half*)x.data_ptr();
  a.y = (half*)y.data_ptr();
  a.order = order.data_ptr<int>();
  a.cnt = cnt.data_ptr<int>();
  a.start = start.data_ptr<int>();
  a.ids = ids.data_ptr<int>();
  a.part = sc.part.data_ptr<float>();
  a.sem = sc.sem.data_ptr<int>();
  a.M = M; a.K = K; a.S = S; a.G = ids.size(0);
  a.ldx = x.stride(0); a.ldy = y.stride(0);
  a.scale = scale;
  a.kparts = (K + lf::KB - 1) / lf::KB;
  a.nparts = a.kparts * S;
  a.off[0] = offset;
  for (int s = 0; s < S; ++s) {
    TORCH_CHECK(A[s].is_contiguous() && B[s].is_contiguous() && A[s].scalar_type() == at::kHalf &&
                B[s].scalar_type() == at::kHalf && A[s].size(-1) == K && A[s].size(-2) == R && B[s].size(-1) == R);
    a.A[s] = (const half*)A[s].data_ptr();
    a.B[s] = (const half*)B[s].data_ptr();
    a.off[s + 1] = a.off[s] + B[s].size(-2);
  }
  TORCH_CHECK(a.off[S] <= y.size(1) && offset % 8 == 0 && y.stride(0) % 8 == 0);
  for (int s = 0; s < S; ++s) TORCH_CHECK((a.off[s + 1] - a.off[s]) % 32 == 0, "列の数が 32 の倍数でない");
  TORCH_CHECK(min_nc % 32 == 0);
  // 段 2 の列の割り当て: スライスをまたがず、CTA の合計が SM の数を超えない最小の幅
  const int cap = max_cta > 0 ? std::min<int>(max_cta, sc.sms) : sc.sms;
  for (int nc = min_nc;; nc += 32) {
    a.cta0[0] = 0;
    for (int s = 0; s < S; ++s) a.cta0[s + 1] = a.cta0[s] + (a.off[s + 1] - a.off[s] + nc - 1) / nc;
    a.nc = nc;
    if (a.cta0[S] <= cap) break;
  }
  a.J = cap;  // 段 1 の (切れ, タイル) は実行時に数が決まるので、いつも上限まで使う
  cudaStream_t st = c10::cuda::getCurrentCUDAStream().stream();
  lf::launch(a, mode, st);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("can_run", &can_run);
  m.def("warm", &warm);
  m.def("run", &run, py::arg("y"), py::arg("x"), py::arg("A"), py::arg("B"), py::arg("order"), py::arg("cnt"),
        py::arg("start"), py::arg("ids"), py::arg("scale") = 1.0, py::arg("offset") = 0, py::arg("mode") = 0,
        py::arg("min_nc") = 128, py::arg("max_cta") = 0);
}
