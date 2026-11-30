# k31: rgminer tarzi tam cekirdek. B parcalari warp icinde tablodan LDSM.trans ile; A blokca 32-k alt adimda STS.128.
# Tablolar onceden global'de (swizzle'li) hazirlanir, cp.async ile yuklenir. Hash halkasi: RS karo smem, kalan global (evict_last).
import pearl_gpu as PG
PRE = PG.B3[:PG.B3.index("// --- gurultu")]
K31 = PRE + r"""
#define AST 4096
#ifndef DD
#define DD 4
#endif
#ifndef RS
#define RS 1
#endif
#define AK_OFF 0
#define BK_OFF 16384
#define AS_OFF 49152
#define RG_OFF (49152 + 2 * DD * AST)
__device__ __forceinline__ void mma_s8(int* c, const unsigned* a, const unsigned* b) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
    : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ void ldsm4t(unsigned* r, unsigned addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void cp16u(unsigned s, const void* g) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(g)); }
#ifdef BIAS63
__device__ __forceinline__ unsigned dif(unsigned a, unsigned b) { return (a + 0x3f3f3f3fu) - b; }
#else
__device__ __forceinline__ unsigned dif(unsigned a, unsigned b) { return ((a | 0x80808080u) - b) ^ 0x80808080u; }
#endif
__device__ __forceinline__ unsigned prm(unsigned a, unsigned b, unsigned s) { unsigned d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d; }
__device__ __forceinline__ unsigned xorv(unsigned a, unsigned b, unsigned c) { unsigned d; asm volatile("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d; }
__device__ __forceinline__ unsigned addb(unsigned x, unsigned a) {   // bayt bayt toplama (tasimasiz)
  unsigned r = 0;
  #pragma unroll
  for (int e = 0; e < 4; ++e) r |= ((((x >> (8 * e)) & 255u) + ((a >> (8 * e)) & 255u)) & 255u) << (8 * e);
  return r;
}

extern "C" __global__ void __launch_bounds__(256, 1)
k31(const unsigned char* __restrict__ alKg, const unsigned char* __restrict__ bKg, const unsigned* __restrict__ fsA, const unsigned* __restrict__ fsB,
    const signed char* __restrict__ nb, unsigned* __restrict__ scr, const unsigned* __restrict__ ca, const unsigned* __restrict__ bound,
    int* count, int* found, int maxfound, int m, int n, int k)
{
  extern __shared__ __align__(16) unsigned char sm[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int nbi = m >> 7;
  const int bj = blockIdx.x / nbi, bi = blockIdx.x % nbi;
  const unsigned sbase = (unsigned)__cvta_generic_to_shared(sm);
  const unsigned aK = sbase + AK_OFF, bK = sbase + BK_OFF;
  unsigned char* ast = sm + AS_OFF;
  unsigned* ringS = (unsigned*)(sm + RG_OFF);
  {
    const unsigned char* ga = alKg + (size_t)bi * 16384; const unsigned char* gb = bKg + (size_t)bj * 32768;
    #pragma unroll
    for (int q = 0; q < 4; ++q) cp16u(aK + (tid + 256 * q) * 16, ga + (tid + 256 * q) * 16);
    #pragma unroll
    for (int q = 0; q < 8; ++q) cp16u(bK + (tid + 256 * q) * 16, gb + (tid + 256 * q) * 16);
    asm volatile("cp.async.commit_group;\n" ::);
  }
  unsigned smid_; asm("mov.u32 %0, %%smid;" : "=r"(smid_)); const size_t slot0 = (size_t)(smid_ & 127);
  int acc[8][4][4];
  #pragma unroll
  for (int a = 0; a < 8; ++a) for (int b = 0; b < 4; ++b) for (int r = 0; r < 4; ++r) acc[a][b][r] = 0;
  const int NS = k / (32 * DD);
  const unsigned wx = (unsigned)warp << 4;
  #define WRITE_A(BUF, SUB, IAV, NB0) { unsigned rf[4], rs[4]; \
      ldsm4t(rf, aK + (((IAV) & 0xffffu) ^ wx)); ldsm4t(rs, aK + (((IAV) >> 16) ^ wx)); \
      unsigned d0 = dif(rf[0], rs[0]), d1 = dif(rf[1], rs[1]), d2 = dif(rf[2], rs[2]), d3 = dif(rf[3], rs[3]); \
      uint4 v; v.x = prm(d0, d1, 0x6420); v.y = prm(d0, d1, 0x7531); v.z = prm(d2, d3, 0x6420); v.w = prm(d2, d3, 0x7531); \
      if (NB0) { if (bi == 0 && warp == 0 && lane < 4) { const unsigned nn = ((unsigned)(unsigned char)nb[2 * lane]) | (((unsigned)(unsigned char)nb[2 * lane + 1]) << 8); v.x = addb(v.x, nn); } } \
      *(uint4*)(ast + (BUF) * (DD * AST) + (SUB) * AST + warp * 512 + lane * 16) = v; }
  unsigned ibS[DD], iaN[DD];
  asm volatile("cp.async.wait_group 0;\n" ::);
  __syncthreads();
  #pragma unroll
  for (int q = 0; q < DD; ++q) { const unsigned i0 = fsA[q * 32 + lane]; WRITE_A(0, q, i0, q == 0); ibS[q] = fsB[q * 32 + lane]; iaN[q] = fsA[32 * DD + q * 32 + lane]; }
  __syncthreads();
  unsigned pf0[4], ps0[4];
  { const unsigned p0x_ = (unsigned)(warp * 2) << 4; ldsm4t(pf0, bK + ((ibS[0] & 0xffffu) ^ p0x_)); ldsm4t(ps0, bK + ((ibS[0] >> 16) ^ p0x_)); }
  for (int S = 0; S < NS; ++S) {
    const int buf = S & 1;
    unsigned ibN[DD], iaNN[DD];
    #pragma unroll
    for (int q = 0; q < DD; ++q) { ibN[q] = fsB[(S + 1) * 32 * DD + q * 32 + lane]; iaNN[q] = fsA[(S + 2) * 32 * DD + q * 32 + lane]; }
    #pragma unroll
    for (int sub = 0; sub < DD; ++sub) {
      unsigned af[8][4];
      #pragma unroll
      for (int rb = 0; rb < 8; ++rb) { const uint4 v = *(const uint4*)(ast + buf * (DD * AST) + sub * AST + rb * 512 + lane * 16); af[rb][0] = v.x; af[rb][1] = v.y; af[rb][2] = v.z; af[rb][3] = v.w; }
      const unsigned ibc = ibS[sub];
      unsigned ef0[4], es0[4], ef1[4], es1[4];
      {
        const unsigned lo = ibc & 0xffffu, hi = ibc >> 16;
        const unsigned p0x = (unsigned)(warp * 2) << 4, p1x = (unsigned)(warp * 2 + 1) << 4;
        (void)p0x;
        #pragma unroll
        for (int q = 0; q < 4; ++q) { ef0[q] = pf0[q]; es0[q] = ps0[q]; }
        ldsm4t(ef1, bK + (lo ^ p1x)); ldsm4t(es1, bK + (hi ^ p1x));
      }
      unsigned rfA[4], rsA[4];
      { const unsigned iav = iaN[sub]; ldsm4t(rfA, aK + ((iav & 0xffffu) ^ wx)); ldsm4t(rsA, aK + ((iav >> 16) ^ wx)); }
      unsigned bX0[2], bY0[2], bX1[2], bY1[2];
      {
        const unsigned e0 = dif(ef0[0], es0[0]), e1 = dif(ef0[1], es0[1]), e2 = dif(ef0[2], es0[2]), e3 = dif(ef0[3], es0[3]);
        bX0[0] = prm(e0, e1, 0x6420); bX0[1] = prm(e2, e3, 0x6420); bY0[0] = prm(e0, e1, 0x7531); bY0[1] = prm(e2, e3, 0x7531);
      }
      #pragma unroll
      for (int rb = 0; rb < 8; ++rb) mma_s8(acc[rb][0], af[rb], bX0);
      {
        const unsigned e0 = dif(ef1[0], es1[0]), e1 = dif(ef1[1], es1[1]), e2 = dif(ef1[2], es1[2]), e3 = dif(ef1[3], es1[3]);
        bX1[0] = prm(e0, e1, 0x6420); bX1[1] = prm(e2, e3, 0x6420); bY1[0] = prm(e0, e1, 0x7531); bY1[1] = prm(e2, e3, 0x7531);
      }
      #pragma unroll
      for (int rb = 0; rb < 8; ++rb) mma_s8(acc[rb][1], af[rb], bY0);
      if (S + 1 < NS) {
        unsigned d0 = dif(rfA[0], rsA[0]), d1 = dif(rfA[1], rsA[1]), d2 = dif(rfA[2], rsA[2]), d3 = dif(rfA[3], rsA[3]);
        uint4 v; v.x = prm(d0, d1, 0x6420); v.y = prm(d0, d1, 0x7531); v.z = prm(d2, d3, 0x6420); v.w = prm(d2, d3, 0x7531);
        *(uint4*)(ast + (buf ^ 1) * (DD * AST) + sub * AST + warp * 512 + lane * 16) = v;
      }
      #pragma unroll
      for (int rb = 0; rb < 8; ++rb) mma_s8(acc[rb][2], af[rb], bX1);
      {
        const unsigned nib = (sub + 1 < DD) ? ibS[(sub + 1) % DD] : ibN[0];
        const unsigned p0x_ = (unsigned)(warp * 2) << 4;
        ldsm4t(pf0, bK + ((nib & 0xffffu) ^ p0x_)); ldsm4t(ps0, bK + ((nib >> 16) ^ p0x_));
      }
      #pragma unroll
      for (int rb = 0; rb < 8; ++rb) mma_s8(acc[rb][3], af[rb], bY1);
      const int ks = S * DD + sub;
#ifndef NOHASH
      if ((ks & 3) == 3) {
        // hash karosu = bu seridin 128 akumulatorunun tamami (satir deseni 16, sutun deseni 8)
        const int stp = ks >> 2, j = stp & 15;
        unsigned w[8];
        #pragma unroll
        for (int a = 0; a < 8; ++a) {
          const unsigned p0 = xorv((unsigned)acc[a][0][0], (unsigned)acc[a][0][1], (unsigned)acc[a][0][2]);
          const unsigned p1 = xorv((unsigned)acc[a][0][3], (unsigned)acc[a][1][0], (unsigned)acc[a][1][1]);
          const unsigned p2 = xorv((unsigned)acc[a][1][2], (unsigned)acc[a][1][3], (unsigned)acc[a][2][0]);
          const unsigned p3 = xorv((unsigned)acc[a][2][1], (unsigned)acc[a][2][2], (unsigned)acc[a][2][3]);
          const unsigned p4 = xorv((unsigned)acc[a][3][0], (unsigned)acc[a][3][1], (unsigned)acc[a][3][2]);
          w[a] = xorv(xorv(p0, p1, p2), xorv(p3, p4, (unsigned)acc[a][3][3]), 0u);
        }
        const unsigned x = xorv(xorv(w[0], w[1], w[2]), xorv(w[3], w[4], w[5]), xorv(w[6], w[7], 0u));
        unsigned* op = ringS + ((warp * 16 + j) * 32 + lane);
        if (stp < 16) *op = x; else { const unsigned o = *op; *op = ((o << 13) | (o >> 19)) ^ x; }
      }
#endif
    }
    #pragma unroll
    for (int q = 0; q < DD; ++q) { ibS[q] = ibN[q]; iaN[q] = iaNN[q]; }
    __syncthreads();
  }
#ifdef NOEPI
  { unsigned t = 0; _Pragma("unroll") for (int a = 0; a < 8; ++a) for (int b = 0; b < 4; ++b) for (int r = 0; r < 4; ++r) t ^= (unsigned)acc[a][b][r]; if (t == 0x12345u) scr[tid] = t; }
#else
  {
    unsigned kk_[8], mm[16], o[8], bd[8];
    #pragma unroll
    for (int jj = 0; jj < 8; ++jj) { kk_[jj] = ca[jj]; bd[jj] = bound[jj]; }
    const unsigned* rb_ = ringS + (warp * 16) * 32 + lane;
    #pragma unroll
    for (int jj = 0; jj < 16; ++jj) mm[jj] = rb_[jj * 32];
    b3_compress(kk_, mm, 0u, 64u, F_START | F_END | F_ROOT | F_KEYED, o);
    bool le = true;
    #pragma unroll
    for (int jj = 7; jj >= 0; --jj) {
      if (o[jj] < bd[jj]) { le = true; break; }
      if (o[jj] > bd[jj]) { le = false; break; }
    }
    if (le) { const size_t slot = (size_t)blockIdx.x * 8 + warp; int pp = atomicAdd(count, 1); if (pp < maxfound) found[pp] = (int)(slot * 32 + lane); }
  }
#endif
}
"""
TABLES = r"""
extern "C" __global__ void build_alK(const signed char* al, unsigned char* out, int m) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= m * 128) return;
  const int row = i >> 7, c = i & 127, bi = row >> 7, r = row & 127;
  const int rb = r >> 4;
  const int pos = ((rb ^ (c & 7)) << 4) + 2 * (r & 7) + ((r >> 3) & 1);
  out[(size_t)bi * 16384 + c * 128 + pos] = (unsigned char)(al[i] + 32);
}
extern "C" __global__ void build_bK(const signed char* bal, unsigned char* out, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n * 128) return;
  const int row = i >> 7, c = i & 127, bj = row >> 8, nl = row & 255;
  const int cP = nl >> 6, rem = nl & 63, ub = (rem >> 4) & 1, p = rem >> 5, e = (rem >> 3) & 1, g = rem & 7;
  const int PB = (cP * 2 + ub) * 2 + p;
  const int pos = ((PB ^ (c & 15)) << 4) + 2 * g + e;
  out[(size_t)bj * 32768 + c * 256 + pos] = (unsigned char)(bal[i] + 32);
}
extern "C" __global__ void build_idx(const int* f, const int* s, unsigned* outA, const int* bf, const int* bs, unsigned* outB, int k, int doB) {
  const int j = blockIdx.x * blockDim.x + threadIdx.x; if (j >= k) return;
  const unsigned fa = f[j] * 128 | ((f[j] & 7) << 4), sa = s[j] * 128 | ((s[j] & 7) << 4);
  outA[j] = fa | (sa << 16);
  if (doB) { const unsigned fb_ = bf[j] * 256 | ((bf[j] & 15) << 4), sb_ = bs[j] * 256 | ((bs[j] & 15) << 4); outB[j] = fb_ | (sb_ << 16); }
}
"""
UNI = PRE + r"""
extern "C" __global__ void k_uniform_alK(const u32* key, const u32* seed, int draws, unsigned char* out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= draws) return;
  u32 m[16], k[8], o[8];
  #pragma unroll
  for (int j = 0; j < 8; ++j) { k[j] = key[j]; m[j] = 0u; m[8 + j] = seed[j]; }
  m[0] = (u32)(1 + i);
  b3_compress(k, m, 0u, 64u, F_START | F_END | F_ROOT | F_KEYED, o);
  const int row = i >> 2, bi = row >> 7, r = row & 127, rb = r >> 4;
  const int pr = 2 * (r & 7) + ((r >> 3) & 1);
  unsigned char* ob = out + (size_t)bi * 16384 + pr;
  #pragma unroll
  for (int w = 0; w < 8; ++w)
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
      const int c = (i & 3) * 32 + w * 4 + b;
      ob[c * 128 + ((rb ^ (c & 7)) << 4)] = (unsigned char)((o[w] >> (8 * b)) & 63u);
    }
}
"""
def smem(DD=4, RS=1):
    return 49152 + 2 * DD * 4096 + 8 * 16 * 32 * 4
