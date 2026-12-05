# k95: k80 + B parcalari is basina onceden hesaplanir (bF, VRAM): dongude B icin LDSM/fark/prmt yok,
# her adimin 12KB B parcasi cp.async ile smem'e (cift tampon) gelir, warp LDS.128 ile okur. bK tablosu smem'de yok.
# k68: k65 + hash XOR zinciri NHW bagimsiz zincire bolundu.
# k65: k63 + 1 alt adimlik dongu govdesi (rgminer gibi), 3 B seti, dinamik tampon.
# k63: k62 + indeks yazmaclari azaltildi (tam zamaninda LDG).
# k62: rgminer'in tam akisi: 8 A parcasi yazmacta, B sutun sutun (8 IMMA), bir sonraki B cifti IMMA'larla ic ice donusur,
# bariyer son sutundan once; yeni A parcalari son sutunun IMMA'lari arasina yuklenir.
# k60: rgminer yapisi. Warp karosu 128 satir x 48 sutun (6 n8 karo, 192 akumulator), blok 128x384.
# Her 32-k alt adimda tek bariyer, A cift tampon (2 x 4KB). B tablosu 3 alt tablo (p) x 128 noise sutunu x 128 bayt.
# Hash karosu = bir seridin 192 akumulatoru: satirlar 8*i (16), sutunlar {0,1,8,9}+{0,128,256} (12) -> 192 eleman.
import pearl_gpu as PG
PRE = PG.B3[:PG.B3.index("// --- gurultu")]
K95 = PRE + r"""
#define AST 4096
#ifndef NHW
#define NHW 2
#endif
#ifndef KREP
#define KREP 1
#endif
#define AK_OFF 0
#define BK_OFF 16384
#define BS_OFF 16384
#define BSZ 12288
#define AS_OFF (16384 + 2 * BSZ)
#define RG_OFF (AS_OFF + 2 * AST)
__device__ __forceinline__ void mma_s8(int* c, const unsigned* a, const unsigned* b) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
    : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ void ldsm4t(unsigned* r, unsigned addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void cp16u(unsigned s, const void* g) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(g)); }
__device__ __forceinline__ unsigned dif(unsigned a, unsigned b) { return (a + 0x3f3f3f3fu) - b; }
__device__ __forceinline__ unsigned prm(unsigned a, unsigned b, unsigned s) { unsigned d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d; }
__device__ __forceinline__ unsigned xorv(unsigned a, unsigned b, unsigned c) { unsigned d; asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d; }
__device__ __forceinline__ unsigned addb(unsigned x, unsigned a) {
  unsigned r = 0;
  #pragma unroll
  for (int e = 0; e < 4; ++e) r |= ((((x >> (8 * e)) & 255u) + ((a >> (8 * e)) & 255u)) & 255u) << (8 * e);
  return r;
}

extern "C" __global__ void __launch_bounds__(256, 1)
k95(const unsigned char* __restrict__ alKg, const uint4* __restrict__ bFg, const unsigned* __restrict__ fsA, const unsigned* __restrict__ fsB,
    const signed char* __restrict__ nb, unsigned* __restrict__ scr, const unsigned* __restrict__ ca, const unsigned* __restrict__ bound,
    int* count, int* found, int maxfound, int m, int n, int k)
{
  extern __shared__ __align__(16) unsigned char sm[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int nbi = m >> 7;
  const int bj = blockIdx.x / nbi, bi = blockIdx.x % nbi;

#ifdef PROF
  long long pc0 = clock64(), pc1 = 0, pc2 = 0; unsigned long long pg0; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(pg0));
#endif
  const unsigned sbase = (unsigned)__cvta_generic_to_shared(sm);
  const unsigned aK = sbase + AK_OFF, bS = sbase + BS_OFF;
  const int K32_ = k >> 5;
  const uint4* gbf = bFg + (size_t)bj * K32_ * 768;
  unsigned char* ast = sm + AS_OFF;
  unsigned* ringS = (unsigned*)(sm + RG_OFF);
  {
    const unsigned char* ga = alKg + (size_t)bi * 16384;
    #pragma unroll
    for (int q = 0; q < 4; ++q) cp16u(aK + (tid + 256 * q) * 16, ga + (tid + 256 * q) * 16);
    #pragma unroll
    for (int q = 0; q < 3; ++q) cp16u(bS + (tid + 256 * q) * 16, gbf + (tid + 256 * q));
    asm volatile("cp.async.commit_group;\n" ::);
  }
  int acc[8][6][4];
  #pragma unroll
  for (int a = 0; a < 8; ++a) for (int b = 0; b < 6; ++b) for (int r = 0; r < 4; ++r) acc[a][b][r] = 0;
  const unsigned wx = (unsigned)warp << 4;
  const int K32 = k >> 5;
  unsigned raw[8];
  asm volatile("cp.async.wait_group 0;\n" ::);
  __syncthreads();
#ifdef PROF
  pc1 = clock64();
#endif
  {   // alt adim 0'in A'si (nonce ekli)
    const unsigned iv = fsA[lane];
    ldsm4t(raw, aK + ((iv & 0xffffu) ^ wx)); ldsm4t(raw + 4, aK + ((iv >> 16) ^ wx));
    const unsigned d0 = dif(raw[0], raw[4]), d1 = dif(raw[1], raw[5]), d2 = dif(raw[2], raw[6]), d3 = dif(raw[3], raw[7]);
    uint4 v; v.x = prm(d0, d1, 0x6420); v.y = prm(d0, d1, 0x7531); v.z = prm(d2, d3, 0x6420); v.w = prm(d2, d3, 0x7531);
    if (bi == 0 && warp == 0 && lane < 4) { const unsigned nn = ((unsigned)(unsigned char)nb[2 * lane]) | (((unsigned)(unsigned char)nb[2 * lane + 1]) << 8); v.x = addb(v.x, nn); }
    *(uint4*)(ast + warp * 512 + lane * 16) = v;
  }
  unsigned bb[3][4];      // [p][X0,X1,Y0,Y1]
  #define LDBF(P, BUF) { const uint4 v_ = *(const uint4*)(sm + BS_OFF + (BUF) * BSZ + ((P) * 8 + warp) * 512 + lane * 16); \
      bb[P][0] = v_.x; bb[P][1] = v_.y; bb[P][2] = v_.z; bb[P][3] = v_.w; }
  LDBF(0, 0);
  unsigned hw[NHW];
  #pragma unroll
  for (int q = 0; q < NHW; ++q) hw[q] = 0;
  __syncthreads();
  unsigned af[8][4];
  #pragma unroll
  for (int rb = 0; rb < 8; ++rb) { const uint4 v = *(const uint4*)(ast + rb * 512 + lane * 16); af[rb][0] = v.x; af[rb][1] = v.y; af[rb][2] = v.z; af[rb][3] = v.w; }
  unsigned bo = 0;
  #pragma unroll 1
  for (int ks = 0; ks < K32 * KREP; ++ks) {
    {
      const bool hsh = (ks & 3) == 3;
      const int Q = ks >> 2;
      const unsigned iaC = fsA[(ks + 1) * 32 + lane];
      const int bcur = ks & 1;
      if (ks + 1 < K32) {
        const uint4* src = gbf + (size_t)(ks + 1) * 768;
        const unsigned dst = bS + (bcur ^ 1) * BSZ;
        #pragma unroll
        for (int q = 0; q < 3; ++q) cp16u(dst + (tid + 256 * q) * 16, src + tid + 256 * q);
      }
      asm volatile("cp.async.commit_group;\n" ::);
      #pragma unroll
      for (int p = 0; p < 3; ++p) {
        const int cs = p, ns = p + 1;
        #pragma unroll
        for (int rb = 0; rb < 8; ++rb) {
          mma_s8(acc[rb][2 * p], af[rb], &bb[cs][0]);
#ifndef NOB
          if (p < 2 && rb == 1) LDBF(p + 1, bcur);
#endif
#ifndef NOA
          if (p == 2 && rb == 0) { ldsm4t(raw, aK + ((iaC & 0xffffu) ^ wx)); ldsm4t(raw + 4, aK + ((iaC >> 16) ^ wx)); }
          if (p == 2 && rb == 4) {
            const unsigned d0 = dif(raw[0], raw[4]), d1 = dif(raw[1], raw[5]), d2 = dif(raw[2], raw[6]), d3 = dif(raw[3], raw[7]);
            uint4 v; v.x = prm(d0, d1, 0x6420); v.y = prm(d0, d1, 0x7531); v.z = prm(d2, d3, 0x6420); v.w = prm(d2, d3, 0x7531);
            *(uint4*)(ast + (bo ^ AST) + warp * 512 + lane * 16) = v;
          }
#endif
#ifndef NOB

#endif
        }
#ifndef NOHASH
        if (hsh) {
          #pragma unroll
          for (int rb = 0; rb < 8; ++rb) hw[rb % NHW] = xorv(hw[rb % NHW], xorv((unsigned)acc[rb][2 * p][0], (unsigned)acc[rb][2 * p][1], (unsigned)acc[rb][2 * p][2]), (unsigned)acc[rb][2 * p][3]);
        }
#endif
#ifndef NOBAR
        if (p == 2) { asm volatile("cp.async.wait_group 0;\n" ::); __syncthreads(); }
#endif
        #pragma unroll
        for (int rb = 0; rb < 8; ++rb) {
          mma_s8(acc[rb][2 * p + 1], af[rb], &bb[cs][2]);
#ifndef NOB
          if (p == 2 && rb == 1) LDBF(0, bcur ^ 1);
#endif
#ifndef NOA
          if (p == 2) { const uint4 v = *(const uint4*)(ast + (bo ^ AST) + rb * 512 + lane * 16); af[rb][0] = v.x; af[rb][1] = v.y; af[rb][2] = v.z; af[rb][3] = v.w; }
#endif
        }
#ifndef NOHASH
        if (hsh) {
          #pragma unroll
          for (int rb = 0; rb < 8; ++rb) hw[rb % NHW] = xorv(hw[rb % NHW], xorv((unsigned)acc[rb][2 * p + 1][0], (unsigned)acc[rb][2 * p + 1][1], (unsigned)acc[rb][2 * p + 1][2]), (unsigned)acc[rb][2 * p + 1][3]);
        }
#endif
      }
      bo ^= AST;
#ifndef NOHASH
      if (hsh) {
        unsigned* op = ringS + ((warp * 16 + (Q & 15)) * 32 + lane);
        unsigned hv = hw[0];
        #pragma unroll
        for (int q = 1; q < NHW; ++q) hv ^= hw[q];
        if (Q < 16) *op = hv; else { const unsigned o = *op; *op = ((o << 13) | (o >> 19)) ^ hv; }
        #pragma unroll
        for (int q = 0; q < NHW; ++q) hw[q] = 0;
      }
#endif
    }
  }
#ifdef PROF
  pc2 = clock64();
#endif
#ifdef NOEPI
  { unsigned t = 0; _Pragma("unroll") for (int a = 0; a < 8; ++a) for (int b = 0; b < 6; ++b) for (int r = 0; r < 4; ++r) t ^= (unsigned)acc[a][b][r]; if (t == 0x12345u) scr[tid] = t; }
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
#ifdef PROF
  if (tid == 0) { const long long pc3 = clock64(); unsigned long long pg1; unsigned smid_; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(pg1)); asm("mov.u32 %0, %%smid;" : "=r"(smid_));
    unsigned* e = scr + (size_t)(blockIdx.x) * 8; e[0] = (unsigned)pg0; e[1] = (unsigned)(pg0 >> 32); e[2] = (unsigned)pg1; e[3] = (unsigned)(pg1 >> 32);
    e[4] = smid_; e[5] = (unsigned)(pc1 - pc0); e[6] = (unsigned)(pc2 - pc1); e[7] = (unsigned)(pc3 - pc2); }
#endif
}

// is basina B parca hazirligi: bF[bj][ks][p][warp][lane] (uint4) = k68'in LDB+CONV ciktisi
extern "C" __global__ void __launch_bounds__(256)
k95_bprep(const unsigned char* __restrict__ bKg, const unsigned* __restrict__ fsB, uint4* __restrict__ bF, int n, int k)
{
  extern __shared__ __align__(16) unsigned char sm[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int K32 = k >> 5;
  const int nch = (K32 + 31) / 32;
  const int bj = blockIdx.x / nch, c = blockIdx.x % nch;
  const unsigned bK = (unsigned)__cvta_generic_to_shared(sm);
  const unsigned char* gb = bKg + (size_t)bj * 49152;
  #pragma unroll
  for (int q = 0; q < 12; ++q) cp16u(bK + (tid + 256 * q) * 16, gb + (tid + 256 * q) * 16);
  asm volatile("cp.async.commit_group;\n" ::);
  asm volatile("cp.async.wait_group 0;\n" ::);
  __syncthreads();
  const unsigned wx = (unsigned)warp << 4;
  unsigned raw[8];
  for (int ks = c * 32; ks < min(K32, c * 32 + 32); ++ks) {
    const unsigned ib = fsB[ks * 32 + lane];
    #pragma unroll
    for (int p = 0; p < 3; ++p) {
      ldsm4t(raw, bK + p * 16384 + ((ib & 0xffffu) ^ wx)); ldsm4t(raw + 4, bK + p * 16384 + ((ib >> 16) ^ wx));
      const unsigned e0 = dif(raw[0], raw[4]), e1 = dif(raw[1], raw[5]), e2 = dif(raw[2], raw[6]), e3 = dif(raw[3], raw[7]);
      uint4 v; v.x = prm(e0, e1, 0x6420); v.y = prm(e2, e3, 0x6420); v.z = prm(e0, e1, 0x7531); v.w = prm(e2, e3, 0x7531);
      bF[((size_t)bj * K32 + ks) * 768 + (p * 8 + warp) * 32 + lane] = v;
    }
  }
}
"""
K31 = K95


def smem():
    return 16384 + 2 * 12288 + 2 * 4096 + 8 * 16 * 32 * 4
