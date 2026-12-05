# k92: bariyersiz satir-oncelikli dongu: her warp 8 A parcasini sabit A tablosundan kendisi uretir (ldmatrix),
# B sonraki adim icin bbN'ye onceden yuklenir. Smem A ara tamponu ve __syncthreads yok.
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
K92 = PRE + r"""
#define AST 4096
#ifndef NHW
#define NHW 2
#endif
#ifndef KREP
#define KREP 1
#endif
#define AK_OFF 0
#define BK_OFF 16384
#define AS_OFF (16384 + 49152)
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
k92(const unsigned char* __restrict__ alKg, const unsigned char* __restrict__ bKg, const unsigned* __restrict__ fsA, const unsigned* __restrict__ fsB,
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
  const unsigned aK = sbase + AK_OFF, bK = sbase + BK_OFF;
  unsigned char* ast = sm + AS_OFF;
  unsigned* ringS = (unsigned*)(sm + RG_OFF);
  {
    const unsigned char* ga = alKg + (size_t)bi * 16384; const unsigned char* gb = bKg + (size_t)bj * 49152;
    #pragma unroll
    for (int q = 0; q < 4; ++q) cp16u(aK + (tid + 256 * q) * 16, ga + (tid + 256 * q) * 16);
    #pragma unroll
    for (int q = 0; q < 12; ++q) cp16u(bK + (tid + 256 * q) * 16, gb + (tid + 256 * q) * 16);
    asm volatile("cp.async.commit_group;\n" ::);
  }
  int acc[8][6][4];
  #pragma unroll
  for (int a = 0; a < 8; ++a) for (int b = 0; b < 6; ++b) for (int r = 0; r < 4; ++r) acc[a][b][r] = 0;
  const unsigned wx = (unsigned)warp << 4;
  const int K32 = k >> 5;
  unsigned rawA[8], rawB[8];
  asm volatile("cp.async.wait_group 0;\n" ::);
  __syncthreads();
#ifdef PROF
  pc1 = clock64();
#endif
  // satir-oncelikli akis: her warp kendi A parcalarini sabit A tablosundan uretir (bariyersiz)
  #define LDA(RB, IV) { ldsm4t(rawA, aK + (((IV) & 0xffffu) ^ ((unsigned)(RB) << 4))); ldsm4t(rawA + 4, aK + (((IV) >> 16) ^ ((unsigned)(RB) << 4))); }
  #define CVA(F) { const unsigned d0 = dif(rawA[0], rawA[4]), d1 = dif(rawA[1], rawA[5]), d2 = dif(rawA[2], rawA[6]), d3 = dif(rawA[3], rawA[7]); \
      F[0] = prm(d0, d1, 0x6420); F[1] = prm(d0, d1, 0x7531); F[2] = prm(d2, d3, 0x6420); F[3] = prm(d2, d3, 0x7531); }
  #define LDB(P, IB) { ldsm4t(rawB, bK + (P) * 16384 + (((IB) & 0xffffu) ^ wx)); ldsm4t(rawB + 4, bK + (P) * 16384 + (((IB) >> 16) ^ wx)); }
  #define CVB(BB, P) { const unsigned e0 = dif(rawB[0], rawB[4]), e1 = dif(rawB[1], rawB[5]), e2 = dif(rawB[2], rawB[6]), e3 = dif(rawB[3], rawB[7]); \
      BB[2 * (P)][0] = prm(e0, e1, 0x6420); BB[2 * (P)][1] = prm(e2, e3, 0x6420); BB[2 * (P) + 1][0] = prm(e0, e1, 0x7531); BB[2 * (P) + 1][1] = prm(e2, e3, 0x7531); }
  unsigned iv = fsA[lane], ib = fsB[lane];
  unsigned af[4], afN[4], bb[6][2], bbN[6][2];
  LDA(0, iv); CVA(af);
  if (bi == 0 && lane < 4) { const unsigned nn = ((unsigned)(unsigned char)nb[2 * lane]) | (((unsigned)(unsigned char)nb[2 * lane + 1]) << 8); af[0] = addb(af[0], nn); }
  #pragma unroll
  for (int p = 0; p < 3; ++p) { LDB(p, ib); CVB(bb, p); }
  unsigned hw[NHW];
  #pragma unroll
  for (int q = 0; q < NHW; ++q) hw[q] = 0;
  #pragma unroll 1
  for (int ks = 0; ks < K32 * KREP; ++ks) {
    const bool hsh = (ks & 3) == 3;
    const int Q = ks >> 2;
    const unsigned ivN = fsA[(ks + 1) * 32 + lane], ibN = fsB[(ks + 1) * 32 + lane];
    #pragma unroll
    for (int rb = 0; rb < 8; ++rb) {
      if (rb < 7) LDA(rb + 1, iv) else LDA(0, ivN);
      if (rb == 0) LDB(0, ibN);
      if (rb == 2) LDB(1, ibN);
      if (rb == 4) LDB(2, ibN);
      #pragma unroll
      for (int c = 0; c < 6; ++c) {
        mma_s8(acc[rb][c], af, bb[c]);
        if (c == 2 && (rb == 1 || rb == 3 || rb == 5)) CVB(bbN, (rb - 1) / 2);
        if (c == 3) CVA(afN);
      }
#ifndef NOHASH
      if (hsh && rb > 0) {
        #pragma unroll
        for (int c = 0; c < 6; ++c) hw[(rb - 1) % NHW] = xorv(hw[(rb - 1) % NHW], xorv((unsigned)acc[rb - 1][c][0], (unsigned)acc[rb - 1][c][1], (unsigned)acc[rb - 1][c][2]), (unsigned)acc[rb - 1][c][3]);
      }
#endif
      #pragma unroll
      for (int q = 0; q < 4; ++q) af[q] = afN[q];
    }
#ifndef NOHASH
    if (hsh) {
      #pragma unroll
      for (int c = 0; c < 6; ++c) hw[7 % NHW] = xorv(hw[7 % NHW], xorv((unsigned)acc[7][c][0], (unsigned)acc[7][c][1], (unsigned)acc[7][c][2]), (unsigned)acc[7][c][3]);
      unsigned* op = ringS + ((warp * 16 + (Q & 15)) * 32 + lane);
      unsigned hv = hw[0];
      #pragma unroll
      for (int q = 1; q < NHW; ++q) hv ^= hw[q];
      if (Q < 16) *op = hv; else { const unsigned o = *op; *op = ((o << 13) | (o >> 19)) ^ hv; }
      #pragma unroll
      for (int q = 0; q < NHW; ++q) hw[q] = 0;
    }
#endif
    #pragma unroll
    for (int c = 0; c < 6; ++c) { bb[c][0] = bbN[c][0]; bb[c][1] = bbN[c][1]; }
    iv = ivN; ib = ibN;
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
"""
K31 = K92
