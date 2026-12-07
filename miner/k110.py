# k110: yeni yazmac plani. k68'in MMA sirasi ters cevrildi: dis dongu A satir blogu (rb), ic dongu 6 n8 karo.
# - A parcalari artik 32 yazmacta durmaz: her rb icin 4 yazmac (LDS.128 ile o anda), adim basina yine 8 LDS.128.
# - Bosalan ~24 yazmacla B iki takim tutulur (bbC: bu adim, bbN: sonraki adim): sonraki adimin B'si bu adim boyunca,
#   her LDSM ile farki arasinda 6 MMA olacak sekilde uretilir (k68'de ptxas 255 sinirinda farki LDSM'nin hemen
#   arkasina cekiyordu: RTX 50 profilinde short_scoreboard %8).
# - Hash: rb'nin akumulatorleri bir sonraki rb'nin MMA'lari arasinda katlanir (MMA sonucunu beklemez).
# - Adim basina tek bariyer (A cift tampon), k68 ile ayni; dongu 2 adim acik (bbA/bbB rol degistirir).
import k68 as _k68

_S = _k68.K68
_HEAD = _S[:_S.index('extern "C" __global__')]
_EPI = _S[_S.index('#ifdef NOEPI'):]

_BODY = r"""
extern "C" __global__ void __launch_bounds__(256, 1)
k110(const unsigned char* __restrict__ alKg, const unsigned char* __restrict__ bKg, const unsigned* __restrict__ fsA, const unsigned* __restrict__ fsB,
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
  unsigned raw[8];
  asm volatile("cp.async.wait_group 0;\n" ::);
  __syncthreads();
  {   // alt adim 0'in A'si (nonce ekli)
    const unsigned iv = fsA[lane];
    ldsm4t(raw, aK + ((iv & 0xffffu) ^ wx)); ldsm4t(raw + 4, aK + ((iv >> 16) ^ wx));
    const unsigned d0 = dif(raw[0], raw[4]), d1 = dif(raw[1], raw[5]), d2 = dif(raw[2], raw[6]), d3 = dif(raw[3], raw[7]);
    uint4 v; v.x = prm(d0, d1, 0x6420); v.y = prm(d0, d1, 0x7531); v.z = prm(d2, d3, 0x6420); v.w = prm(d2, d3, 0x7531);
    if (bi == 0 && warp == 0 && lane < 4) { const unsigned nn = ((unsigned)(unsigned char)nb[2 * lane]) | (((unsigned)(unsigned char)nb[2 * lane + 1]) << 8); v.x = addb(v.x, nn); }
    *(uint4*)(ast + warp * 512 + lane * 16) = v;
  }
  #define LDB(P, IB) { ldsm4t(raw, bK + (P) * 16384 + (((IB) & 0xffffu) ^ wx)); ldsm4t(raw + 4, bK + (P) * 16384 + (((IB) >> 16) ^ wx)); }
  #define CONVTO(D, SET) { const unsigned e0 = dif(raw[0], raw[4]), e1 = dif(raw[1], raw[5]), e2 = dif(raw[2], raw[6]), e3 = dif(raw[3], raw[7]); \
      D[SET][0] = prm(e0, e1, 0x6420); D[SET][1] = prm(e2, e3, 0x6420); D[SET][2] = prm(e0, e1, 0x7531); D[SET][3] = prm(e2, e3, 0x7531); }
  #define FOLD(R) { _Pragma("unroll") for (int t_ = 0; t_ < 6; ++t_) hw[(R) % NHW] = xorv(hw[(R) % NHW], xorv((unsigned)acc[R][t_][0], (unsigned)acc[R][t_][1], (unsigned)acc[R][t_][2]), (unsigned)acc[R][t_][3]); }
  unsigned bbA[3][4], bbB[3][4];      // [p][X0,X1,Y0,Y1]
  { const unsigned ib0 = fsB[lane]; LDB(0, ib0); CONVTO(bbA, 0); LDB(1, ib0); CONVTO(bbA, 1); LDB(2, ib0); CONVTO(bbA, 2); }
  unsigned hw[NHW];
  #pragma unroll
  for (int q = 0; q < NHW; ++q) hw[q] = 0;
  __syncthreads();
  unsigned bo = 0;
#ifdef AFPF
  // A parcasi bir rb onceden okunur (LDS gecikmesi MMA'larin arkasina)
  #define PF0 uint4 afn_ = *(const uint4*)(ast + bo + lane * 16);
  #define AFLOAD { af[0] = afn_.x; af[1] = afn_.y; af[2] = afn_.z; af[3] = afn_.w; if (rb < 7) afn_ = *(const uint4*)(ast + bo + (rb + 1) * 512 + lane * 16); }
#else
  #define PF0
  #define AFLOAD { const uint4 v = *(const uint4*)(ast + bo + rb * 512 + lane * 16); af[0] = v.x; af[1] = v.y; af[2] = v.z; af[3] = v.w; }
#endif
#define STEP(BC, BN) { \
    const bool hsh = (ks & 3) == 3; \
    const int Q = ks >> 2; \
    const unsigned iaC = fsA[(ks + 1) * 32 + lane], ibC = fsB[(ks + 1) * 32 + lane]; \
    PF0 \
    _Pragma("unroll") \
    for (int rb = 0; rb < 8; ++rb) { \
      unsigned af[4]; \
      AFLOAD \
      _Pragma("unroll") \
      for (int t = 0; t < 6; ++t) mma_s8(acc[rb][t], af, &BC[t >> 1][(t & 1) * 2]); \
      if (rb == 0) LDB(0, ibC); \
      if (rb == 1) CONVTO(BN, 0); \
      if (rb == 2) LDB(1, ibC); \
      if (rb == 3) CONVTO(BN, 1); \
      if (rb == 4) LDB(2, ibC); \
      if (rb == 5) CONVTO(BN, 2); \
      if (rb == 6) { ldsm4t(raw, aK + ((iaC & 0xffffu) ^ wx)); ldsm4t(raw + 4, aK + ((iaC >> 16) ^ wx)); } \
      if (rb == 7) { \
        const unsigned d0 = dif(raw[0], raw[4]), d1 = dif(raw[1], raw[5]), d2 = dif(raw[2], raw[6]), d3 = dif(raw[3], raw[7]); \
        uint4 w; w.x = prm(d0, d1, 0x6420); w.y = prm(d0, d1, 0x7531); w.z = prm(d2, d3, 0x6420); w.w = prm(d2, d3, 0x7531); \
        *(uint4*)(ast + (bo ^ AST) + warp * 512 + lane * 16) = w; \
      } \
      if (hsh && rb > 0) FOLD(rb - 1); \
    } \
    if (hsh) FOLD(7); \
    __syncthreads(); \
    bo ^= AST; \
    if (hsh) { \
      unsigned* op = ringS + ((warp * 16 + (Q & 15)) * 32 + lane); \
      unsigned hv = hw[0]; \
      _Pragma("unroll") \
      for (int q = 1; q < NHW; ++q) hv ^= hw[q]; \
      if (Q < 16) *op = hv; else { const unsigned o = *op; *op = ((o << 13) | (o >> 19)) ^ hv; } \
      _Pragma("unroll") \
      for (int q = 0; q < NHW; ++q) hw[q] = 0; \
    } \
  }
#ifdef EARLYA
  // k110q: A uretimi adimin basinda (rb 0-1), B rb 2-7; bariyer rb 6'nin MMA'larindan sonra; rb 7'de bir sonraki
  // adimin rb 0 A parcasi (bariyerden sonra gorunur) onceden okunur -> adim sinirinda bekleme yok.
  uint4 afq_ = *(const uint4*)(ast + lane * 16);
#undef STEP
#define STEP(BC, BN) { \
    const bool hsh = (ks & 3) == 3; \
    const int Q = ks >> 2; \
    const unsigned iaC = fsA[(ks + 1) * 32 + lane], ibC = fsB[(ks + 1) * 32 + lane]; \
    _Pragma("unroll") \
    for (int rb = 0; rb < 8; ++rb) { \
      unsigned af[4] = {afq_.x, afq_.y, afq_.z, afq_.w}; \
      if (rb < 7) afq_ = *(const uint4*)(ast + bo + (rb + 1) * 512 + lane * 16); \
      _Pragma("unroll") \
      for (int t = 0; t < 6; ++t) mma_s8(acc[rb][t], af, &BC[t >> 1][(t & 1) * 2]); \
      if (rb == 0) { ldsm4t(raw, aK + ((iaC & 0xffffu) ^ wx)); ldsm4t(raw + 4, aK + ((iaC >> 16) ^ wx)); } \
      if (rb == 1) { \
        const unsigned d0 = dif(raw[0], raw[4]), d1 = dif(raw[1], raw[5]), d2 = dif(raw[2], raw[6]), d3 = dif(raw[3], raw[7]); \
        uint4 w; w.x = prm(d0, d1, 0x6420); w.y = prm(d0, d1, 0x7531); w.z = prm(d2, d3, 0x6420); w.w = prm(d2, d3, 0x7531); \
        *(uint4*)(ast + (bo ^ AST) + warp * 512 + lane * 16) = w; \
      } \
      if (rb == 2) LDB(0, ibC); \
      if (rb == 3) CONVTO(BN, 0); \
      if (rb == 4) LDB(1, ibC); \
      if (rb == 5) CONVTO(BN, 1); \
      if (rb == 6) { LDB(2, ibC); __syncthreads(); } \
      if (rb == 7) { CONVTO(BN, 2); afq_ = *(const uint4*)(ast + (bo ^ AST) + lane * 16); } \
      if (hsh && rb > 0) FOLD(rb - 1); \
    } \
    if (hsh) FOLD(7); \
    bo ^= AST; \
    if (hsh) { \
      unsigned* op = ringS + ((warp * 16 + (Q & 15)) * 32 + lane); \
      unsigned hv = hw[0]; \
      _Pragma("unroll") \
      for (int q = 1; q < NHW; ++q) hv ^= hw[q]; \
      if (Q < 16) *op = hv; else { const unsigned o = *op; *op = ((o << 13) | (o >> 19)) ^ hv; } \
      _Pragma("unroll") \
      for (int q = 0; q < NHW; ++q) hw[q] = 0; \
    } \
  }
#endif
  #pragma unroll 1
  for (int ks = 0; ks < K32; ) {
    STEP(bbA, bbB)
    ++ks;
    STEP(bbB, bbA)
    ++ks;
  }
"""

K110 = _HEAD + _BODY + _EPI


def smem():
    return _k68.smem()
