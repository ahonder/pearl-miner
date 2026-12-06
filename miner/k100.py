# k100: "once hazirla, sonra saf carpma".
# Eski cekirdekler (k68/k85) A' ve B' parcalarini her 32-k adiminda kucuk gurultu tablolarindan LDSM + dif (+PRMT) +
# adres hesabiyla uretiyordu: warp basina adimda ~83 MMA disi komut (RTX 50'de her biri ~0.5 tensor dongusu).
# k100'de:
#   - B' (n x k int8 = 63 + bal[:,bf] - bal[:,bs]) is basina bir kez, A' (m x k int8 = 63 + al[:,f] - al[:,s] (+ nonce))
#     deneme basina bir kez ayri cekirdeklerle global bellege yazilir (karo duzeni: her (blok, 32-k adim) 4 KB / 12 KB
#     bitisik, 32 baytlik satirlar).
#   - Ana cekirdek: cp.async ile S asamali boru hatti (adim basina A 4 KB + B 12 KB), ldmatrix.x4 (b16, transpozesiz)
#     ile dogrudan MMA parcalari, 48 IMMA, 4 adimda bir hash. Warp karosu ve hash karosu k68 ile birebir ayni
#     (warp w: tum 128 satir, sutunlar p*128 + w*16 + 0..15) -> sonuc k68 ile bit bit ayni olmali.
import pearl_gpu as PG
PRE = PG.B3[:PG.B3.index("// --- gurultu")]
NST_DEF = 4

K100 = PRE + r"""
#ifndef NST
#define NST 4
#endif
#ifndef NHW
#define NHW 4
#endif
#define STG 16384               // asama: A 4096 + B 12288 bayt
#ifndef RG
#define RG 8
#endif
#define RG_OFF (NST * STG)
__device__ __forceinline__ void mma_s8(int* c, const unsigned* a, const unsigned* b) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
    : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ void ldsm4(unsigned* r, unsigned addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void cp16(unsigned s, const void* g) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(g)); }
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N)); }
__device__ __forceinline__ unsigned xorv(unsigned a, unsigned b, unsigned c) { unsigned d; asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d; }
// 32 baytlik satir r'nin 16 baytlik parcasi c -> asama icindeki ofset (ldmatrix banka cakismasiz: r>>2 tek ise parcalar yer degistirir)
__device__ __forceinline__ unsigned swz(unsigned r, unsigned c) { return r * 32u + ((c ^ ((r >> 2) & 1u)) << 4); }

extern "C" __global__ void __launch_bounds__(256, 1)
k100(const unsigned char* __restrict__ Ag, const unsigned char* __restrict__ Bg, unsigned* __restrict__ scr,
     const unsigned* __restrict__ ca, const unsigned* __restrict__ bound, int* count, int* found, int maxfound, int m, int n, int k)
{
  extern __shared__ __align__(128) unsigned char sm[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int nbi = m >> 7, nbj = n / 384;
  // gruplu sira: ardisik RG blok ayni bj'yi paylasir (farkli bi), bir dalga ~RG satir x (SM/RG) sutun blogu -> L2 yeniden kullanim
  int bi, bj;
  {
    const int gp = RG * nbj, g = blockIdx.x / gp, fb = g * RG, gs = min(nbi - fb, RG), w_ = blockIdx.x % gp;
    bi = fb + w_ % gs; bj = w_ / gs;
  }
  const unsigned canon = (unsigned)(bj * nbi + bi);   // k68 ile ayni bilet numarasi (bj*nbi + bi)
  const int K32 = k >> 5;
  const unsigned sbase = (unsigned)__cvta_generic_to_shared(sm);
  unsigned* ringS = (unsigned*)(sm + RG_OFF);
  // cp.async: adim basina 1024 parca (A 256 + B 768) -> thread basina 4; parca q = tid + 256*j
  // global duzen adim oncelikli: A' [ks][bi][128 satir x 32 B], B' [ks][bj][384 satir x 32 B]
  // (ayni anda calisan bloklar ardisik adreslerden okur; bloklar arasi 2'nin kuvveti adimli erisim yok)
  const size_t SA = (size_t)m * 32, SB = (size_t)n * 32;
  const unsigned char* ga = Ag + (size_t)bi * 4096 + tid * 16;
  const unsigned char* gb = Bg + (size_t)bj * 12288 + tid * 16;
  // asama icindeki hedef: A parcasi q=tid -> swz(q>>1, q&1); B parcalari ayni ofset + 4096 * (1, 2, 3) (satir +128 sarmali bozmaz)
  const unsigned dA = swz(tid >> 1, tid & 1);
  #pragma unroll
  for (int s = 0; s < NST - 1; ++s) {
    const unsigned st = sbase + s * STG + dA;
    if (s < K32) {
      cp16(st, ga + (size_t)s * SA);
      cp16(st + 4096, gb + (size_t)s * SB); cp16(st + 8192, gb + (size_t)s * SB + 4096); cp16(st + 12288, gb + (size_t)s * SB + 8192);
    }
    cp_commit();
  }
  // ldmatrix adresleri (asama icinde): A: satir rb*16 + (lane&15), parca lane>>4; B: satir 128p + 16w + (lane&7) + 8*(lane>>4), parca (lane>>3)&1
  const unsigned oA = swz(lane & 15, lane >> 4);
  const unsigned oB = 4096 + swz(warp * 16 + (lane & 7) + ((lane >> 4) << 3), (lane >> 3) & 1);
  int acc[8][6][4];
  #pragma unroll
  for (int a = 0; a < 8; ++a) for (int b = 0; b < 6; ++b) for (int r = 0; r < 4; ++r) acc[a][b][r] = 0;
  unsigned hw[NHW];
  #pragma unroll
  for (int q = 0; q < NHW; ++q) hw[q] = 0;
  unsigned af[8][4], bb[3][4];
  cp_wait<NST - 3>();
  __syncthreads();
  #pragma unroll
  for (int rb = 0; rb < 8; ++rb) ldsm4(af[rb], sbase + oA + rb * 512);
  ldsm4(bb[0], sbase + oB);
  unsigned cur = 0;            // adim ks'nin asama ofseti
  #pragma unroll 1
  for (int ks = 0; ks < K32; ++ks) {
    const bool hsh = (ks & 3) == 3;
    const int Q = ks >> 2;
    const unsigned nxt = (cur + STG == NST * STG) ? 0u : cur + STG;
    #pragma unroll
    for (int p = 0; p < 3; ++p) {
      #pragma unroll
      for (int rb = 0; rb < 8; ++rb) {
        mma_s8(acc[rb][2 * p], af[rb], &bb[p][0]);
        if (p < 2 && rb == 1) ldsm4(bb[p + 1], sbase + cur + oB + (p + 1) * 4096);
      }
#ifndef NOHASH
      if (hsh) {
        #pragma unroll
        for (int rb = 0; rb < 8; ++rb) hw[rb % NHW] = xorv(hw[rb % NHW], xorv((unsigned)acc[rb][2 * p][0], (unsigned)acc[rb][2 * p][1], (unsigned)acc[rb][2 * p][2]), (unsigned)acc[rb][2 * p][3]);
      }
#endif
      if (p == 2) {
        // adim ks+1 verisi indi + herkes adim ks-1 tamponunu birakti -> o tampona adim ks+NST-1 yuklenir
        cp_wait<NST - 3>();
        __syncthreads();
        const int sn = ks + NST - 1;
        if (sn < K32) {
          const unsigned st = sbase + ((cur + (NST - 1) * STG) % (NST * STG)) + dA;
          cp16(st, ga + (size_t)sn * SA);
          cp16(st + 4096, gb + (size_t)sn * SB); cp16(st + 8192, gb + (size_t)sn * SB + 4096); cp16(st + 12288, gb + (size_t)sn * SB + 8192);
        }
        cp_commit();
      }
      #pragma unroll
      for (int rb = 0; rb < 8; ++rb) {
        mma_s8(acc[rb][2 * p + 1], af[rb], &bb[p][2]);
        if (p == 2) ldsm4(af[rb], sbase + nxt + oA + rb * 512);
        if (p == 2 && rb == 3) ldsm4(bb[0], sbase + nxt + oB);
      }
#ifndef NOHASH
      if (hsh) {
        #pragma unroll
        for (int rb = 0; rb < 8; ++rb) hw[rb % NHW] = xorv(hw[rb % NHW], xorv((unsigned)acc[rb][2 * p + 1][0], (unsigned)acc[rb][2 * p + 1][1], (unsigned)acc[rb][2 * p + 1][2]), (unsigned)acc[rb][2 * p + 1][3]);
      }
#endif
    }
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
    cur = nxt;
  }
  cp_wait<0>();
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
    if (le) { const size_t slot = (size_t)canon * 8 + warp; int pp = atomicAdd(count, 1); if (pp < maxfound) found[pp] = (int)(slot * 32 + lane); }
  }
#endif
}
"""
K31 = K100

# hazirlik: A' (deneme basina) ve B' (is basina), adim oncelikli karo duzeni [32-k adim][blok][satir][32 bayt]
PREP = r"""
// A'[i][kk] = 63 + al[i][f[kk]] - al[i][s[kk]]; satir 0'in ilk 8 k'sina nonce farki nb (int8) eklenir.
// thread: 4 bayt (bir satirin 4 ardisik k'si)
extern "C" __global__ void prep_A(const signed char* __restrict__ al, const int* __restrict__ f, const int* __restrict__ s,
                                  const signed char* __restrict__ nb, unsigned* __restrict__ out, int m, int k) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t tot = (size_t)m * (k >> 2);
  if (t >= tot) return;
  const int K32 = k >> 5;
  // cikti sirasi (adim oncelikli): adim ks, blok bi, satir r (128), kelime w (8) -> t = ((ks*nbi + bi)*128 + r)*8 + w
  const int nbi = m >> 7;
  const int w = (int)(t & 7), r = (int)((t >> 3) & 127);
  const size_t bk = t >> 10;
  const int bi = (int)(bk % nbi), ks = (int)(bk / nbi);
  const int row = bi * 128 + r, k0 = ks * 32 + w * 4;
  const signed char* a = al + (size_t)row * 128;
  unsigned v = 0;
  #pragma unroll
  for (int e = 0; e < 4; ++e) {
    int x = 63 + a[f[k0 + e]] - a[s[k0 + e]];
    if (row == 0 && k0 + e < 8) x += nb[k0 + e];
    v |= ((unsigned)(x & 255)) << (8 * e);
  }
  out[t] = v;
}
extern "C" __global__ void prep_B(const signed char* __restrict__ bal, const int* __restrict__ f, const int* __restrict__ s,
                                  unsigned* __restrict__ out, int n, int k) {
  const size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t tot = (size_t)n * (k >> 2);
  if (t >= tot) return;
  const int K32 = k >> 5;
  // adim oncelikli: adim ks, blok bj (384 satir), satir c, kelime w (8): t = ((ks*nbj + bj)*384 + c)*8 + w
  const int nbj = n / 384;
  const int w = (int)(t & 7);
  const size_t rc = t >> 3;
  const int c = (int)(rc % 384);
  const size_t bk = rc / 384;
  const int bj = (int)(bk % nbj), ks = (int)(bk / nbj);
  const int row = bj * 384 + c, k0 = ks * 32 + w * 4;
  const signed char* b = bal + (size_t)row * 128;
  unsigned v = 0;
  #pragma unroll
  for (int e = 0; e < 4; ++e) {
    const int x = 63 + b[f[k0 + e]] - b[s[k0 + e]];
    v |= ((unsigned)(x & 255)) << (8 * e);
  }
  out[t] = v;
}
"""


def smem(nst=NST_DEF):
    return nst * 16384 + 8 * 16 * 32 * 4
