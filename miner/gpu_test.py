"""Pearl transcript cekirdegi (sm_80+ int8 tensor core): dogruluk + hiz testi.

Her sonuc pearl_ref.py'deki NumPy referansiyla bit-bit karsilastirilir.
Kullanim:  python gpu_test.py
"""
import sys
import time

import numpy as np
import cupy as cp

sys.path.insert(0, ".")
import pearl_ref as R

KERNEL = r'''
__device__ __forceinline__ void mma_s8(int* c, const unsigned* a, const unsigned* b) {
  asm volatile(
    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
    : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// Blok: 128 satir x 64 sutun, 8 warp. Warp w: a = w/2, b = w%2.
// Thread (g,t) = lane>>2, lane&3 kendi hash tile'ini (r0=g+16a, c0=2t+16b)
// tamamen register'larinda tutar: satirlar r0+{0,8,64,72}, sutunlar c0+{0,1,8,9,32,33,40,41}.
extern "C" __global__ void __launch_bounds__(256)
pearl_transcripts(const signed char* __restrict__ A,    // m x k, satir-major
                  const signed char* __restrict__ Bt,   // n x k, satir-major (B'nin transpozu)
                  unsigned int* __restrict__ out,       // (m/128*32) x (n/64*8) x 16
                  int m, int n, int k)
{
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int g = lane >> 2, t = lane & 3;
  const int a = warp >> 1, b = warp & 1;
  const int bi = blockIdx.y, bj = blockIdx.x;
  const int rowbase = bi * 128 + 16 * a;
  const int colbase = bj * 64 + 16 * b;

  const signed char* arow[2][2];
  #pragma unroll
  for (int mi = 0; mi < 2; ++mi)
    #pragma unroll
    for (int h = 0; h < 2; ++h)
      arow[mi][h] = A + (size_t)(rowbase + 64 * mi + g + 8 * h) * k + 4 * t;

  const int nofs[4] = {0, 8, 32, 40};
  const signed char* bcol[4];
  #pragma unroll
  for (int ni = 0; ni < 4; ++ni)
    bcol[ni] = Bt + (size_t)(colbase + nofs[ni] + g) * k + 4 * t;

  unsigned tr[16];
  #pragma unroll
  for (int j = 0; j < 16; ++j) tr[j] = 0u;
  int acc[2][4][4];
  #pragma unroll
  for (int mi = 0; mi < 2; ++mi)
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni)
      #pragma unroll
      for (int r = 0; r < 4; ++r) acc[mi][ni][r] = 0;

  const int S = k >> 7;  // rank adimi sayisi (k / 128)
  for (int s0 = 0; s0 < S; s0 += 16) {
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
      if (s0 + j < S) {
        const int kb0 = (s0 + j) * 128;
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          const int kb = kb0 + kk * 32;
          unsigned af[2][4], bf[4][2];
          #pragma unroll
          for (int mi = 0; mi < 2; ++mi) {
            af[mi][0] = *(const unsigned*)(arow[mi][0] + kb);
            af[mi][1] = *(const unsigned*)(arow[mi][1] + kb);
            af[mi][2] = *(const unsigned*)(arow[mi][0] + kb + 16);
            af[mi][3] = *(const unsigned*)(arow[mi][1] + kb + 16);
          }
          #pragma unroll
          for (int ni = 0; ni < 4; ++ni) {
            bf[ni][0] = *(const unsigned*)(bcol[ni] + kb);
            bf[ni][1] = *(const unsigned*)(bcol[ni] + kb + 16);
          }
          #pragma unroll
          for (int mi = 0; mi < 2; ++mi)
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni)
              mma_s8(acc[mi][ni], af[mi], bf[ni]);
        }
        unsigned x = 0u;
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi)
          #pragma unroll
          for (int ni = 0; ni < 4; ++ni)
            #pragma unroll
            for (int r = 0; r < 4; ++r) x ^= (unsigned)acc[mi][ni][r];
        tr[j] = ((tr[j] << 13) | (tr[j] >> 19)) ^ x;
      }
    }
  }

  const int ti = bi * 32 + a * 8 + g;
  const int tj = bj * 8 + b * 4 + t;
  const int Tc = (n >> 6) * 8;
  unsigned* o = out + ((size_t)ti * Tc + tj) * 16;
  #pragma unroll
  for (int j = 0; j < 16; ++j) o[j] = tr[j];
}
'''

KERNEL2 = r'''
#ifndef NS
#define NS 3
#endif
#ifndef GM
#define GM 0
#endif
#ifndef MINB
#define MINB 2
#endif
__device__ __forceinline__ void mma_s8(int* c, const unsigned* a, const unsigned* b) {
#ifdef NO_MMA
  c[0] += a[0] ^ b[0] ^ a[1] ^ b[1] ^ a[2] ^ a[3]; return;
#endif
  asm volatile(
    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
    : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ void cp16(void* smem, const void* gmem) {
  unsigned s = (unsigned)__cvta_generic_to_shared(smem);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
#if NS == 2
#define CPW asm volatile("cp.async.wait_group 0;\n" ::)
#elif NS == 3
#define CPW asm volatile("cp.async.wait_group 1;\n" ::)
#else
#define CPW asm volatile("cp.async.wait_group 2;\n" ::)
#endif
__device__ __forceinline__ void cp_wait1() { CPW; }

// v2: A (128x64) ve B (64x64) k-parcalari shared memory'ye cp.async ile (3 asamali boru hatti),
// 16 bayt'lik parcalar XOR ile karistirilmis (bank cakismasi yok). Hesap v1 ile ayni.
extern "C" __global__ void __launch_bounds__(256, MINB)
pearl_transcripts_v2(const signed char* __restrict__ A, const signed char* __restrict__ Bt,
                     unsigned int* __restrict__ out, int m, int n, int k)
{
  __shared__ __align__(16) signed char sm[NS][12288];  // A: 128*64 = 8192, B: 64*64 = 4096
  const int tid = threadIdx.x;
  const int warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3;
  const int a = warp >> 1, b = warp & 1;
#if GM > 0
  // L2 yerelligi icin bloklari GM satir-blokluk gruplar halinde sirala
  const int nbi = gridDim.y, nbj = gridDim.x;
  const int lin = blockIdx.y * nbj + blockIdx.x;
  const int per = GM * nbj, grp = lin / per, wi = lin - grp * per;
  const int gm = min(GM, nbi - grp * GM);
  const int bi = grp * GM + (wi % gm), bj = wi / gm;
#else
  const int bi = blockIdx.y, bj = blockIdx.x;
#endif
  const int KC = k >> 6;   // 64'luk k parcalari
  const int S = k >> 7;    // rank adimlari

  // yukleme: thread basina 3 parca (2 A + 1 B)
  const int lr = tid >> 2, lc = tid & 3;
  const signed char* gA0 = A + (size_t)(bi * 128 + lr) * k + lc * 16;
  const signed char* gA1 = A + (size_t)(bi * 128 + 64 + lr) * k + lc * 16;
  const signed char* gB  = Bt + (size_t)(bj * 64 + lr) * k + lc * 16;
  const int swl = (lc ^ ((lr >> 1) & 3)) << 4;   // 64 satirlik iki blokta (lr, lr+64) ayni
  const int offA0 = lr * 64 + swl, offA1 = (64 + lr) * 64 + swl, offB = 8192 + lr * 64 + swl;

  // okuma: satir = 8'in kati + g  ->  karistirma sadece g'ye bagli
  const int sw = (g >> 1) & 3;
  int aoff[2][2], boff[4];
  const int nofs[4] = {0, 8, 32, 40};
  #pragma unroll
  for (int mi = 0; mi < 2; ++mi)
    #pragma unroll
    for (int h = 0; h < 2; ++h) aoff[mi][h] = (16 * a + 64 * mi + g + 8 * h) * 64 + 4 * t;
  #pragma unroll
  for (int ni = 0; ni < 4; ++ni) boff[ni] = 8192 + (16 * b + nofs[ni] + g) * 64 + 4 * t;

#ifdef NO_CP
  #define ISSUE(CH) { cp_commit(); }
#else
  #define ISSUE(CH) { int _c = (CH); if (_c < KC) { signed char* s_ = sm[_c % NS]; int ko = _c * 64; \
      cp16(s_ + offA0, gA0 + ko); cp16(s_ + offA1, gA1 + ko); cp16(s_ + offB, gB + ko); } cp_commit(); }
#endif

#ifdef NO_LDS
  #define LDS_A ((unsigned)(aoff[mi][h] + cb + kk))
  #define LDS_B ((unsigned)(boff[ni] + cb + kk))
#else
  #define LDS_A (*(const unsigned*)(sa + aoff[mi][h] + cb))
  #define LDS_B (*(const unsigned*)(sa + boff[ni] + cb))
#endif
  unsigned tr[16];
  #pragma unroll
  for (int j = 0; j < 16; ++j) tr[j] = 0u;
  int acc[2][4][4];
  #pragma unroll
  for (int mi = 0; mi < 2; ++mi)
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni)
      #pragma unroll
      for (int r = 0; r < 4; ++r) acc[mi][ni][r] = 0;

  #pragma unroll
  for (int i_ = 0; i_ < NS - 1; ++i_) ISSUE(i_);
  int ch = 0;
  for (int s0 = 0; s0 < S; s0 += 16) {
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
      if (s0 + j < S) {
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
          cp_wait1();
          __syncthreads();
          ISSUE(ch + NS - 1);
          const signed char* sa = sm[ch % NS];
          #pragma unroll
          for (int kk = 0; kk < 2; ++kk) {
            unsigned af[2][4], bf[4][2];
            #pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
              const int cb = ((kk * 2 + hh) ^ sw) << 4;
              #pragma unroll
              for (int mi = 0; mi < 2; ++mi)
                #pragma unroll
                for (int h = 0; h < 2; ++h)
                  af[mi][h + 2 * hh] = LDS_A;
              #pragma unroll
              for (int ni = 0; ni < 4; ++ni)
                bf[ni][hh] = LDS_B;
            }
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi)
              #pragma unroll
              for (int ni = 0; ni < 4; ++ni) mma_s8(acc[mi][ni], af[mi], bf[ni]);
          }
          ++ch;
        }
        unsigned x = 0u;
#ifdef NO_X
        x = (unsigned)acc[0][0][0];
        if (0)
#endif
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi)
          #pragma unroll
          for (int ni = 0; ni < 4; ++ni)
            #pragma unroll
            for (int r = 0; r < 4; ++r) x ^= (unsigned)acc[mi][ni][r];
        tr[j] = ((tr[j] << 13) | (tr[j] >> 19)) ^ x;
      }
    }
  }
  const int ti = bi * 32 + a * 8 + g;
  const int tj = bj * 8 + b * 4 + t;
  const int Tc = (n >> 6) * 8;
  unsigned* o = out + ((size_t)ti * Tc + tj) * 16;
  #pragma unroll
  for (int j = 0; j < 16; ++j) o[j] = tr[j];
}
'''

KERNEL3 = KERNEL2.replace("pearl_transcripts_v2", "pearl_transcripts_v3").replace(
"""  unsigned tr[16];""", """  // ldmatrix: tek komutla 4 matris (her lane kendi satir adresini verir)
  const unsigned sbase = (unsigned)__cvta_generic_to_shared(sm);
  const int q = lane >> 3, rr = lane & 7, swL = (rr >> 1) & 3;
  unsigned laoff[2], lboff[2]; int cA[2], cB[2];
  #pragma unroll
  for (int mi = 0; mi < 2; ++mi) laoff[mi] = (16 * a + 64 * mi + rr + 8 * (q & 1)) * 64;
  #pragma unroll
  for (int p = 0; p < 2; ++p) lboff[p] = 8192 + (16 * b + nofs[2 * p + (q >> 1)] + rr) * 64;
  #pragma unroll
  for (int kk = 0; kk < 2; ++kk) { cA[kk] = ((kk * 2 + (q >> 1)) ^ swL) << 4; cB[kk] = ((kk * 2 + (q & 1)) ^ swL) << 4; }
  unsigned tr[16];""", 1).replace("__device__ __forceinline__ void cp_commit()", """__device__ __forceinline__ void ldsm4(unsigned* r, unsigned addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void cp_commit()""", 1).replace(
'''            unsigned af[2][4], bf[4][2];
            #pragma unroll
            for (int hh = 0; hh < 2; ++hh) {
              const int cb = ((kk * 2 + hh) ^ sw) << 4;
              #pragma unroll
              for (int mi = 0; mi < 2; ++mi)
                #pragma unroll
                for (int h = 0; h < 2; ++h)
                  af[mi][h + 2 * hh] = LDS_A;
              #pragma unroll
              for (int ni = 0; ni < 4; ++ni)
                bf[ni][hh] = LDS_B;
            }
''', '''            unsigned af[2][4], bf[4][2];
            const unsigned sb = sbase + (ch % NS) * 12288;
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi)
              ldsm4(af[mi], sb + laoff[mi] + cA[kk]);
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
              unsigned r4[4];
              ldsm4(r4, sb + lboff[p] + cB[kk]);
              bf[2 * p][0] = r4[0]; bf[2 * p][1] = r4[1]; bf[2 * p + 1][0] = r4[2]; bf[2 * p + 1][1] = r4[3];
            }
''', 1)



_OLD_X = """        unsigned x = 0u;
#ifdef NO_X
        x = (unsigned)acc[0][0][0];
        if (0)
#endif
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi)
          #pragma unroll
          for (int ni = 0; ni < 4; ++ni)
            #pragma unroll
            for (int r = 0; r < 4; ++r) x ^= (unsigned)acc[mi][ni][r];
"""
_NEW_X = """        unsigned v[32], w1[12], w2[4];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi)
          #pragma unroll
          for (int ni = 0; ni < 4; ++ni)
            #pragma unroll
            for (int r = 0; r < 4; ++r) v[mi * 16 + ni * 4 + r] = (unsigned)acc[mi][ni][r];
        #pragma unroll
        for (int i = 0; i < 10; ++i) w1[i] = xor3(v[3 * i], v[3 * i + 1], v[3 * i + 2]);
        w1[10] = v[30]; w1[11] = v[31];
        #pragma unroll
        for (int i = 0; i < 4; ++i) w2[i] = xor3(w1[3 * i], w1[3 * i + 1], w1[3 * i + 2]);
        const unsigned x = xor3(w2[0], w2[1], w2[2]) ^ w2[3];
"""
KERNEL5 = KERNEL3.replace("pearl_transcripts_v3", "pearl_transcripts_v5").replace(_OLD_X, _NEW_X, 1).replace(
"__device__ __forceinline__ void cp_commit()", """__device__ __forceinline__ unsigned xor3(unsigned a, unsigned b, unsigned c) {
  unsigned d; asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d;
}
__device__ __forceinline__ void cp_commit()""", 1)
assert "xor3(w2[0]" in KERNEL5

KERNEL4 = r'''
#ifndef NS
#define NS 3
#endif
#define STG 24576   /* A: 256x64 = 16384, B: 128x64 = 8192 */
__device__ __forceinline__ void mma_s8(int* c, const unsigned* a, const unsigned* b) {
  asm volatile(
    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
    : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ void cp16u(unsigned s, const void* gmem) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
#if NS == 3
#define CPWAIT asm volatile("cp.async.wait_group 1;\n" ::)
#else
#define CPWAIT asm volatile("cp.async.wait_group 2;\n" ::)
#endif
__device__ __forceinline__ void ldsm4(unsigned* r, unsigned addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}

// v4: blok 256x128, 8 warp, warp basina 4 "unite" (2 satir-grubu x 2 sutun-grubu), her unite
// = thread basina 1 hash tile (32 mma-akumulatoru). Transcript'ler yerel bellekte (dinamik indeks).
extern "C" __global__ void __launch_bounds__(256, 1)
pearl_transcripts_v4(const signed char* __restrict__ A, const signed char* __restrict__ Bt,
                     unsigned int* __restrict__ out, int m, int n, int k)
{
  extern __shared__ __align__(16) signed char sm[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, t = lane & 3;
  const int aP = warp & 1, cP = (warp >> 1) & 1, rP = warp >> 2;
  const int bi = blockIdx.y, bj = blockIdx.x;
  const int KC = k >> 6, S = k >> 7;
  const unsigned sbase = (unsigned)__cvta_generic_to_shared(sm);

  const int lr = tid >> 2, lc = tid & 3;
  const int swl = (lc ^ ((lr >> 1) & 3)) << 4;
  const signed char* gA = A + (size_t)(bi * 256 + lr) * k + lc * 16;
  const signed char* gB = Bt + (size_t)(bj * 128 + lr) * k + lc * 16;
  const size_t k64 = (size_t)64 * k;
  const unsigned dA = lr * 64 + swl, dB = 16384 + lr * 64 + swl;

  #define ISSUE(CH) { int _c = (CH); if (_c < KC) { const unsigned sb_ = sbase + (_c % NS) * STG; const int ko = _c * 64; \
      _Pragma("unroll") for (int q_ = 0; q_ < 4; ++q_) cp16u(sb_ + dA + q_ * 4096, gA + q_ * k64 + ko); \
      _Pragma("unroll") for (int q_ = 0; q_ < 2; ++q_) cp16u(sb_ + dB + q_ * 4096, gB + q_ * k64 + ko); } cp_commit(); }

  const int q = lane >> 3, rr = lane & 7, swL = (rr >> 1) & 3;
  const int nofs[4] = {0, 8, 32, 40};
  unsigned laoff[2][2], lboff[2][2]; int cA[2], cB[2];
  #pragma unroll
  for (int ua = 0; ua < 2; ++ua)
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
      laoff[ua][mi] = (rP * 128 + 16 * (2 * aP + ua) + 64 * mi + rr + 8 * (q & 1)) * 64;
  #pragma unroll
  for (int ub = 0; ub < 2; ++ub)
    #pragma unroll
    for (int p = 0; p < 2; ++p)
      lboff[ub][p] = 16384 + (cP * 64 + 16 * ub + nofs[2 * p + (q >> 1)] + rr) * 64;
  #pragma unroll
  for (int kk = 0; kk < 2; ++kk) { cA[kk] = ((kk * 2 + (q >> 1)) ^ swL) << 4; cB[kk] = ((kk * 2 + (q & 1)) ^ swL) << 4; }

  unsigned tr[4][16];
  #pragma unroll
  for (int u = 0; u < 4; ++u)
    #pragma unroll
    for (int j = 0; j < 16; ++j) tr[u][j] = 0u;
  int acc[2][2][2][4][4];
  #pragma unroll
  for (int ua = 0; ua < 2; ++ua)
   #pragma unroll
   for (int ub = 0; ub < 2; ++ub)
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
      #pragma unroll
      for (int ni = 0; ni < 4; ++ni)
        #pragma unroll
        for (int r = 0; r < 4; ++r) acc[ua][ub][mi][ni][r] = 0;

  #pragma unroll
  for (int i = 0; i < NS - 1; ++i) ISSUE(i);
  int ch = 0;
  for (int s = 0; s < S; ++s) {
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
      CPWAIT;
      __syncthreads();
      ISSUE(ch + NS - 1);
      const unsigned sb = sbase + (ch % NS) * STG;
      #pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        unsigned af[2][2][4], bf[2][4][2];
        #pragma unroll
        for (int ua = 0; ua < 2; ++ua)
          #pragma unroll
          for (int mi = 0; mi < 2; ++mi) ldsm4(af[ua][mi], sb + laoff[ua][mi] + cA[kk]);
        #pragma unroll
        for (int ub = 0; ub < 2; ++ub)
          #pragma unroll
          for (int p = 0; p < 2; ++p) {
            unsigned r4[4];
            ldsm4(r4, sb + lboff[ub][p] + cB[kk]);
            bf[ub][2 * p][0] = r4[0]; bf[ub][2 * p][1] = r4[1];
            bf[ub][2 * p + 1][0] = r4[2]; bf[ub][2 * p + 1][1] = r4[3];
          }
        #pragma unroll
        for (int ua = 0; ua < 2; ++ua)
         #pragma unroll
         for (int ub = 0; ub < 2; ++ub)
          #pragma unroll
          for (int mi = 0; mi < 2; ++mi)
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) mma_s8(acc[ua][ub][mi][ni], af[ua][mi], bf[ub][ni]);
      }
      ++ch;
    }
    const int j = s & 15;
    #pragma unroll
    for (int ua = 0; ua < 2; ++ua)
     #pragma unroll
     for (int ub = 0; ub < 2; ++ub) {
      unsigned x = 0u;
      #pragma unroll
      for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
          #pragma unroll
          for (int r = 0; r < 4; ++r) x ^= (unsigned)acc[ua][ub][mi][ni][r];
      unsigned o = tr[ua * 2 + ub][j];
      tr[ua * 2 + ub][j] = ((o << 13) | (o >> 19)) ^ x;
     }
  }
  const int Tc = (n >> 6) * 8;
  #pragma unroll
  for (int ua = 0; ua < 2; ++ua)
   #pragma unroll
   for (int ub = 0; ub < 2; ++ub) {
    const int ti = (bi * 2 + rP) * 32 + (2 * aP + ua) * 8 + g;
    const int tj = (bj * 2 + cP) * 8 + ub * 4 + t;
    unsigned* o = out + ((size_t)ti * Tc + tj) * 16;
    #pragma unroll
    for (int j = 0; j < 16; ++j) o[j] = tr[ua * 2 + ub][j];
   }
}
'''


def build(name='pearl_transcripts', src=None, options=(), smem=0):
    kern = cp.RawKernel(src or KERNEL, name, options=options)
    if smem:
        kern.max_dynamic_shared_size_bytes = smem
    return kern


def run_kernel(cfg, a_gpu, bt_gpu, m, n, k, out=None):
    kern, bm, bn, smem = cfg[:4]
    tr, tc = m // 128 * 32, n // 64 * 8
    if out is None:
        out = cp.zeros(tr * tc * 16, dtype=cp.uint32)
    kern((n // bn, m // bm), (128 if (len(cfg) > 4 and cfg[4] == 'v8') else 256,), (a_gpu, bt_gpu, out, np.int32(m), np.int32(n), np.int32(k)),
         shared_mem=smem)
    return out, (tr, tc)


def check(cfg, m, n, k, seed):
    rng = np.random.default_rng(seed)
    ap = rng.integers(-128, 128, (m, k), dtype=np.int8)
    bp = rng.integers(-128, 128, (k, n), dtype=np.int8)
    c, rows, cols = R.make_config(k)
    RR, CC = R.tile_geometry(rows, cols, m, n)
    ref = R.transcripts(ap, bp, RR, CC)
    out, (tr, tc) = run_kernel(cfg, cp.asarray(ap), cp.asarray(np.ascontiguousarray(bp.T)), m, n, k)
    got = cp.asnumpy(out)
    if len(cfg) > 4 and cfg[4] == "v8":
        ti = np.arange(tr)[:, None]; tj = np.arange(tc)[None, :]
        bi_, a_, g_ = ti // 32, (ti % 32) // 8, ti % 8
        aP, ua = a_ // 2, a_ % 2
        pj, ub, t_ = tj // 8, (tj % 8) // 4, tj % 4
        bj_, cP = pj // 2, pj % 2
        warp = aP + 2 * cP
        u = ua * 2 + ub
        lane = 4 * g_ + t_
        nbj = n // 128
        base = (((bi_ * nbj + bj_) * 4 + warp) * 4 + u) * 16
        jj = np.arange(16)[None, None, :]
        idx = (base[:, :, None] + jj) * 32 + lane[:, :, None]
        got = got[idx]
    elif len(cfg) > 4 and cfg[4] in ("v6", "v7"):
        ti = np.arange(tr)[:, None]; tj = np.arange(tc)[None, :]
        pi, a_, g_ = ti // 32, (ti % 32) // 8, ti % 8
        bi_, rP, aP, ua = pi // 2, pi % 2, a_ // 2, a_ % 2
        pj, ub, t_ = tj // 8, (tj % 8) // 4, tj % 4
        bj_, cP = pj // 2, pj % 2
        warp = aP + 2 * cP + 4 * rP
        u = ua * 2 + ub
        lane = 4 * g_ + t_
        nbj = n // 128
        base = (((bi_ * nbj + bj_) * 8 + warp) * 4 + u) * 16
        jj = np.arange(16)[None, None, :]
        idx = (base[:, :, None] + jj) * 32 + lane[:, :, None]
        got = got[idx]
    else:
        got = got.reshape(tr, tc, 16)
    bad = np.argwhere(got != ref)
    ok = len(bad) == 0
    print(f"  m={m} n={n} k={k}: {'OK' if ok else 'UYUSMUYOR'}  "
          f"(tile {tr}x{tc}, farkli kelime: {len(bad)})")
    if not ok:
        for ti, tj, j in bad[:5]:
            print(f"    tile({ti},{tj}) kelime {j}: gpu={got[ti, tj, j]:#010x} ref={ref[ti, tj, j]:#010x}")
    return ok


def bench(cfg, m, n, k, iters=20):
    rng = np.random.default_rng(5)
    a = cp.asarray(rng.integers(-64, 64, (m, k), dtype=np.int8))
    bt = cp.asarray(rng.integers(-64, 64, (n, k), dtype=np.int8))
    out, _ = run_kernel(cfg, a, bt, m, n, k)
    cp.cuda.Device().synchronize()
    e0, e1 = cp.cuda.Event(), cp.cuda.Event()
    e0.record()
    for _ in range(iters):
        run_kernel(cfg, a, bt, m, n, k, out)
    e1.record()
    e1.synchronize()
    ms = cp.cuda.get_elapsed_time(e0, e1) / iters
    tmac = m * n * k / (ms * 1e-3) / 1e12
    print(f"  m={m} n={n} k={k}: {ms:.2f} ms/cagri  ->  {tmac:.1f} TMAC/s  "
          f"(olculen tavan 144.5 TMAC/s'nin %{100 * tmac / 144.5:.0f}'i)")


def sustained(label, cfg, a_np, bt_np, secs=4.0):
    """Uzun sure yuk: gercek saat hizi ve guc (nvidia-smi) ile birlikte olc."""
    import subprocess
    m, k = a_np.shape
    n = bt_np.shape[0]
    a = cp.asarray(a_np)
    bt = cp.asarray(bt_np)
    out, _ = run_kernel(cfg, a, bt, m, n, k)
    cp.cuda.Device().synchronize()
    e0, e1 = cp.cuda.Event(), cp.cuda.Event()
    e0.record()
    for _ in range(20):
        run_kernel(cfg, a, bt, m, n, k, out)
    e1.record(); e1.synchronize()
    ms = cp.cuda.get_elapsed_time(e0, e1) / 20
    iters = int(secs * 1000 / ms)
    e0.record()
    for _ in range(iters):
        run_kernel(cfg, a, bt, m, n, k, out)
    e1.record()
    time_wait = 1.5
    import time as _t
    _t.sleep(time_wait)
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=clocks.sm,clocks.max.sm,power.draw,power.limit,temperature.gpu,clocks_throttle_reasons.active",
                            "--format=csv,noheader"], capture_output=True, text=True, timeout=20)
        smi = r.stdout.strip()
    except Exception as e:
        smi = "nvidia-smi okunamadi: %s" % e
    e1.synchronize()
    ms = cp.cuda.get_elapsed_time(e0, e1) / iters
    tmac = m * n * k / (ms * 1e-3) / 1e12
    print(f"  {label}: {tmac:.1f} TMAC/s (surekli) | nvidia-smi [sm MHz, max, W, limit W, C, throttle]: {smi}")


_trdecl = """  unsigned tr[4][16];
  #pragma unroll
  for (int u = 0; u < 4; ++u)
    #pragma unroll
    for (int j = 0; j < 16; ++j) tr[u][j] = 0u;
"""
_upd_start = "    const int j = s & 15;"
_upd_end = "  const int Tc = (n >> 6) * 8;"
def _make6():
    k = KERNEL4
    assert _trdecl in k
    k = k.replace(_trdecl, "", 1)
    a = k.index(_upd_start); b = k.index(_upd_end)
    new_upd = """    const int j = s & 15;
    #pragma unroll
    for (int ua = 0; ua < 2; ++ua)
     #pragma unroll
     for (int ub = 0; ub < 2; ++ub) {
      unsigned v[32], w1[12], w2[4];
      #pragma unroll
      for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
          #pragma unroll
          for (int r = 0; r < 4; ++r) v[mi * 16 + ni * 4 + r] = (unsigned)acc[ua][ub][mi][ni][r];
      #pragma unroll
      for (int i = 0; i < 10; ++i) w1[i] = xor3(v[3 * i], v[3 * i + 1], v[3 * i + 2]);
      w1[10] = v[30]; w1[11] = v[31];
      #pragma unroll
      for (int i = 0; i < 4; ++i) w2[i] = xor3(w1[3 * i], w1[3 * i + 1], w1[3 * i + 2]);
      const unsigned x = xor3(w2[0], w2[1], w2[2]) ^ w2[3];
      unsigned* op = out + ((((size_t)(bi * gridDim.x + bj) * 8 + warp) * 4 + (ua * 2 + ub)) * 16 + j) * 32 + lane;
      if (s < 16) { *op = x; }
      else { const unsigned o = *op; *op = ((o << 13) | (o >> 19)) ^ x; }
     }
  }
}
"""
    k = k[:a] + new_upd
    k = k.replace("pearl_transcripts_v4", "pearl_transcripts_v6")
    k = k.replace("__device__ __forceinline__ void cp_commit()", """__device__ __forceinline__ unsigned xor3(unsigned a, unsigned b, unsigned c) {
  unsigned d; asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d;
}
__device__ __forceinline__ void cp_commit()""", 1)
    return k
KERNEL6 = _make6()


KERNEL7 = r"""
#define STG7 49152   /* A: 256x128 = 32768, B: 128x128 = 16384 */
__device__ __forceinline__ void mma_s8(int* c, const unsigned* a, const unsigned* b) {
  asm volatile(
    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
    : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ void cp16u(unsigned s, const void* gmem) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
__device__ __forceinline__ void cp_wait0() { asm volatile("cp.async.wait_group 0;\n" ::); }
__device__ __forceinline__ void ldsm4(unsigned* r, unsigned addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ unsigned xor3(unsigned a, unsigned b, unsigned c) {
  unsigned d; asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d;
}

// v7: v6 + 128'lik k parcasi (rank adimi basina tek barrier, 128B tam satir yuklemeleri), 2 asama.
extern "C" __global__ void __launch_bounds__(256, 1)
pearl_transcripts_v7(const signed char* __restrict__ A, const signed char* __restrict__ Bt,
                     unsigned int* __restrict__ out, int m, int n, int k)
{
  extern __shared__ __align__(16) signed char sm[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int aP = warp & 1, cP = (warp >> 1) & 1, rP = warp >> 2;
  const int bi = blockIdx.y, bj = blockIdx.x;
  const int S = k >> 7;
  const unsigned sbase = (unsigned)__cvta_generic_to_shared(sm);

  const int lr = tid >> 3, lc = tid & 7;
  const int swl = (lc ^ (lr & 7)) << 4;
  const signed char* gA = A + (size_t)(bi * 256 + lr) * k + lc * 16;
  const signed char* gB = Bt + (size_t)(bj * 128 + lr) * k + lc * 16;
  const size_t k32 = (size_t)32 * k;
  const unsigned dA = lr * 128 + swl, dB = 32768 + lr * 128 + swl;

  #define ISSUE7(CH) { int _c = (CH); if (_c < S) { const unsigned sb_ = sbase + (_c & 1) * STG7; const int ko = _c * 128; \
      _Pragma("unroll") for (int q_ = 0; q_ < 8; ++q_) cp16u(sb_ + dA + q_ * 4096, gA + q_ * k32 + ko); \
      _Pragma("unroll") for (int q_ = 0; q_ < 4; ++q_) cp16u(sb_ + dB + q_ * 4096, gB + q_ * k32 + ko); } cp_commit(); }

  const int q = lane >> 3, rr = lane & 7;
  const int nofs[4] = {0, 8, 32, 40};
  unsigned laoff[2][2], lboff[2][2]; int cA[4], cB[4];
  #pragma unroll
  for (int ua = 0; ua < 2; ++ua)
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
      laoff[ua][mi] = (rP * 128 + 16 * (2 * aP + ua) + 64 * mi + rr + 8 * (q & 1)) * 128;
  #pragma unroll
  for (int ub = 0; ub < 2; ++ub)
    #pragma unroll
    for (int p = 0; p < 2; ++p)
      lboff[ub][p] = 32768 + (cP * 64 + 16 * ub + nofs[2 * p + (q >> 1)] + rr) * 128;
  #pragma unroll
  for (int kk = 0; kk < 4; ++kk) { cA[kk] = ((kk * 2 + (q >> 1)) ^ rr) << 4; cB[kk] = ((kk * 2 + (q & 1)) ^ rr) << 4; }

  int acc[2][2][2][4][4];
  #pragma unroll
  for (int ua = 0; ua < 2; ++ua)
   #pragma unroll
   for (int ub = 0; ub < 2; ++ub)
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
      #pragma unroll
      for (int ni = 0; ni < 4; ++ni)
        #pragma unroll
        for (int r = 0; r < 4; ++r) acc[ua][ub][mi][ni][r] = 0;

  ISSUE7(0);
  for (int s = 0; s < S; ++s) {
    cp_wait0();
    __syncthreads();
    ISSUE7(s + 1);
    const unsigned sb = sbase + (s & 1) * STG7;
    #pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
      unsigned af[2][2][4], bf[2][4][2];
      #pragma unroll
      for (int ua = 0; ua < 2; ++ua)
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) ldsm4(af[ua][mi], sb + laoff[ua][mi] + cA[kk]);
      #pragma unroll
      for (int ub = 0; ub < 2; ++ub)
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
          unsigned r4[4];
          ldsm4(r4, sb + lboff[ub][p] + cB[kk]);
          bf[ub][2 * p][0] = r4[0]; bf[ub][2 * p][1] = r4[1];
          bf[ub][2 * p + 1][0] = r4[2]; bf[ub][2 * p + 1][1] = r4[3];
        }
      #pragma unroll
      for (int ua = 0; ua < 2; ++ua)
       #pragma unroll
       for (int ub = 0; ub < 2; ++ub)
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi)
          #pragma unroll
          for (int ni = 0; ni < 4; ++ni) mma_s8(acc[ua][ub][mi][ni], af[ua][mi], bf[ub][ni]);
    }
    const int j = s & 15;
    #pragma unroll
    for (int ua = 0; ua < 2; ++ua)
     #pragma unroll
     for (int ub = 0; ub < 2; ++ub) {
      unsigned v[32], w1[12], w2[4];
      #pragma unroll
      for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
          #pragma unroll
          for (int r = 0; r < 4; ++r) v[mi * 16 + ni * 4 + r] = (unsigned)acc[ua][ub][mi][ni][r];
      #pragma unroll
      for (int i = 0; i < 10; ++i) w1[i] = xor3(v[3 * i], v[3 * i + 1], v[3 * i + 2]);
      w1[10] = v[30]; w1[11] = v[31];
      #pragma unroll
      for (int i = 0; i < 4; ++i) w2[i] = xor3(w1[3 * i], w1[3 * i + 1], w1[3 * i + 2]);
      const unsigned x = xor3(w2[0], w2[1], w2[2]) ^ w2[3];
      unsigned* op = out + ((((size_t)(bi * gridDim.x + bj) * 8 + warp) * 4 + (ua * 2 + ub)) * 16 + j) * 32 + lane;
      if (s < 16) { *op = x; }
      else { const unsigned o = *op; *op = ((o << 13) | (o >> 19)) ^ x; }
     }
  }
}
"""


KERNEL8 = r"""
#ifndef NS
#define NS 3
#endif
#define STG8 16384   /* A: 128x64 = 8192, B: 128x64 = 8192 */
__device__ __forceinline__ void mma_s8(int* c, const unsigned* a, const unsigned* b) {
  asm volatile(
    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
    : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ void cp16u(unsigned s, const void* gmem) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
#if NS == 2
#define CPWAIT asm volatile("cp.async.wait_group 0;\n" ::)
#elif NS == 3
#define CPWAIT asm volatile("cp.async.wait_group 1;\n" ::)
#else
#define CPWAIT asm volatile("cp.async.wait_group 2;\n" ::)
#endif
__device__ __forceinline__ void ldsm4(unsigned* r, unsigned addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ unsigned xor3(unsigned a, unsigned b, unsigned c) {
  unsigned d; asm("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d;
}

// v8: 128x128 blok, 4 warp (warp basina 4 unite), SM basina 2 bagimsiz blok.
extern "C" __global__ void __launch_bounds__(128, 2)
pearl_transcripts_v8(const signed char* __restrict__ A, const signed char* __restrict__ Bt,
                     unsigned int* __restrict__ out, int m, int n, int k)
{
  extern __shared__ __align__(16) signed char sm[];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int aP = warp & 1, cP = warp >> 1;
  const int bi = blockIdx.y, bj = blockIdx.x;
  const int KC = k >> 6, S = k >> 7;
  const unsigned sbase = (unsigned)__cvta_generic_to_shared(sm);

  const int lr = tid >> 2, lc = tid & 3;
  const int swl = (lc ^ ((lr >> 1) & 3)) << 4;
  const signed char* gA = A + (size_t)(bi * 128 + lr) * k + lc * 16;
  const signed char* gB = Bt + (size_t)(bj * 128 + lr) * k + lc * 16;
  const size_t k32 = (size_t)32 * k;
  const unsigned dA = lr * 64 + swl, dB = 8192 + lr * 64 + swl;

  #define ISSUE8(CH) { int _c = (CH); if (_c < KC) { const unsigned sb_ = sbase + (_c % NS) * STG8; const int ko = _c * 64; \
      _Pragma("unroll") for (int q_ = 0; q_ < 4; ++q_) cp16u(sb_ + dA + q_ * 2048, gA + q_ * k32 + ko); \
      _Pragma("unroll") for (int q_ = 0; q_ < 4; ++q_) cp16u(sb_ + dB + q_ * 2048, gB + q_ * k32 + ko); } cp_commit(); }

  const int q = lane >> 3, rr = lane & 7, swL = (rr >> 1) & 3;
  const int nofs[4] = {0, 8, 32, 40};
  unsigned laoff[2][2], lboff[2][2]; int cA[2], cB[2];
  #pragma unroll
  for (int ua = 0; ua < 2; ++ua)
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
      laoff[ua][mi] = (16 * (2 * aP + ua) + 64 * mi + rr + 8 * (q & 1)) * 64;
  #pragma unroll
  for (int ub = 0; ub < 2; ++ub)
    #pragma unroll
    for (int p = 0; p < 2; ++p)
      lboff[ub][p] = 8192 + (cP * 64 + 16 * ub + nofs[2 * p + (q >> 1)] + rr) * 64;
  #pragma unroll
  for (int kk = 0; kk < 2; ++kk) { cA[kk] = ((kk * 2 + (q >> 1)) ^ swL) << 4; cB[kk] = ((kk * 2 + (q & 1)) ^ swL) << 4; }

  int acc[2][2][2][4][4];
  #pragma unroll
  for (int ua = 0; ua < 2; ++ua)
   #pragma unroll
   for (int ub = 0; ub < 2; ++ub)
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
      #pragma unroll
      for (int ni = 0; ni < 4; ++ni)
        #pragma unroll
        for (int r = 0; r < 4; ++r) acc[ua][ub][mi][ni][r] = 0;

  #pragma unroll
  for (int i = 0; i < NS - 1; ++i) ISSUE8(i);
  int ch = 0;
  for (int s = 0; s < S; ++s) {
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
      CPWAIT;
      __syncthreads();
      ISSUE8(ch + NS - 1);
      const unsigned sb = sbase + (ch % NS) * STG8;
      #pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        unsigned af[2][2][4], bf[2][4][2];
        #pragma unroll
        for (int ua = 0; ua < 2; ++ua)
          #pragma unroll
          for (int mi = 0; mi < 2; ++mi) ldsm4(af[ua][mi], sb + laoff[ua][mi] + cA[kk]);
        #pragma unroll
        for (int ub = 0; ub < 2; ++ub)
          #pragma unroll
          for (int p = 0; p < 2; ++p) {
            unsigned r4[4];
            ldsm4(r4, sb + lboff[ub][p] + cB[kk]);
            bf[ub][2 * p][0] = r4[0]; bf[ub][2 * p][1] = r4[1];
            bf[ub][2 * p + 1][0] = r4[2]; bf[ub][2 * p + 1][1] = r4[3];
          }
        #pragma unroll
        for (int ua = 0; ua < 2; ++ua)
         #pragma unroll
         for (int ub = 0; ub < 2; ++ub)
          #pragma unroll
          for (int mi = 0; mi < 2; ++mi)
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) mma_s8(acc[ua][ub][mi][ni], af[ua][mi], bf[ub][ni]);
      }
      ++ch;
    }
    const int j = s & 15;
    #pragma unroll
    for (int ua = 0; ua < 2; ++ua)
     #pragma unroll
     for (int ub = 0; ub < 2; ++ub) {
      unsigned v[32], w1[12], w2[4];
      #pragma unroll
      for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
          #pragma unroll
          for (int r = 0; r < 4; ++r) v[mi * 16 + ni * 4 + r] = (unsigned)acc[ua][ub][mi][ni][r];
      #pragma unroll
      for (int i = 0; i < 10; ++i) w1[i] = xor3(v[3 * i], v[3 * i + 1], v[3 * i + 2]);
      w1[10] = v[30]; w1[11] = v[31];
      #pragma unroll
      for (int i = 0; i < 4; ++i) w2[i] = xor3(w1[3 * i], w1[3 * i + 1], w1[3 * i + 2]);
      const unsigned x = xor3(w2[0], w2[1], w2[2]) ^ w2[3];
      unsigned* op = out + ((((size_t)(bi * gridDim.x + bj) * 4 + warp) * 4 + (ua * 2 + ub)) * 16 + j) * 32 + lane;
      if (s < 16) { *op = x; }
      else { const unsigned o = *op; *op = ((o << 13) | (o >> 19)) ^ x; }
     }
  }
}
"""


def attrs(kern):
    try:
        a = kern.attributes
        return "regs=%s local=%sB smem=%sB" % (a["num_regs"], a["local_size_bytes"], a["shared_size_bytes"])
    except Exception as e:
        return "attr?" + str(e)[:40]


def sweep():
    print("== TARAMA: derleme ayarlari (reg/yerel bellek) + dogruluk + hiz ==")
    variants = [
        ("v6 256x128 NS=3", KERNEL6, ("-DNS=3",), 256, 128, 3 * 24576, "v6"),
        ("v7 128'lik parca NS=2", KERNEL7, (), 256, 128, 2 * 49152, "v7"),
    ]
    for label, src, opts, bm, bn, smem, tag in variants:
        try:
            kern = build("pearl_transcripts_" + tag, src, opts, smem)
            cfg = (kern, bm, bn, smem, tag)
            ok = True
            for i_, (m_, n_, k_) in enumerate([(256, 128, 256), (512, 256, 2048), (256, 128, 4096), (768, 384, 1280), (512, 256, 2304)]):
                ok &= check(cfg, m_, n_, k_, 300 + i_)
            print(f"  [{label}] {attrs(kern)} dogru={ok}")
            if ok:
                bench(cfg, 8192, 4096, 2048)
                bench(cfg, 4096, 4096, 2048)
        except Exception as e:
            print(f"  [{label}] HATA: {str(e)[:300]}")
    for label, ns, smem_ in []:
        try:
            kern = build("pearl_transcripts_v4", KERNEL4, ("-DNS=%d" % ns,), smem_)
            print(f"  [{label}] {attrs(kern)}")
        except Exception as e:
            print(f"  [{label}] HATA: {str(e)[:200]}")


def main():
    props = cp.cuda.runtime.getDeviceProperties(0)
    print("GPU:", props["name"].decode(), "| sm_%d%d" % (props["major"], props["minor"]))
    variants = [
        ("v7 (256x128, 8 warp)", "pearl_transcripts_v7", KERNEL7, (), 256, 128, 2 * 49152, "v7"),
        ("v8 128x128 NS=3", "pearl_transcripts_v8", KERNEL8, ("-DNS=3",), 128, 128, 3 * 16384, "v8"),
        ("v8 128x128 NS=2", "pearl_transcripts_v8", KERNEL8, ("-DNS=2",), 128, 128, 2 * 16384, "v8"),
        ("v8 128x128 NS=4", "pearl_transcripts_v8", KERNEL8, ("-DNS=4",), 128, 128, 4 * 16384, "v8"),
    ]
    for label, name, src, opts, bm, bn, smem, tag in variants:
        try:
            kern = build(name, src, opts, smem)
            cfg = (kern, bm, bn, smem, tag)
            ok = True
            for i_, (m_, n_, k_) in enumerate([(256, 128, 256), (512, 256, 2048), (256, 128, 4096), (768, 384, 1280), (512, 256, 2304)]):
                ok &= check(cfg, m_, n_, k_, 500 + i_)
            print(f"  [{label}] {attrs(kern)} dogru={ok}")
            if ok:
                bench(cfg, 8192, 4096, 2048)
                bench(cfg, 4096, 4096, 2048)
        except Exception as e:
            print(f"  [{label}] HATA: {str(e)[:300]}")


if __name__ == "__main__":
    main()
