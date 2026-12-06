# k101 / k102: "kaynasik tensor, 1 blok/SM" ailesi icinde B' tarafini is basina BIR KEZ hazirlamak.
# B' = 63 + bal[:, bf] - bal[:, bs] is (job) boyunca sabit, butun nonce'larda ayni. k85/k68 her 32-k adiminda
# warp basina B icin 6 LDSM (rastgele sutunlardan, banka cakismali) + 12 dif (+ k68'de 12 PRMT) + indeks LDG yapiyordu.
# Burada B' MMA parca duzeninde (warp/serit basina 16 bayt = bb[p][0..3]) is basina global bellege yazilir
# (bfrag / bfrag8: k68 / k85'in kendi LDB+CONV kodu, bit bit ayni) ve ana cekirdek her p icin tek LDG.128 ile
# dogrudan yazmaca alir (L1'e yazmadan; ayni bj'yi paylasan 64 blok L2'den okur). Bir sonraki adimin B'si,
# o p'nin son MMA'larindan hemen sonra istenir (~2/3 adim gecikme payi).
# A tarafi, hash, halka, epilog: k85 / k68 ile ayni.
# Bfrag duzeni (uint4 birimi): ((bj * K32 + ks) * 3 + p) * 256 + warp * 32 + lane; sonda 1 adimlik (768 uint4) dolgu.
import k85 as _k85
import k68 as _k68

LDG = r"""
__device__ __forceinline__ uint4 ldg16(const uint4* p) {
  uint4 r;
#ifdef LDGV
  asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
#else
  asm("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
#endif
  return r;
}
"""
DIF = "__device__ __forceinline__ unsigned dif(unsigned a, unsigned b) { return (a + 0x3f3f3f3fu) - b; }\n"
GB = ("  const uint4* gB = (const uint4*)bKg + ((size_t)bj * (size_t)K32 * 24 + warp) * 32 + lane;\n"
      "  #define LDGB(SET, OFF) { const uint4 v_ = ldg16(gB + (OFF)); bb[SET][0] = v_.x; bb[SET][1] = v_.y; bb[SET][2] = v_.z; bb[SET][3] = v_.w; }\n"
      "  LDGB(0, 0); LDGB(1, 256); LDGB(2, 512);\n")


def _rep(s, old, new, count=1):
    c = s.count(old)
    assert c == count, (old[:60], c)
    return s.replace(old, new)


def _common(s):
    s = _rep(s, DIF, DIF + LDG)
    s = _rep(s, "    #pragma unroll\n    for (int q = 0; q < 12; ++q) cp16u(bK + (tid + 256 * q) * 16, gb + (tid + 256 * q) * 16);\n", "")
    s = _rep(s, "  unsigned ibK = fsB[lane];                                 // alt adim ks indeksi (B)\n  LDB(0, ibK); CONV(0);\n", GB)
    return s


def _k101():
    s = _common(_k85.K85)
    s = _rep(s, ", ibC = fsB[(ks + 1) * 32 + lane]", "", 2)
    s = _rep(s, "#ifndef NOB\n          if (p < 2 && rb == PLB) LDB(p + 1, ibK);\n#endif\n", "")
    s = _rep(s, "#ifndef NOB\n          if (p == 2 && rb == PB0) LDB(0, ibC);\n#endif\n", "")
    s = _rep(s, "#ifndef NOB\n          if (p < 2 && rb == PCV) CONV(ns);\n#endif\n", "")
    s = _rep(s, "af[rb][3] = v.w; }\n#endif\n        }\n", "af[rb][3] = v.w; }\n#endif\n        }\n        LDGB(p, 768 + p * 256);\n")
    s = _rep(s, "#ifndef NOB\n      CONV(0);\n#endif\n      ibK = ibC; bo ^= AST;", "      gB += 768; bo ^= AST;")
    s = _rep(s, "\nk85(", "\nk101(")
    return s


def _k102():
    s = _common(_k68.K68)
    s = _rep(s, ", ibC = fsB[(ks + 1) * 32 + lane]", "")
    s = _rep(s, "          if (p < 2 && rb == 1) LDB(p + 1, ibK);\n", "")
    s = _rep(s, "          if (p == 2 && rb == 6) LDB(0, ibC);\n", "")
    s = _rep(s, "          if (p < 2 && rb == 3) CONV(ns);\n", "")
    s = _rep(s, "af[rb][3] = v.w; }\n        }\n", "af[rb][3] = v.w; }\n        }\n        LDGB(p, 768 + p * 256);\n")
    s = _rep(s, "      CONV(0);\n      ibK = ibC; bo ^= AST;", "      gB += 768; bo ^= AST;")
    s = _rep(s, "\nk68(", "\nk102(")
    return s


K101 = _k101()
K102 = _k102()

# B' parca hazirlayicilar: is basina bir kez, n/384 blok x 256 is parcacigi. LDB+CONV satirlari k85 / k68 ile ayni.
_BF_HEAD = r"""
extern "C" __global__ void __launch_bounds__(256) NAME(const unsigned char* __restrict__ bKg, const unsigned* __restrict__ fsB, uint4* __restrict__ out, int k) {
  __shared__ __align__(16) unsigned char sm[49152];
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, bj = blockIdx.x;
  const uint4* gb = (const uint4*)(bKg + (size_t)bj * 49152);
  for (int q = tid; q < 3072; q += 256) ((uint4*)sm)[q] = gb[q];
  __syncthreads();
  const unsigned bK = (unsigned)__cvta_generic_to_shared(sm), wx = (unsigned)warp << 4;
  const int K32 = k >> 5;
  uint4* o = out + ((size_t)bj * (size_t)K32 * 24 + warp) * 32 + lane;
  unsigned raw[8];
  for (int ks = 0; ks < K32; ++ks) {
    const unsigned ib = fsB[ks * 32 + lane];
    #pragma unroll
    for (int p = 0; p < 3; ++p) {
      LDM(raw, bK + p * 16384 + ((ib & 0xffffu) ^ wx)); LDM(raw + 4, bK + p * 16384 + ((ib >> 16) ^ wx));
      uint4 v;
      CONVV
      o[(size_t)ks * 768 + p * 256] = v;
    }
  }
}
"""
BFRAG8 = (r"""
__device__ __forceinline__ void ldsm16x2(unsigned* r, unsigned addr) {
  asm volatile("ldmatrix.sync.aligned.m16n16.x2.trans.shared.b8 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
""" + DIF + _BF_HEAD.replace("NAME", "bfrag8").replace("LDM", "ldsm16x2")
          .replace("CONVV", "v.x = dif(raw[0], raw[4]); v.y = dif(raw[2], raw[6]); v.z = dif(raw[1], raw[5]); v.w = dif(raw[3], raw[7]);"))
BFRAG = (r"""
__device__ __forceinline__ void ldsm4t(unsigned* r, unsigned addr) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ unsigned prm(unsigned a, unsigned b, unsigned s) { unsigned d; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s)); return d; }
""" + DIF + _BF_HEAD.replace("NAME", "bfrag").replace("LDM", "ldsm4t")
         .replace("CONVV", "const unsigned e0 = dif(raw[0], raw[4]), e1 = dif(raw[1], raw[5]), e2 = dif(raw[2], raw[6]), e3 = dif(raw[3], raw[7]);\n"
                           "      v.x = prm(e0, e1, 0x6420); v.y = prm(e2, e3, 0x6420); v.z = prm(e0, e1, 0x7531); v.w = prm(e2, e3, 0x7531);"))
BFRAG8_OPTS = ("--sm120a",)
BFRAG_OPTS = ()


def bfrag_bytes(n, k):
    return (n // 384) * (k // 32) * 768 * 16 + 4 * 768 * 16   # 4 adim dolgu (k103/k104 3 adim ileri kopyalar)


# k103 / k104: ayni B' parcalari, ama yazmaca dogrudan LDG yerine cp.async ile 4 asamali paylasilan bellek halkasina
# (k85/k68'in bos kalan 48 KB B tablosu alani: asama = 12 KB = bir 32-k adimi) ve oradan cakismasiz LDS.128.
# k101'de ptxas LDG hedefleri icin ek yazmac ayirip dongude 7 yazmac tasmasi (LDL/STL) uretti; cp.async yazmac istemez.
# Adim ks'nin basinda adim ks+3 kopyalanir (asama (ks+3)&3 = (ks-1)&3, bariyer(ks-1)'den beri bos);
# p==2 bariyerinden once wait_group 1 -> adim ks+2 hazir (ilk okumasi adim ks+1'in p==2'sinde).
CPB = ("  const unsigned char* gBs = bKg + ((size_t)bj * (size_t)K32 + 3) * 12288 + tid * 16;\n"
       "  const unsigned sBw = bK + warp * 512 + lane * 16, sBc = bK + tid * 16;\n"
       "  #define LDSB(SET, ADDR) { unsigned x0_, x1_, x2_, x3_; asm volatile(\"ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];\" : \"=r\"(x0_), \"=r\"(x1_), \"=r\"(x2_), \"=r\"(x3_) : \"r\"(ADDR)); bb[SET][0] = x0_; bb[SET][1] = x1_; bb[SET][2] = x2_; bb[SET][3] = x3_; }\n"
       "  LDSB(0, sBw);\n")
CPTOP = ("      const int Q = ks >> 2;\n"
         "      { const unsigned d_ = sBc + ((ks + 3) & 3) * 12288;\n"
         "        cp16u(d_, gBs); cp16u(d_ + 4096, gBs + 4096); cp16u(d_ + 8192, gBs + 8192); asm volatile(\"cp.async.commit_group;\\n\" ::); gBs += 12288; }\n"
         "      const unsigned rbc = sBw + (ks & 3) * 12288, rbn = sBw + ((ks + 1) & 3) * 12288;\n")


def _cp_common(s):
    s = _rep(s, "    #pragma unroll\n    for (int q = 0; q < 12; ++q) cp16u(bK + (tid + 256 * q) * 16, gb + (tid + 256 * q) * 16);\n",
             "    const unsigned char* gB0 = bKg + (size_t)bj * (size_t)(k >> 5) * 12288;\n"
             "    #pragma unroll\n    for (int q = 0; q < 9; ++q) cp16u(bK + (tid + 256 * q) * 16, gB0 + (tid + 256 * q) * 16);\n")
    s = _rep(s, "  unsigned ibK = fsB[lane];                                 // alt adim ks indeksi (B)\n  LDB(0, ibK); CONV(0);\n", CPB)
    s = _rep(s, "      const int Q = ks >> 2;\n", CPTOP)
    s = _rep(s, "        if (p == 2) __syncthreads();\n", "        if (p == 2) { asm volatile(\"cp.async.wait_group 1;\\n\" ::); __syncthreads(); }\n")
    return s


def _k103():
    s = _cp_common(_k85.K85)
    s = _rep(s, ", ibC = fsB[(ks + 1) * 32 + lane]", "", 2)
    s = _rep(s, "if (p < 2 && rb == PLB) LDB(p + 1, ibK);", "if (p < 2 && rb == PLB) LDSB(p + 1, rbc + (p + 1) * 4096);")
    s = _rep(s, "if (p == 2 && rb == PB0) LDB(0, ibC);", "if (p == 2 && rb == PB0) LDSB(0, rbn);")
    s = _rep(s, "#ifndef NOB\n          if (p < 2 && rb == PCV) CONV(ns);\n#endif\n", "")
    s = _rep(s, "#ifndef NOB\n      CONV(0);\n#endif\n      ibK = ibC; bo ^= AST;", "      bo ^= AST;")
    s = _rep(s, "\nk85(", "\nk103(")
    return s


def _k104():
    s = _cp_common(_k68.K68)
    s = _rep(s, ", ibC = fsB[(ks + 1) * 32 + lane]", "")
    s = _rep(s, "if (p < 2 && rb == 1) LDB(p + 1, ibK);", "if (p < 2 && rb == 1) LDSB(p + 1, rbc + (p + 1) * 4096);")
    s = _rep(s, "if (p == 2 && rb == 6) LDB(0, ibC);", "if (p == 2 && rb == 6) LDSB(0, rbn);")
    s = _rep(s, "          if (p < 2 && rb == 3) CONV(ns);\n", "")
    s = _rep(s, "      CONV(0);\n      ibK = ibC; bo ^= AST;", "      bo ^= AST;")
    s = _rep(s, "\nk68(", "\nk104(")
    return s


K103 = _k103()
K104 = _k104()
