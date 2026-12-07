"""Madencinin calisma aninda kullandigi tum CUDA modulleri (kaynak, secenekler).
build_kernels.py bunlari onceden derler; minicupy ayni anahtarla yukler."""
import pearl_gpu as PG
import k68 as K

FILL = 63
MAIN_KERNEL = ("k68", K.K31, ("-DNHW=4",))
# RTX 50 (compute 12.0) icin ayri cekirdek: (fonksiyon, modul adi, secenekler); None ise MAIN_KERNEL kullanilir.
# b8 duzenli cekirdekler (k85/k86) alK8/bK8 tablo duzeni ister (tables8 + uniform_alK8).
def _main120():
    import k85
    return ("k85", k85.K31, ("-DNHW=4", "--sm120a", "-DAPH=0", "-DPLB=5"))
MAIN_KERNEL_120 = _main120()   # rig olcumu (1.47-1.49): 5070 Ti %89.9 (k68 %89.6), 3 olcumde tutarli; daha dusuk guc


def tn63_source(fill=FILL):
    f = "0x%02x%02x%02x%02xu" % (fill, fill, fill, fill)
    return (PG.B3.replace("for (int j = 0; j < 16; ++j) mm[j] = 0u;", "for (int j = 0; j < 16; ++j) mm[j] = " + f + ";")
                 .replace("mm[0] = 0u; mm[1] = 0u;", "mm[0] = " + f + "; mm[1] = " + f + ";"))


GATHER = r"""
extern "C" __global__ void gather_u32(const unsigned* __restrict__ src, const int* __restrict__ p, unsigned* __restrict__ dst, int n) {
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j < n) dst[j] = src[p[j]];
}
"""
# k sirasi yeniden dizimi (kperm) kalibrasyonda bu temel adaylar icin ayrica denenir
CALIB_PERM = ("k85", "k68", "k110q")
# aday basina farkli paylasilan bellek (verilmeyen: k68.smem())
CAND_SMEM = {"k68e": 16384 + 49152 + 4 * 4096 + 8 * 16 * 32 * 4}


def all_modules():
    import k101
    mods = [("gather", GATHER, ()), ("bfrag", k101.BFRAG, k101.BFRAG_OPTS),
        ("pearl_b3", PG.B3, ("--std=c++14",)),
        ("tree_nonce63", tn63_source(), ("--std=c++14",)),
        ("tables", K.TABLES, ()),
        ("uniform_alK", K.UNI, ()),
        ("main_k68", MAIN_KERNEL[1], MAIN_KERNEL[2]),
    ] + main120_modules()
    seen = {(s_, o_) for _, s_, o_ in mods}
    for nm, fn, src, opts, tur, ccs in calib_candidates():
        if (src, opts) not in seen:
            seen.add((src, opts)); mods.append(("kal_" + fn, src, opts))
    return mods


def calib_candidates():
    """Acilis kalibrasyonu adaylari: (ad, fonksiyon, kaynak, secenekler, tablo turu, uygun mimariler).
    Bir mimari icin listedeki ILK uygun aday referanstir (varsayilan uretim cekirdegi); digerleri ancak ayni biletleri
    bulur ve daha hizliysa secilir. Hepsi ayni paylasilan bellek boyutunu (k68.smem) ve ayni arguman duzenini kullanir."""
    c = []
    if MAIN_KERNEL_120 is not None:
        import k85
        c.append(("k85", "k85", MAIN_KERNEL_120[1], MAIN_KERNEL_120[2], "8", {"120"}))
    c.append(("k68", MAIN_KERNEL[0], MAIN_KERNEL[1], MAIN_KERNEL[2], "", {"86", "89", "120"}))
    # 1.76: 3060 profili (short_scoreboard %7 A-dif'te, bariyer %3.4) -> A okumasini erkene alan varyantlar
    c.append(("k68a", MAIN_KERNEL[0], MAIN_KERNEL[1], MAIN_KERNEL[2] + ("-DAEARLY=5",), "", {"89", "120"}))
    c.append(("k68b", MAIN_KERNEL[0], MAIN_KERNEL[1], MAIN_KERNEL[2] + ("-DAEARLY=5", "-DPAC=1"), "", {"89", "120"}))
    # (1.81 olcumu: NHW=2 kaybetti: 5070 Ti 167.8 vs 176.0, 5060 Ti 86.5 vs 90.4, 3060 40.6 vs 41.6 -> ozet zinciri gecikmesi onemli)
    # 1.84: yeni yazmac plani (k110.py): A rb rb akar, B iki takim, sonraki adimin B'si LDSM-fark arasi 6 MMA
    import k110
    # (1.84 olcumu: k110 dogru ama -%7..-%9; A okumasi MMA'larin hemen onunde) 1.85: A bir rb once okunur
    # (1.85 olcumu: k110p = k110; 5060 Ti profili: tensor %79, bariyer %5, adim basi A parcasi bariyer ardindan bekleniyor)
    # 1.87: k110q - A adim basinda uretilir, bariyer rb 6'dan sonra, sonraki adimin ilk A parcasi onceden
    c.append(("k110q", "k110", k110.K110, MAIN_KERNEL[2] + ("-DEARLYA",), "", {"86", "89", "120"}))
    # (1.82 olcumu: NHW=8 de kaybetti: k68b8 5070 Ti 167.1 / 5060 Ti 86.0; k68_8 3060 39.8 -> NHW=4 yerel en iyi)
    # 1.79: A 3 adim once, bariyer iki adimda bir (k105.py); 96 KB paylasilan bellek
    # (1.79 olcumu: k68e -%10..-%11 her kartta -> cikarildi)
    # (1.77 olcumu: k68c/d ve k68a-d+sira, k68a/b ile ayni ya da yavas -> cikarildi; 3060'ta hepsi 40.3 vs k68+sira 41.6)
    # (1.68 kalibrasyonu: hazir B' parcalari (k101-k104, k101.py) dogru ama her kartta yavas -> cikarildi:
    #  5070 Ti k103 166 / k104 168 vs k68+sira 175.5; 5060 Ti 85.7 / 86.6 vs 90.4; 3060 k104 31.2 vs 41.8)
    # (1.62 kalibrasyonu: k85 hw2/aph2 ve k68 hw2 her kartta %1-3 yavas, k85 plb1 HATALI -> cikarildi)
    return c


def main120_modules():
    if MAIN_KERNEL_120 is None:
        return []
    import k85
    import k101
    return [("main_120", MAIN_KERNEL_120[1], MAIN_KERNEL_120[2]), ("tables8", k85.TABLES8, ()), ("uniform_alK8", k85.UNI8, ()),
            ("bfrag8", k101.BFRAG8, k101.BFRAG8_OPTS)]


PURE_MMA = r"""
extern "C" __global__ void __launch_bounds__(256) pure_mma(int* out, int iters) {
  int acc[8][4] = {}; unsigned a[4] = {threadIdx.x, 3u, 5u, 7u}, b[2] = {11u, threadIdx.x};
  for (int i = 0; i < iters; ++i) {
    #pragma unroll
    for (int r = 0; r < 8; ++r)
      asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(acc[r][0]), "+r"(acc[r][1]), "+r"(acc[r][2]), "+r"(acc[r][3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
  }
  int t = 0; for (int r = 0; r < 8; ++r) t += acc[r][0] + acc[r][1] + acc[r][2] + acc[r][3];
  if (t == 0x1234567) out[0] = t;
}
"""


# Mikro olcum: SMSP basina 2 warp (k85 gibi), her MMA'dan sonra NX adet bagimsiz ek komut (OP: 1 lop3, 2 dp4a, 3 add).
# Soru: RTX 50'de tensor hattini besleyen bir SMSP'de MMA disi komutlar MMA'larin golgesinde bedava mi, yoksa her biri
# ~1 tensor dongusu mu?
MICRO = r"""
extern "C" __global__ void __launch_bounds__(256, 1) micro(int* out, int iters, unsigned s0) {
  int acc[16][4] = {};
  unsigned a[4] = {threadIdx.x, 3u, 5u, 7u}, b[2] = {11u, threadIdx.x};
  unsigned x[4] = {s0 ^ threadIdx.x, s0 * 3u, s0 * 5u + threadIdx.x, s0 * 7u}, y = s0 + 1u, z = s0 + 2u;
  for (int i = 0; i < iters; ++i) {
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
      asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(acc[r][0]), "+r"(acc[r][1]), "+r"(acc[r][2]), "+r"(acc[r][3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
      #pragma unroll
      for (int q = 0; q < NX; ++q) {
#if OP == 1
        asm volatile("lop3.b32 %0, %0, %1, %2, 0x96;" : "+r"(x[(r * NX + q) & 3]) : "r"(y), "r"(z));
#elif OP == 2
        asm volatile("dp4a.s32.s32 %0, %1, %2, %0;" : "+r"(x[(r * NX + q) & 3]) : "r"(y), "r"(z));
#else
        asm volatile("add.u32 %0, %0, %1;" : "+r"(x[(r * NX + q) & 3]) : "r"(y));
#endif
      }
    }
  }
  int t = x[0] ^ x[1] ^ x[2] ^ x[3];
  for (int r = 0; r < 16; ++r) t += acc[r][0] + acc[r][1] + acc[r][2] + acc[r][3];
  if (t == 0x1234567) out[0] = t;
}
"""
MICRO_VARIANTS = [("0 ek komut", 1, 0), ("1 LOP3/MMA", 1, 1), ("2 LOP3/MMA", 1, 2), ("4 LOP3/MMA", 1, 4),
                  ("2 ADD/MMA", 3, 2), ("1 DP4A/MMA", 2, 1), ("2 DP4A/MMA", 2, 2), ("4 DP4A/MMA", 2, 4)]
def micro_opts(op, nx):
    return ("-DOP=%d" % op, "-DNX=%d" % nx)


def bench_variants():
    """Test araci (bench.py) icin cekirdek varyantlari: (ad, fonksiyon, kaynak, secenekler, tur).
    '// PATCH:' isaretli kaynaklar: derlenmis sm_120 kodu uzerinde SASS yamasi (yalniz RTX 50)."""
    import k74, k76, k78, k80, k81, k82, k84, k85, k86, k89, k90, k91, k92, k93, k94, k95, k96, k97, k98, k99, k100
    base = ("-DNHW=4",)
    off = base + ("-DNOA", "-DNOB", "-DNOHASH", "-DNOBAR", "-DNOEPI")
    a120 = base + ("--sm120a",)
    return [
        ("k68 uretim", "k68", K.K31, base, ""),
        ("k85 uretim RTX50", MAIN_KERNEL_120[0], MAIN_KERNEL_120[1], MAIN_KERNEL_120[2], "8"),
        ("k100 S4", "k100", k100.K31, ("-DNST=4",), "g"),
        ("k100 S5", "k100", k100.K31, ("-DNST=5",), "g"),
        ("k100 S4 grup16", "k100", k100.K31, ("-DNST=4", "-DRG=16"), "g"),
        ("k100 S4 hashsiz", "k100", k100.K31, ("-DNST=4", "-DNOHASH", "-DNOEPI"), "gx"),
        ("k85 uretim RTX50 #2", MAIN_KERNEL_120[0], MAIN_KERNEL_120[1], MAIN_KERNEL_120[2], "8"),
    ]


def bench_modules():
    import k85
    import k100
    mods = [("pure_mma", PURE_MMA, ()), ("tables8", k85.TABLES8, ()), ("prep100", k100.PREP, ())] + [("micro", MICRO, micro_opts(op, nx)) for _, op, nx in MICRO_VARIANTS]
    seen = set()
    for nm, fn, src, opt, tur in bench_variants():
        key = (src, opt)
        if key in seen:
            continue
        seen.add(key)
        mods.append(("b_" + fn, src, opt))
    return mods
