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


def all_modules():
    return [
        ("pearl_b3", PG.B3, ("--std=c++14",)),
        ("tree_nonce63", tn63_source(), ("--std=c++14",)),
        ("tables", K.TABLES, ()),
        ("uniform_alK", K.UNI, ()),
        ("main_k68", MAIN_KERNEL[1], MAIN_KERNEL[2]),
    ] + main120_modules()


def main120_modules():
    if MAIN_KERNEL_120 is None:
        return []
    import k85
    return [("main_120", MAIN_KERNEL_120[1], MAIN_KERNEL_120[2]), ("tables8", k85.TABLES8, ()), ("uniform_alK8", k85.UNI8, ())]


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


def bench_variants():
    """Test araci (bench.py) icin cekirdek varyantlari: (ad, fonksiyon, kaynak, secenekler, tur).
    '// PATCH:' isaretli kaynaklar: derlenmis sm_120 kodu uzerinde SASS yamasi (yalniz RTX 50)."""
    import k74, k76, k78, k80, k81, k82, k84, k85, k86, k89, k90, k91, k92, k93, k94, k95, k96, k97, k98, k99
    base = ("-DNHW=4",)
    off = base + ("-DNOA", "-DNOB", "-DNOHASH", "-DNOBAR", "-DNOEPI")
    a120 = base + ("--sm120a",)
    return [
        ("k68 uretim", "k68", K.K31, base, ""),
        ("k85 uretim RTX50", MAIN_KERNEL_120[0], MAIN_KERNEL_120[1], MAIN_KERNEL_120[2], "8"),
        ("t: k85 cubin aynen", "k85", k85.K31 + "\n// PATCH: c120none\n", MAIN_KERNEL_120[2], "8"),
        ("t: k85 1 MMA silindi", "k85", k85.K31 + "\n// PATCH: c120brk\n", MAIN_KERNEL_120[2], "8"),
        ("t: k85 IMMA aralik 8", "k85", k85.K31 + "\n// PATCH: c120imma8\n", MAIN_KERNEL_120[2], "8"),
        ("t: k85 capmerc sifir", "k85", k85.K31 + "\n// PATCH: c120capz\n", MAIN_KERNEL_120[2], "8"),
        ("t: k85 el SASS (69)", "k85", k85.K31 + "\n// PATCH: c120ks69\n", MAIN_KERNEL_120[2], "8"),
        ("t: k85 el SASS (96)", "k85", k85.K31 + "\n// PATCH: c120ks96\n", MAIN_KERNEL_120[2], "8"),
        ("k85 uretim RTX50 #2", MAIN_KERNEL_120[0], MAIN_KERNEL_120[1], MAIN_KERNEL_120[2], "8"),
    ]


def bench_modules():
    import k85
    mods = [("pure_mma", PURE_MMA, ()), ("tables8", k85.TABLES8, ())]
    seen = set()
    for nm, fn, src, opt, tur in bench_variants():
        key = (src, opt)
        if key in seen:
            continue
        seen.add(key)
        mods.append(("b_" + fn, src, opt))
    return mods
