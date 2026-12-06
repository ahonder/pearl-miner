"""Madencinin calisma aninda kullandigi tum CUDA modulleri (kaynak, secenekler).
build_kernels.py bunlari onceden derler; minicupy ayni anahtarla yukler."""
import pearl_gpu as PG
import k68 as K

FILL = 63
MAIN_KERNEL = ("k68", K.K31, ("-DNHW=4",))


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
    ]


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
    import k80, k89, k90, k91, k92, k93, k94, k95, k96, k97, k98, k99
    base = ("-DNHW=4",)
    off = base + ("-DNOA", "-DNOB", "-DNOHASH", "-DNOBAR", "-DNOEPI")
    return [
        ("k68 uretim", "k68", K.K31, base, ""),
        ("k98 faz kaydirmali", "k98", k98.K31, base, ""),
        ("k89 hash sabit dagitik", "k89", k89.K31, base, ""),
        ("olc: yalniz MMA", "k99", k99.K31, off, "x"),
        ("olc: +1 ALU/MMA", "k99", k99.K31, off + ("-DFALU=1",), "x"),
        ("olc: +2 ALU/MMA", "k99", k99.K31, off + ("-DFALU=2",), "x"),
        ("olc: +4 ALU/MMA", "k99", k99.K31, off + ("-DFALU=4",), "x"),
        ("olc: +6 LDSM/adim", "k99", k99.K31, off + ("-DFLD=1",), "x"),
        ("olc: +12 LDSM/adim", "k99", k99.K31, off + ("-DFLD=2",), "x"),
        ("olc: +2ALU +12LDSM", "k99", k99.K31, off + ("-DFALU=2", "-DFLD=2"), "x"),
        ("olc: +1 taze akum okuma", "k99", k99.K31, off + ("-DFACC=1",), "x"),
        ("olc: +1 eski akum okuma", "k99", k99.K31, off + ("-DFACC=2",), "x"),
        ("olc: yalniz bariyer", "k99", k99.K31, base + ("-DNOA", "-DNOB", "-DNOHASH", "-DNOEPI"), "x"),
        ("olc: yalniz hash", "k99", k99.K31, base + ("-DNOA", "-DNOB", "-DNOBAR"), "x"),
        ("olc: A yok", "k99", k99.K31, base + ("-DNOA",), "x"),
        ("olc: B yok", "k99", k99.K31, base + ("-DNOB",), "x"),
        ("k68 uretim #2", "k68", K.K31, base, "x"),
    ]


def bench_modules():
    mods = [("pure_mma", PURE_MMA, ())]
    seen = set()
    for nm, fn, src, opt, tur in bench_variants():
        key = (src, opt)
        if key in seen:
            continue
        seen.add(key)
        mods.append(("b_" + fn, src, opt))
    return mods
