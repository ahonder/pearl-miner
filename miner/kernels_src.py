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
    """Test araci (bench.py) icin cekirdek varyantlari: (ad, fonksiyon, kaynak, secenekler, tur)
    tur: '' = standart arguman, 'f4' = +fsA4/fsB4, 'bf' = bK yerine bF, 'x' = yalniz zamanlama (yanlis sonuc)."""
    import k77, k79, k80, k83, k87
    return [
        ("k68 NHW4 (mevcut)", "k68", K.K31, ("-DNHW=4",), ""),
        ("k68 NHW2", "k68", K.K31, ("-DNHW=2",), ""),
        ("k68 NHW1", "k68", K.K31, ("-DNHW=1",), ""),
        ("k68 NHW8", "k68", K.K31, ("-DNHW=8",), ""),
        ("k83 iki govde", "k83", k83.K83, ("-DNHW=4",), ""),
        ("k87 4 adim acik", "k87", k87.K87, ("-DNHW=4",), "f4"),
        ("k77 yari bariyer", "k77", k77.K77, ("-DNHW=4",), "s77"),
        ("k79 B smem", "k79", k79.K79, ("-DNHW=4",), "bf"),
        ("k68 NHW4 nvcc13", "k68", K.K31, ("-DNHW=4", "-DCC13"), ""),
        ("k68 NHW1 nvcc13", "k68", K.K31, ("-DNHW=1", "-DCC13"), ""),
        ("k83 iki govde nvcc13", "k83", k83.K83, ("-DNHW=4", "-DCC13"), ""),
        ("k77 yari bar. nvcc13", "k77", k77.K77, ("-DNHW=4", "-DCC13"), "s77"),
        ("yalniz MMA nvcc13", "k80", k80.K80, ("-DNHW=4", "-DNOA", "-DNOB", "-DNOBAR", "-DNOHASH", "-DNOEPI", "-DCC13"), "x"),
        ("tavan: A/B/bar yok", "k80", k80.K80, ("-DNHW=4", "-DNOA", "-DNOB", "-DNOBAR"), "x"),
        ("tavan: yalniz MMA", "k80", k80.K80, ("-DNHW=4", "-DNOA", "-DNOB", "-DNOBAR", "-DNOHASH", "-DNOEPI"), "x"),
    ]


def bench_modules():
    import k79
    mods = [("pure_mma", PURE_MMA, ()), ("bfrag79", k79.BFRAG, ())]
    seen = set()
    for nm, fn, src, opt, tur in bench_variants():
        key = (src, opt)
        if key in seen:
            continue
        seen.add(key)
        mods.append(("b_" + fn, src, opt))
    return mods
