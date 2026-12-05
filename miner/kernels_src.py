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
    tur: '' = standart arguman, 'x' = yalniz zamanlama. '--knob:Ad=Deger' ptxas ic ayaridir (sadece derlemede)."""
    import k80
    base = ("-DNHW=4",)
    V = [("k68 (mevcut)", "k68", K.K31, base, "")]
    knobs = [("IMMA mesgul 4", "SchedResBusyIMMA=4"), ("IMMA mesgul 8", "SchedResBusyIMMA=8"),
             ("IMMA mesgul 16", "SchedResBusyIMMA=16"), ("IMMA mesgul 32", "SchedResBusyIMMA=32"),
             ("IMMA mesgul 64", "SchedResBusyIMMA=64"), ("MMA bagimsiz", "SchedHmmaImmaBmmaCoupledAmperePlus=0"),
             ("ReduceReg 0", "SchedReduceRegBudget=0"), ("DynBatch 0", "SchedDynBatchBudget=0"),
             ("CrossBlock 0", "SchedCrossBlock=0"), ("ters sira", "SchedForceReverseOrder=1"),
             ("PostSched 0", "PostSchedBudget=0"), ("MaxRTarget 255", "SchedMaxRTarget=255"),
             ("LDS gecikme 20", "SchedLDSLatency=20"), ("LDS gecikme 40", "SchedLDSLatency=40")]
    for nm, kb in knobs:
        V.append(("k68 " + nm, "k68", K.K31, base + ("--knob:" + kb,), ""))
    for nm, kb in knobs[:3]:
        V.append(("k68 " + nm + " (dosya)", "k68", K.K31, base + ("--kfile:" + kb,), ""))
    V.append(("tavan: yalniz MMA", "k80", k80.K80, ("-DNHW=4", "-DNOA", "-DNOB", "-DNOBAR", "-DNOHASH", "-DNOEPI"), "x"))
    return V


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
