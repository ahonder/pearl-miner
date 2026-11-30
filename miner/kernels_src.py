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
