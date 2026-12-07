"""Acilis kalibrasyonu: karttaki derlenmis cekirdek adaylarini kendi uzerinde olcer, dogru ve en hizli olani secer.
Her aday once kucuk bir problemde varsayilan (referans) cekirdekle ayni biletleri buluyor mu diye denetlenir (bit bit ayni hash),
sonra gercekci boyutta (her SM'de 4 dalga) suresi olculur. Bir hata olursa None doner; madenci varsayilanla devam eder."""
import time
import numpy as np
import minicupy as cp
import kernels_src as KS
import pearl_ref as R
from pearl_gpu import words


def _tables(gpu, m, n, k, rng):
    ca = cp.asarray(rng.integers(0, 2 ** 32, 8, dtype=np.uint64).astype(np.uint32))
    cb = cp.asarray(rng.integers(0, 2 ** 32, 8, dtype=np.uint64).astype(np.uint32))
    sA = cp.asarray(words(R.SEED_A)); sB = cp.asarray(words(R.SEED_B))
    al = cp.empty(m * 128, dtype=cp.int8); bal = cp.empty(n * 128, dtype=cp.int8)
    f = cp.empty(k, dtype=cp.int32); s = cp.empty(k, dtype=cp.int32); bf = cp.empty(k, dtype=cp.int32); bs = cp.empty(k, dtype=cp.int32)
    gpu.uniform(ca, sA, m, al); gpu.perm(ca, sA, k, f, s); gpu.uniform(cb, sB, n, bal); gpu.perm(cb, sB, k, bf, bs)
    import k68
    tb = cp.RawModule(code=k68.TABLES)
    fsA = cp.zeros(k + 1024, dtype=cp.uint32); fsB = cp.zeros(k + 1024, dtype=cp.uint32)
    tb.get_function("build_idx")(((k + 255) // 256,), (256,), (f, s, fsA, bf, bs, fsB, np.int32(k), np.int32(1)))
    t = {"": None, "8": None}
    alK = cp.zeros(m * 128, dtype=cp.uint8); bK = cp.zeros(n * 128, dtype=cp.uint8)
    tb.get_function("build_alK")(((m * 128 + 255) // 256,), (256,), (al, alK, np.int32(m)))
    tb.get_function("build_bK")(((n * 128 + 255) // 256,), (256,), (bal, bK, np.int32(n)))
    t[""] = (alK, bK)
    try:
        import k85
        t8 = cp.RawModule(code=k85.TABLES8)
        alK8 = cp.zeros(m * 128, dtype=cp.uint8); bK8 = cp.zeros(n * 128, dtype=cp.uint8)
        t8.get_function("build_alK8")(((m * 128 + 255) // 256,), (256,), (al, alK8, np.int32(m)))
        t8.get_function("build_bK8")(((n * 128 + 255) // 256,), (256,), (bal, bK8, np.int32(n)))
        t["8"] = (alK8, bK8)
    except Exception:
        pass
    # B' is basina hazir parca duzeninde (k101/k102): tablolarla ayni LDB+CONV kodundan uretilir
    import k101
    t["F"] = (alK, bfrag(bK, fsB, n, k, False))
    if t["8"] is not None:
        try:
            t["8F"] = (t["8"][0], bfrag(t["8"][1], fsB, n, k, True))
        except Exception:
            t["8F"] = None
    else:
        t["8F"] = None
    nb = cp.asarray(rng.integers(-95, 64, 8).astype(np.int8))
    # k sirasi yeniden dizilmis indeksler (banka cakismasi azaltma; sonuc ayni olmali)
    import kperm
    pi = cp.asarray(kperm.perm_b(cp.asnumpy(bf), cp.asnumpy(bs)))
    ga = cp.RawModule(code=KS.GATHER).get_function("gather_u32")
    fsAp = cp.zeros(k + 1024, dtype=cp.uint32); fsBp = cp.zeros(k + 1024, dtype=cp.uint32)
    ga(((k + 255) // 256,), (256,), (fsA, pi, fsAp, np.int32(k))); ga(((k + 255) // 256,), (256,), (fsB, pi, fsBp, np.int32(k)))
    return dict(ca=ca, fsA=fsA, fsB=fsB, fsAp=fsAp, fsBp=fsBp, nb=nb, t=t)


def bfrag(bK, fsB, n, k, b8, out=None, stream=None):
    """B' parcalari (k101/k102 icin): n/384 blok; out verilmezse yeni tampon."""
    import k101
    fn = cp.RawModule(code=k101.BFRAG8 if b8 else k101.BFRAG, options=k101.BFRAG8_OPTS if b8 else k101.BFRAG_OPTS).get_function("bfrag8" if b8 else "bfrag")
    if out is None:
        out = cp.zeros(k101.bfrag_bytes(n, k), dtype=cp.uint8)
    fn((n // 384,), (256,), (bK, fsB, out, np.int32(k)), stream=stream)
    return out


def _launch(fn, smem, d, tur, m, n, k, bound, cnt, fnd, maxf, scr, perm=False):
    alK, bK = d["t"][tur]
    fa, fb = (d["fsAp"], d["fsBp"]) if perm else (d["fsA"], d["fsB"])
    fn((m // 128 * (n // 384),), (256,), (alK, bK, fa, fb, d["nb"], scr, d["ca"], bound, cnt, fnd,
                                          np.int32(maxf), np.int32(m), np.int32(n), np.int32(k)), shared_mem=smem)


def choose(gpu, cc, smem, say, secs=0.8):
    """-> (ad, fonksiyon, kaynak, secenekler, tur, cekirdek, k_sirasi) ya da None. Ilk uygun aday referanstir (varsayilan)."""
    cands = [c for c in KS.calib_candidates() if cc in c[5]]
    if not cands:
        return None
    rng = np.random.default_rng(12345)
    sms = cp.cuda.Device().attributes["MultiProcessorCount"]
    scr = cp.zeros(256 * 1024, dtype=cp.uint32)
    built = []
    for nm, fname, src, opts, tur, _ in cands:
        try:
            fn = cp.build(fname, src, opts, KS.CAND_SMEM.get(nm, smem))
        except Exception as e:
            say("y", f"kalibrasyon: {nm} yuklenemedi ({str(e)[:60]})"); continue
        built.append((nm, fname, src, opts, tur, fn, False))
        if nm in KS.CALIB_PERM:
            built.append((nm + "+sira", fname, src, opts, tur, fn, True))
    if len(built) < 2:
        return None
    # 1) dogruluk: kucuk problem, sinir 2^255 (biletlerin ~yarisi bulunur) -> bulunan kume referansla ayni olmali
    mc, nc, kc = 256, 768, 4096
    dc = _tables(gpu, mc, nc, kc, rng)
    bound = cp.asarray(words((2 ** 255).to_bytes(32, "little")))
    maxf = 4096
    sets = []
    for nm, fname, src, opts, tur, fn, pm in built:
        if dc["t"][tur] is None:
            sets.append(None); continue
        cnt = cp.zeros(1, dtype=cp.int32); fnd = cp.zeros(3 * maxf, dtype=cp.int32)   # bulunan + 2 hash sozcugu (k85/k68)
        _launch(fn, KS.CAND_SMEM.get(nm.split("+")[0], smem), dc, tur, mc, nc, kc, bound, cnt, fnd, maxf, scr, pm)
        cp.cuda.Device().synchronize()
        c = int(cp.asnumpy(cnt)[0])
        sets.append(tuple(sorted(cp.asnumpy(fnd)[:min(c, maxf)].tolist())) if 0 < c <= maxf else None)
    ref = sets[0]
    if ref is None:
        say("y", "kalibrasyon: referans cekirdek denetimi basarisiz, varsayilan kullaniliyor")
        return None
    # 2) hiz: m = 128*SM, n = 4*384 -> her SM'de tam 4 dalga; k = 4096
    m, n, k = 128 * sms, 4 * 384, 4096
    d = _tables(gpu, m, n, k, rng)
    bnd0 = cp.zeros(8, dtype=cp.uint32)
    cnt = cp.zeros(1, dtype=cp.int32); fnd = cp.zeros(48, dtype=cp.int32)
    res = []
    for (nm, fname, src, opts, tur, fn, pm), st in zip(built, sets):
        if st != ref:
            res.append((nm, None)); continue
        go = lambda: _launch(fn, KS.CAND_SMEM.get(nm.split("+")[0], smem), d, tur, m, n, k, bnd0, cnt, fnd, 16, scr, pm)
        go(); cp.cuda.Device().synchronize()
        t0 = time.time(); go(); cp.cuda.Device().synchronize(); dt = max(time.time() - t0, 1e-4)
        it = max(3, int(secs / dt))
        e0 = cp.cuda.Event(); e1 = cp.cuda.Event(); e0.record()
        for _ in range(it):
            go()
        e1.record(); e1.synchronize()
        res.append((nm, m * n * k * it / (cp.cuda.get_elapsed_time(e0, e1) * 1e-3) / 1e12))
    ok = [(i, v) for i, (nm, v) in enumerate(res) if v is not None]
    best = max(ok, key=lambda x: x[1])
    # gurultu yuzunden gidip gelmesin: varsayilan ancak %0.3'ten fazla geride ise degisir
    pick = best[0] if res[0][1] is None or best[1] > res[0][1] * 1.003 else 0
    say("c", "Kalibrasyon: " + " | ".join(f"{nm} {('HATALI' if v is None else '%.1f' % v)}" for nm, v in res) + f"  -> {res[pick][0]}")
    nm, fname, src, opts, tur, fn, pm = built[pick]
    return nm, fname, src, opts, tur, fn, pm
