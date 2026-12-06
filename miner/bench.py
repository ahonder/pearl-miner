"""Cekirdek test araci: her varyanti dogruluk kontroluyle olcer, kartin tensor tavanini gosterir.
Kullanim (HiveOS):  miner stop
                    cd /hive/miners/custom/pearlminer && PYTHONPATH=lib:miner ./python/bin/python3 miner/bench.py --gpu 0,1,2
                    miner start
--gpu: nvidia-smi numaralari (virgulle) ya da 'tipler' (her kart modelinden bir tane)."""
import argparse, os, subprocess, sys, threading, time
import numpy as np


def smi_query(idx, fields):
    o = subprocess.run(["nvidia-smi", "-i", str(idx), "--query-gpu=" + fields, "--format=csv,noheader,nounits"],
                       capture_output=True, text=True, timeout=20).stdout.strip()
    return [x.strip() for x in o.split(",")]


def gpu_table():
    o = subprocess.run(["nvidia-smi", "--query-gpu=index,name", "--format=csv,noheader"], capture_output=True, text=True, timeout=20).stdout
    return [(int(l.split(",")[0]), l.split(",", 1)[1].strip()) for l in o.strip().splitlines() if l.strip()]


def main_multi(args):
    if args.gpu == "tipler":
        seen, gpus = set(), []
        for i, nm in gpu_table():
            if nm not in seen:
                seen.add(nm); gpus.append(i)
    else:
        gpus = [int(x) for x in args.gpu.split(",") if x.strip()]
    for g in gpus:
        cmd = [sys.executable, "-u", os.path.abspath(__file__), "--gpu", str(g), "--secs", str(args.secs), "--k", str(args.k)] + (["--no-check"] if args.no_check else []) + (["--mikro"] if args.mikro else [])
        subprocess.run(cmd)


def main_mikro(args):
    """SMSP basina 2 warp ile MMA + ek komut mikro olcumu (her kart tipi icin)."""
    import minicupy as cp
    import kernels_src as KS
    g = int(args.gpu)
    cidx = cp.device_by_pci(smi_query(g, "pci.bus_id")[0])
    if cidx is None:
        print("GPU%d CUDA tarafindan kullanilamiyor" % g); return
    cp.cuda.Device(cidx).use()
    sms = cp.cuda.Device(cidx).attributes["MultiProcessorCount"]
    print("=" * 78)
    print("MIKRO GPU%d %s | SM %d, blok/SM 1, warp/SMSP 2" % (g, smi_query(g, "name")[0], sms), flush=True)
    outb = cp.zeros(1, dtype=cp.int32)
    for nm, op, nx in KS.MICRO_VARIANTS:
        f = cp.RawModule(code=KS.MICRO, options=KS.micro_opts(op, nx)).get_function("micro")
        it = 2000
        go = lambda: f((sms,), (256,), (outb, np.int32(it), np.uint32(12345)))
        macs = sms * 8 * it * 16 * 4096
        go(); cp.cuda.Device().synchronize()
        t0 = time.time(); go(); cp.cuda.Device().synchronize(); dt = max(time.time() - t0, 1e-4)
        n = max(3, int(args.secs / dt))
        res = {}
        th = threading.Thread(target=lambda: res.setdefault("c", (time.sleep(args.secs * 0.5), smi_query(g, "clocks.sm"))[1]))
        th.start()
        e0 = cp.cuda.Event(); e1 = cp.cuda.Event(); e0.record()
        for _ in range(n): go()
        e1.record(); e1.synchronize(); th.join()
        tm = macs * n / (cp.cuda.get_elapsed_time(e0, e1) * 1e-3) / 1e12
        clk = float(res["c"][0])
        peak = sms * 1024 * clk * 1e6 / 1e12
        print("  %-14s %7.1f TMAC/s %6.1f%%  %s MHz" % (nm, tm, tm / peak * 100, res["c"][0]), flush=True)


def main_one(args):
    import minicupy as cp
    import kernels_src as KS
    import k68, k77, k79
    from pearl_gpu import PearlGPU, words
    import pearl_ref as R
    from blake3 import blake3
    g = int(args.gpu)
    if args.only is None:
        # her varyant ayri surecte: biri coker ise digerleri yine olculur
        print("=" * 78)
        print("GPU%d %s | %s" % (g, smi_query(g, "name")[0], " ".join(smi_query(g, "clocks.sm,clocks.mem,power.limit"))), flush=True)
        print("  %-22s %8s %7s %6s %6s %s" % ("varyant", "TMAC/s", "%tepe", "MHz", "W", "dogru"), flush=True)
        names = ["saf MMA (tavan)"] + [v[0] for v in KS.bench_variants()]
        for j in range(-1, len(names) - 1):
            r = subprocess.run([sys.executable, "-u", os.path.abspath(__file__), "--gpu", str(g), "--secs", str(args.secs), "--k", str(args.k), "--only", str(j)]
                               + (["--no-check"] if args.no_check else []), capture_output=True, text=True)
            out = [l for l in r.stdout.splitlines() if l.startswith("  ")]
            if r.returncode != 0 or not out:
                err = (r.stderr.strip().splitlines() or ["?"])[-1]
                print("  %-22s COKTU: %s" % (names[j + 1], err[:90]), flush=True)
            else:
                print("\n".join(out), flush=True)
        return
    bus = smi_query(g, "pci.bus_id")[0]
    cidx = cp.device_by_pci(bus)
    if cidx is None:
        print("GPU%d CUDA tarafindan kullanilamiyor" % g); return
    cp.cuda.Device(cidx).use()
    name = smi_query(g, "name")[0]
    sms = cp.cuda.Device(cidx).attributes["MultiProcessorCount"]
    gpu = PearlGPU()
    TB = cp.RawModule(code=k68.TABLES); bA = TB.get_function("build_alK"); bB = TB.get_function("build_bK"); bI = TB.get_function("build_idx")
    import k90
    import k94, k95
    import k100
    SMX = {"k100": k100.smem(5), "k74": k68.smem(), "k81": k68.smem(), "k75": k68.smem(), "k76": k68.smem(), "k78": k68.smem() + 512, "k82": k68.smem(), "k85": k68.smem(), "k86": k68.smem(), "k84": k68.smem(), "k89": k68.smem(), "k99": k68.smem(), "k98": k68.smem(), "k97": k68.smem(), "k96": k68.smem(), "k95": k95.smem(), "k94": k94.smem(), "k93": k68.smem(), "k92": k68.smem(), "k91": k90.smem(), "k90": k90.smem(), "k68": k68.smem(), "k80": k68.smem(), "k83": k68.smem(), "k87": k68.smem(), "k77": k77.smem(), "k79": k79.smem()}
    V = []
    PREP = [None]
    for j, (nm, fn, src, opt, tur) in enumerate(KS.bench_variants()):
        if j != args.only:
            continue
        try:
            V.append((nm, fn, cp.build(fn, src, opt, SMX[fn]), tur, SMX[fn]))
            if "bf" in tur:
                PREP[0] = cp.build("k95_bprep", src, opt, 49152)
        except Exception as e:
            print("  %-22s yuklenemedi (bu kart icin yok)" % nm)
    rng = np.random.default_rng(3)

    def setup(m, n, k):
        ca = cp.asarray(rng.integers(0, 2 ** 32, 8, dtype=np.uint64).astype(np.uint32)); cb = cp.asarray(rng.integers(0, 2 ** 32, 8, dtype=np.uint64).astype(np.uint32))
        sA = cp.asarray(words(R.SEED_A)); sB = cp.asarray(words(R.SEED_B))
        al = cp.empty(m * 128, dtype=cp.int8); bal = cp.empty(n * 128, dtype=cp.int8)
        f = cp.empty(k, dtype=cp.int32); s = cp.empty(k, dtype=cp.int32); bf = cp.empty(k, dtype=cp.int32); bs = cp.empty(k, dtype=cp.int32)
        gpu.uniform(ca, sA, m, al); gpu.perm(ca, sA, k, f, s); gpu.uniform(cb, sB, n, bal); gpu.perm(cb, sB, k, bf, bs)
        alK = cp.zeros(m * 128, dtype=cp.uint8); bK = cp.zeros(n * 128, dtype=cp.uint8)
        fsA = cp.zeros(k + 1024, dtype=cp.uint32); fsB = cp.zeros(k + 1024, dtype=cp.uint32)
        bA(((m * 128 + 255) // 256,), (256,), (al, alK, np.int32(m))); bB(((n * 128 + 255) // 256,), (256,), (bal, bK, np.int32(n)))
        alK8 = cp.zeros(m * 128, dtype=cp.uint8); bK8 = cp.zeros(n * 128, dtype=cp.uint8)
        try:
            import k85 as _k85
            T8 = cp.RawModule(code=_k85.TABLES8)
            T8.get_function("build_alK8")(((m * 128 + 255) // 256,), (256,), (al, alK8, np.int32(m)))
            T8.get_function("build_bK8")(((n * 128 + 255) // 256,), (256,), (bal, bK8, np.int32(n)))
        except Exception:
            pass
        bI(((k + 255) // 256,), (256,), (f, s, fsA, bf, bs, fsB, np.int32(k), np.int32(1)))
        K32 = k // 32
        fa, fb = cp.asnumpy(fsA), cp.asnumpy(fsB)
        fsA4 = cp.asarray(np.ascontiguousarray(fa[32:32 + K32 * 32].reshape(K32 // 4, 4, 32).transpose(0, 2, 1)))
        fsB4 = cp.asarray(np.ascontiguousarray(fb[32:32 + K32 * 32].reshape(K32 // 4, 4, 32).transpose(0, 2, 1)))
        bF = bK
        if PREP[0] is not None:
            nch = (K32 + 31) // 32
            bF = cp.zeros((n // 384) * K32 * 768 * 4, dtype=cp.uint32)
            PREP[0](((n // 384) * nch,), (256,), (bK, fsB, bF, np.int32(n), np.int32(k)), shared_mem=49152)
        nonce = rng.integers(-32, 32, 8).astype(np.int8)
        nb = cp.asarray((nonce.astype(np.int16) - 63).astype(np.int8))
        cp.cuda.Device().synchronize()
        Ap = Bp = None
        if any("g" in x[3] for x in V):   # k100: A'/B' onceden hazir (karo duzeni)
            PM100 = cp.RawModule(code=k100.PREP)
            Ap = cp.zeros(m * k // 4, dtype=cp.uint32); Bp = cp.zeros(n * k // 4, dtype=cp.uint32)
            PM100.get_function("prep_B")(((n * k // 4 + 255) // 256,), (256,), (bal, bf, bs, Bp, np.int32(n), np.int32(k)))
            PM100.get_function("prep_A")(((m * k // 4 + 255) // 256,), (256,), (al, f, s, nb, Ap, np.int32(m), np.int32(k)))
            cp.cuda.Device().synchronize()
        return dict(alK8=alK8, bK8=bK8, ca=ca, al=al, bal=bal, f=f, s=s, bf=bf, bs=bs, alK=alK, bK=bK, bF=bF, fsA=fsA, fsB=fsB, fsA4=fsA4, fsB4=fsB4, nb=nb, nonce=nonce, Ap=Ap, Bp=Bp)

    scr = cp.zeros(256 * 16384, dtype=cp.uint32)
    ringbuf = cp.zeros(max(sms, 1) * 4096, dtype=cp.uint32)

    def prof_report(nm, clk):
        e = cp.asnumpy(scr[:200000]).reshape(-1, 8).astype(np.int64)
        e = e[(e[:, 0] != 0) | (e[:, 1] != 0)]
        if len(e) == 0:
            print("    PROF: kayit yok"); return
        g0 = e[:, 0] + (e[:, 1] << 32); g1 = e[:, 2] + (e[:, 3] << 32)
        mhz = float(clk) if clk else 1000.0
        print("    PROF %s: karo %d | basla->yukleme bitti %.0f | ana dongu %.0f | epilog %.0f dongu (ort)" % (
            nm, len(e), e[:, 5].mean(), e[:, 6].mean(), e[:, 7].mean()), flush=True)
        gaps = []; spans = []; busy = []
        for smid in np.unique(e[:, 4]):
            ix = np.where(e[:, 4] == smid)[0]; o = ix[np.argsort(g0[ix])]
            if len(o) > 1:
                gaps += list((g0[o[1:]] - g1[o[:-1]]) * mhz / 1000.0)
            spans.append((g1[o].max() - g0[o].min()) * mhz / 1000.0); busy.append(((g1[o] - g0[o]).sum()) * mhz / 1000.0)
        gaps = np.array(gaps) if gaps else np.zeros(1)
        t_all = (g1.max() - g0.min()) * mhz / 1000.0
        print("    PROF %s: SM sayisi %d | karo arasi bosluk ort %.0f max %.0f dongu | SM dolu orani %.1f%% | en uzun SM %.0f / toplam %.0f dongu" % (
            nm, len(spans), gaps.mean(), gaps.max(), 100.0 * sum(busy) / (len(spans) * t_all), max(spans), t_all), flush=True)

    def launch(kk, tur, smx, d, m, n, k, bound, cnt, fnd, maxf):
        if "g" in tur:
            kk((m // 128 * (n // 384),), (256,), (d["Ap"], d["Bp"], scr, d["ca"], bound, cnt, fnd, np.int32(maxf), np.int32(m), np.int32(n), np.int32(k)), shared_mem=smx)
            return
        a = (d["alK8"] if "8" in tur else d["alK"], d["bF"] if "bf" in tur else (d["bK8"] if "8" in tur else d["bK"]), d["fsA"], d["fsB"], d["nb"], scr, d["ca"], bound, cnt, fnd,
             np.int32(maxf), np.int32(m), np.int32(n), np.int32(k))
        if tur == "f4":
            a = a + (d["fsA4"], d["fsB4"])
        if tur.startswith("p"):
            tiles = m // 128 * (n // 384)
            G = 1 if m == 256 else min(sms, tiles)
            kk((G,), (256,), a + (ringbuf,), shared_mem=smx)
            return
        kk((m // 128 * (n // 384),), (256,), a, shared_mem=smx)

    # ---- dogruluk (kucuk boyut, numpy referans)
    if not args.no_check and V and V[0][3] != "x":
        m, n, k = 256, 768, args.k
        d = setup(m, n, k)
        import pickle
        cache = ("/tmp/pearl_bench_ref%d.pkl" % k) if os.name != "nt" else os.path.join(os.environ.get("TEMP", "."), "pearl_bench_ref%d.pkl" % k)
        bound_int = 2 ** 254
        try:
            exp = pickle.load(open(cache, "rb"))
        except Exception:
            al = cp.asnumpy(d["al"]).reshape(m, 128).astype(np.int64); bal = cp.asnumpy(d["bal"]).reshape(n, 128).astype(np.int64)
            f, s, bf, bs = [cp.asnumpy(d[x]) for x in ("f", "s", "bf", "bs")]
            ap = 63 + al[:, f] - al[:, s]; ap[0, :8] = d["nonce"].astype(np.int64) + (al[0, f[:8]] - al[0, s[:8]])
            bp = 63 + bal[:, bf] - bal[:, bs]
            C = np.zeros((m, n), dtype=np.int64)
            ring = np.zeros((m // 128 * 8, n // 384 * 32, 16), dtype=np.uint32)
            rows = np.arange(16) * 8; cols = np.array(k68.COLS)
            for st in range(k // 128):
                C += ap[:, st * 128:(st + 1) * 128] @ bp[:, st * 128:(st + 1) * 128].T
                Cu = (C & 0xffffffff).astype(np.uint64).astype(np.uint32)
                for ti in range(m // 128 * 8):
                    rr = (ti // 8) * 128 + (ti % 8) + rows
                    for tj in range(n // 384 * 32):
                        cc = (tj // 32) * 384 + ((tj // 4) % 8) * 16 + (tj % 4) * 2 + cols
                        x_ = np.bitwise_xor.reduce(Cu[np.ix_(rr, cc)].reshape(-1)); o_ = ring[ti, tj, st % 16]
                        ring[ti, tj, st % 16] = ((o_ << np.uint32(13)) | (o_ >> np.uint32(19))) ^ x_
            key = cp.asnumpy(d["ca"]).astype("<u4").tobytes()
            bound_int = 2 ** 254
            exp = set()
            for ti in range(ring.shape[0]):
                for tj in range(ring.shape[1]):
                    if int.from_bytes(blake3(ring[ti, tj].astype("<u4").tobytes(), key=key).digest(), "little") <= bound_int:
                        exp.add((ti, tj))
            try:
                pickle.dump(exp, open(cache, "wb"))
            except Exception:
                pass
        bw = cp.asarray(words(bound_int.to_bytes(32, "little")))
        okmap = {}
        for nm, fn, kk, tur, smx in V:
            if "x" in tur:
                continue
            cnt = cp.zeros(1, dtype=cp.int32); fnd = cp.zeros(300000, dtype=cp.int32)
            launch(kk, tur, smx, d, m, n, k, bw, cnt, fnd, 100000); cp.cuda.Device().synchronize()
            c = int(cp.asnumpy(cnt)[0]); got = set(); nbi = m // 128
            for t in cp.asnumpy(fnd)[:c].tolist():
                slot, lane = t >> 5, t & 31; warp = slot % 8; blk = slot // 8
                bj, bi = blk // nbi, blk % nbi
                got.add((bi * 8 + (lane >> 2), (bj * 8 + warp) * 4 + (lane & 3)))
            okmap[nm] = got == exp
        del d
    # ---- hiz
    m, k = 8192, args.k
    try:
        import pearl_miner as PM
        n = PM.auto_n(sms, m)
    except Exception:
        n = 7680
    d = setup(m, n, k)
    bw2 = cp.asarray(words((2 ** 120).to_bytes(32, "little"))); cnt = cp.zeros(1, dtype=cp.int32); fnd = cp.zeros(192, dtype=cp.int32)

    def clocked(fn):
        res = {}
        th = threading.Thread(target=lambda: res.setdefault("c", (time.sleep(args.secs * 0.5), smi_query(g, "clocks.sm,power.draw"))[1]))
        th.start(); r = fn(); th.join()
        return r, res["c"]

    def run(go, macs, it):
        for _ in range(3): go()
        cp.cuda.Device().synchronize()
        e0 = cp.cuda.Event(); e1 = cp.cuda.Event(); e0.record()
        for _ in range(it): go()
        e1.record(); e1.synchronize()
        return macs * it / (cp.cuda.get_elapsed_time(e0, e1) * 1e-3) / 1e12

    if args.only != -1:
        pm_ = None
    # tavan: saf MMA
    pm_ = cp.RawModule(code=KS.PURE_MMA).get_function("pure_mma") if args.only == -1 else None
    outb = cp.zeros(1, dtype=cp.int32)
    it_ = 4000
    gm = lambda: pm_((sms * 4,), (256,), (outb, np.int32(it_)))
    macs = sms * 4 * 8 * it_ * 8 * 16 * 8 * 32
    if pm_ is not None:
        t0 = time.time(); gm(); cp.cuda.Device().synchronize(); dt = max(time.time() - t0, 1e-4)
        th, (clk, pw) = clocked(lambda: run(gm, macs, max(3, int(args.secs / dt))))
        peak = sms * 1024 * float(clk) * 1e6 / 1e12
        print("  %-22s %8.1f %6.1f%% %6s %6s %s" % ("saf MMA (tavan)", th, th / peak * 100, clk, pw, "-"), flush=True)
    for nm, fn, kk, tur, smx in V:
        go = lambda kk=kk, tur=tur, smx=smx: launch(kk, tur, smx, d, m, n, k, bw2, cnt, fnd, 64)
        t0 = time.time(); go(); cp.cuda.Device().synchronize(); dt = max(time.time() - t0, 1e-4)
        th, (clk, pw) = clocked(lambda: run(go, m * n * k, max(5, int(args.secs / dt))))
        peak = sms * 1024 * float(clk) * 1e6 / 1e12
        ok = "-" if "x" in tur or args.no_check else ("EVET" if okmap.get(nm) else "HAYIR")
        print("  %-22s %8.1f %6.1f%% %6s %6s %s" % (nm, th, th / peak * 100, clk, pw, ok), flush=True)
        if tur.endswith("P"):
            scr.fill(0); go(); go(); cp.cuda.Device().synchronize()
            prof_report(nm, clk)
        if "T" in tur:
            scr.fill(0); go(); cp.cuda.Device().synchronize()
            nb_ = m // 128 * (n // 384)
            t = cp.asnumpy(scr[:nb_ * 128]).astype(np.float64).reshape(nb_, 8, 16)
            K32_ = k // 32
            cnt = {0: nb_ * (K32_ - K32_ // 4), 8: nb_ * (K32_ // 4)}
            lab = ["p0h0", "p0h1", "p1h0", "p1h1", "p2h0", "bar", "p2h1+son"]
            for off, nm2 in ((0, "hashsiz adim"), (8, "hash adimi")):
                per_w = t[:, :, off:off + 7].sum(axis=0) / (cnt[off] / 1.0)     # (8 warp, 7)
                avg = per_w.mean(axis=0); tot = avg.sum()
                print("    ZAMAN %s (warp basina ort. dongu; ideal yarim-adim 256, adim 1536): %s | toplam %.0f" % (
                    nm2, " ".join("%s=%.0f" % (lab[i], avg[i]) for i in range(7)), tot), flush=True)
                print("      warp toplam min/max: %.0f / %.0f" % (per_w.sum(axis=1).min(), per_w.sum(axis=1).max()), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", default="tipler")
    ap.add_argument("--secs", type=float, default=4.0)
    ap.add_argument("--no-check", action="store_true")
    ap.add_argument("--only", type=int, default=None)
    ap.add_argument("--k", type=int, default=2048, help="ortak boyut (k); 2048'in kati")
    ap.add_argument("--mikro", action="store_true", help="MMA + ek komut maliyeti mikro olcumu")
    a = ap.parse_args()
    if a.gpu.isdigit() and a.mikro:
        main_mikro(a)
    elif a.gpu.isdigit():
        main_one(a)
    else:
        main_multi(a)
