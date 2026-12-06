"""Verim (TH/W) olcumu: her kart tipinde saat hizini kademe kademe kilitleyip gercek madenci cekirdeginin hizini ve kartin
cektigi gucu olcer. Sonunda kart tipi basina en iyi TH/W ve "hizdan en fazla %5 kayipla en iyi TH/W" noktalarini onerir.
Saatler bitince geri alinir: HiveOS'ta 'nvidia-oc' (kendi OC ayarini yeniden uygular), yoksa 'nvidia-smi -rgc'.
Kullanim (HiveOS, root, pearlminer klasorunde):
  miner stop
  PYTHONPATH=lib:miner ./python/bin/python3 miner/verim.py            # her kart tipinden bir kart (~2 dk / tip)
  miner start
Secenekler: --gpu 2,5 (belirli kartlar)  --adim 7 (kac kademe)  --sure 8 (kademe basina olcum saniyesi)"""
import argparse, os, shutil, subprocess, sys, threading, time


def smi(idx, fields):
    o = subprocess.run(["nvidia-smi", "-i", str(idx), "--query-gpu=" + fields, "--format=csv,noheader,nounits"],
                       capture_output=True, text=True, timeout=20).stdout.strip()
    return [x.strip() for x in o.split(",")]


def gpus():
    o = subprocess.run(["nvidia-smi", "--query-gpu=index,name", "--format=csv,noheader"], capture_output=True, text=True, timeout=20).stdout
    return [(int(l.split(",")[0]), l.split(",", 1)[1].strip()) for l in o.strip().splitlines() if l.strip()]


def lock(idx, mhz):
    if mhz is None:
        r = subprocess.run(["nvidia-smi", "-i", str(idx), "-rgc"], capture_output=True, text=True)
    else:
        r = subprocess.run(["nvidia-smi", "-i", str(idx), "-lgc", "%d,%d" % (mhz, mhz)], capture_output=True, text=True)
    return r.returncode == 0, (r.stdout + r.stderr).strip()


def one(args):
    """tek kart: temel (mevcut HiveOS ayari) + kilitli saat kademeleri"""
    import numpy as np
    import minicupy as cp
    import kernels_src as KS
    import calib, k68
    from pearl_gpu import PearlGPU
    g = int(args.gpu)
    name = smi(g, "name")[0]
    cidx = cp.device_by_pci(smi(g, "pci.bus_id")[0])
    if cidx is None:
        print("GPU%d CUDA tarafindan kullanilamiyor" % g); return
    cp.cuda.Device(cidx).use()
    cc = cp.cuda.Device().compute_capability
    c = [x for x in KS.calib_candidates() if cc in x[5]][0]
    nm, fname, src, opts, tur, _ = c
    smem = k68.smem()
    fn = cp.build(fname, src, opts, smem)
    sms = cp.cuda.Device().attributes["MultiProcessorCount"]
    m, n, k = 128 * sms, 4 * 384, 4096
    d = calib._tables(PearlGPU(), m, n, k, np.random.default_rng(3))
    scr = cp.zeros(256 * 1024, dtype=cp.uint32); cnt = cp.zeros(1, dtype=cp.int32); fnd = cp.zeros(16, dtype=cp.int32)
    bnd = cp.zeros(8, dtype=cp.uint32)
    go = lambda: calib._launch(fn, smem, d, tur, m, n, k, bnd, cnt, fnd, 16, scr)
    go(); cp.cuda.Device().synchronize()
    t0 = time.time(); go(); cp.cuda.Device().synchronize(); dt = max(time.time() - t0, 1e-5)
    batch = max(1, int(0.25 / dt))

    def measure(settle, secs):
        """settle saniye isindir, sonra secs saniye: TMAC/s, ort. W, ort. MHz, sicaklik"""
        end = time.time() + settle
        while time.time() < end:
            for _ in range(batch): go()
            cp.cuda.Device().synchronize()
        samp, stop = [], [False]
        def poll():
            while not stop[0]:
                try:
                    p, cl, t = smi(g, "power.draw,clocks.sm,temperature.gpu")
                    samp.append((float(p), float(cl), float(t)))
                except Exception:
                    pass
                time.sleep(0.4)
        th = threading.Thread(target=poll, daemon=True); th.start()
        e0 = cp.cuda.Event(); e1 = cp.cuda.Event(); e0.record(); it = 0
        end = time.time() + secs
        while time.time() < end:
            for _ in range(batch): go()
            it += batch
            cp.cuda.Device().synchronize()
        e1.record(); e1.synchronize(); stop[0] = True; th.join()
        ths = m * n * k * it / (cp.cuda.get_elapsed_time(e0, e1) * 1e-3) / 1e12
        if not samp:
            return ths, float("nan"), float("nan"), float("nan")
        return ths, sum(s[0] for s in samp) / len(samp), sum(s[1] for s in samp) / len(samp), max(s[2] for s in samp)

    print("=" * 78)
    print("GPU%d %s | cekirdek %s | guc limiti %s W" % (g, name, nm, smi(g, "power.limit")[0]), flush=True)
    print("  %-16s %8s %8s %7s %7s %6s %5s" % ("ayar", "MHz", "TH/s", "W", "TH/W", "hiz%", "C"), flush=True)
    rows = []
    try:
        lock(g, None) if args.sifirla else None
        ths, w, mhz, tc = measure(4, args.sure)
        rows.append(("mevcut (HiveOS)", None, ths, w, mhz, tc))
        base_ths, base_mhz = ths, mhz
        print("  %-16s %8.0f %8.1f %7.1f %7.3f %6.1f %5.0f" % ("mevcut (HiveOS)", mhz, ths, w, ths / w, 100.0, tc), flush=True)
        for i in range(1, args.adim + 1):
            f = int(round(base_mhz * (1 - 0.05 * i) / 15.0) * 15)
            ok, msg = lock(g, f)
            if not ok:
                print("  saat kilidi %d MHz basarisiz: %s" % (f, msg[:80]), flush=True); break
            ths, w, mhz, tc = measure(4, args.sure)
            rows.append(("kilit %d" % f, f, ths, w, mhz, tc))
            print("  %-16s %8.0f %8.1f %7.1f %7.3f %6.1f %5.0f" % ("kilit %d" % f, mhz, ths, w, ths / w, 100 * ths / base_ths, tc), flush=True)
    finally:
        lock(g, None)
    best = max(rows, key=lambda r: r[2] / r[3])
    ok95 = [r for r in rows if r[2] >= 0.95 * base_ths]
    bal = max(ok95, key=lambda r: r[2] / r[3])
    b0 = rows[0]
    for lab, r in (("EN IYI VERIM", best), ("DENGELI (<=%5 hiz kaybi)", bal)):
        print("  -> %-24s %-16s %.1f TH/s  %.0f W  %.3f TH/W  (hiz %+.1f%%, guc %+.1f%%)" % (
            lab, r[0], r[2], r[3], r[2] / r[3], 100 * (r[2] / b0[2] - 1), 100 * (r[3] / b0[3] - 1)), flush=True)
    print("SONUC|%s|%s|%s" % (name, bal[1] or 0, best[1] or 0), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", default="tipler")
    ap.add_argument("--adim", type=int, default=7)
    ap.add_argument("--sure", type=float, default=8.0)
    ap.add_argument("--sifirla", action="store_true", help="temel olcumden once saat kilidini kaldir")
    a = ap.parse_args()
    if a.gpu.isdigit():
        one(a); return
    if a.gpu == "tipler":
        seen, sel = set(), []
        for i, nm in gpus():
            if nm not in seen:
                seen.add(nm); sel.append(i)
    else:
        sel = [int(x) for x in a.gpu.split(",") if x.strip()]
    busy = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    if busy:
        print("UYARI: kartlarda calisan surec var; olcum bozulur. Once 'miner stop'.", flush=True)
    res = []
    try:
        for g in sel:
            r = subprocess.run([sys.executable, "-u", os.path.abspath(__file__), "--gpu", str(g), "--adim", str(a.adim), "--sure", str(a.sure)]
                               + (["--sifirla"] if a.sifirla else []), capture_output=True, text=True)
            out = r.stdout.splitlines()
            print("\n".join(l for l in out if not l.startswith("SONUC|")), flush=True)
            if r.returncode != 0:
                print("  HATA:", (r.stderr.strip().splitlines() or ["?"])[-1][:120], flush=True)
            res += [l.split("|")[1:] for l in out if l.startswith("SONUC|")]
    finally:
        if shutil.which("nvidia-oc"):
            print("HiveOS OC ayarlari geri yukleniyor (nvidia-oc)...", flush=True)
            subprocess.run(["nvidia-oc"], capture_output=True, text=True, timeout=300)
        else:
            for g, _ in gpus():
                lock(g, None)
    if res:
        print("=" * 78)
        print("HiveOS OC onerisi (Core Clock alanina 500'den buyuk deger = saat kilidi):")
        for nm, bal, best in res:
            print("  %-28s dengeli: %s MHz   en iyi verim: %s MHz" % (nm, bal if bal != "0" else "mevcut", best if best != "0" else "mevcut"))


if __name__ == "__main__":
    main()
