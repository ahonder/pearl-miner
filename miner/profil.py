"""Nsight Compute ile cekirdek profili (HiveOS / Linux, root). Sisteme bir sey kurmaz: NVIDIA'nin resmi CUDA deposundan
nsight-compute .deb paketini indirip bir klasore acar.
Kullanim (pearlminer klasorunde):
  PYTHONPATH=lib:miner ./python/bin/python3 miner/profil.py indir            # madenci calisirken (~300 MB indirme)
  miner stop
  PYTHONPATH=lib:miner ./python/bin/python3 miner/profil.py olc --gpu 2      # nvidia-smi numarasi; ~1-3 dk
  miner start
  PYTHONPATH=lib:miner ./python/bin/python3 miner/profil.py ozet             # ozeti yeniden yazdir
Ic kullanim: profil.py calis [--aday ad]  (ncu altinda tek cekirdek cagrisi)"""
import csv, glob, io, os, re, shutil, subprocess, sys, urllib.request

REPO = "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2004/x86_64/"
SURUMLER = {"2025.2.1": "nsight-compute-2025.2.1_2025.2.1.3-1_amd64.deb", "2025.1.1": "nsight-compute-2025.1.1_2025.1.1.2-1_amd64.deb"}


def isdir():
    for d in ("/home/user", "/root", "/tmp"):
        if os.path.isdir(d):
            try:
                if shutil.disk_usage(d).free > 2.5e9:
                    return os.path.join(d, "pearlprof")
            except Exception:
                pass
    return "/tmp/pearlprof"


def surucu():
    try:
        v = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], capture_output=True, text=True, timeout=20).stdout.split()[0]
        return v, int(v.split(".")[0])
    except Exception:
        return "?", 0


def ncu_yolu(d):
    c = sorted(glob.glob(os.path.join(d, "ncu", "opt", "nvidia", "nsight-compute", "*", "ncu")))
    return c[-1] if c else None


def indir(args):
    d = isdir(); os.makedirs(d, exist_ok=True)
    v, maj = surucu()
    sur = args.surum or ("2025.2.1" if maj >= 575 else "2025.1.1")
    print("surucu %s -> Nsight Compute %s | klasor %s" % (v, sur, d), flush=True)
    if maj and maj < 570:
        print("UYARI: RTX 50 profili icin surucu >= 570 gerekir")
    deb = os.path.join(d, SURUMLER[sur])
    if not os.path.exists(deb) or os.path.getsize(deb) < 1e8:
        url = REPO + SURUMLER[sur]
        print("indiriliyor:", url, flush=True)
        try:
            with urllib.request.urlopen(url, timeout=60) as r, open(deb + ".part", "wb") as f:
                tot = int(r.headers.get("Content-Length", 0)); got = 0; last = -1
                while True:
                    b = r.read(1 << 20)
                    if not b:
                        break
                    f.write(b); got += len(b)
                    if tot and got * 10 // tot != last:
                        last = got * 10 // tot; print("  %%%d" % (last * 10), flush=True)
            os.replace(deb + ".part", deb)
        except Exception as e:
            print("python indirmesi basarisiz (%s), wget deneniyor" % e, flush=True)
            if subprocess.run(["wget", "-q", "-O", deb, url]).returncode != 0:
                sys.exit("indirme basarisiz")
    out = os.path.join(d, "ncu")
    shutil.rmtree(out, ignore_errors=True)
    if subprocess.run(["dpkg", "-x", deb, out]).returncode != 0:
        sys.exit("dpkg -x basarisiz")
    n = ncu_yolu(d)
    if not n:
        sys.exit("ncu bulunamadi")
    r = subprocess.run([n, "--version"], capture_output=True, text=True)
    print((r.stdout + r.stderr).strip().splitlines()[-1:] or ["?"], flush=True)
    print("HAZIR. Simdi: miner stop ; ... profil.py olc --gpu <numara> ; miner start")


def calis(args):
    import numpy as np
    import minicupy as cp
    import kernels_src as KS
    import calib
    from pearl_gpu import PearlGPU, words
    import k68
    cp.cuda.Device(0).use()
    cc = cp.cuda.Device().compute_capability
    cands = [c for c in KS.calib_candidates() if cc in c[5]]
    c = cands[0] if not args.aday else [x for x in cands if x[0] == args.aday][0]
    nm, fname, src, opts, tur, _ = c
    smem = k68.smem()
    fn = cp.build(fname, src, opts, smem)
    sms = cp.cuda.Device().attributes["MultiProcessorCount"]
    m, n, k = 128 * sms, 4 * 384, 4096
    d = calib._tables(PearlGPU(), m, n, k, np.random.default_rng(7))
    scr = cp.zeros(256 * 1024, dtype=cp.uint32)
    cnt = cp.zeros(1, dtype=cp.int32); fnd = cp.zeros(48, dtype=cp.int32)
    bnd = cp.zeros(8, dtype=cp.uint32)
    calib._launch(fn, smem, d, tur, m, n, k, bnd, cnt, fnd, 16, scr)
    cp.cuda.Device().synchronize()
    print("calis: %s (sm_%s) m=%d n=%d k=%d tamam" % (nm, cc, m, n, k), flush=True)


def olc(args):
    d = isdir(); n = ncu_yolu(d)
    if not n:
        sys.exit("once: profil.py indir")
    u = subprocess.run(["nvidia-smi", "-i", str(args.gpu), "--query-gpu=uuid,name", "--format=csv,noheader"], capture_output=True, text=True, timeout=20).stdout.strip()
    uuid, name = [x.strip() for x in u.split(",", 1)]
    print("GPU%d %s %s" % (args.gpu, name, uuid), flush=True)
    busy = subprocess.run(["nvidia-smi", "-i", str(args.gpu), "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
    if busy:
        print("UYARI: bu kartta calisan surec var (%s); olcum bozulur. 'miner stop' yapildi mi?" % busy.replace("\n", ","), flush=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=uuid)
    rep = os.path.join(d, "rapor")
    cmd = [n, "--target-processes", "all", "-k", "regex:^k[0-9]+[a-z]*$", "-c", "1", "--set", "full", "-f", "-o", rep,
           sys.executable, os.path.abspath(__file__), "calis"] + (["--aday", args.aday] if args.aday else [])
    print("ncu calisiyor (1-3 dk)...", flush=True)
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    tail = (r.stdout + r.stderr).strip().splitlines()
    print("\n".join(tail[-8:]), flush=True)
    if not os.path.exists(rep + ".ncu-rep"):
        if any("driver" in l.lower() for l in tail):
            print("Surucu uyumsuz olabilir: 'profil.py indir --surum 2025.1.1' ile tekrar deneyin")
        sys.exit("rapor olusmadi")
    ozet(args)


def _csv(n, rep, page, extra=()):
    r = subprocess.run([n, "--import", rep, "--page", page, "--csv"] + list(extra), capture_output=True, text=True)
    return list(csv.reader(io.StringIO(r.stdout)))


def _num(x):
    try:
        return float(x.replace(",", ""))
    except Exception:
        return None


def ozet(args):
    d = isdir(); n = ncu_yolu(d); rep = os.path.join(d, "rapor.ncu-rep")
    rows = _csv(n, rep, "raw")
    with open(os.path.join(d, "raw.csv"), "w") as f:
        csv.writer(f).writerows(rows)
    if len(rows) < 3:
        sys.exit("raw sayfasi okunamadi")
    hdr, unit, val = rows[0], rows[1], rows[2]
    M = {h: (v, u) for h, v, u in zip(hdr, val, unit)}
    def show(title, keys):
        print("== " + title)
        for k_ in keys:
            v, u = M[k_]
            print("  %-78s %s %s" % (k_[:78], v, u))
    print("=" * 100)
    show("genel", [k_ for k_ in ("Kernel Name", "Block Size", "Grid Size", "gpu__time_duration.sum", "sm__cycles_elapsed.avg.per_second",
                                 "sm__throughput.avg.pct_of_peak_sustained_elapsed", "smsp__issue_active.avg.pct_of_peak_sustained_active",
                                 "smsp__inst_executed.avg.per_cycle_active", "sm__warps_active.avg.per_cycle_active",
                                 "dram__throughput.avg.pct_of_peak_sustained_elapsed") if k_ in M])
    show("tensor / boru hatlari (% tepe)", sorted([k_ for k_ in M if ("pipe_tensor" in k_ or "pipe_alu" in k_ or "pipe_fma" in k_ or "pipe_lsu" in k_ or "pipe_shared" in k_ or "mio" in k_)
                                               and "pct_of_peak_sustained_active" in k_ and (_num(M[k_][0]) or 0) > 0.5], key=lambda x: -(_num(M[x][0]) or 0))[:14])
    st = [(re.search(r"issue_stalled_(\w+?)_per_", k_).group(1), _num(M[k_][0])) for k_ in M
          if re.match(r"smsp__average_warps?_issue_stalled_\w+_per_issue_active\.ratio$", k_) and _num(M[k_][0]) is not None]
    st.sort(key=lambda x: -x[1])
    tot = sum(v for _, v in st) or 1
    print("== bekleme sebepleri (verilen her komut basina bekleyen warp; buyukten kucuge)")
    for r_, v in st[:14]:
        print("  %-28s %7.3f  %5.1f%%" % (r_, v, 100 * v / tot))
    show("paylasilan bellek", [k_ for k_ in M if "bank_conflict" in k_ or ("shared" in k_ and "wavefronts" in k_)][:8])
    # komut bazinda (SASS) ornekleme
    src = _csv(n, rep, "source", ["--print-source", "sass"])
    with open(os.path.join(d, "source.csv"), "w") as f:
        csv.writer(f).writerows(src)
    hi = next((i for i, r_ in enumerate(src) if any("Source" == c or "Address" == c for c in r_)), None)
    if hi is None:
        print("(source sayfasi okunamadi)"); return
    H = src[hi]
    body = [r_ for r_ in src[hi + 1:] if len(r_) == len(H)]
    ci_src = H.index("Source") if "Source" in H else 1
    samp = [i for i, h in enumerate(H) if "Sampling" in h and "All" in h] or [i for i, h in enumerate(H) if "Sampl" in h]
    if not samp:
        print("(ornekleme sutunu yok) sutunlar:", H[:30]); return
    si = samp[0]
    nz = [r_ for r_ in body if (_num(r_[si]) or 0) > 0]
    tot = sum(_num(r_[si]) for r_ in nz) or 1
    print("== en cok bekleme orneklenen 18 komut (%s; toplam %d ornek, %d komut)" % (H[si], tot, len(body)))
    ai = H.index("Address") if "Address" in H else 0
    rc = [i for i, h in enumerate(H) if i != si and ("stall" in h.lower() or "Stall" in h) and "Sampling" not in h]
    for r_ in sorted(nz, key=lambda x: -_num(x[si]))[:18]:
        why = sorted([(H[i], _num(r_[i]) or 0) for i in rc], key=lambda x: -x[1])[:2]
        print("  %6s %5.1f%%  %-70s %s" % (r_[ai][-6:], 100 * _num(r_[si]) / tot, r_[ci_src][:70],
              " ".join("%s=%g" % (h[:18], v) for h, v in why if v > 0)))
    # opkod bazinda toplam
    agg = {}
    for r_ in nz:
        op = re.sub(r"^@!?U?P[T\d]\s+", "", r_[ci_src].strip()).split(" ")[0].split(".")[0]
        agg[op] = agg.get(op, 0) + _num(r_[si])
    print("== opkod bazinda ornek payi: " + "  ".join("%s %.1f%%" % (o, 100 * v / tot) for o, v in sorted(agg.items(), key=lambda x: -x[1])[:10]))
    print("source sutunlari (%d):" % len(H), " | ".join(h[:24] for h in H)[:400])
    print("dosyalar:", d)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("is_", choices=["indir", "olc", "ozet", "calis"])
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--aday", default=None)
    ap.add_argument("--surum", default=None, choices=sorted(SURUMLER))
    a = ap.parse_args()
    {"indir": indir, "olc": olc, "ozet": ozet, "calis": calis}[a.is_](a)


if __name__ == "__main__":
    main()
