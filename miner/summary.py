"""Tum GPU'larin ozet tablosu (h-run.sh dakikada bir cagirir). Kaynak: /tmp/pearlminer/gpu*.json"""
import glob, json, os, sys, time

C = {"r": "\033[91m", "g": "\033[92m", "y": "\033[93m", "c": "\033[96m", "B": "\033[94m", "w": "\033[97m", "d": "\033[90m", "b": "\033[1m", "0": "\033[0m"}


def col(s, *c):
    return "".join(C[x] for x in c) + s + C["0"]


def pad(s, w, right=False):
    return s.rjust(w) if right else s.ljust(w)


def fmt_diff(d):
    if not d:
        return "-"
    for u, v in (("P", 1e15), ("T", 1e12), ("G", 1e9), ("M", 1e6), ("K", 1e3)):
        if d >= v:
            x = d / v
            return (f"{x:.2f}" if x < 10 else f"{x:.1f}" if x < 100 else f"{x:.0f}") + u
    return f"{d:.0f}"


def render(D):
    out = []
    rows = []
    for p in glob.glob(os.path.join(D, "gpu*.json")):
        try:
            rows.append(json.load(open(p)))
        except Exception:
            pass
    rows.sort(key=lambda r: r.get("gpu", 0))
    if not rows:
        return
    now = time.time()
    tot = acc = rej = pw = 0.0
    AV = {"avg15": 0.0, "avg30": 0.0, "avg60": 0.0, "avg180": 0.0}
    live = 0
    lines = []
    W = [5, 13, 12, 7, 6, 7, 8, 11, 8, 8]
    hdr = ["GPU", "Model", "Hız", "Sıcak", "Fan", "Güç", "Verim", "Kabul/Red", "Havuz", "En iyi"]
    pdiffs = []
    for r in rows:
        name = (r.get("name") or "?").replace("NVIDIA ", "").replace("GeForce ", "")[:13]
        stale = now - r.get("ts", 0) > 180
        up = r.get("uptime", 0) or 0
        ths = r.get("ths") or 0.0
        t, f, p = r.get("temp"), r.get("fan"), r.get("power")
        a, j = int(r.get("acc") or 0), int(r.get("rej") or 0)
        acc += a; rej += j
        if stale:
            hz = col(pad("DURDU", W[2], True), "r", "b")
        elif up == 0:
            hz = col(pad("başlıyor", W[2], True), "d")
        else:
            hz = col(pad("%.1f TH/s" % ths, W[2], True), "g")
            tot += ths
            live += 1
            for kk in AV:
                v = r.get(kk)
                AV[kk] = None if (v is None or AV[kk] is None) else AV[kk] + v
            pw += p or 0
        ts = "-" if t is None else "%d°C" % t
        tc = ("r", "b") if (t or 0) >= 80 else ("y",) if (t or 0) >= 70 else ("w",)
        fs = "-" if f is None else "%d%%" % f
        fc = ("r", "b") if (f is not None and f == 0 and (t or 0) >= 50) else ("w",)
        ps = "-" if p is None else "%dW" % p
        eff = "-" if (not p or stale or up == 0 or not ths) else "%.2f" % (ths / p)
        ar = col("%d" % a, "g") + col("/", "d") + col("%d" % j, ("r" if j else "d"))
        arw = len("%d/%d" % (a, j))
        pdv, bdv = r.get("pdiff"), r.get("best")
        if pdv:
            pdiffs.append(pdv)
        dz = " " * max(1, W[7] - arw - 1) + pad(fmt_diff(pdv), W[8], True) + " " + col(pad(fmt_diff(bdv), W[9], True), "y")
        lines.append("  " + pad("GPU%d" % r.get("gpu", 0), W[0]) + " " + col(pad(name, W[1]), "c") + " " + hz + " " +
                     col(pad(ts, W[3], True), *tc) + " " + col(pad(fs, W[4], True), *fc) + " " + pad(ps, W[5], True) + " " +
                     pad(eff, W[6], True) + "   " + ar + dz)
    bar = "─" * 98
    eff_t = (" · %.2f TH/W" % (tot / pw)) if pw else ""
    out.append(col(bar, "d"))
    out.append("  " + col("PEARL MADENCİ", "c", "b") + col("  │  ", "d") + col("Toplam %.1f TH/s" % tot, "g", "b") +
          col("  │  ", "d") + "%dW%s" % (pw, eff_t) + col("  │  ", "d") + "Kabul " + col("%d" % acc, "g") + " / Red " +
          col("%d" % rej, "r" if rej else "d"))
    out.append(col("  " + " ".join(pad(h, w, i in (2, 3, 4, 5, 6, 8, 9)) for i, (h, w) in enumerate(zip(hdr, W))), "d"))
    for l in lines:
        out.append(l)
    av = lambda kk: "-" if (not live or AV[kk] is None) else "%.1f" % AV[kk]
    out.append(col(bar, "d"))
    out.append("  " + col("Ortalama toplam:  15dk %s  │  30dk %s  │  1sa %s  │  3sa %s  TH/s" %
                     (av("avg15"), av("avg30"), av("avg60"), av("avg180")), "B", "b"))
    return out


if __name__ == "__main__":
    for _l in render(sys.argv[1] if len(sys.argv) > 1 else "/tmp/pearlminer"):
        print(_l)
    sys.stdout.flush()
