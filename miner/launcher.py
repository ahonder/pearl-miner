"""Windows tek-exe giris noktasi.

pearlminer.exe [--gpus 0,1,..] <madenci argumanlari>
  --gpu verilmezse: her GPU icin kendini ayri bir surecte baslatir (coken yeniden baslar),
  dakikada bir renkli ozet tablosu basar.
  --gpu N verilirse: dogrudan o GPU'da madenciyi calistirir (alt surec modu).
"""
import os, subprocess, sys, tempfile, threading, time

STATS_DIR = os.path.join(tempfile.gettempdir(), "pearlminer")


def enable_ansi():
    if os.name != "nt":
        return
    try:
        import ctypes
        k = ctypes.windll.kernel32
        h = k.GetStdHandle(-11)
        m = ctypes.c_uint()
        if k.GetConsoleMode(h, ctypes.byref(m)):
            k.SetConsoleMode(h, m.value | 0x0004)
    except Exception:
        pass


def gpu_list():
    try:
        o = subprocess.run(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"], capture_output=True, text=True,
                           timeout=30).stdout.split()
        return [int(x) for x in o if x.strip().isdigit()]
    except Exception:
        return [0]


def self_cmd():
    if getattr(sys, "frozen", False):
        return [sys.executable]
    return [sys.executable, "-u", os.path.abspath(__file__)]


_plock = threading.Lock()


def out(line):
    with _plock:
        try:
            sys.stdout.write(line + "\n")
            sys.stdout.flush()
        except Exception:
            pass


def worker(g, args, stop):
    sf = os.path.join(STATS_DIR, "gpu%d.json" % g)
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    while not stop.is_set():
        p = None
        cmd = self_cmd() + ["--gpu", str(g), "--quiet", "--stats-file", sf] + args
        try:
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env)
            for raw in p.stdout:
                out("[GPU%d] %s" % (g, raw.decode("utf-8", "replace").rstrip()))
            p.wait()
        except Exception as e:
            out("[GPU%d] baslatilamadi: %s" % (g, e))
        if stop.is_set():
            break
        if p is not None and p.returncode == 3:
            out("[GPU%d] kart kullanilamiyor, 5 dk sonra tekrar denenecek" % g)
            stop.wait(300)
            continue
        out("[GPU%d] madenci durdu, 10 sn sonra yeniden baslatiliyor..." % g)
        stop.wait(10)


def multi(argv):
    gpus = None
    args = []
    i = 0
    while i < len(argv):
        if argv[i] == "--gpus" and i + 1 < len(argv):
            gpus = [int(x) for x in argv[i + 1].split(",") if x.strip()]
            i += 2
            continue
        args.append(argv[i])
        i += 1
    if gpus is None:
        gpus = gpu_list()
    os.makedirs(STATS_DIR, exist_ok=True)
    for f in os.listdir(STATS_DIR):
        if f.startswith("gpu") and f.endswith(".json"):
            try:
                os.remove(os.path.join(STATS_DIR, f))
            except OSError:
                pass
    out("Pearl Madenci | GPU'lar: %s" % ",".join(map(str, gpus)))
    stop = threading.Event()
    ths = [threading.Thread(target=worker, args=(g, args, stop), daemon=True) for g in gpus]
    for t in ths:
        t.start()
    import summary
    nxt = time.time() + 75
    try:
        while True:
            time.sleep(1)
            if time.time() >= nxt:
                nxt = time.time() + 60
                lines = summary.render(STATS_DIR)
                if lines:
                    out("\n".join(lines))
    except KeyboardInterrupt:
        stop.set()
        out("durduruluyor (OC ayarlari geri aliniyor)...")
        for t in ths:
            t.join(timeout=15)


def main():
    enable_ansi()
    argv = sys.argv[1:]
    if "--gpu" in argv:
        import pearl_miner
        pearl_miner.main(argv)
    else:
        multi(argv)


if __name__ == "__main__":
    main()
