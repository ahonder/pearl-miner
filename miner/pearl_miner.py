"""Pearl GPU madencisi (Ahmet). Gateway'e JSON-RPC ile baglanir, isi alir, GPU'da arar, kaniti yollar.
Kullanim: python pearl_miner.py --port 8337 --seconds 0 [--m 8192 --n 7680 --k 16384]"""
import argparse, base64, json, os, random, socket, sys, threading, time, queue
import warnings
warnings.filterwarnings("ignore", message="CUDA path could not be detected")
import numpy as np
import minicupy as cp
from blake3 import blake3
import pearl_mining as pm
import pearl_ref as R
import minicupy as G
import kernels_src as KS
import k68 as k31
import pearl_gpu as PG
def make_config128(k):
    # hash karosu 16 satir x 12 sutun = 192 eleman (k65 serit karosu; hedef eleman sayisiyla orantili)
    rows = pm.PeriodicPattern.from_list([8 * i for i in range(16)])
    cols = pm.PeriodicPattern.from_list(list(k31.COLS))
    cfg = pm.MiningConfiguration(common_dim=k, rank=R.RANK, mma_type=pm.MMAType.Int7xInt7ToInt32, rows_pattern=rows, cols_pattern=cols, moe=None)
    return cfg, rows, cols
FILL = 63   # A = B = 63 sabit matris (int7 gecerli); fark uretimi tek IADD3
from pearl_gpu import PearlGPU, words, nonce_bytes
import merkle_fast as MF

BATCH = 256              # en buyuk tur boyu (tamponlar buna gore); asil tur boyu self.B, ~1.5 sn'ye ayarlanir
B_HEDEF = 1.5            # bir turun hedef suresi (sn): yeni is, en fazla bir tur sonra baslar -> bayat is azalir
MAXF = 32
DIFF1 = 0xFFFF << 208     # havuz zorlugu = DIFF1 / hedef (Kryptex is kimligindeki sayi ile ayni olcek)


def fmt_diff(d):
    """Zorlugu okunur yaz: 2.10M, 15.3G ..."""
    if d is None:
        return "-"
    for u, v in (("P", 1e15), ("T", 1e12), ("G", 1e9), ("M", 1e6), ("K", 1e3)):
        if d >= v:
            x = d / v
            return (f"{x:.2f}" if x < 10 else f"{x:.1f}" if x < 100 else f"{x:.0f}") + u
    return f"{d:.0f}"


import gzip, ssl
import sys, subprocess, datetime

try:
    import colorama
    colorama.just_fix_windows_console()
except Exception:
    pass
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def _tr_ok():
    try:
        "Paylaşım".encode(sys.stdout.encoding or "ascii")
        return True
    except Exception:
        return False


TR = _tr_ok()
SHARE_WORD = "Paylaşım" if TR else "Paylasim"
def T(tr, asc):
    return tr if TR else asc


HIZ = "Hız" if TR else "Hiz"
REDW = "REDDEDİLDİ" if TR else "REDDEDILDI"
C = {"g": "\033[92m", "r": "\033[91m", "y": "\033[93m", "c": "\033[96m", "d": "\033[90m", "w": "\033[97m", "0": "\033[0m"}


def say(color, msg):
    print(f"{C['d']}[{datetime.datetime.now().strftime('%H:%M:%S')}]{C['0']} {C[color]}{msg}{C['0']}", flush=True)


GPU_INDEX = 0
PCI_BUS = None
GPU_NAME = None
from gpu_tune import read_offsets
_Q = ["temperature.gpu", "temperature.memory", "power.draw", "power.limit", "clocks.sm", "clocks.mem",
      "clocks.max.sm", "clocks.max.mem", "fan.speed"]


def gpu_query():
    """nvidia-smi'den sayisal degerler; okunamayan alan None."""
    try:
        o = subprocess.run(["nvidia-smi", "-i", str(GPU_INDEX), "--query-gpu=" + ",".join(_Q), "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=5).stdout.strip().splitlines()[0].split(",")
        d = {}
        for k_, v in zip(_Q, o):
            try:
                d[k_] = float(v.strip())
            except ValueError:
                d[k_] = None
        return d
    except Exception:
        return None


def gpu_stats(d=None):
    d = d or gpu_query()
    if not d:
        return "-"
    f = lambda k_, fmt="%.0f": (fmt % d[k_]) if d.get(k_) is not None else "-"
    return f"{f('temperature.gpu')}C {f('power.draw')}W {f('clocks.sm')}MHz fan %{f('fan.speed')}"


def avg(vals):
    v = [x for x in vals if x is not None]
    return sum(v) / len(v) if v else None


def fmt_time(sec):
    sec = int(sec)
    return f"{sec // 3600:02d}:{sec % 3600 // 60:02d}:{sec % 60:02d}"



STATS_FILE = None
QUIET = False
PROF = os.environ.get("PEARL_PROF")


def write_stats(**kw):
    """HiveOS vb. icin durum dosyasi (atomik yazim)."""
    if not STATS_FILE:
        return
    try:
        kw["ts"] = time.time()
        tmp = STATS_FILE + ".tmp"
        with open(tmp, "w") as f:
            json.dump(kw, f)
        os.replace(tmp, STATS_FILE)
    except Exception:
        pass


def auto_n(sms, m=8192):
    """Blok sayisi (m/128 * n/384) SM sayisinin tam katina en yakin olacak n (1 blok/SM)."""
    bi = max(1, m // 128)
    best = None
    for nbj in range(16, 29):
        b = bi * nbj
        eff = b / (sms * -(-b // sms))
        key = (round(eff, 3), -abs(nbj - 20))
        if best is None or key > best[0]:
            best = (key, nbj)
    return best[1] * 384


def parse_pool(url):
    """stratum+tcp://host:port | stratum+ssl://host:port | stratum+tls://.. | host:port -> (host, port, tls)"""
    u = url.strip()
    tls = False
    if "://" in u:
        sch, u = u.split("://", 1)
        tls = any(x in sch.lower() for x in ("ssl", "tls"))
    u = u.split("/", 1)[0]
    if ":" not in u:
        raise ValueError("havuz adresinde port yok: " + url)
    host, port = u.rsplit(":", 1)
    return host, int(port), tls


APP_NAME = "Pearl Madenci"
APP_VERSION = "1.2"
DEV_WALLET = "prl1p89rwr37f04p897jkf66csx2x8mh9ed64gkye6dall3m4suy8h9aszgr7dq"


def bits_up(target):
    size = (target.bit_length() + 7) // 8
    mant = (target >> (8 * (size - 3))) + 1
    if mant >= 0x800000:
        mant >>= 8; size += 1
    return (size << 24) | mant


class Job:
    def __init__(self, hdr_bytes, target, cert, job_id, pool):
        self.hdr_bytes, self.target, self.cert, self.job_id, self.pool = hdr_bytes, target, cert, job_id, pool

    def same(self, o):
        return o is not None and self.hdr_bytes == o.hdr_bytes and self.target == o.target and self.pool is o.pool and self.job_id == o.job_id


class Stratum:
    """Kryptex'in Suprnova-benzeri JSON-satir Stratum lehcesi (subscribe yok, params nesne)."""

    def __init__(self, name, host, port, wallet, worker, tls=False, password=None, active=True):
        self.name, self.host, self.port, self.tls = name, host, port, tls
        self.active = active          # False: baglanti yalnizca start() ile acilir (dev fee: pencere oncesi)
        self.login = f"{wallet}.{worker}"
        self.worker, self.password = worker, password
        self.job = None
        self.gzip = False
        self.accepted = 0
        self.rejected = 0
        self.jobs = 0
        self.events = []
        self.pending = {}          # id -> (gonderim zamani, pay zorlugu)
        self.diff = None           # havuzun su anki is zorlugu
        self.job_t = None          # son is (notify) zamani
        self.id = 10
        self.sock = None
        self.lock = threading.Lock()
        self.stop = False
        threading.Thread(target=self._loop, daemon=True).start()

    def start(self):
        self.active = True

    def close(self):
        """Baglantiyi kapat ve yeniden kurma (start() ile tekrar acilir)."""
        self.active = False
        s = self.sock
        if s is not None:
            try:
                s.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass

    def _send(self, obj):
        with self.lock:
            self.sock.sendall((json.dumps(obj) + "\n").encode())

    def _loop(self):
        delay = 1
        while not self.stop:
            if not self.active:
                self.job = None
                time.sleep(0.5); delay = 1; continue
            try:
                s = socket.create_connection((self.host, self.port), timeout=30)
                if self.tls:
                    s = ssl.create_default_context().wrap_socket(s, server_hostname=self.host)
                # Havuz yeni blok yoksa dakikalarca sessiz kalabiliyor (rig logu: 120 sn'de hepsi TimeoutError ile kopuyordu;
                # her kopma yeni oturum = vardiff sifirlanir, bekleyen pay yanitlari kaybolur, is yeniden kurulur).
                # Olu baglantiyi TCP keepalive yakalar; okuma zaman asimi 300 sn.
                try:
                    s.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
                    for _o, _v in (("TCP_KEEPIDLE", 60), ("TCP_KEEPINTVL", 15), ("TCP_KEEPCNT", 4)):
                        if hasattr(socket, _o):
                            s.setsockopt(socket.IPPROTO_TCP, getattr(socket, _o), _v)
                except OSError:
                    pass
                s.settimeout(120)     # 1.72-1.74'te 300 sn idi; o surumlerden beri bayat pay artti -> eski degere donuldu
                self.sock = s
                params = {"wallet": self.login, "worker": self.worker, "agent": f"{APP_NAME}/{APP_VERSION}", "type": "v2"}
                if self.password:
                    params["pass"] = self.password
                self._send({"id": 1, "method": "mining.authorize", "params": params})
                buf = b""
                while not self.stop and self.active:
                    d = s.recv(65536)
                    if not d:
                        raise ConnectionError("pool baglantiyi kapatti")
                    buf += d
                    while b"\n" in buf:
                        line, buf = buf.split(b"\n", 1)
                        if line.strip():
                            self._handle(json.loads(line))
                    delay = 1
            except Exception as e:
                self.job = None
                if not self.active:
                    say("d", f"[{self.name}] baglanti kapatildi")
                    continue
                say("y", f"[{self.name}] baglanti koptu ({type(e).__name__}); {delay} sn sonra tekrar denenecek")
                time.sleep(delay); delay = min(delay * 2, 30)
            try:
                s.close()
            except Exception:
                pass

    def _handle(self, m):
        if m.get("method") == "mining.notify":
            p = m["params"]
            hdr = bytes.fromhex(p["header"])
            if len(hdr) != 76:
                return
            self.job = Job(hdr, int(p["target"], 16), int(p.get("cert_version", 3)), str(p["job_id"]), self)
            self.jobs += 1
            self.job_t = time.time()
            d = DIFF1 / max(self.job.target, 1)
            if self.diff is None or abs(d / self.diff - 1) > 1e-6:
                say("c", f"[{self.name}] havuz zorlugu: {fmt_diff(d)}" + (f" (onceki {fmt_diff(self.diff)})" if self.diff else ""))
            self.diff = d
            return
        if m.get("id") == 1:
            if m.get("error"):
                say("r", f"[{self.name}] giris hatasi: {m['error']}")
            else:
                r = m.get("result")
                self.gzip = (m.get("type") == "v2") or (isinstance(r, dict) and r.get("type") == "v2")
                say("c", f"[{self.name}] havuza giris yapildi (sikistirma: {'acik' if self.gzip else 'kapali'})")
            return
        if "id" in m and m.get("id") not in (None, 1):
            pe = self.pending.pop(m["id"], None)
            t0, sd, tf = pe if pe else (None, None, None)
            ms = (f"{(time.time() - t0) * 1000:.0f} ms" if t0 else "? ms") + (f" | zorluk {fmt_diff(sd)}" if sd else "")
            if tf and t0:   # bulunmasindan gonderilmesine kadar gecen sure ve isin yasi (bayat pay teshisi)
                ja = (f", is {t0 - self.job_t:.0f} sn once degisti" if (self.job_t and self.job_t > tf) else "")
                ms += f" | bulundu->gonderildi {(t0 - tf) * 1000:.0f} ms{ja}"
            tag = "" if self.name == "kullanici" else f"[{self.name}] "
            if m.get("error"):
                self.rejected += 1
                self.events.append((time.time(), False))
                say("r", f"GPU{GPU_INDEX} {tag}{SHARE_WORD} {REDW} ({self.accepted}/{self.rejected}) {ms} - {m['error']}")
            else:
                self.accepted += 1
                self.events.append((time.time(), True))
                say("g", f"GPU{GPU_INDEX} {tag}{SHARE_WORD} kabul edildi ({self.accepted}/{self.rejected}) {ms}")

    def submit(self, job_id, raw_proof, sdiff=None, tfound=None):
        data = gzip.compress(raw_proof, 1) if self.gzip else raw_proof   # k=65536 kaniti ~2 MB: seviye 1 cok daha hizli, sabit dolgu yine iyi sikisir
        self.id += 1
        self.pending[self.id] = (time.time(), sdiff, tfound)
        self._send({"id": self.id, "method": "mining.submit",
                    "params": {"job_id": job_id, "plain_proof": base64.b64encode(data).decode()}})


class Miner:
    def __init__(self, user_pool, dev_pool, devfee, period_min, m, n, k):
        self.m, self.n, self.k = m, n, k
        self.user_pool, self.dev_pool = user_pool, dev_pool
        self.devfee, self.period = devfee / 100.0, period_min * 60.0
        self.t_start = time.time()
        self.gsamples = []
        self.gpu = PearlGPU()
        self.SM9 = 2 * 24576 + 128 * 136 + 32768
        try: cp.cuda.runtime.deviceSetLimit(6, 4 * 1024 * 1024)
        except Exception: pass
        self.SM9 = k31.smem()
        self.cc = cp.cuda.Device().compute_capability
        self.b8 = KS.MAIN_KERNEL_120 is not None and self.cc == "120"
        mk = KS.MAIN_KERNEL_120 if self.b8 else KS.MAIN_KERNEL
        self.kname = mk[0]
        ch = None
        if os.environ.get("PEARL_KALIBRASYON", "1") != "0":
            try:
                import calib
                say("c", "Kalibrasyon: cekirdek adaylari bu kartta olculuyor (birkac saniye)...")
                ch = calib.choose(self.gpu, self.cc, self.SM9, say)
            except Exception as e:
                say("y", f"Kalibrasyon atlandi ({str(e)[:80]}), varsayilan cekirdek kullaniliyor")
                ch = None
        self.perm_on = False
        self.bfr_on = False
        if ch is not None:
            self.kname, self.b8, self.k9, self.perm_on = ch[0], ch[4].startswith("8"), ch[5], ch[6]
            self.bfr_on = "F" in ch[4]
            self.SM9 = KS.CAND_SMEM.get(self.kname.split("+")[0], self.SM9)
        else:
            self.k9 = G.build(mk[0], mk[1], mk[2], self.SM9)
        if self.perm_on:   # k sirasi yeniden dizimi: indeksler is basina hesaplanan pi ile dizilir (kperm.py)
            self.gat = cp.RawModule(code=KS.GATHER).get_function("gather_u32")
            self.pi_d = cp.zeros(k, dtype=cp.int32)
            self.fsBt = cp.zeros(k + 1024, dtype=cp.uint32)
            self.fsAt = [cp.zeros(k + 1024, dtype=cp.uint32) for _ in range(2)]
        self.tn63 = cp.RawModule(code=KS.tn63_source(FILL), options=("--std=c++14",)).get_function("k_tree_nonce")
        _tb = cp.RawModule(code=k31.TABLES)
        self.bA = _tb.get_function("build_alK"); self.bB = _tb.get_function("build_bK"); self.bI = _tb.get_function("build_idx")
        if self.b8:   # RTX 50: 8-bit ldmatrix duzeni (duz tablo)
            import k85
            self.uA = cp.RawModule(code=k85.UNI8).get_function("k_uniform_alK")
            self.bB = cp.RawModule(code=k85.TABLES8).get_function("build_bK8")
        else:
            self.uA = cp.RawModule(code=k31.UNI).get_function("k_uniform_alK")
        self.alK = cp.zeros(m * 128, dtype=cp.uint8); self.bK = cp.zeros(n * 128, dtype=cp.uint8)
        if self.bfr_on:   # k101/k102: B' is basina bir kez MMA parca duzeninde (n x k bayt + 1 adim dolgu)
            import k101
            self.Bfr = cp.zeros(k101.bfrag_bytes(n, k), dtype=cp.uint8)
        self.fsA = cp.zeros(k + 1024, dtype=cp.uint32); self.fsB = cp.zeros(k + 1024, dtype=cp.uint32)
        # cift tampon: hazirlik (sP akisinda) ana cekirdekle (sM akisinda) ayni anda calisir
        self.alKd = [self.alK, cp.zeros(m * 128, dtype=cp.uint8)]
        self.fsAd = [self.fsA, cp.zeros(k + 1024, dtype=cp.uint32)]
        self.fd = [cp.empty(k, dtype=cp.int32) for _ in range(2)]; self.sd = [cp.empty(k, dtype=cp.int32) for _ in range(2)]
        self.sP = cp.cuda.Stream(non_blocking=True); self.sM = cp.cuda.Stream(non_blocking=True)
        self.evP = [cp.cuda.Event(disable_timing=True) for _ in range(2)]; self.evK = [cp.cuda.Event(disable_timing=True) for _ in range(2)]
        for e_ in self.evK: e_.record(self.sM)
        self._pe0 = cp.cuda.Event(); self._pe1 = cp.cuda.Event()
        self.scr = cp.zeros(256 * 16384, dtype=cp.uint32)
        # sabit tamponlar (CUDA grafigi bu adresleri kullanir)
        self.nonce_d = cp.zeros(BATCH, dtype=cp.uint64)
        self.ca_d = cp.zeros((BATCH, 8), dtype=cp.uint32); self.ra_d = cp.zeros((BATCH, 8), dtype=cp.uint32)
        self.count_d = cp.zeros(BATCH, dtype=cp.int32); self.found_d = cp.zeros(BATCH * MAXF * 3, dtype=cp.int32)   # deneme basina: MAXF bulunan + 2*MAXF hash sozcugu
        self.nb_d = cp.zeros(BATCH * 8, dtype=cp.int8)
        self.saltA_d = cp.asarray(words(R.SALT_A))
        self.graph = None
        self.evJ = cp.cuda.Event(disable_timing=True)
        self.fb = cp.zeros(k + 64, dtype=cp.uint16); self.sb = cp.zeros(k + 64, dtype=cp.uint16)
        self.fbv = self.fb[:k]; self.sbv = self.sb[:k]
        self.cfg, self.rows, self.cols = make_config128(k)
        self.RR, self.CC = R.tile_geometry(self.rows, self.cols, m, n)
        self.ntiles = (m // 128 * 8) * (n // 384 * 32)
        # tampon
        self.al = cp.empty(m * 128, dtype=cp.int8)
        self.f = cp.empty(k, dtype=cp.int32); self.s = cp.empty(k, dtype=cp.int32)
        self.bal = cp.empty(n * 128, dtype=cp.int8)
        self.bf = cp.empty(k, dtype=cp.int32); self.bs = cp.empty(k, dtype=cp.int32)
        self.Bt = cp.empty(n * k, dtype=cp.int8)
        self.zero_nb = cp.zeros(8, dtype=cp.int8)
        self.seedA = cp.asarray(words(R.SEED_A)); self.seedB = cp.asarray(words(R.SEED_B))
        self.job = None
        self.stop = False
        self.lock = threading.Lock()
        self.attempts = 0
        self.exp_total = 0.0
        self.found_total = 0
        self.shares = 0
        self.subq = queue.Queue()
        self.dev_skip = 0.0            # dev isi kurulamazsa bu ana kadar dev penceresi atlanir
        self.dev_win = None            # acik dev penceresi: [baslangic, kazilan sn, bulunan cozum]
        self.dev_secs = 0.0; self.dev_found = 0
        self.B = 64                    # tur boyu (deneme); ilk turlarda ~B_HEDEF saniyeye ayarlanir
        self.best_diff = None          # oturumun en zor payi
        self.pfactor = pm.penalized_target_bound(1, self.cfg)   # rank cezali hedef carpani (karo x k)
        self._tcache = {}
        self.hash_t0 = time.time()
        threading.Thread(target=self._submitter, daemon=True).start()

    # ---- is / dev fee secimi
    def active_pool(self):
        """Dev fee penceresi saate bagli: her 'period' dilimin son %devfee kismi (100 dk'da 1 dk).
        Eskiden surecin acilisindan sayiliyordu; madenci 99 dk dolmadan yeniden baslatilinca pencere hic gelmiyordu."""
        now = time.time()
        if self.dev_pool is not None and self.devfee > 0 and now >= self.dev_skip:
            if now % self.period >= self.period * (1.0 - self.devfee):
                return self.dev_pool
        return self.user_pool

    def _dev_conn(self, now):
        """Dev baglantisi yalnizca pencere cevresinde acik: pencereden 45 sn once acilir (havuz giristen hemen sonra is
        gonderir), pencere bittikten 30 sn sonra (son paylarin yaniti gelsin) kapanir. Surekli acik bosta duran dev
        baglantisini havuz yaklasik saatte bir kapatiyordu."""
        d = self.dev_pool
        if d is None or self.devfee <= 0:
            return
        pos = now % self.period
        ws = self.period * (1.0 - self.devfee)
        want = pos >= ws - 45 or pos < 30
        if want and not d.active:
            d.start()
        elif not want and d.active and not any(now - t[0] < 60 for t in list(d.pending.values())):
            d.close()

    def _dev_log(self, start, now, aps=None):
        if start:
            self.dev_win = [now, 0.0, 0]
            say("c", f"dev-fee penceresi basladi ({self.period * self.devfee:.0f} sn, cuzdan {DEV_WALLET[:10]}..{DEV_WALLET[-6:]}.devfee)")
            try:   # teshis: dev hedefi kullaniciya gore ne kadar zor, pencerede kac cozum beklenir
                dj, uj = self.dev_pool.job, self.user_pool.job
                db = pm.penalized_target_bound(dj.target, self.cfg)
                rt = (f"{uj.target / dj.target:.2f}x" if uj is not None else "?")
                ex = (f"{aps * self.period * self.devfee * db / 2.0 ** 256 * self.ntiles:.3f}" if (aps and db is not None) else "?")
                say("c", f"dev-fee hedefi 0x{dj.target:064x} (kullanici hedefinin {rt} zoru), pencerede beklenen cozum ~{ex}")
            except Exception as e:
                say("y", f"dev-fee teshis yazilamadi ({str(e)[:60]})")
        elif self.dev_win is not None:
            w = self.dev_win; self.dev_win = None
            d = self.dev_pool
            say("c", f"dev-fee penceresi bitti: {w[1]:.0f} sn kazildi, {w[2]} cozum | dev toplam {self.dev_secs / 60:.1f} dk, "
                     f"{self.dev_found} cozum, havuz kabul/red {d.accepted}/{d.rejected}")


    def setup(self, job):
        m, n, k = self.m, self.n, self.k
        self.hdr = pm.IncompleteBlockHeader.from_bytes(job.hdr_bytes)
        key = blake3(job.hdr_bytes + self.cfg.to_bytes()).digest()
        self.key = key
        bound = pm.penalized_target_bound(job.target, self.cfg)
        if bound is None:
            # Hedef, ceza carpaniyla 2^256'yi asacak kadar kolay. Kullanici isinin (daha zor, gecerli) hedefiyle aranir:
            # onu saglayan her cozum bu isin hedefini de saglar. Eskiden burada cokuluyordu.
            uj = self.user_pool.job
            bound = pm.penalized_target_bound(uj.target, self.cfg) if (uj is not None and uj is not job) else None
            if bound is None:
                raise RuntimeError("hedef cok kolay/gecersiz")
            say("y", f"[{job.pool.name}] havuz hedefi cok kolay (0x{job.target:064x}); kullanici hedefiyle araniyor")
        self.bound_w = cp.asarray(words(bound.to_bytes(32, "little")))
        # A ve B sabit dolgulu: veriyi RAM'e acmadan yalnizca Merkle katmanlari (GPU'da)
        assert (m * k // MF.CHUNK) & (m * k // MF.CHUNK - 1) == 0, "m*k/1024 2'nin kuvveti olmali"
        lb = self.gpu.const_layers(words(key), n * k // MF.CHUNK, FILL)
        _kw = MF.kwords(key)
        for _i in (0, len(lb[0]) - 1):   # GPU yaprak cekirdegi denetimi
            if tuple(int(v) for v in lb[0][_i]) != MF.chunk_cv(_kw, bytes([FILL & 0xFF]) * MF.CHUNK, _i):
                raise RuntimeError("Merkle yaprak denetimi basarisiz")
        self.tree_b = MF.ConstTree(key, lb, FILL)
        rb = R.bind_root(self.tree_b.root, n, R.SALT_B)
        self.cb = blake3(key + rb).digest()
        la = self.gpu.const_layers(words(key), m * k // MF.CHUNK, FILL)
        self._tcache[key] = (la, self.tree_b)
        while len(self._tcache) > 3:
            self._tcache.pop(next(iter(self._tcache)))
        self.sibs = np.ascontiguousarray(np.stack([la[l][1] for l in range(len(la) - 1)]).astype(np.uint32))
        self.key_w = words(key)
        # B' = gurultu (B = 0): Bt (n x k) dogrudan
        cbw = cp.asarray(words(self.cb))
        self.gpu.uniform(cbw, self.seedB, n, self.bal)
        self.gpu.perm(cbw, self.seedB, k, self.bf, self.bs)
        self.bB(((n * 128 + 255) // 256,), (256,), (self.bal, self.bK, np.int32(n)))
        if self.perm_on:
            import kperm
            pi = kperm.perm_b(cp.asnumpy(self.bf), cp.asnumpy(self.bs))
            self.pi_d[:] = pi
            self.bI(((k + 255) // 256,), (256,), (self.f, self.s, self.fsA, self.bf, self.bs, self.fsBt, np.int32(k), np.int32(1)))
            self.gat(((k + 255) // 256,), (256,), (self.fsBt, self.pi_d, self.fsB, np.int32(k)))
        else:
            self.bI(((k + 255) // 256,), (256,), (self.f, self.s, self.fsA, self.bf, self.bs, self.fsB, np.int32(k), np.int32(1)))
        if self.bfr_on:
            import calib
            calib.bfrag(self.bK, self.fsB, n, k, self.b8, out=self.Bfr)
        total = n * (k // 4)
        self.gpu.k_gatherA(((total + 255) // 256,), (256,), (self.bal, self.bf, self.bs, np.int32(n), np.int32(k), self.zero_nb, self.Bt))
        self.keyw_d = cp.asarray(self.key_w); self.sibs_d = cp.asarray(self.sibs.reshape(-1)); self.cbw_d = cp.asarray(words(self.cb))
        self._build_graph()
        self.job = job
        self.nonce0 = random.getrandbits(47)
        self.nonce_ctr = 0
        cp.cuda.Device().synchronize()
        p_tile = bound / 2.0 ** 256
        self.exp_per_attempt = p_tile * self.ntiles

    # ---- kanit gonderimi
    def _submitter(self):
        while True:
            item = self.subq.get()
            if item is None:
                return
            job, nonce, ti, tj, sd, tf = item
            try:
                m, n, k = self.m, self.n, self.k
                kj = self.key_for(job)
                if kj not in self._tcache:
                    say("r", "kanit: is anahtari onbellekte yok, pay atlandi")
                    continue
                la, tb = self._tcache[kj]
                ta = MF.ConstTree(kj, la, FILL)
                chunk0 = bytearray([FILL & 0xFF]) * MF.CHUNK
                chunk0[0:8] = bytes(np.asarray(nonce_bytes(nonce), dtype=np.int8).tobytes())
                ta.set_leaf0(bytes(chunk0))
                rows_a, cols_b = self.RR[ti].tolist(), self.CC[tj].tolist()
                mpa = ta.proof(pm, pm.MerkleTree.compute_leaf_indices_from_rows(rows_a, (m, k)))
                mpb = tb.proof(pm, pm.MerkleTree.compute_leaf_indices_from_rows(cols_b, (n, k)))
                proof = pm.PlainProof(m=m, n=n, k=k, noise_rank=R.RANK,
                                      a_merkle_proof=pm.MatrixMerkleProof(proof=mpa, row_indices=rows_a),
                                      bt_merkle_proof=pm.MatrixMerkleProof(proof=mpb, row_indices=cols_b), moe=None)
                hdr = pm.IncompleteBlockHeader.from_bytes(job.hdr_bytes)
                ok, msg = pm.verify_plain_proof_for_cert_version(job.cert, hdr, proof, nbits_override=bits_up(job.target))
                if not ok:
                    say("r", f"yerel dogrulama basarisiz: {msg}")
                    continue
                job.pool.submit(job.job_id, base64.b64decode(proof.to_base64()), sd, tf)
                self.shares += 1
            except Exception as e:
                say("r", f"kanit hatasi: {e!r}")

    def key_for(self, job):
        return blake3(job.hdr_bytes + self.cfg.to_bytes()).digest()

    def rate(self, hist, now, win):
        """Son 'win' saniyedeki ortalama TH/s; calisma suresi winden kisaysa None."""
        if now - hist[0][0] < win - 30:
            return None
        ref = hist[0]
        for h in hist:
            if now - h[0] <= win + 30:
                ref = h
                break
        dt = now - ref[0]
        return (self.attempts - ref[1]) * self.m * self.n * self.k / dt / 1e12 if dt > 0 else None

    def summary(self, hist, now):
        wins = [("1dk", 60), ("15dk", 900), ("30dk", 1800), ("1sa", 3600), ("3sa", 10800)]
        up = self.user_pool
        hz, sh = [], []
        for name, w in wins:
            r = self.rate(hist, now, w) if w > 60 else None
            if w == 60:
                r = self.rate(hist, now, 60) if len(hist) > 1 else None
            hz.append(f"{name} {('%.1f' % r) if r else '-'}")
            if now - self.t_start < w - 30:
                sh.append(f"{name} -")
            else:
                ok = sum(1 for t, a in up.events if now - t <= w and a)
                bad = sum(1 for t, a in up.events if now - t <= w and not a)
                sh.append(f"{name} {ok}/{bad}")
        say("c", f"==== {T('5 dk özeti','5 dk ozeti')} ====")
        say("c", f"{HIZ:8s}: " + " | ".join(hz) + " TH/s")
        say("c", f"{SHARE_WORD:8s}: " + " | ".join(sh) + " (kabul/red)")
        say("c", f"{T('Teşhis','Teshis'):8s}: {T('çözüm','cozum')} bulunan {self.found_total} | beklenen {self.exp_total:.1f} | {T('gönderilen','gonderilen')} {self.shares}")
        gs = [g for g in self.gsamples if g]
        if gs:
            def A(key):
                return avg([g.get(key) for g in gs])
            def N(v, fmt="%.0f"):
                return (fmt % v) if v is not None else "-"
            r5 = self.rate(hist, now, 300) if len(hist) > 5 else None
            pw = A("power.draw")
            eff = (f"{r5 / pw:.3f} TH/W ({pw / r5:.1f} W/TH)" if (r5 and pw) else "-")
            tmax = max([g["temperature.gpu"] for g in gs if g.get("temperature.gpu") is not None] or [None]) if any(g.get("temperature.gpu") is not None for g in gs) else None
            tm = A("temperature.memory")
            say("c", f"{'Verim':8s}: {eff}")
            say("c", f"{T('Sıcaklık','Sicaklik'):8s}: {T('çekirdek','cekirdek')} {N(A('temperature.gpu'))}C ({T('en yüksek','en yuksek')} {N(tmax)}C)" + (f" | bellek {tm:.0f}C" if tm else ""))
            say("c", f"{'Fan':8s}: %{N(A('fan.speed'))}")
            say("c", f"{T('Güç','Guc'):8s}: {N(pw)} W (limit {N(A('power.limit'))} W)")
            _off = read_offsets(GPU_INDEX)
            _offs = f" | ofset {_off[0]:+d}/{_off[1]:+d}" if _off else ""
            say("c", f"{'OC':8s}: {T('çekirdek','cekirdek')} {N(A('clocks.sm'))} MHz (azami {N(A('clocks.max.sm'))}) | bellek {N(A('clocks.mem'))} MHz (azami {N(A('clocks.max.mem'))}){_offs}")
            say("c", f"{'Dev fee':8s}: %{self.devfee*100:g}")

    def _build_graph(self):
        """Bir tur (BATCH deneme): nonce agaci + her deneme icin hazirlik (sP) ve ana cekirdek (sM), tek CUDA grafigi."""
        m, n, k = self.m, self.n, self.k
        cp.cuda.Device().synchronize()
        if self.graph is not None:
            self.graph.destroy(); self.graph = None
        PB = 64
        sM, sP = self.sM, self.sP
        sM.begin_capture()
        try:
            self.tn63(((self.B + 127) // 128,), (128,), (self.keyw_d, self.sibs_d, np.int32(self.sibs.shape[0]), self.saltA_d, self.cbw_d,
                      np.uint32(m), self.nonce_d, np.int32(self.B), self.ca_d, self.ra_d), stream=sM)
            for e_ in self.evK:
                e_.record(sM)
            def prep(j):
                bb = j & 1
                sP.wait_event(self.evK[bb])
                cj = self.ca_d[j]
                self.uA(((m * 4 + PB - 1) // PB,), (PB,), (cj, self.seedA, np.int32(m * 4), self.alKd[bb]), stream=sP)
                dr = (k * 4 + 31) // 32
                self.gpu.k_perm(((dr + PB - 1) // PB,), (PB,), (cj, self.seedA, np.int32(dr), np.int32(k), self.fd[bb], self.sd[bb]), stream=sP)
                if self.perm_on:
                    self.bI(((k + PB - 1) // PB,), (PB,), (self.fd[bb], self.sd[bb], self.fsAt[bb], self.bf, self.bs, self.fsB, np.int32(k), np.int32(0)), stream=sP)
                    self.gat(((k + 255) // 256,), (256,), (self.fsAt[bb], self.pi_d, self.fsAd[bb], np.int32(k)), stream=sP)
                else:
                    self.bI(((k + PB - 1) // PB,), (PB,), (self.fd[bb], self.sd[bb], self.fsAd[bb], self.bf, self.bs, self.fsB, np.int32(k), np.int32(0)), stream=sP)
                self.evP[bb].record(sP)
            prep(0)
            for i in range(self.B):
                if i + 1 < self.B:
                    prep(i + 1)
                bb = i & 1
                sM.wait_event(self.evP[bb])
                self.k9((m // 128 * (n // 384),), (256,), (self.alKd[bb], self.Bfr if self.bfr_on else self.bK, self.fsAd[bb], self.fsB, self.nb_d[i * 8:(i + 1) * 8], self.scr,
                        self.ca_d[i], self.bound_w, self.count_d[i:i + 1], self.found_d[i * 3 * MAXF:(i + 1) * 3 * MAXF], np.int32(MAXF),
                        np.int32(m), np.int32(n), np.int32(k)), shared_mem=self.SM9, stream=sM)
                self.evK[bb].record(sM)
        finally:
            self.graph = sM.end_capture()

    # ---- ana dongu
    def run(self, seconds):
        m, n, k = self.m, self.n, self.k
        t_end = time.time() + seconds if seconds else None
        last = time.time(); last_att = 0; hist = [(time.time(), 0)]; ticks = 0
        roll = [(time.time(), 0)]; last_st = time.time(); gq = None; gq_t = 0.0
        while not self.stop and (t_end is None or time.time() < t_end):
            self._dev_conn(time.time())
            ap = self.active_pool()
            pj = ap.job
            if ap is self.dev_pool and pj is None:      # dev havuzunda is yok (baglanti yeni/koptu): kullaniciya devam
                pj = self.user_pool.job
            if pj is not None and not pj.same(self.job):
                if self.job is None or pj.pool is not self.job.pool:
                    if self.dev_pool is not None and pj.pool is self.dev_pool:
                        _n = time.time(); _r = roll[0]
                        self._dev_log(True, _n, (self.attempts - _r[1]) / (_n - _r[0]) if _n > _r[0] + 5 else None)
                    elif self.dev_win is not None:
                        self._dev_log(False, time.time())
                    else:
                        say("d", f"aktif havuz: {pj.pool.name}")
                try:
                    self.setup(pj)
                except Exception as e:
                    if self.dev_pool is None or pj.pool is not self.dev_pool:
                        raise
                    say("y", f"dev-fee isi kurulamadi ({str(e)[:80]}); bu pencere atlaniyor")
                    self.dev_skip = time.time() + self.period * self.devfee + 5
                    self.job = None          # tamponlar yarim kalmis olabilir: kullanici isi bastan kurulsun
                    self._dev_log(False, time.time())
                    continue
            if self.job is None or self.job.pool.job is None:
                time.sleep(0.2); continue
            job = self.job
            _t_top = time.perf_counter()
            B = self.B
            nonces = [(self.nonce0 + self.nonce_ctr + i) & ((1 << 48) - 1) for i in range(B)]
            self.nonce_ctr += B
            self.nonce_d[:B] = np.asarray(nonces, dtype=np.uint64)
            nbh = (np.concatenate([nonce_bytes(x) for x in nonces]).astype(np.int16) - FILL).astype(np.int8)
            self.nb_d[:B * 8] = nbh
            self.count_d[:] = 0
            cp.cuda.Stream.null.synchronize()
            if PROF:
                _pf = (_t_top, self._pe0.record(self.sM))
            self.graph.launch(self.sM)
            if PROF:
                self._pe1.record(self.sM)
            self.sM.synchronize()
            cnt = cp.asnumpy(self.count_d)
            found = self.found_d
            if PROF:
                _w = time.perf_counter() - _pf[0]; _g = cp.cuda.get_elapsed_time(self._pe0, self._pe1) / 1000
                self._pa = [a + b for a, b in zip(getattr(self, "_pa", [0, 0, 0]), (_w, _g, 1))]
                if self._pa[2] >= 10:
                    W, Gt, nb_ = self._pa
                    say("d", "PROF %d batch: duvar %.1f ms, gpu(ana akis) %.1f ms, bosluk %.1f%%, k9+hazirlik/deneme %.3f ms -> %.1f TH/s (gpu) %.1f TH/s (duvar)" % (
                        nb_, W / nb_ * 1e3, Gt / nb_ * 1e3, (1 - Gt / W) * 100, Gt / nb_ / B * 1e3, B * nb_ * m * n * k / Gt / 1e12, B * nb_ * m * n * k / W / 1e12))
                    self._pa = [0, 0, 0]
            self.attempts += B
            self.exp_total += B * self.exp_per_attempt
            # tur boyunu ~B_HEDEF saniyeye ayarla (ilk turlarda 1-3 adimda oturur; grafik yeniden kurulur)
            _w = time.perf_counter() - _t_top
            _nb = B
            if _w > B_HEDEF * 1.6 and B > 16:
                _nb = B // 2
            elif _w < B_HEDEF / 1.6 and B < BATCH:
                _nb = B * 2
            if _nb != B:
                self.B = _nb
                self._build_graph()
            self.found_total += int(cnt.sum())
            if self.dev_pool is not None and job.pool is self.dev_pool:
                _dt = time.perf_counter() - _t_top
                self.dev_secs += _dt; self.dev_found += int(cnt.sum())
                if self.dev_win is not None:
                    self.dev_win[1] += _dt; self.dev_win[2] += int(cnt.sum())
            if cnt.any():
                fh = cp.asnumpy(found)
                nbi = m // 128
                pd = DIFF1 / max(job.target, 1)
                for i in np.nonzero(cnt)[0]:
                    base = i * 3 * MAXF
                    for q in range(min(int(cnt[i]), MAXF)):
                        tid = fh[base + q]
                        # payin zorlugu: hash'in ust 64 biti (cekirdek yazar) -> DIFF1 * ceza carpani / hash
                        hv = ((int(fh[base + MAXF + 2 * q]) & 0xffffffff) << 224) | ((int(fh[base + MAXF + 2 * q + 1]) & 0xffffffff) << 192)
                        sd = DIFF1 * self.pfactor / hv if hv else None
                        if sd and (self.best_diff is None or sd > self.best_diff):
                            self.best_diff = sd
                        slot, lane = int(tid) >> 5, int(tid) & 31
                        warp = slot % 8; blk = slot // 8
                        bj, bi = divmod(blk, nbi)
                        g, tt = lane >> 2, lane & 3
                        ti = bi * 8 + g
                        tj = (bj * 8 + warp) * 4 + tt
                        say("y", f"GPU{GPU_INDEX} cozum buldu (zorluk {fmt_diff(sd)}, havuz {fmt_diff(pd)}), dogrulanip gonderiliyor...")
                        self.subq.put((job, nonces[i], ti, tj, sd, time.time()))
            now = time.time()
            roll.append((now, self.attempts))
            while len(roll) > 2 and now - roll[1][0] >= 60:
                roll.pop(0)
            if now - last_st >= 10:
                last_st = now
                r0 = roll[0]
                ths_r = (self.attempts - r0[1]) * m * n * k / (now - r0[0]) / 1e12 if now > r0[0] else 0.0
                if gq is None or now - gq_t >= 30:
                    gq, gq_t = gpu_query(), now
                up = self.user_pool
                try:
                    write_stats(gpu=GPU_INDEX, ths=round(ths_r, 3), avg15=self.rate(hist, now, 900), avg30=self.rate(hist, now, 1800),
                                avg60=self.rate(hist, now, 3600), avg180=self.rate(hist, now, 10800),
                                acc=up.accepted, rej=up.rejected, uptime=int(now - self.t_start), pdiff=up.diff, best=self.best_diff, temp=gq.get("temperature.gpu"),
                                fan=gq.get("fan.speed"), power=gq.get("power.draw"), bus=PCI_BUS, name=GPU_NAME)
                except Exception:
                    pass
            if now - last >= 60:
                ticks += 1
                ths = (self.attempts - last_att) * m * n * k / (now - last) / 1e12
                hist.append((now, self.attempts))
                while len(hist) > 2 and now - hist[1][0] > 3 * 3600 + 120:
                    hist.pop(0)
                up = self.user_pool
                if not QUIET:
                    avg15 = self.rate(hist, now, 900)
                    g = gq if gq is not None else gpu_query()
                    self.gsamples.append(g)
                    self.gsamples = self.gsamples[-5:]
                    say("w", f"{HIZ}: {ths:6.1f} TH/s (1dk) | {('%6.1f' % avg15) if avg15 else '     -'} (15dk) | GPU {gpu_stats(g)} | "
                             f"{SHARE_WORD}: {up.accepted}/{up.rejected} | Is: {up.jobs} | Sure {fmt_time(now - self.t_start)}")
                    if ticks % 5 == 0:
                        self.summary(hist, now)
                last, last_att = now, self.attempts
        say("d", "madenci durduruldu")


def default_k():
    """k=16384. Rig olcumu: 32768 anlik hizda +%0.3 (1217 vs 1213 TH/s) ama uzun vadede stale paylari artiriyor
    (her deneme ~2 kat uzun, is degisiminde daha fazla eski is) ve RAM'i kart basina ~0.15 GB artiriyor."""
    return 16384



KRYPTEX_PRL = ["prl.kryptex.network", "prl-eu.kryptex.network", "prl-ae.kryptex.network", "prl-ru.kryptex.network",
               "prl-us.kryptex.network", "prl-br.kryptex.network", "prl-sg.kryptex.network", "prl-hk.kryptex.network"]


def en_yakin_kryptex(host, port):
    """Kryptex'in bolge sunuculari arasindan TCP baglanti suresi en kisa olani. Is bildirimi ve pay gonderimi bu
    gecikmeyi iki kez yasar: 145 ms yerine 50 ms'lik bir sunucu bayat paylari belirgin azaltir. Tum GPU surecleri ayni
    secimi kullansin diye sonuc 30 dk dosyada tutulur."""
    import tempfile, threading
    cache = os.path.join(tempfile.gettempdir(), "pearlminer_sunucu.json")
    try:
        d = json.load(open(cache))
        if time.time() - d["t"] < 1800 and d["port"] == port:
            return d["host"]
    except Exception:
        pass
    res = {}

    def olc(h):
        best = None
        for _ in range(3):
            try:
                t = time.perf_counter()
                s = socket.create_connection((h, port), timeout=2)
                dt = (time.perf_counter() - t) * 1000
                s.close()
                best = dt if best is None else min(best, dt)
            except Exception:
                pass
        if best is not None:
            res[h] = best

    th = [threading.Thread(target=olc, args=(h,), daemon=True) for h in KRYPTEX_PRL]
    [t.start() for t in th]
    [t.join(8) for t in th]
    if not res:
        return host
    sec = min(res, key=res.get)
    say("c", "sunucu gecikmeleri: " + ", ".join(f"{h.split('.')[0]} {v:.0f} ms" for h, v in sorted(res.items(), key=lambda x: x[1]))
        + f" -> {sec} (kapatmak icin --sunucu sabit)")
    try:
        json.dump({"t": time.time(), "port": port, "host": sec}, open(cache, "w"))
    except Exception:
        pass
    return sec

def run_once(args):
    global GPU_INDEX
    if args.k is None:
        args.k = default_k()
    random.seed()
    global STATS_FILE, PCI_BUS, GPU_NAME, QUIET
    QUIET = args.quiet
    GPU_INDEX = args.gpu
    # nvidia-smi sirasi ile CUDA sirasi farkli olabilir (CUDA bir karti goremezse kayar): PCI adresiyle esle
    cuda_idx = args.gpu
    try:
        _bus = subprocess.run(["nvidia-smi", "-i", str(args.gpu), "--query-gpu=pci.bus_id", "--format=csv,noheader"],
                              capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:
        _bus = ""
    if _bus:
        cuda_idx = cp.device_by_pci(_bus)
        if cuda_idx is None:
            say("r", f"GPU{args.gpu} ({_bus}) CUDA tarafindan kullanilamiyor: surucu bu karti baslatamadi. "
                     f"Riser/kablo/guc ve OC'yi kontrol edin (dmesg | grep Xid). Bu kart atlaniyor.")
            sys.exit(3)
    cp.cuda.Device(cuda_idx).use()
    if not args.n:
        args.n = auto_n(cp.cuda.Device(cuda_idx).attributes["MultiProcessorCount"], args.m)
    if args.pool:
        args.host, args.port, _tls = parse_pool(args.pool)
        args.tls = args.tls or _tls
    STATS_FILE = args.stats_file
    try:
        _o = subprocess.run(["nvidia-smi", "-i", str(args.gpu), "--query-gpu=pci.bus,name", "--format=csv,noheader"],
                            capture_output=True, text=True, timeout=20).stdout.strip().split(",")
        PCI_BUS, GPU_NAME = int(_o[0].strip(), 16), _o[1].strip()
    except Exception:
        PCI_BUS, GPU_NAME = None, None
    write_stats(gpu=args.gpu, ths=0.0, avg15=None, acc=0, rej=0, uptime=0, temp=None, fan=None, power=None, bus=PCI_BUS, name=GPU_NAME)
    from gpu_tune import Tuner
    tuner = Tuner(args.gpu, say)
    tuner.apply(args.core_lock, args.mem_lock, args.power_limit, args.core_offset, args.mem_offset, args.fan)
    port = args.port
    if args.sunucu == "oto" and args.host.lower() == "prl.kryptex.network":
        args.host = en_yakin_kryptex(args.host, port)
    user = Stratum("kullanici", args.host, port, args.wallet, args.worker, tls=args.tls)
    dev = None
    if args.devfee > 0:
        dev = Stratum("dev-fee", args.host, port, DEV_WALLET, "devfee", tls=args.tls, active=False)
    say("c", f"{APP_NAME} v{APP_VERSION} | {args.host}:{args.port} | isci: {args.worker} | matris {args.m}x{args.n}x{args.k}")
    say("c", f"Dev fee: %{args.devfee} (her {args.period:g} dk icinde {args.devfee * args.period / 100:.1f} dk, cuzdan {DEV_WALLET[:10]}..{DEV_WALLET[-6:]})")
    mi = None
    os.environ["PEARL_BICIM"] = args.bicim
    os.environ["PEARL_ROT_K"] = str(args.rot_k)
    if args.katlama == "normal":   # llmjob normal katlama: k=2048, kucuk kanit (havuz yaniti hizli), rotasyonsuz
        os.environ["PEARL_FOLD_ROT"] = "0"
    if args.motor != "eski":
        try:
            import llm_core
            core = llm_core.Core(cuda_idx)
            mi = llm_core.LLMMiner(user, dev, args.devfee, args.period, core)
            say("c", f"Motor: llmjob ({core.fold}, k={core.k}, m={core.m}, n={core.n}, karo {len(core.rows)}x{len(core.cols)})"
                     + (f" | {core.note}" if core.note else "")
                     + f" | CPU {os.cpu_count()}, sira aramasi {os.environ.get('PEARL_ROT_SEARCH_THREADS')} is parcacigi"
                     + (", ince arama kapali" if os.environ.get("PEARL_ROT_ORDER") == "1" else ""))
        except Exception as e:
            if args.motor == "llmjob":
                raise
            say("y", f"llmjob motoru kullanilamadi ({str(e)[:120]}); eski cekirdekle devam")
            mi = None
    if mi is None:
        mi = Miner(user, dev, args.devfee, args.period, args.m, args.n, args.k)
    say("c", f"GPU cekirdegi: {mi.kname}" + (f" (sm_{mi.cc})" if hasattr(mi, "cc") else ""))
    mi.run(args.seconds)
    time.sleep(8)       # bekleyen kanitlar bitsin
    mi.stop = True


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", default=None, help="havuz adresi: stratum+tcp://host:port, stratum+ssl://host:port ya da host:port")
    ap.add_argument("--host", default="prl.kryptex.network"); ap.add_argument("--port", type=int, default=7048)
    ap.add_argument("--stats-file", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--tls", action="store_true")
    ap.add_argument("--quiet", action="store_true", help="dakikalik kart satirlarini yazma (HiveOS)")
    ap.add_argument("--wallet", default=DEV_WALLET); ap.add_argument("--worker", default=socket.gethostname().replace(" ", "-").replace(".", "-")[:24])
    ap.add_argument("--devfee", type=float, default=1.0, help=argparse.SUPPRESS); ap.add_argument("--period", type=float, default=100.0, help=argparse.SUPPRESS)
    ap.add_argument("--m", type=int, default=8192); ap.add_argument("--n", type=int, default=0, help="0 = karta gore otomatik")
    ap.add_argument("--k", type=int, default=None, help="ortak boyut (varsayilan 16384)"); ap.add_argument("--seconds", type=int, default=0)
    ap.add_argument("--gpu", type=int, default=0, help="GPU numarasi")
    ap.add_argument("--power-limit", type=float, help="guc limiti (W)")
    ap.add_argument("--core-lock", type=int, help="cekirdek saat kilidi (MHz)")
    ap.add_argument("--mem-lock", type=int, help="bellek saat kilidi (MHz)")
    ap.add_argument("--core-offset", type=int, help="cekirdek ofset (MHz, NVML)")
    ap.add_argument("--mem-offset", type=int, help="bellek ofset (MHz, NVML)")
    ap.add_argument("--fan", type=int, default=None, help="sabit fan hizi yuzde (0-100)")
    ap.add_argument("--sunucu", choices=["oto", "sabit"], default=os.environ.get("PEARL_SUNUCU", "oto"),
                    help="oto: havuz prl.kryptex.network ise en dusuk gecikmeli bolge sunucusunu sec (bayat payi azaltir)")
    ap.add_argument("--rot-k", type=int, choices=[16384, 32768, 65536], default=int(os.environ.get("PEARL_ROT_K", "65536")),
                    help="rotasyon katlamasinin k'si: kucuk k = kucuk kanit, havuz daha hizli dogrular (deneysel: 16384, 32768)")
    ap.add_argument("--katlama", choices=["rot", "normal"], default=os.environ.get("PEARL_KATLAMA", "rot"),
                    help="llmjob katlamasi: rot (k=65536, en hizli) ya da normal (k=2048, kucuk kanit, hizli havuz yaniti)")
    ap.add_argument("--bicim", choices=["verim", "hiz", "192", "96"], default=os.environ.get("PEARL_BICIM", "verim"),
                    help="RTX 50 katlama bicimi: verim (TH/W en iyisi, varsayilan), hiz, 192 (192x256), 96 (96x512)")
    ap.add_argument("--motor", choices=["oto", "llmjob", "eski"], default=os.environ.get("PEARL_MOTOR", "oto"),
                    help="oto: llmjob cekirdegi (rotasyon katlamasi) varsa o, yoksa eski cekirdek")
    run_once(ap.parse_args(argv))


if __name__ == "__main__":
    sys.modules["pearl_miner"] = sys.modules["__main__"]   # llm_core ayni modulu (ayni genel degiskenleri) gorsun
    main()
