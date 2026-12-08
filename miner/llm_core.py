"""llmjob motoru: kazma cekirdegi llmjob'un CUDA cekirdegi (github.com/super3/llmjob, MIT, (c) 2026 Shawn Wilkinson),
RTX 30/40/50'de rotasyon katlamasiyla (k=65536). Stratum, dev fee, yerel dogrulama, pay zorlugu ve istatistik bizim
(pearl_miner.py). Kutuphane: kernels/libpearl_llm.so (Linux) ya da kernels/pearl_llm.dll (Windows), rotasyon
cubin'leri yaninda (pearl_rot_sm86/89/120.cubin).

Arama dongusu llmjob'un pearl_core.cc SearchLoop'unun Python karsiligi: iki toplu is kuyrukta, eskisi okunurken
yenisi calisir; bir tuzun bolgeleri bitince yeni tuz (operandlar yeniden cekilir)."""
import ctypes, os, random, sys, time
from collections import deque
import pearl_mining as pm
import pearl_miner as P

say = P.say
_LIB = None


def lib_path():
    d = os.environ.get("PEARL_LLM_DIR") or P.G.KERNEL_DIR
    return os.path.join(d, "pearl_llm.dll" if sys.platform == "win32" else "libpearl_llm.so")


def load():
    global _LIB
    if _LIB is not None:
        return _LIB
    p = lib_path()
    if not os.path.exists(p):
        raise RuntimeError(f"llmjob cekirdegi yok ({os.path.basename(p)})")
    os.environ.setdefault("PEARL_FOLD_ROT", "1")       # rotasyon katlamasi (RTX 30/40/50)
    if sys.platform == "win32" and hasattr(os, "add_dll_directory"):
        os.add_dll_directory(os.path.dirname(p))
    L = ctypes.CDLL(p)
    vp, u32p, u64p, cp_ = ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint64), ctypes.c_char_p
    L.pl_open.restype = vp
    L.pl_open.argtypes = [ctypes.c_int, u32p, u32p, u32p, cp_, ctypes.c_int, cp_, ctypes.c_int, cp_, ctypes.c_int]
    L.pl_bind.argtypes = [vp]
    L.pl_fold_name.restype = ctypes.c_char_p; L.pl_fold_name.argtypes = [vp]
    L.pl_set_job.argtypes = [vp, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint64]
    L.pl_reseed.argtypes = [vp, ctypes.c_uint64]
    L.pl_submit.restype = ctypes.c_int
    L.pl_submit.argtypes = [vp, ctypes.c_uint64, ctypes.c_uint32, u64p, cp_, ctypes.c_int]
    L.pl_collect.restype = ctypes.c_int
    L.pl_collect.argtypes = [vp, u64p, cp_, ctypes.c_int]
    L.pl_hit.restype = ctypes.c_longlong
    L.pl_hit.argtypes = [vp, ctypes.c_void_p, ctypes.c_longlong]
    L.pl_close.argtypes = [vp]
    L.pl_shape_count.restype = ctypes.c_int; L.pl_shape_count.argtypes = [vp]
    L.pl_shape_name.argtypes = [vp, ctypes.c_int, cp_, ctypes.c_int]
    L.pl_set_shape.restype = ctypes.c_int; L.pl_set_shape.argtypes = [vp, ctypes.c_int]
    _LIB = L
    return L


# ---- bolge -> karo (llmjob earn/src/shared/miner/pearlhash.js regionToTile)
def pattern_from_list(lst):
    p = list(lst); shape = []
    while len(p) > 1:
        for period in range(1, len(p)):
            if len(p) % period:
                continue
            stride = p[period]
            if all(p[i] + stride == p[i + period] for i in range(len(p) - period)):
                shape.insert(0, (stride, len(p) // period))
                p = p[:period]
                break
        else:
            raise ValueError("desen periyodik degil")
    return shape


def nth_valid(shape, i):
    rest, out, period = i, 0, 1
    for stride, length in shape:
        f = stride // period
        out += (rest % f) * period
        rest //= f
        period = stride * length
    return out + rest * period


def valid_count(shape, dim):
    count, period = 1, 1
    for stride, length in shape:
        count *= stride // period
        period = stride * length
    return (dim // period) * count


def region_to_tile(region, rows, cols, m, n):
    rs, cs = pattern_from_list(rows), pattern_from_list(cols)
    rv = valid_count(rs, m)
    ro = nth_valid(rs, region % rv)
    co = nth_valid(cs, (region // rv) % valid_count(cs, n))
    return [ro + r for r in rows], [co + c for c in cols]


class Core:
    def __init__(self, cuda_idx):
        # llmjob tum kartlari tek surecte surer; biz kart basina bir surec aciyoruz. Her surec is degisiminde sira
        # aramasi icin CPU'nun "bos" cekirdeklerinden 7'ye kadar is parcacigi odunc aliyordu: 11 surec x 7 = CPU
        # firtinasi (LA 3-4, yavas is kurulumu, gec gelen havuz yanitlari). CPU'lar kartlar arasinda paylastirilir.
        if not os.environ.get("PEARL_ROT_SEARCH_THREADS"):
            try:
                ng = max(1, int(P.cp.cuda.runtime.getDeviceCount()))
            except Exception:
                ng = 1
            os.environ["PEARL_ROT_SEARCH_THREADS"] = str(max(1, min(8, ((os.cpu_count() or 2) - 1) // ng)))
        # RTX 50'de llmjob her tuz icin "ince" sira aramasi yapar (eski aramanin ~3.5 kati CPU, kazanci ~%0.3).
        # llmjob bunu RTX 40'ta kart basina 2 CPU'dan az varsa kapatir; az cekirdekli rig'de 8 RTX 50 karti CPU'yu
        # surekli doyuruyordu (yuksek LA, gec is kurulumu, gec okunan havuz yanitlari). Ayni kural RTX 50 icin de.
        if not os.environ.get("PEARL_ROT_ORDER"):
            try:
                ng2 = max(1, int(P.cp.cuda.runtime.getDeviceCount()))
            except Exception:
                ng2 = 1
            if (os.cpu_count() or 2) < 2 * ng2:
                os.environ["PEARL_ROT_ORDER"] = "1"
        L = load()
        info = (ctypes.c_uint32 * 6)(); rows = (ctypes.c_uint32 * 64)(); cols = (ctypes.c_uint32 * 64)()
        name = ctypes.create_string_buffer(256); note = ctypes.create_string_buffer(192); err = ctypes.create_string_buffer(256)
        h = L.pl_open(int(cuda_idx), info, rows, cols, name, 256, note, 192, err, 256)
        if not h:
            raise RuntimeError(err.value.decode(errors="replace") or "llmjob cekirdegi acilamadi")
        self.L, self.h = L, h
        self.k, self.m, self.n, nr, nc, self.batch = (int(x) for x in info)
        self.rows, self.cols = list(rows[:nr]), list(cols[:nc])
        self.name, self.note = name.value.decode(errors="replace"), note.value.decode(errors="replace")
        self.fold = (L.pl_fold_name(h) or b"?").decode(errors="replace")
        self.err = ctypes.create_string_buffer(256)
        self.buf = ctypes.create_string_buffer(4 << 20)

    def shapes(self):
        n = self.L.pl_shape_count(self.h)
        out = []
        for i in range(n):
            b = ctypes.create_string_buffer(64); self.L.pl_shape_name(self.h, i, b, 64)
            out.append(b.value.decode(errors="replace"))
        return out

    def set_shape(self, i):
        return bool(self.L.pl_set_shape(self.h, i))

    def bind(self):
        self.L.pl_bind(self.h)

    def set_job(self, hdr, bound, salt):
        self.L.pl_set_job(self.h, bytes(hdr), bound.to_bytes(32, "big"), salt)

    def reseed(self, salt):
        self.L.pl_reseed(self.h, salt)

    def submit(self, nonce):
        r = ctypes.c_uint64(0)
        if not self.L.pl_submit(self.h, nonce, self.batch, ctypes.byref(r), self.err, 256):
            raise RuntimeError(self.err.value.decode(errors="replace"))
        return r.value

    def collect(self):
        a = ctypes.c_uint64(0)
        nh = self.L.pl_collect(self.h, ctypes.byref(a), self.err, 256)
        if nh < 0:
            raise RuntimeError(self.err.value.decode(errors="replace"))
        hits = []
        while True:
            w = self.L.pl_hit(self.h, self.buf, len(self.buf))
            if w < 0:
                self.buf = ctypes.create_string_buffer(int(-w) + 1024); continue
            if w == 0:
                break
            hits.append(parse_hit(self.buf.raw[:w]))
        return a.value, hits


def _side(b, o):
    ni = int.from_bytes(b[o:o + 4], "little"); o += 4
    idx = [int.from_bytes(b[o + 4 * i:o + 4 * i + 4], "little") for i in range(ni)]; o += 4 * ni
    leaves = [bytes(b[o + 1024 * i:o + 1024 * (i + 1)]) for i in range(ni)]; o += 1024 * ni
    ns = int.from_bytes(b[o:o + 4], "little"); o += 4
    sib = [bytes(b[o + 32 * i:o + 32 * (i + 1)]) for i in range(ns)]; o += 32 * ns
    root = bytes(b[o:o + 32]); o += 32
    total = int.from_bytes(b[o:o + 8], "little"); o += 8
    return (leaves, idx, root, sib, total), o


def parse_hit(b):
    nonce = int.from_bytes(b[0:8], "little"); salt = int.from_bytes(b[8:16], "little")
    jack = bytes(b[16:48])
    sa, o = _side(b, 112)
    sb, o = _side(b, o)
    return {"nonce": nonce, "salt": salt, "jackpot": jack, "a": sa, "bt": sb}


class LLMMiner(P.Miner):
    """Miner'in havuz/dev fee/ozet mantigi; GPU tarafi llmjob cekirdegi."""

    def __init__(self, user_pool, dev_pool, devfee, period_min, core):
        import queue, threading
        self.core = core
        self.user_pool, self.dev_pool = user_pool, dev_pool
        self.devfee, self.period = devfee / 100.0, period_min * 60.0
        self.t_start = time.time()
        self.gsamples = []
        self.pm_m, self.pm_n, self.k = core.m, core.n, core.k
        self.m, self.n = 256, 1            # rate(): deneme (bolge) x 256 x k = MAC
        self.kname = f"llmjob/{core.fold}"
        self.cfg = pm.MiningConfiguration(common_dim=core.k, rank=128, mma_type=pm.MMAType.Int7xInt7ToInt32,
                                          rows_pattern=pm.PeriodicPattern.from_list(core.rows),
                                          cols_pattern=pm.PeriodicPattern.from_list(core.cols), moe=None)
        self.ntiles = 1
        self.job = None; self.bound = None
        self.stop = False
        self.lock = threading.Lock()
        self.attempts = 0; self.exp_total = 0.0; self.found_total = 0; self.shares = 0
        self.subq = queue.Queue()
        self.dev_skip = 0.0; self.dev_win = None; self.dev_secs = 0.0; self.dev_found = 0
        self.best_diff = None
        self.verified = 0; self.verify_first = os.environ.get("PEARL_ONCE_DOGRULA") == "1"
        self.pfactor = pm.penalized_target_bound(1, self.cfg)
        self.hash_t0 = time.time()
        self.salt = random.getrandbits(40) << 8
        threading.Thread(target=self._submitter, daemon=True).start()

    def bound_for(self, job):
        b = pm.penalized_target_bound(job.target, self.cfg)
        if b is None:
            uj = self.user_pool.job
            b = pm.penalized_target_bound(uj.target, self.cfg) if (uj is not None and uj is not job) else None
            if b is None:
                raise RuntimeError("hedef cok kolay/gecersiz")
            say("y", f"[{job.pool.name}] havuz hedefi cok kolay (0x{job.target:064x}); kullanici hedefiyle araniyor")
        return b

    def _submitter(self):
        while True:
            item = self.subq.get()
            if item is None:
                return
            job, hit, sd, tf = item
            t0 = time.perf_counter()
            try:
                m, n, k = self.pm_m, self.pm_n, self.k
                rows_a, cols_b = region_to_tile(hit["nonce"], self.core.rows, self.core.cols, m, n)
                mpa = pm.MerkleProof(*hit["a"])
                mpb = pm.MerkleProof(*hit["bt"])
                proof = pm.PlainProof(m=m, n=n, k=k, noise_rank=128,
                                      a_merkle_proof=pm.MatrixMerkleProof(proof=mpa, row_indices=rows_a),
                                      bt_merkle_proof=pm.MatrixMerkleProof(proof=mpb, row_indices=cols_b), moe=None)
                hdr = pm.IncompleteBlockHeader.from_bytes(job.hdr_bytes)
                raw = P.base64.b64decode(proof.to_base64())
                t1 = time.perf_counter()
                # k=65536 kaniti ~4 kat buyuk, dogrulamasi ~70 ms. Ilk paylar (ve bir hata goruldukten sonra hepsi)
                # once dogrulanir; sonra once gonderilip ardindan dogrulanir: bulundu->gonderildi gecikmesi kisalir,
                # her pay yine yerelde denetlenir.
                first = self.verify_first or self.verified < 3
                if not first:
                    job.pool.submit(job.job_id, raw, sd, tf)
                    self.shares += 1
                ok, msg = pm.verify_plain_proof_for_cert_version(job.cert, hdr, proof, nbits_override=P.bits_up(job.target))
                t2 = time.perf_counter()
                if not ok:
                    say("r", f"yerel dogrulama basarisiz: {msg}" + ("" if first else " (gonderilmisti; bundan sonra her pay once dogrulanacak)"))
                    self.verify_first = True
                    continue
                self.verified += 1
                if first:
                    job.pool.submit(job.job_id, raw, sd, tf)
                    self.shares += 1
                if self.verified <= 3 and os.environ.get("PEARL_AYRINTI") == "1":
                    say("d", f"kanit: hazirlama {(t1 - t0) * 1000:.0f} ms, dogrulama {(t2 - t1) * 1000:.0f} ms, {len(raw) / 1e6:.2f} MB")
            except Exception as e:
                say("r", f"kanit hatasi: {e!r}")

    def run(self, seconds):
        c = self.core
        c.bind()
        t_end = time.time() + seconds if seconds else None
        last = time.time(); last_att = 0; hist = [(time.time(), 0)]; ticks = 0
        roll = [(time.time(), 0)]; last_st = time.time(); gq = None; gq_t = 0.0
        span = (c.m // 16) * (c.n // 16)
        queued = deque()
        nonce = 0; drawn = False; t_col = time.perf_counter()
        # Bicim denemesi (llmjob'un shape trial'i): RTX 50'de 192x256 ve 96x512 katlama; saat kilitli kartta hangisi
        # hizliysa o. 60 sn isinmadan sonra 3 tur, her bicim 15 sn olculur (ilk 3 sn sayilmaz).
        shapes = c.shapes() if os.environ.get("PEARL_LLM_DENEME", "1") != "0" else []
        tr = {"on": len(shapes) > 1, "t0": time.time() + 60, "legs": [], "i": -1, "rates": {}, "pw": {}}
        fm = os.environ.get("PEARL_BICIM", "verim")
        if tr["on"] and fm in ("192", "96"):
            idx = [i for i, nm in enumerate(shapes) if (" 96 " in nm) == (fm == "96")]
            tr["on"] = False
            if idx:
                tr["pend"], tr["final"] = idx[0], True
                pass
        if tr["on"]:
            seq = []
            for r in range(3):
                seq += list(range(len(shapes))) if r % 2 == 0 else list(reversed(range(len(shapes))))
            tr["legs"] = seq

        def trial_step(now):
            if not tr["on"] or now < tr["t0"]:
                return
            if tr.get("pend") is not None:
                return                       # bicim degisimi tuz sonunu bekliyor
            i = tr["i"]
            if i >= 0:
                leg = tr.get("leg")
                if now - leg["t"] < 18:
                    if leg.get("a0") is None and now - leg["t"] >= 3:
                        leg["a0"], leg["ta"] = self.attempts, now
                    return
                rate = (self.attempts - leg["a0"]) / (now - leg["ta"])
                f = tr["legs"][i]
                tr["rates"].setdefault(f, []).append(rate)
                try:
                    tr["pw"].setdefault(f, []).append(float(P.gpu_query().get("power.draw")))
                except Exception:
                    pass
            i += 1
            tr["i"] = i
            if i == 0:
                say("c", "Kart kalibre ediliyor...")
            if i >= len(tr["legs"]):
                tr["on"] = False
                # Secim (--bicim): verim (varsayilan) = hizi en iyinin %1'i icindeki bicimlerden TH/W'si en yuksek;
                # hiz = en hizli (+%0.3 esigi). Rig olcumu: 96x512 kart basina 2-7 W az, hiz -%0-0.5.
                mode = os.environ.get("PEARL_BICIM", "verim")
                th, pw, parts = {}, {}, []
                for f in range(len(shapes)):
                    rs = tr["rates"].get(f, [])
                    th[f] = sum(rs) / len(rs) * 256 * self.k / 1e12 if rs else 0.0
                    p = tr["pw"].get(f, [])
                    pw[f] = sum(p) / len(p) if p else None
                    parts.append(f"{shapes[f]}: {th[f]:.1f} TH/s" + (f" {pw[f]:.0f} W" if pw[f] else ""))
                best = 0
                if mode == "hiz":
                    for f in th:
                        if f and th[0] and th[f] > th[0] * 1.003:
                            best = f if th[f] > th[best] else best
                else:
                    top = max(th.values()) or 1.0
                    ok = [f for f in th if th[f] >= top * 0.99 and pw[f]]
                    if ok:
                        best = max(ok, key=lambda f: th[f] / pw[f])
                tr["pend"] = best; tr["final"] = True
                if os.environ.get("PEARL_AYRINTI") == "1":
                    say("c", f"bicim denemesi: {' | '.join(parts)} -> {shapes[best]}")
                return
            tr["pend"] = tr["legs"][i]

        def apply_shape():
            # bicim yalnizca tuz basinda degisir (llmjob da boyle yapar): bekleyen toplu isler once okunur
            f = tr.get("pend")
            if f is None:
                return
            while queued:
                collect()
            c.set_shape(f)
            tr["pend"] = None
            if not tr.get("final"):
                tr["leg"] = {"t": time.time(), "a0": None}

        def collect():
            nonlocal t_col
            att, hits = c.collect()
            job, bound = queued.popleft()
            now_p = time.perf_counter(); dt = now_p - t_col; t_col = now_p
            self.attempts += att
            self.exp_total += att * bound / 2.0 ** 256
            self.found_total += len(hits)
            if self.dev_pool is not None and job.pool is self.dev_pool:
                self.dev_secs += dt; self.dev_found += len(hits)
                if self.dev_win is not None:
                    self.dev_win[1] += dt; self.dev_win[2] += len(hits)
            pd = P.DIFF1 / max(job.target, 1)
            for h in hits:
                hv = int.from_bytes(h["jackpot"], "little")
                sd = P.DIFF1 * self.pfactor / hv if hv else None
                if sd and (self.best_diff is None or sd > self.best_diff):
                    self.best_diff = sd
                say("y", f"GPU{P.GPU_INDEX} cozum buldu (zorluk {P.fmt_diff(sd)}, havuz {P.fmt_diff(pd)})")
                self.subq.put((job, h, sd, time.time()))

        while not self.stop and (t_end is None or time.time() < t_end):
            self._dev_conn(time.time())
            ap = self.active_pool()
            pj = ap.job
            if ap is self.dev_pool and pj is None:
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
                    b = self.bound_for(pj)
                except Exception as e:
                    if self.dev_pool is None or pj.pool is not self.dev_pool:
                        raise
                    say("y", f"dev-fee isi kurulamadi ({str(e)[:80]}); bu pencere atlaniyor")
                    self.dev_skip = time.time() + self.period * self.devfee + 5
                    self._dev_log(False, time.time())
                    continue
                _ts = time.perf_counter()
                apply_shape()
                while queued:
                    collect()
                _td = time.perf_counter()
                if drawn:
                    self.salt += 1
                c.set_job(pj.hdr_bytes, b, self.salt)
                _tj = time.perf_counter()
                self._njob = getattr(self, "_njob", 0) + 1
                if os.environ.get("PEARL_AYRINTI") == "1" and (self._njob <= 5 or self._njob % 20 == 0):
                    lag = (time.time() - pj.pool.job_t) * 1000 if pj.pool.job_t else 0
                    say("d", f"is gecisi: eski toplu isler {(_td - _ts) * 1000:.0f} ms, yeni is kurulumu {(_tj - _td) * 1000:.0f} ms "
                             f"(havuzdan gelisten beri {lag:.0f} ms)")
                self.job, self.bound = pj, b
                drawn = True; nonce = 0
            if self.job is None or self.job.pool.job is None:
                time.sleep(0.2); continue
            regions = c.submit(nonce)
            queued.append((self.job, self.bound))
            nonce += regions
            if nonce + regions > span:
                apply_shape()
                self.salt += 1
                c.reseed(self.salt)
                nonce = 0
            if len(queued) >= 2:
                collect()
            now = time.time()
            trial_step(now)
            if now - roll[-1][0] >= 1.0:
                roll.append((now, self.attempts))
                while len(roll) > 2 and now - roll[1][0] >= 60:
                    roll.pop(0)
            if now - last_st >= 10:
                last_st = now
                r0 = roll[0]
                ths_r = (self.attempts - r0[1]) * 256 * self.k / (now - r0[0]) / 1e12 if now > r0[0] else 0.0
                if gq is None or now - gq_t >= 30:
                    gq, gq_t = P.gpu_query(), now
                up = self.user_pool
                try:
                    P.write_stats(gpu=P.GPU_INDEX, ths=round(ths_r, 3), avg15=self.rate(hist, now, 900), avg30=self.rate(hist, now, 1800),
                                  avg60=self.rate(hist, now, 3600), avg180=self.rate(hist, now, 10800),
                                  acc=up.accepted, rej=up.rejected, uptime=int(now - self.t_start), pdiff=up.diff, best=self.best_diff,
                                  temp=gq.get("temperature.gpu"), fan=gq.get("fan.speed"), power=gq.get("power.draw"),
                                  bus=P.PCI_BUS, name=P.GPU_NAME)
                except Exception:
                    pass
            if now - last >= 60:
                ticks += 1
                ths = (self.attempts - last_att) * 256 * self.k / (now - last) / 1e12
                hist.append((now, self.attempts))
                while len(hist) > 2 and now - hist[1][0] > 3 * 3600 + 120:
                    hist.pop(0)
                up = self.user_pool
                if not P.QUIET:
                    avg15 = self.rate(hist, now, 900)
                    g = gq if gq is not None else P.gpu_query()
                    self.gsamples.append(g); self.gsamples = self.gsamples[-5:]
                    say("w", f"{P.HIZ}: {ths:6.1f} TH/s (1dk) | {('%6.1f' % avg15) if avg15 else '     -'} (15dk) | GPU {P.gpu_stats(g)} | "
                             f"{P.SHARE_WORD}: {up.accepted}/{up.rejected} | Is: {up.jobs} | Sure {P.fmt_time(now - self.t_start)}")
                    if ticks % 5 == 0:
                        self.summary(hist, now)
                last, last_att = now, self.attempts
        while queued:
            try:
                collect()
            except Exception:
                break
        say("d", "madenci durduruldu")
