"""GPU ayar sabitleme: guc limiti, cekirdek/bellek saat kilidi, ofsetler. Yonetici izni gerekir.
Saat kilidi ve guc limiti nvidia-smi ile, ofsetler NVML (nvidia-ml-py) ile uygulanir."""
import atexit, subprocess, sys


def is_admin():
    try:
        import ctypes
        return bool(ctypes.windll.shell32.IsUserAnAdmin())
    except Exception:
        import os
        return hasattr(os, "geteuid") and os.geteuid() == 0


def _smi(args, idx):
    r = subprocess.run(["nvidia-smi", "-i", str(idx)] + args, capture_output=True, text=True, timeout=20)
    return r.returncode == 0, (r.stdout + r.stderr).strip().splitlines()[-1:] or [""]


def _nvml(idx):
    import pynvml
    pynvml.nvmlInit()
    return pynvml, pynvml.nvmlDeviceGetHandleByIndex(idx)


class Tuner:
    def __init__(self, idx, say):
        self.idx, self.say, self.undo = idx, say, []

    def apply(self, core_lock=None, mem_lock=None, power_limit=None, core_offset=None, mem_offset=None, fan=None):
        want = any(v is not None for v in (core_lock, mem_lock, power_limit, core_offset, mem_offset, fan))
        if not want:
            return
        if not is_admin():
            self.say("r", "GPU ayarlari icin YONETICI izni gerekli: run_miner.bat'a sag tikla > Yonetici olarak calistir. Ayarlar uygulanmadi.")
            return
        # belirtilmeyen ayarlar varsayilana doner (baska programin biraktigi kilitler kalmasin)
        if core_lock is None:
            _smi(["-rgc"], self.idx)
        if mem_lock is None:
            _smi(["-rmc"], self.idx)
        if power_limit is None:
            try:
                d = subprocess.run(["nvidia-smi", "-i", str(self.idx), "--query-gpu=power.default_limit", "--format=csv,noheader,nounits"],
                                   capture_output=True, text=True, timeout=10).stdout.strip()
                _smi(["-pl", str(int(float(d)))], self.idx)
            except Exception:
                pass
        if power_limit is not None:
            ok, m = _smi(["-pl", str(int(power_limit))], self.idx)
            self.say("g" if ok else "r", f"guc limiti {int(power_limit)} W: {'tamam' if ok else m[0]}")
            if ok:
                self.undo.append(("pl", None))
        if core_lock is not None:
            ok, m = _smi(["-lgc", f"{int(core_lock)},{int(core_lock)}"], self.idx)
            self.say("g" if ok else "r", f"cekirdek saat kilidi {int(core_lock)} MHz: {'tamam' if ok else m[0]}")
            if ok:
                self.undo.append(("rgc", None))
        if mem_lock is not None:
            ok, m = _smi(["-lmc", f"{int(mem_lock)},{int(mem_lock)}"], self.idx)
            self.say("g" if ok else "r", f"bellek saat kilidi {int(mem_lock)} MHz: {'tamam' if ok else m[0]}")
            if ok:
                self.undo.append(("rmc", None))
        if core_offset is not None or mem_offset is not None:
            try:
                nv, h = _nvml(self.idx)
                if core_offset is not None:
                    try:
                        nv.nvmlDeviceSetGpcClkVfOffset(h, int(core_offset))
                        self.undo.append(("goff", 0))
                    except Exception:
                        import nvoff
                        nvoff.init(); nvoff.set_offset(int(core_offset))
                        self.undo.append(("goff_nvapi", 0))
                    self.say("g", f"cekirdek ofset {int(core_offset):+d} MHz: tamam")
                if mem_offset is not None:
                    nv.nvmlDeviceSetMemClkVfOffset(h, int(mem_offset))
                    self.say("g", f"bellek ofset {int(mem_offset):+d} MHz: tamam"); self.undo.append(("moff", 0))
            except ImportError:
                self.say("r", "ofset icin 'nvidia-ml-py' paketi kurulu degil (pip install nvidia-ml-py)")
            except Exception as e:
                self.say("r", f"ofset uygulanamadi: {e}")
        if fan is not None:
            try:
                nv, h = _nvml(self.idx)
                n = nv.nvmlDeviceGetNumFans(h)
                for i in range(n):
                    nv.nvmlDeviceSetFanSpeed_v2(h, i, int(fan))
                self.say("g", f"fan %{int(fan)} sabit ({n} fan): tamam"); self.undo.append(("fan", n))
            except ImportError:
                self.say("r", "fan icin 'nvidia-ml-py' paketi kurulu degil")
            except Exception as e:
                self.say("r", f"fan ayarlanamadi (surucu/kart desteklemiyor olabilir): {e}")
        atexit.register(self.reset)
        # pencere X ile kapatilsa / Ctrl+C / oturum kapansa bile ayarlari geri al
        try:
            import ctypes
            H = ctypes.WINFUNCTYPE(ctypes.c_uint, ctypes.c_uint)

            def _h(ev):
                if ev in (0, 1, 2, 5, 6):
                    self.reset()
                return 0
            self._h = H(_h)
            ctypes.windll.kernel32.SetConsoleCtrlHandler(self._h, True)
        except Exception:
            pass

    def reset(self):
        for kind, v in self.undo:
            try:
                if kind == "pl":
                    r = subprocess.run(["nvidia-smi", "-i", str(self.idx), "--query-gpu=power.default_limit", "--format=csv,noheader,nounits"],
                                       capture_output=True, text=True, timeout=10).stdout.strip()
                    _smi(["-pl", str(int(float(r)))], self.idx)
                elif kind in ("rgc", "rmc"):
                    _smi(["-" + kind], self.idx)
                elif kind == "fan":
                    nv, h = _nvml(self.idx)
                    for i in range(v):
                        nv.nvmlDeviceSetDefaultFanSpeed_v2(h, i)
                elif kind == "goff_nvapi":
                    import nvoff
                    nvoff.init(); nvoff.set_offset(0)
                elif kind in ("goff", "moff"):
                    nv, h = _nvml(self.idx)
                    (nv.nvmlDeviceSetGpcClkVfOffset if kind == "goff" else nv.nvmlDeviceSetMemClkVfOffset)(h, 0)
            except Exception:
                pass
        self.undo = []


def read_offsets(idx):
    """Gercek (suruculerden okunan) cekirdek/bellek ofsetleri; okunamazsa None."""
    try:
        nv, h = _nvml(idx)
        g = nv.nvmlDeviceGetGpcClkVfOffset(h)
        m = nv.nvmlDeviceGetMemClkVfOffset(h)
        g = g[0] if isinstance(g, (tuple, list)) else g
        m = m[0] if isinstance(m, (tuple, list)) else m
        return int(g), int(m)
    except Exception:
        return None
