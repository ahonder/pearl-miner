"""minicupy: madencinin kullandigi CuPy alt kumesinin NVIDIA surucu API'si (libcuda / nvcuda.dll) ile
dogrudan uygulamasi. Ek kutuphane gerektirmez; kernel'ler onceden derlenmis fatbin dosyalarindan yuklenir
(kernels/<anahtar>.fatbin, anahtar = kaynak + derleme seceneklerinin sha1'i; bkz. build_kernels.py)."""
import ctypes, hashlib, os, sys, threading
import numpy as np

int8, uint8, int16, uint16, int32, uint32, int64, uint64 = (np.int8, np.uint8, np.int16, np.uint16,
                                                            np.int32, np.uint32, np.int64, np.uint64)
KERNEL_DIR = os.environ.get("PEARL_KERNEL_DIR") or os.path.join(getattr(sys, "_MEIPASS", None) or os.path.dirname(os.path.abspath(__file__)), "kernels")

_lib = None
_ctx = None
_dev = None
_tls = threading.local()


def kernel_key(code, options=()):
    h = hashlib.sha1()
    h.update(code.encode("utf-8"))
    h.update(b"\0OPTS\0")
    h.update(" ".join(options).encode("utf-8"))
    return h.hexdigest()[:20]


class CUDAError(RuntimeError):
    pass


def _load():
    global _lib
    if _lib is None:
        names = ["nvcuda.dll"] if sys.platform == "win32" else ["libcuda.so.1", "libcuda.so"]
        err = None
        for nm in names:
            try:
                _lib = (ctypes.WinDLL if sys.platform == "win32" else ctypes.CDLL)(nm)
                break
            except OSError as e:
                err = e
        if _lib is None:
            raise CUDAError("NVIDIA surucusu (libcuda) bulunamadi: %s" % err)
        _chk(_lib.cuInit(0), "cuInit")
    return _lib


def _chk(r, what):
    if r != 0:
        s = ctypes.c_char_p()
        try:
            _lib.cuGetErrorString(r, ctypes.byref(s))
            msg = s.value.decode() if s.value else ""
        except Exception:
            msg = ""
        raise CUDAError("%s hata %d %s" % (what, r, msg))


def _f(name):
    return getattr(_load(), name)


def _ensure():
    """Baglam bu iş parcaciginda gecerli olsun."""
    if _ctx is None:
        Device(0).use()
    if getattr(_tls, "ctx", None) is not _ctx:
        _chk(_f("cuCtxSetCurrent")(_ctx), "cuCtxSetCurrent")
        _tls.ctx = _ctx


# ---------------- aygit / baglam
class Device:
    def __init__(self, idx=None):
        self.idx = _dev if idx is None else idx

    def use(self):
        global _ctx, _dev
        _load()
        d = ctypes.c_int()
        _chk(_f("cuDeviceGet")(ctypes.byref(d), ctypes.c_int(self.idx)), "cuDeviceGet")
        # Beklerken islemciyi meshgul etme (CU_CTX_SCHED_BLOCKING_SYNC): cok GPU'lu rig'de yuk (LA) dusuk kalir
        try:
            fn = getattr(_lib, "cuDevicePrimaryCtxSetFlags_v2", None) or _lib.cuDevicePrimaryCtxSetFlags
            fn(d, ctypes.c_uint(0x4))
        except Exception:
            pass
        c = ctypes.c_void_p()
        _chk(_f("cuDevicePrimaryCtxRetain")(ctypes.byref(c), d), "cuDevicePrimaryCtxRetain")
        _ctx, _dev = c, self.idx
        _tls.ctx = None
        _ensure()
        return self

    def synchronize(self):
        _ensure()
        _chk(_f("cuCtxSynchronize")(), "cuCtxSynchronize")

    def attribute(self, attr):
        _ensure()
        d = ctypes.c_int(); v = ctypes.c_int()
        _chk(_f("cuDeviceGet")(ctypes.byref(d), ctypes.c_int(self.idx)), "cuDeviceGet")
        _chk(_f("cuDeviceGetAttribute")(ctypes.byref(v), ctypes.c_int(attr), d), "cuDeviceGetAttribute")
        return v.value

    @property
    def compute_capability(self):
        return "%d%d" % (self.attribute(75), self.attribute(76))

    @property
    def attributes(self):
        return {"MultiProcessorCount": self.attribute(16)}


# ---------------- bellek (basit tekrar kullanimli havuz; cuMemFree cagrilmaz -> ortulu senkronizasyon yok)
_pool = {}
_pool_lock = threading.Lock()


def _alloc(nbytes):
    nb = max(256, (nbytes + 255) & ~255)
    with _pool_lock:
        lst = _pool.get(nb)
        if lst:
            return lst.pop(), nb
    _ensure()
    p = ctypes.c_uint64()
    _chk(_f("cuMemAlloc_v2")(ctypes.byref(p), ctypes.c_size_t(nb)), "cuMemAlloc")
    return p.value, nb


class _Block:
    __slots__ = ("ptr", "nb")

    def __init__(self, nbytes):
        self.ptr, self.nb = _alloc(nbytes)

    def __del__(self):
        try:
            with _pool_lock:
                _pool.setdefault(self.nb, []).append(self.ptr)
        except Exception:
            pass


class ndarray:
    def __init__(self, shape, dtype, block=None, ptr=None):
        self.shape = tuple(shape) if isinstance(shape, (tuple, list)) else (int(shape),)
        self.dtype = np.dtype(dtype)
        self.size = int(np.prod(self.shape)) if self.shape else 1
        self.nbytes = self.size * self.dtype.itemsize
        self._block = block if block is not None else _Block(self.nbytes)
        self.ptr = self._block.ptr if ptr is None else ptr

    @property
    def data(self):
        return self

    def __len__(self):
        return self.shape[0]

    def _view(self, off_elems, shape):
        return ndarray(shape, self.dtype, block=self._block, ptr=self.ptr + off_elems * self.dtype.itemsize)

    def __getitem__(self, key):
        row = self.size // self.shape[0]
        if isinstance(key, (int, np.integer)):
            k = int(key)
            if k < 0:
                k += self.shape[0]
            return self._view(k * row, self.shape[1:] or (1,)) if len(self.shape) > 1 else self._view(k, (1,))
        if isinstance(key, slice):
            a, b, st = key.indices(self.shape[0])
            if st != 1:
                raise IndexError("adimli dilim desteklenmiyor")
            return self._view(a * row, (b - a,) + self.shape[1:])
        raise IndexError("desteklenmeyen indeks")

    def __setitem__(self, key, val):
        dst = self[key] if not (isinstance(key, slice) and key == slice(None)) else self
        _ensure()
        if isinstance(val, ndarray):
            _chk(_f("cuMemcpyDtoD_v2")(ctypes.c_uint64(dst.ptr), ctypes.c_uint64(val.ptr), ctypes.c_size_t(min(dst.nbytes, val.nbytes))), "cuMemcpyDtoD")
        elif np.isscalar(val) and val == 0:
            _chk(_f("cuMemsetD8_v2")(ctypes.c_uint64(dst.ptr), ctypes.c_ubyte(0), ctypes.c_size_t(dst.nbytes)), "cuMemsetD8")
        else:
            h = np.ascontiguousarray(np.broadcast_to(np.asarray(val, dtype=dst.dtype), dst.shape))
            _chk(_f("cuMemcpyHtoD_v2")(ctypes.c_uint64(dst.ptr), h.ctypes.data_as(ctypes.c_void_p), ctypes.c_size_t(dst.nbytes)), "cuMemcpyHtoD")

    def fill(self, v):
        self[:] = v

    def get(self):
        return asnumpy(self)

    def reshape(self, *shape):
        shape = shape[0] if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape
        shape = list(shape)
        if -1 in shape:
            i = shape.index(-1); rest = int(np.prod([s for s in shape if s != -1]))
            shape[i] = self.size // rest
        return ndarray(tuple(shape), self.dtype, block=self._block, ptr=self.ptr)


def empty(shape, dtype=np.float32):
    return ndarray(shape, dtype)


def zeros(shape, dtype=np.float32):
    a = ndarray(shape, dtype)
    a[:] = 0
    return a


def asarray(x, dtype=None):
    if isinstance(x, ndarray):
        return x
    h = np.ascontiguousarray(np.asarray(x, dtype=dtype))
    a = ndarray(h.shape if h.shape else (1,), h.dtype)
    _ensure()
    if a.nbytes:
        _chk(_f("cuMemcpyHtoD_v2")(ctypes.c_uint64(a.ptr), h.ctypes.data_as(ctypes.c_void_p), ctypes.c_size_t(a.nbytes)), "cuMemcpyHtoD")
    return a


def asnumpy(a):
    if not isinstance(a, ndarray):
        return np.asarray(a)
    h = np.empty(a.shape, dtype=a.dtype)
    _ensure()
    if a.nbytes:
        _chk(_f("cuMemcpyDtoH_v2")(h.ctypes.data_as(ctypes.c_void_p), ctypes.c_uint64(a.ptr), ctypes.c_size_t(a.nbytes)), "cuMemcpyDtoH")
    return h


# ---------------- akis / olay
class Stream:
    def __init__(self, non_blocking=False, _handle=None):
        if _handle is not None:
            self.h = _handle
            return
        _ensure()
        s = ctypes.c_void_p()
        _chk(_f("cuStreamCreate")(ctypes.byref(s), ctypes.c_uint(1 if non_blocking else 0)), "cuStreamCreate")
        self.h = s

    def synchronize(self):
        _ensure()
        _chk(_f("cuStreamSynchronize")(self.h), "cuStreamSynchronize")

    def wait_event(self, ev):
        _ensure()
        _chk(_f("cuStreamWaitEvent")(self.h, ev.h, ctypes.c_uint(0)), "cuStreamWaitEvent")


    def begin_capture(self):
        """Akisi CUDA grafigine kaydetmeye basla (yalnizca bu is parcacigi)."""
        _ensure()
        _chk(_f("cuStreamBeginCapture_v2")(self.h, ctypes.c_int(1)), "cuStreamBeginCapture")

    def end_capture(self):
        _ensure()
        g = ctypes.c_void_p()
        _chk(_f("cuStreamEndCapture")(self.h, ctypes.byref(g)), "cuStreamEndCapture")
        e = ctypes.c_void_p()
        _chk(_f("cuGraphInstantiateWithFlags")(ctypes.byref(e), g, ctypes.c_ulonglong(0)), "cuGraphInstantiate")
        return Graph(e, g)


class Graph:
    def __init__(self, exec_h, graph_h):
        self.e, self.g = exec_h, graph_h

    def launch(self, stream):
        _chk(_f("cuGraphLaunch")(self.e, stream.h), "cuGraphLaunch")

    def destroy(self):
        try:
            if self.e:
                _f("cuGraphExecDestroy")(self.e)
            if self.g:
                _f("cuGraphDestroy")(self.g)
        except Exception:
            pass
        self.e = self.g = None


Stream.null = Stream(_handle=ctypes.c_void_p(0))


class Event:
    def __init__(self, disable_timing=False):
        _ensure()
        e = ctypes.c_void_p()
        _chk(_f("cuEventCreate")(ctypes.byref(e), ctypes.c_uint(2 if disable_timing else 0)), "cuEventCreate")
        self.h = e

    def record(self, stream=None):
        _ensure()
        _chk(_f("cuEventRecord")(self.h, stream.h if stream is not None else ctypes.c_void_p(0)), "cuEventRecord")

    def synchronize(self):
        _ensure()
        _chk(_f("cuEventSynchronize")(self.h), "cuEventSynchronize")


def get_elapsed_time(e0, e1):
    v = ctypes.c_float()
    _chk(_f("cuEventElapsedTime")(ctypes.byref(v), e0.h, e1.h), "cuEventElapsedTime")
    return v.value


# ---------------- modul / kernel
_SCALARS = {np.dtype(np.int8): ctypes.c_int8, np.dtype(np.uint8): ctypes.c_uint8, np.dtype(np.int16): ctypes.c_int16,
            np.dtype(np.uint16): ctypes.c_uint16, np.dtype(np.int32): ctypes.c_int32, np.dtype(np.uint32): ctypes.c_uint32,
            np.dtype(np.int64): ctypes.c_int64, np.dtype(np.uint64): ctypes.c_uint64, np.dtype(np.float32): ctypes.c_float,
            np.dtype(np.float64): ctypes.c_double}


class Function:
    def __init__(self, module, name):
        _ensure()
        f = ctypes.c_void_p()
        _chk(_f("cuModuleGetFunction")(ctypes.byref(f), module.h, name.encode()), "cuModuleGetFunction(%s)" % name)
        self.h, self.name, self._keep = f, name, module

    @property
    def max_dynamic_shared_size_bytes(self):
        return self._smem if hasattr(self, "_smem") else 0

    @max_dynamic_shared_size_bytes.setter
    def max_dynamic_shared_size_bytes(self, v):
        _ensure()
        _chk(_f("cuFuncSetAttribute")(self.h, ctypes.c_int(8), ctypes.c_int(int(v))), "cuFuncSetAttribute")
        self._smem = int(v)

    def attribute(self, attr):
        v = ctypes.c_int()
        _chk(_f("cuFuncGetAttribute")(ctypes.byref(v), ctypes.c_int(attr), self.h), "cuFuncGetAttribute")
        return v.value

    @property
    def num_regs(self):
        return self.attribute(4)

    @property
    def local_size_bytes(self):
        return self.attribute(3)

    def __call__(self, grid, block, args, shared_mem=0, stream=None):
        _ensure()
        holders = []
        for a in args:
            if isinstance(a, ndarray):
                holders.append(ctypes.c_uint64(a.ptr))
            elif isinstance(a, np.generic):
                holders.append(_SCALARS[a.dtype](a.item()))
            elif isinstance(a, bool):
                holders.append(ctypes.c_int8(int(a)))
            elif isinstance(a, int):
                holders.append(ctypes.c_int32(a))
            elif isinstance(a, float):
                holders.append(ctypes.c_float(a))
            else:
                raise TypeError("desteklenmeyen kernel argumani: %r" % type(a))
        params = (ctypes.c_void_p * max(1, len(holders)))(*[ctypes.cast(ctypes.pointer(h), ctypes.c_void_p) for h in holders])
        g = tuple(grid) + (1,) * (3 - len(grid)); b = tuple(block) + (1,) * (3 - len(block))
        hs = stream.h if stream is not None else ctypes.c_void_p(0)
        _chk(_f("cuLaunchKernel")(self.h, ctypes.c_uint(g[0]), ctypes.c_uint(g[1]), ctypes.c_uint(g[2]),
                                  ctypes.c_uint(b[0]), ctypes.c_uint(b[1]), ctypes.c_uint(b[2]),
                                  ctypes.c_uint(int(shared_mem)), hs, params, ctypes.c_void_p(0)), "cuLaunchKernel(%s)" % self.name)


class RawModule:
    _cache = {}

    def __init__(self, code=None, options=(), name_expressions=None, **kw):
        key = kernel_key(code, tuple(options))
        if key in RawModule._cache:
            self.h = RawModule._cache[key]
            return
        path = os.path.join(KERNEL_DIR, key + ".fatbin")
        if not os.path.exists(path):
            raise CUDAError("onceden derlenmis kernel bulunamadi: %s (paket eksik ya da surum uyusmuyor)" % path)
        data = open(path, "rb").read()
        self._buf = ctypes.create_string_buffer(data, len(data))
        _ensure()
        m = ctypes.c_void_p()
        r = _f("cuModuleLoadData")(ctypes.byref(m), self._buf)
        if r != 0:
            _chk(r, "cuModuleLoadData (kart mimarisi sm_%s bu paketle desteklenmiyor olabilir)" % Device().compute_capability)
        self.h = m
        RawModule._cache[key] = m

    def get_function(self, name):
        return Function(self, name)


def RawKernel(code, name, options=(), **kw):
    return RawModule(code=code, options=options).get_function(name)


def build(name, src, options=(), smem=0):
    k = RawKernel(src, name, options=tuple(options))
    if smem:
        k.max_dynamic_shared_size_bytes = smem
    return k


def attrs(k):
    return "regs=%d local=%dB" % (k.num_regs, k.local_size_bytes)


def device_by_pci(bus_id):
    """nvidia-smi pci.bus_id ('00000000:0B:00.0') -> CUDA aygit numarasi; CUDA gormuyorsa None."""
    _load()
    parts = bus_id.strip().split(":")
    if len(parts) == 3 and len(parts[0]) > 4:
        parts[0] = parts[0][-4:]
    b = ":".join(parts).encode()
    d = ctypes.c_int()
    if _f("cuDeviceGetByPCIBusId")(ctypes.byref(d), ctypes.c_char_p(b)) != 0:
        return None
    return d.value


class _Runtime:
    @staticmethod
    def deviceSetLimit(*a):
        pass

    @staticmethod
    def getDeviceCount():
        _load()
        n = ctypes.c_int()
        _chk(_f("cuDeviceGetCount")(ctypes.byref(n)), "cuDeviceGetCount")
        return n.value


class _CudaNS:
    Device = Device
    Stream = Stream
    Event = Event
    runtime = _Runtime
    get_elapsed_time = staticmethod(get_elapsed_time)


cuda = _CudaNS
