# NVAPI ile cekirdek saat ofseti (Pstates20, P0, grafik alani)
import ctypes, struct
_nv = None
def _q(id_, restype=ctypes.c_int, argtypes=()):
    f = _nv.nvapi_QueryInterface(ctypes.c_uint(id_))
    if not f: raise OSError("nvapi fonksiyonu yok %x" % id_)
    return ctypes.CFUNCTYPE(restype, *argtypes)(f)
def init():
    global _nv, _gpu, _get, _set
    _nv = ctypes.CDLL("nvapi64.dll")
    _nv.nvapi_QueryInterface.restype = ctypes.c_void_p
    _nv.nvapi_QueryInterface.argtypes = [ctypes.c_uint]
    r = _q(0x0150E828)()
    if r != 0: raise OSError("NvAPI_Initialize %d" % r)
    handles = (ctypes.c_void_p * 64)(); cnt = ctypes.c_uint(0)
    r = _q(0xE5AC921F, argtypes=(ctypes.c_void_p, ctypes.c_void_p))(handles, ctypes.byref(cnt))
    if r != 0 or cnt.value == 0: raise OSError("EnumPhysicalGPUs %d" % r)
    _gpu = handles[0]
    _get = _q(0x6FF81213, argtypes=(ctypes.c_void_p, ctypes.c_void_p))
    _set = _q(0x0F4DAE6B, argtypes=(ctypes.c_void_p, ctypes.c_void_p))
CLK = 44; BV = 24; PS = 8 + 8 * CLK + 4 * BV
SIZE1 = 20 + 16 * PS; SIZE2 = SIZE1 + 4 + 4 * BV
def get_offset():
    for size, ver in ((SIZE2, 2), (SIZE1, 1)):
        buf = ctypes.create_string_buffer(size)
        struct.pack_into("<I", buf, 0, size | (ver << 16))
        r = _get(_gpu, buf)
        if r == 0:
            raw = buf.raw
            nps, nclk = struct.unpack_from("<II", raw, 8)
            out = []
            for p in range(nps):
                base = 20 + p * PS
                pid = struct.unpack_from("<I", raw, base)[0]
                for c in range(nclk):
                    cb = base + 8 + c * CLK
                    dom, typ, ed, dval, dmin, dmax = struct.unpack_from("<IIIiii", raw, cb)
                    out.append((pid, dom, ed & 1, dval // 1000, dmin // 1000, dmax // 1000))
            return ver, out
        last = r
    raise OSError("GetPstates20 %d" % last)
def set_offset(mhz, mem_mhz=None):
    for size, ver in ((SIZE1, 1), (SIZE2, 2)):
        buf = ctypes.create_string_buffer(size)
        struct.pack_into("<I", buf, 0, size | (ver << 16))
        nclk = 1 if mem_mhz is None else 2
        struct.pack_into("<III", buf, 8, 1, nclk, 0)   # numPstates, numClocks, numBaseVoltages
        base = 20
        struct.pack_into("<II", buf, base, 0, 0)       # P0
        struct.pack_into("<IIIi", buf, base + 8, 0, 0, 0, int(mhz) * 1000)   # grafik
        if mem_mhz is not None:
            struct.pack_into("<IIIi", buf, base + 8 + CLK, 4, 0, 0, int(mem_mhz) * 1000)
        r = _set(_gpu, buf)
        if r == 0: return ver
        last = r
    raise OSError("SetPstates20 %d" % last)
if __name__ == "__main__":
    init(); print(get_offset())
