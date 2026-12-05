"""El SASS derleyici: python sasm_build.py <orijinal.cubin> <yeni.cuasm> <cikti.cubin>
CuAssembler ile derler, yalnizca .text.<cekirdek> bolumunu orijinal cubin'e yerlestirir,
'desc[' iceren bellek komutlarinda CuAssembler'in yanlis kurdugu biti (101) temizler."""
import os, re, struct, subprocess, sys
orig, cuasm, out = sys.argv[1:4]
here = os.path.dirname(os.path.abspath(__file__))
tmp = out + ".tmp.cubin"
r = subprocess.run([sys.executable, os.path.join(here, "CuAssembler", "bin", "cuasm.py"), cuasm, "-o", tmp], capture_output=True, text=True)
if r.returncode != 0 or not os.path.exists(tmp):
    print(r.stdout[-3000:], r.stderr[-3000:]); sys.exit(1)

def text_sec(d):
    shoff = struct.unpack_from("<Q", d, 0x28)[0]; es, n, si = struct.unpack_from("<HHH", d, 0x3A)
    secs = [struct.unpack_from("<IIQQQQIIQQ", d, shoff + i * es) for i in range(n)]
    so = secs[si][4]
    for s in secs:
        o = so + s[0]; nm = d[o:d.index(b"\0", o)].decode()
        if nm.startswith(".text."):
            return s[4], s[5]
a = bytearray(open(orig, "rb").read()); b = open(tmp, "rb").read()
ao, al = text_sec(a); bo, bl = text_sec(b)
if al != bl:
    print("HATA: .text boyutu farkli", al, bl); sys.exit(1)
t = bytearray(b[bo:bo + bl])
fix = 0
for l in open(cuasm):
    m = re.search(r"/\*([0-9a-f]{4,})\*/\s+(.*?);", l)
    if m and "desc[" in m.group(2):
        off = int(m.group(1), 16)
        if t[off + 12] & 0x20:
            t[off + 12] &= ~0x20 & 0xff; fix += 1
a[ao:ao + al] = t
open(out, "wb").write(a)
os.remove(tmp)
nd = sum(1 for i in range(al) if a[ao + i] != open(orig, "rb").read()[ao + i])
print("tamam: .text %d bayt, desc duzeltme %d, orijinalden farkli bayt %d" % (al, fix, nd))
