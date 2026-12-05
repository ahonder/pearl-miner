"""sm_120 cubin icinde iki bagimsiz komutun yerini degistirir (SASS duzeyi deneme).
Kullanim: python sass_patch.py <girdi.cubin> <cikti.cubin> <mod: none|swap|swapraw> <cuobjdump>
Kontrol bitleri (Volta+ duzeni varsayimi, ust 64 bit): stall[41:45] yield[45] wbar[46:49] rbar[49:52] wait[52:58] reuse[58:62]"""
import re, struct, subprocess, sys

src, dst, mode, cuobj = sys.argv[1:5]
data = bytearray(open(src, "rb").read())

# --- ELF: .text.k68 bolumunun dosya ofseti
shoff = struct.unpack_from("<Q", data, 0x28)[0]
shentsize, shnum, shstrndx = struct.unpack_from("<HHH", data, 0x3A)
secs = [struct.unpack_from("<IIQQQQIIQQ", data, shoff + i * shentsize) for i in range(shnum)]
stro = secs[shstrndx][4]
def sname(s):
    o = stro + s[0]; e = data.index(b"\0", o); return data[o:e].decode()
text = [s for s in secs if sname(s).startswith(".text.") and "k68" in sname(s)]
assert text, "k68 metni bulunamadi"
toff, tsize = text[0][4], text[0][5]

# --- SASS listesi
sass = subprocess.run([cuobj, "-sass", src], capture_output=True, text=True).stdout
ins = []   # (ofset, metin, etiket_once)
lab = False
for l in sass.splitlines():
    if re.match(r"\s*\.L_x_\d+:", l):
        lab = True; continue
    m = re.match(r"\s*/\*([0-9a-f]{4,})\*/\s+(.*?)\s*;\s*/\*", l)
    if m:
        ins.append((int(m.group(1), 16), m.group(2), lab)); lab = False
print("komut sayisi", len(ins), "metin", tsize)
if not ins:
    print("---- cuobjdump ciktisi (ilk 40 satir) ----"); print("\n".join(sass.splitlines()[:40]))
    r = subprocess.run([cuobj, "-sass", src], capture_output=True, text=True); print("stderr:", r.stderr[:500])

def regs(tok, n):
    m = re.match(r"-?R(\d+)", tok)
    return set(range(int(m.group(1)), int(m.group(1)) + n)) if m and tok != "RZ" else set()
def parse(t):
    t = re.sub(r"^@!?U?P\w+\s+", "", t)
    op = t.split()[0]
    args = [a.strip() for a in t[len(op):].split(",")]
    return op, args
def rw(t):
    op, a = parse(t)
    if op.startswith("IMMA"):
        return regs(a[0], 4), regs(a[1], 4) | regs(a[2], 2) | regs(a[3], 4)
    d = regs(a[0], 1); s = set()
    for x in a[1:]:
        s |= regs(x, 1)
    return d, s

cands = []
for i in range(len(ins) - 1):
    a, b = ins[i], ins[i + 1]
    if not a[1].startswith("IMMA") or b[2]:
        continue
    opb, ab = parse(b[1])
    if b[1].startswith("@") or opb.split(".")[0] not in ("LOP3", "IADD3", "PRMT") or "P" in ab[0]:
        continue
    da, sa = rw(a[1]); db, sb = rw(b[1])
    if db & sa or db & da or da & sb:
        continue
    cands.append(i)
print("uygun cift sayisi", len(cands))
if mode == "none":
    open(dst, "wb").write(data); print("yazildi (degismeden)"); sys.exit(0)
assert cands, "uygun cift yok"
i = cands[len(cands) // 2]
a, b = ins[i], ins[i + 1]
print("secilen:", hex(a[0]), a[1], "|", hex(b[0]), b[1])

def word(off):
    p = toff + off
    return struct.unpack_from("<QQ", data, p)
def put(off, lo, hi):
    struct.pack_into("<QQ", data, toff + off, lo, hi)
def ctl(hi):
    return dict(stall=(hi >> 41) & 0xF, yld=(hi >> 45) & 1, wbar=(hi >> 46) & 7, rbar=(hi >> 49) & 7, wait=(hi >> 52) & 0x3F, reuse=(hi >> 58) & 0xF)
def setctl(hi, c):
    hi &= ~(((1 << 21) - 1) << 41)
    return hi | (c["stall"] << 41) | (c["yld"] << 45) | (c["wbar"] << 46) | (c["rbar"] << 49) | (c["wait"] << 52) | (c["reuse"] << 58)

la, ha = word(a[0]); lb, hb = word(b[0])
ca, cb = ctl(ha), ctl(hb)
print("IMMA kontrol", ca, "| diger", cb)
if mode == "swap":
    st = max(ca["stall"], cb["stall"])
    nb = dict(cb, wait=cb["wait"] | ca["wait"], stall=st, reuse=0)   # one gelen: A'nin beklemelerini de ustlenir
    na = dict(ca, stall=st, reuse=0)
    put(a[0], lb, setctl(hb, nb)); put(b[0], la, setctl(ha, na))
elif mode == "swapraw":
    put(a[0], lb, hb); put(b[0], la, ha)
open(dst, "wb").write(data)
print("yazildi", dst, mode)
