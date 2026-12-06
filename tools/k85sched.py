"""k85 (sm_120a) ana dongusu icin SASS yeniden siralayici.
ptxas RTX 50'de her warp'ta IMMA'lari 16 dongu aralikla dizip araya cogunlukla NOP koyuyor; hash XOR'lari ve B hazirligi
IMMA'siz bloklarda kaliyor. Ayni SMSP'deki iki warp her adimda bariyerde bulustugu icin ikisi de ayni anda bu IMMA'siz
bloklarda oluyor ve tensor hatti bosta kaliyor. Bu arac dongu govdesini (hash dallari kosullu komuta cevrilerek) tek blok
olarak yeniden siralar: IMMA'lar 16 dongu aralikla kalir, diger komutlar aradaki bosluklara dagitilir.

Kullanim: python k85sched.py <girdi.cubin> <cikti.cubin> <cuobjdump | liste.sass> [secenekler]
  secenekler: lat=<IMMA->okuyucu gecikmesi, vars. 69 (ptxas sm_120 bloklar arasi en kisa)>  keeplast=0/1  ifc=0/1 (hash dallarini kosullu komuta cevir, vars. 1)
              gap=<IMMA araligi, vars. 16>  dry (yazma, yalniz rapor)
Guvenlik: tum yazmac bagimliliklari (RAW/WAR/WAW) korunur; sabit gecikmeli ciftler icin statik mesafe gozlenen en kisa
ptxas mesafesinden (ya da orijinal mesafeden) kisa olmaz; bellek komutlarinin ve IMMA'larin goreli sirasi degismez;
degisken gecikmeli ureticilerin tuketicileri bariyer yeniden kurulmadan once kalir; bekleme maskeleri tum dongu
(giris + govde + kuyruk, iki tur) benzetilerek yeniden hesaplanir; sonuc bagimsiz bir denetleyiciyle dogrulanir."""
import os, re, struct, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sass120ir import parse_listing, analyze, ctl, setctl, VL_OPS, MEM_OPS, CF_OPS

src, dst, lst = sys.argv[1:4]
OPT = dict(a.split("=", 1) if "=" in a else (a, "1") for a in sys.argv[4:])
IMMA_LAT = int(OPT.get("lat", 69))   # ptxas sm_120 bloklar arasi IMMA->LOP3 en kisa 69 dongu
IFC = OPT.get("ifc", "1") == "1"
GAP = int(OPT.get("gap", 16))

data = bytearray(open(src, "rb").read())
shoff = struct.unpack_from("<Q", data, 0x28)[0]
shentsize, shnum, shstrndx = struct.unpack_from("<HHH", data, 0x3A)
secs = [struct.unpack_from("<IIQQQQIIQQ", data, shoff + i * shentsize) for i in range(shnum)]
stro = secs[shstrndx][4]
def sname(s):
    o = stro + s[0]; e = data.index(b"\0", o); return data[o:e].decode()
text = [s for s in secs if sname(s).startswith(".text.")]
assert len(text) == 1
fname = sname(text[0])[len(".text."):]
toff, tsize = text[0][4], text[0][5]
listing = open(lst).read() if lst.endswith(".sass") else subprocess.run([lst, "-sass", src], capture_output=True, text=True).stdout
INS = parse_listing(listing)[fname]
assert len(INS) * 16 == tsize, (len(INS), tsize)
for off, t, lo, hi, _ in INS:
    assert struct.unpack_from("<QQ", data, toff + off) == (lo, hi), "liste ile cubin uyusmuyor @%x" % off
# ---- yazmac yeniden adlandirma (k85'e ozgu, metin dogrulamali). B LDSM adres gecicileri R240/R241 ayni zamanda
# 2. grubun B parcasi; adresler bu yuzden 2. grup bitmeden hesaplanamiyordu.
# ren=bos (varsayilan): bos yazmac yok (R1 yigin isaretcisi, R253/R254 sistem icin ayrilmis), adresler LDSM'lerin
#   kendi hedef yazmaclarinda hesaplanir: cift 2 icin A1->R239, A2->R238 (cift 1 verisi tuketildikten sonra bos);
#   cift 3 icin adresler 3 komutla yeniden hesaplanir: A1->R236, A2->R234 (cift 2 verisi tuketildikten sonra bos).
# ren=253: 1.56 denemesi (R253/R254) - 'illegal instruction' verdi. ptxas her cekirdekte en buyuk kullanilan
#   yazmac+2'yi ayiriyor (REG = maxR + 3); yalniz bu hipotezi dogrulamak icin (siralamasiz).
SHF0 = "SHF.R.U32.HI R240, RZ, 0x10, R248.reuse"
L1_0 = "LOP3.LUT R241, R251, 0xffff, R248, 0x78, !PT"
L2_0 = "LOP3.LUT R240, R240, R251, RZ, 0x3c, !PT"
P2A = "LDSM.8.MT1616.2 R232, [R241+UR5+0x8000]"
P2B = "LDSM.8.MT1616.2 R236, [R240+UR5+0x8000]"
P3A = "LDSM.8.MT1616.2 R232, [R241+UR5+0xc000]"
P3B = "LDSM.8.MT1616.2 R236, [R240+UR5+0xc000]"
REN_TAB = {
    "253": ({0x1250: (SHF0, "SHF.R.U32.HI R254, RZ, 0x10, R248.reuse", {"d": 254}),
             0x1260: (L1_0, "LOP3.LUT R253, R251, 0xffff, R248, 0x78, !PT", {"d": 253}),
             0x1270: (L2_0, "LOP3.LUT R254, R254, R251, RZ, 0x3c, !PT", {"d": 254, "a": 254}),
             0x1280: (P2A, P2A.replace("R241", "R253"), {"a": 253}),
             0x1290: (P2B, P2B.replace("R240", "R254"), {"a": 254}),
             0x15d0: (P3A, P3A.replace("R241", "R253"), {"a": 253}),
             0x15e0: (P3B, P3B.replace("R240", "R254"), {"a": 254})}, [], {}),
    "bos": ({0x1250: (SHF0, "SHF.R.U32.HI R239, RZ, 0x10, R248.reuse", {"d": 239}),
             0x1260: (L1_0, "LOP3.LUT R238, R251, 0xffff, R248, 0x78, !PT", {"d": 238}),
             0x1270: (L2_0, "LOP3.LUT R239, R239, R251, RZ, 0x3c, !PT", {"d": 239, "a": 239}),
             0x1280: (P2A, P2A.replace("R241", "R238"), {"a": 238}),
             0x1290: (P2B, P2B.replace("R240", "R239"), {"a": 239}),
             0x15d0: (P3A, P3A.replace("R241", "R234"), {"a": 234}),
             0x15e0: (P3B, P3B.replace("R240", "R236"), {"a": 236})},
            # eklenen komutlar (cift 3 oncesi): (sahte ofset, kopyalanan ofset, metin, alan degisiklikleri)
            [(0x15d0 - 12, 0x1250, "SHF.R.U32.HI R236, RZ, 0x10, R248.reuse", {"d": 236}),
             (0x15d0 - 8, 0x1270, "LOP3.LUT R236, R236, R251, RZ, 0x3c, !PT", {"d": 236, "a": 236}),
             (0x15d0 - 4, 0x1260, "LOP3.LUT R234, R251, 0xffff, R248, 0x78, !PT", {"d": 234})],
            # yeni degerin okuyuculari (yazildigi yerden bir sonraki orijinal yazilisa kadar yalniz bunlar okuyabilir)
            {(0x1250, "R239"): {0x1270, 0x1290}, (0x1270, "R239"): {0x1290}, (0x1260, "R238"): {0x1280},
             (0x15d0 - 12, "R236"): {0x15d0 - 8}, (0x15d0 - 8, "R236"): {0x15e0}, (0x15d0 - 4, "R234"): {0x15d0}}),
}
RENM = OPT.get("ren", "bos")
SYN = set()   # eklenen komutlarin (16'nin kati olmayan) sahte ofsetleri
def setf(lo, f, chk=(240, 241)):
    if "d" in f:
        assert (lo >> 16) & 255 in chk; lo = (lo & ~(255 << 16)) | (f["d"] << 16)
    if "a" in f:
        assert (lo >> 24) & 255 in chk; lo = (lo & ~(255 << 24)) | (f["a"] << 24)
    return lo
if RENM != "0":
    REN, ADD, USERS = REN_TAB[RENM]
    if RENM == "253":
        for off, t, lo, hi, _ in INS:
            b_, op_, d_, s_, g_ = analyze(t); assert not ({"R253", "R254"} & (d_ | s_))
    orig_lo = {off: lo for off, t, lo, hi, _ in INS}
    for k, (off, t, lo, hi, lb) in enumerate(INS):
        if off in REN:
            old_t, new_t, f = REN[off]
            assert t == old_t, (hex(off), t)
            lo = setf(lo, f)
            INS[k] = (off, new_t, lo, hi, lb)
            struct.pack_into("<QQ", data, toff + off, lo, hi)
    for soff, srcoff, stext, f in ADD:
        hi0 = [z for z in INS if z[0] == srcoff][0][3]
        lo0 = setf(orig_lo[srcoff], f)
        k = [i for i, z in enumerate(INS) if z[0] == 0x15d0][0]
        INS.insert(k, (soff, stext, lo0, hi0, False)); SYN.add(soff)
    # kodlama ile metin tutarli mi (Rd/Ra alanlari)
    for off, t, lo, hi, _ in INS:
        if off in REN or off in SYN:
            m = re.findall(r"R(\d+)", t)
            assert (lo >> 16) & 255 == int(m[0]) or t.startswith("LDSM"), (hex(off), t)
    # anlam korunuyor mu: her yeni deger, bir sonraki orijinal yazilisa kadar yalniz amaclanan komutlarca okunur
    o_ = [z[0] for z in INS]
    for (wo, reg), users in USERS.items():
        for z in INS[o_.index(wo) + 1:]:
            b_, op_, d_, s_, g_ = analyze(z[1])
            if reg in s_:
                assert z[0] in users, (hex(wo), reg, hex(z[0]), z[1])
            if reg in d_:
                break
    print("yeniden adlandirma (%s): %d komut, +%d komut" % (RENM, len(REN), len(ADD)))
if OPT.get("sched", "1") == "0":
    assert not SYN, "eklenen komut siralama olmadan yazilamaz"
    open(dst, "wb").write(data); print("yalniz yeniden adlandirma yazildi", dst); sys.exit(0)

def tgt(t):
    m = re.search(r"BRA(?:\.U)?\s+(?:!?U?P\w+,\s*)?(0x[0-9a-f]+)", t)
    return int(m.group(1), 16) if m else None

# ---- dongu: geri dallanma BRA.U UP0, <bas>
back = [(o, tgt(t)) for o, t, lo, hi, _ in INS if t.startswith("BRA.U") and tgt(t) is not None and tgt(t) < o]
assert len(back) == 1, back
LEND, RS = back[0]
# bolge sonu: ilk dal hedefi bolge disina (dongu sonu kuyrugu) giden kosullu dal
cand = [o for o, t, lo, hi, _ in INS if RS <= o < LEND and t.startswith("@") and " BRA " in t and tgt(t) > o]
RE = None
for o in cand:
    t = [x for x in INS if x[0] == o][0][1]
    blk_end = tgt(t)
    body = [x for x in INS if o < x[0] < blk_end]
    if any(" BRA " in x[1] or x[1].startswith("BRA") for x in body):
        RE = o; break
assert RE is not None
if OPT.get("keeplast", "1") == "1":
    # son hash blogu (6. grubun akumulatorleri) dalli kalir: hash olmayan adimlarda atlanir, bolge bu dalda biter
    RE = max(o for o in cand if o < RE)
print("fonksiyon %s, dongu %x..%x, bolge %x..%x" % (fname, RS, LEND, RS, RE))

class N:
    pass
nodes, fill = [], 0
hashblk = set()
for o, t, lo, hi, _ in INS:
    if not (RS <= o < RE):
        continue
    if IFC and re.match(r"@P0 BRA ", t) and tgt(t) <= RE:
        for x in INS:
            if o < x[0] < tgt(t):
                hashblk.add(x[0])
        fill += 1; continue
    if t == "NOP":
        fill += 1; continue
    n = N(); n.off, n.t, n.lo, n.hi = o, t, lo, hi
    if o in hashblk:
        assert not t.startswith("@") and (lo >> 12) & 0xF == 7, t
        n.lo = (lo & ~0xF000) | 0x8000; n.t = "@!P0 " + t
    n.b, n.op, n.d, n.s, n.g = analyze(n.t)
    if n.g:
        n.s = n.s | n.d          # kosullu yazma: eski deger korunur
    n.c = ctl(n.hi)
    n.vl = n.b in VL_OPS or n.c["wbar"] != 7 or n.c["rbar"] != 7
    n.mem = n.b in MEM_OPS
    nodes.append(n)
NN = len(nodes)
print("bolge komutu %d, dugum %d, dolgu (NOP/dal) %d, hash blogu komutu %d" % ((RE - RS) // 16, NN, fill, len(hashblk)))

# orijinal statik zaman (bolge icinde)
t0 = {}
tt = 0
for o, t, lo, hi, _ in INS:
    if RS <= o < RE:
        t0[o] = tt; tt += 0 if o in SYN else max(1, ctl(hi)["stall"])
ORIG_LEN = tt
odist = lambda a, b: t0[b.off] - t0[a.off]

# gozlenen en kisa ptxas mesafeleri (sabit gecikmeli uretici -> tuketici), tum fonksiyonlardan
OBS = {}
for fn, L in parse_listing(listing).items():
    A, tt = [], 0
    leaders = {tgt(x[1]) for x in L if "BRA" in x[1]}
    for o, t, lo, hi, _ in L:
        b, op, d, s, g = analyze(t); c = ctl(hi)
        A.append((o, b, d, s, c, tt)); tt += max(1, c["stall"])
    for i, (o, b, d, s, c, ta) in enumerate(A):
        if b in VL_OPS or c["wbar"] != 7 or not d:
            continue
        for j in range(i + 1, min(len(A), i + 40)):
            o2, b2, d2, s2, c2, tb = A[j]
            if o2 in leaders or A[j - 1][1] in CF_OPS:
                break
            if d & s2:
                OBS[(b, b2)] = min(OBS.get((b, b2), 999), tb - ta); break
            if d & d2:
                break

INT = {"LOP3", "IADD3", "SHF", "LEA", "ISETP", "PRMT", "SEL", "IMAD", "IADD", "MOV", "IABS", "VIADD", "BMSK", "POPC", "FLO"}
def raw_need(a, b):
    if a.b == "IMMA":
        return IMMA_LAT
    if b.b == "IMMA":
        return min(odist(a, b), 16)
    o = OBS.get((a.b, b.b))
    return o if o is not None else min(odist(a, b), 16)

# ---- bagimlilik kenarlari (i -> j, en az mesafe)
E = [dict() for _ in range(NN)]
P = [dict() for _ in range(NN)]
def edge(i, j, dmin):
    if i == j:
        return
    if E[i].get(j, -1) < dmin:
        E[i][j] = dmin; P[j][i] = dmin
VLDEP = set()   # (uretici, tuketici): degisken gecikmeli veri bagimliligi (zamanlamada tahmini gecikme)
VLSB = {}   # dugum -> (bariyer, vekil dugum) : sonucu hangi bariyerle beklenir
for i, a in enumerate(nodes):
    if a.vl and a.b not in ("STS", "BAR") and a.d:
        if a.c["wbar"] != 7:
            VLSB[i] = (a.c["wbar"], i)
        else:   # bariyersiz: ayni kuyruktaki bir sonraki bariyerli yukleme ile birlikte tamamlanir (sirali)
            for j in range(i + 1, NN):
                if nodes[j].b in ("LDS", "LDSM") and nodes[j].c["wbar"] != 7:
                    VLSB[i] = (nodes[j].c["wbar"], j); break
            assert i in VLSB, a.t
for j, b in enumerate(nodes):
    for i in range(j - 1, -1, -1):
        a = nodes[i]
        raw, waw, war = a.d & b.s, a.d & b.d, a.s & b.d
        if not (raw or waw or war):
            continue
        if raw or waw:
            if i in VLSB:
                edge(VLSB[i][1], j, 1); edge(i, j, 1); VLDEP.add((i, j))
            else:
                edge(i, j, raw_need(a, b) if raw else min(odist(a, b), IMMA_LAT if a.b == "IMMA" else 16))
        if war:
            if a.b == "IMMA":
                edge(i, j, 8)
            elif a.vl and a.c["rbar"] != 7:
                edge(i, j, 1)
            elif a.vl:
                edge(i, j, min(odist(a, b), 64))
            else:
                edge(i, j, min(odist(a, b), 4))
mems = [i for i, n in enumerate(nodes) if n.mem]
for x, y in zip(mems, mems[1:]):
    edge(x, y, 1)
immas = [i for i, n in enumerate(nodes) if n.b == "IMMA"]
for x, y in zip(immas, immas[1:]):
    edge(x, y, GAP)
# tuketiciler, ureticinin bariyeri yeniden kurulmadan once kalir (bekleme anlami degismesin)
arms = {}
for i, n in enumerate(nodes):
    for bar in (n.c["wbar"], n.c["rbar"]):
        if bar != 7:
            arms.setdefault(bar, []).append(i)
for i, (bar, px) in VLSB.items():
    nxt = [k for k in arms.get(bar, []) if k > px]
    if not nxt:
        continue
    for j in E[i]:
        if j < nxt[0] and (nodes[i].d & (nodes[j].s | nodes[j].d)):
            edge(j, nxt[0], 1)
for i, n in enumerate(nodes):
    if n.c["rbar"] != 7:
        nxt = [k for k in arms[n.c["rbar"]] if k > i]
        if nxt:
            for j in list(E[i]):
                if j < nxt[0] and (n.s & nodes[j].d):
                    edge(j, nxt[0], 1)
# kontrol: kenarlar hep ileri (orijinal sira korunarak donguye girmez)
assert all(j > i for i in range(NN) for j in E[i])

# ---- liste zamanlama
VLLAT = {"LDS": 30, "LDSM": 30, "LDG": 400}
pipe_of = lambda n: "IMMA" if n.b == "IMMA" else "MIO" if n.b in ("LDS", "LDSM", "STS", "LDG") else "INT" if n.b in INT else "U" if n.b.startswith("U") else "X"
occ = {"IMMA": 1, "MIO": 4, "INT": 2, "U": 1, "X": 1}
H = [0] * NN
for i in range(NN - 1, -1, -1):
    H[i] = max([d + H[j] for j, d in E[i].items()] + [1])

def schedule(minstart, endpad):
    T, order, busy, t = {}, [], {}, 0
    npred = [len(P[j]) for j in range(NN)]
    ready = {j for j in range(NN) if npred[j] == 0}
    def rt(j):
        r = minstart.get(j, 0)
        for i, d in P[j].items():
            r = max(r, T[i] + d)
            if (i, j) in VLDEP and VLSB[i][1] in T:
                r = max(r, T[VLSB[i][1]] + VLLAT.get(nodes[VLSB[i][1]].b, 30))
        return r
    while len(order) < NN:
        cands = [(j, rt(j)) for j in ready]
        ok = [(j, r) for j, r in cands if r <= t and busy.get(pipe_of(nodes[j]), 0) <= t]
        if not ok:
            t = min(max(r, busy.get(pipe_of(nodes[j]), 0)) for j, r in cands); continue
        im = [x for x in ok if nodes[x[0]].b == "IMMA"]
        j = im[0][0] if im else max(ok, key=lambda x: (H[x[0]], -x[0]))[0]
        T[j] = t; order.append(j); ready.discard(j)
        busy[pipe_of(nodes[j])] = t + occ[pipe_of(nodes[j])]
        for k in E[j]:
            npred[k] -= 1
            if npred[k] == 0:
                ready.add(k)
        t += 1
    END = max(T[i] + 1 for i in range(NN)) + endpad
    return T, order, END

NOPW = [x for x in INS if x[1] == "NOP"][0]
def item(o, t, lo, hi):
    b, op, d, s, g = analyze(t)
    if g:
        s = s | d
    return dict(t=t, lo=lo, hi=hi, c=ctl(hi), d=d, s=s, b=b, node=None, off=o, key=o)

def build(T, order, END):
    """komut akisi + NOP dolgu (statik bosluk > 15 ise NOP; kalan NOP'lar en uzun beklemeleri boler)"""
    seq = []
    for k, j in enumerate(order):
        nt = T[order[k + 1]] if k + 1 < len(order) else END
        g = nt - T[j]
        st = min(g, 15)
        seq.append([j, st]); g -= st
        while g > 0:
            s2 = min(g, 15); seq.append([None, s2]); g -= s2
    nf = (RE - RS) // 16 - len(seq)
    if nf < 0:
        return None
    while nf > 0:
        k = max(range(len(seq)), key=lambda k: seq[k][1])
        if seq[k][1] < 2:
            break
        seq[k][1] -= 1; seq.insert(k + 1, [None, 1]); nf -= 1
    while nf > 0:
        seq.append([None, 1]); nf -= 1
    reg = []
    for j, st in seq:
        if j is None:
            c = ctl(NOPW[3]); c.update(stall=st, wait=0, wbar=7, rbar=7, reuse=0, yld=1)
            reg.append(dict(t="NOP", lo=NOPW[2], hi=NOPW[3], c=c, d=set(), s=set(), b="NOP", node=None, key=-1))
        else:
            n = nodes[j]
            c = dict(n.c); c.update(stall=st, reuse=0, wait=0)
            reg.append(dict(t=n.t, lo=n.lo, hi=n.hi, c=c, d=n.d, s=n.s, b=n.b, node=j, key=n.off))
    return reg

LOADS = ("LDS", "LDSM", "LDG", "LDC", "LDCU", "LD", "LDL")
def run(stream, st, fix, note=None):
    """bekleme benzetimi. st: (pend_w yazmac->bariyerler, pend_r yazmac->bariyerler); fix: eksik beklemeyi ekle"""
    pw, pr = st
    added = 0
    for k, x in enumerate(stream):
        need = 0
        for r in x["s"] | x["d"]:
            for b in pw.get(r, ()):
                need |= 1 << b
        if x["b"] not in LOADS:   # ayni kuyruktaki yukleme sirali yazar (ptxas da boyle varsayiyor)
            for r in x["d"]:
                for b in pr.get(r, ()):
                    need |= 1 << b
        if need & ~x["c"]["wait"]:
            if fix:
                x["c"]["wait"] |= need; added += 1
            elif note is not None:
                note.append(x["t"])
        w = x["c"]["wait"]
        if w:
            for m in (pw, pr):
                for r in list(m):
                    m[r] = {b for b in m[r] if not (w >> b & 1)}
                    if not m[r]:
                        del m[r]
        vl = x["b"] in VL_OPS or x["c"]["wbar"] != 7 or x["c"]["rbar"] != 7
        if x["d"]:
            if x["c"]["wbar"] != 7:
                for r in x["d"]:
                    pw[r] = {x["c"]["wbar"]}
            elif vl and x["b"] in ("LDS", "LDSM"):
                nb = [y["c"]["wbar"] for y in stream[k + 1:] if y["b"] in ("LDS", "LDSM") and y["c"]["wbar"] != 7]
                assert nb, x["t"]
                for r in x["d"]:
                    pw[r] = {nb[0]}
            else:
                for r in x["d"]:
                    pw.pop(r, None)
        if x["c"]["rbar"] != 7:
            for r in x["s"]:
                pr[r] = pr.get(r, set()) | {x["c"]["rbar"]}
    return added
def cp_st(st):
    return ({r: set(v) for r, v in st[0].items()}, {r: set(v) for r, v in st[1].items()})
def merge(a, b):
    for m, n in zip(a, b):
        for r, v in n.items():
            m[r] = m.get(r, set()) | v
    return a

pro = [item(*x[:4]) for x in INS if x[0] < RS]
pre = [x for x in pro if x["off"] >= 0x880]
origreg = [item(*x[:4]) for x in INS if RS <= x[0] < RE]
toffs = [x[0] for x in INS if RE <= x[0] <= LEND]
paths = []
def walk(i, acc):
    if i >= len(toffs):
        paths.append(acc); return
    o = toffs[i]; t_ = [x for x in INS if x[0] == o][0][1]
    acc = acc + [o]
    if t_.startswith("BRA.U"):
        paths.append(acc); return
    if t_.startswith("@") and " BRA " in t_:
        walk(toffs.index(tgt(t_)), acc)
    walk(i + 1, acc)
walk(0, [])
note = []
run(pro, ({}, {}), False, note)
print("giris kodunda model farki:", len(note), note[:3])

def waits(reg):
    """bolge + kuyruk bekleme maskeleri (kuyruk her yol icin ayri; durumlar birlesir); kuyruk ogeleri yeni kopya"""
    tail = {x[0]: item(*x[:4]) for x in INS if RE <= x[0] <= LEND}
    st = ({}, {})
    run(pro, st, False)
    tot = 0
    for it in range(4):
        tot += run(reg, st, True)
        outs = None
        for pth in paths:
            s2 = cp_st(st)
            tot += run([tail[o] for o in pth], s2, True)
            outs = s2 if outs is None else merge(outs, s2)
        st = outs
    return tail, tot

def req(a, b, kind):
    if kind == "RAW":
        return IMMA_LAT if a["b"] == "IMMA" else 16 if b["b"] == "IMMA" else OBS.get((a["b"], b["b"]), 16)
    if kind == "WAW":
        return IMMA_LAT if a["b"] == "IMMA" else 16
    return 8 if a["b"] == "IMMA" else 4
def fixed(x):
    return not (x["b"] in VL_OPS or x["c"]["wbar"] != 7 or x["c"]["rbar"] != 7)
def pairs(stream):
    """[(segment, oge)] -> {(a_anahtar, b_anahtar, tur): (mesafe, gerekli, b_segment)} yalniz segmentler arasi"""
    out, tt, lastw, rd = {}, 0, {}, {}
    def put(key, dd, rq, sb):
        if key not in out or dd < out[key][0]:
            out[key] = (dd, rq, sb)
    for seg, x in stream:
        x["_t"] = tt
        for r in x["s"]:
            if r in lastw and lastw[r][0] != seg and fixed(lastw[r][1]):
                a = lastw[r][1]; put((a["key"], x["key"], "RAW"), tt - a["_t"], req(a, x, "RAW"), seg)
        for r in x["d"]:
            if r in lastw and lastw[r][0] != seg and fixed(lastw[r][1]):
                a = lastw[r][1]; put((a["key"], x["key"], "WAW"), tt - a["_t"], req(a, x, "WAW"), seg)
            for sa, a in rd.get(r, []):
                if sa != seg and fixed(a):
                    put((a["key"], x["key"], "WAR"), tt - a["_t"], req(a, x, "WAR"), seg)
        for r in x["s"]:
            rd.setdefault(r, []).append((seg, x))
        for r in x["d"]:
            lastw[r] = (seg, x); rd[r] = []
        tt += max(1, x["c"]["stall"])
    return out
def boundary(reg, tail):
    allp = {}
    streams = [[("p", x) for x in pre] + [("r", x) for x in reg]]
    for pth in paths:
        streams.append([("r", x) for x in reg] + [("t", tail[o]) for o in pth] + [("r2", x) for x in reg])
    for st_ in streams:
        for k, v in pairs(st_).items():
            if k not in allp or v[0] < allp[k][0]:
                allp[k] = v
    return allp
otail = {x[0]: item(*x[:4]) for x in INS if RE <= x[0] <= LEND}
ORIGP = boundary(origreg, otail)

minstart, endpad = {}, 0
node_of = {n.off: i for i, n in enumerate(nodes)}
for attempt in range(20):
    T, order, END = schedule(minstart, endpad)
    reg = build(T, order, END)
    if reg is None:
        raise SystemExit("NOP dolgusu yetersiz")
    tail, tot = waits(reg)
    viol = []
    for k, (dd, rq, sb) in boundary(reg, tail).items():
        need = min(rq, ORIGP.get(k, (rq,))[0])
        if dd < need:
            viol.append((k, need - dd, sb))
    if not viol:
        break
    for (a, b, kind), defi, sb in viol:
        print("  sinir: %x -> %x %s eksik %d (%s)" % (a, b, kind, defi, sb))
        if sb in ("r", "r2") and b in node_of:
            minstart[node_of[b]] = T[node_of[b]] + defi
        else:
            endpad += defi
else:
    raise SystemExit("sinir kosullari saglanamadi")
print("statik bolge suresi: orijinal %d dongu -> yeni %d dongu (IMMA %d x %d = %d); eklenen bekleme %d" % (
    ORIG_LEN, END, len(immas), GAP, len(immas) * GAP, tot))

# ---- bagimsiz denetim: tum kenarlar yeni akista dogru sirada ve mesafede mi
pos, tnew = {}, {}
tt = 0
for k, x in enumerate(reg):
    if x["node"] is not None:
        pos[x["node"]] = k; tnew[x["node"]] = tt
    tt += max(1, x["c"]["stall"])
bad = 0
for i in range(NN):
    for j, d in E[i].items():
        if not (pos[i] < pos[j] and tnew[j] - tnew[i] >= d):
            bad += 1; print("IHLAL", nodes[i].t, "->", nodes[j].t, d, tnew[j] - tnew[i])
# her degisken gecikmeli uretici -> tuketici arasinda uretici bariyerinin beklenmesi (bekleme benzetimi bagimsiz tekrar)
chk = []
st = ({}, {}); run(pro, st, False)
for it in range(3):
    run(reg, st, False, chk)
    outs = None
    for pth in paths:
        s2 = cp_st(st); run([tail[o] for o in pth], s2, False, chk); outs = s2 if outs is None else merge(outs, s2)
    st = outs
assert not chk, chk[:5]
ii = [tnew[i] for i in immas]
print("IMMA araliklari: en az %d, en cok %d; dugum sayisi %d, akista %d" % (
    min(b - a for a, b in zip(ii, ii[1:])), max(b - a for a, b in zip(ii, ii[1:])), NN, sum(1 for x in reg if x["node"] is not None)))
assert bad == 0 and sorted(x["node"] for x in reg if x["node"] is not None) == list(range(NN))
if "dbg" in OPT or "list" in OPT:
    tt = 0
    for x in reg:
        c = x["c"]
        print("  t=%4d S%-2d %s%s%s %s" % (tt, c["stall"], "w%d" % c["wbar"] if c["wbar"] != 7 else "  ", "r%d" % c["rbar"] if c["rbar"] != 7 else "  ",
              " W%02x" % c["wait"] if c["wait"] else "    ", x["t"][:80]))
        tt += max(1, c["stall"])
if "dry" in OPT:
    sys.exit(0)
for k, x in enumerate(reg):
    struct.pack_into("<QQ", data, toff + RS + 16 * k, x["lo"], setctl(x["hi"], x["c"]))
for o, x in tail.items():
    struct.pack_into("<QQ", data, toff + o, x["lo"], setctl(x["hi"], x["c"]))
# son denetim: bolge disi baytlar ayni; bolgedeki komut kodlari (kontrol bitleri haric) = dugumler + NOP'lar
orig = open(src, "rb").read()
CM = ((1 << 23) - 1) << 41
def body(b, o):
    lo, hi = struct.unpack_from("<QQ", b, toff + o); return (lo, hi & ~CM)
for o in range(0, tsize, 16):
    if not (RS <= o <= LEND):
        assert body(data, o) == body(orig, o)
from collections import Counter
got = Counter(body(data, o) for o in range(RS, RE, 16))
want = Counter([(n.lo, n.hi & ~CM) for n in nodes] + [(NOPW[2], NOPW[3] & ~CM)] * ((RE - RS) // 16 - NN))
assert got == want, "bolge komut kumesi uyusmuyor"
assert data[:toff] == orig[:toff] and data[toff + tsize:] == orig[toff + tsize:]
open(dst, "wb").write(data)
print("yazildi", dst)
