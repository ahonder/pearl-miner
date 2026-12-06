"""RTX 50 (sm_120/sm_120a) cubin uzerinde surucu testi: surucu bizim .text SASS'imizi mi calistiriyor?
Kullanim: python sass120.py <girdi.cubin> <cikti.cubin> <mod> <cuobjdump>
  none : cubin aynen (nvcc -cubin yolu ile uretim fatbin'i ayni sonucu vermeli)
  brk  : dongudeki bir IMMA komutu NOP yapilir -> sonuc YANLIS cikmali (surucu .text'i calistiriyorsa)
  imma8: IMMA S15+NOP araliklari 16 yerine 8 dongu (donanim tensor hattini kendisi kisiyor mu?)
  capz : .nv.capmerc.text.* bolumu sifirlanir -> surucu bu bolume dayaniyorsa yukleme/sonuc bozulur
Ayrica SASS listesi 'SASSDUMP|' onekiyle yazdirilir (CI kaydindan cikarmak icin).
Kontrol bitleri (Volta+ duzeni, ust 64 bit): stall[41:45] yield[45] wbar[46:49] rbar[49:52] wait[52:58] reuse[58:62]"""
import re, struct, subprocess, sys

src, dst, mode, cuobj = sys.argv[1:5]
data = bytearray(open(src, "rb").read())

shoff = struct.unpack_from("<Q", data, 0x28)[0]
shentsize, shnum, shstrndx = struct.unpack_from("<HHH", data, 0x3A)
secs = [struct.unpack_from("<IIQQQQIIQQ", data, shoff + i * shentsize) for i in range(shnum)]
stro = secs[shstrndx][4]
def sname(s):
    o = stro + s[0]; e = data.index(b"\0", o); return data[o:e].decode()
print("ELF osabi %d abiver %d flags 0x%x" % (data[7], data[8], struct.unpack_from("<I", data, 0x30)[0]))
for s in secs:
    print("  bolum %-36s tur=0x%08x bayrak=0x%08x boyut=%d" % (sname(s), s[1], s[2], s[5]))
text = [s for s in secs if sname(s).startswith(".text.")]
assert len(text) == 1, "tek .text bekleniyordu"
toff, tsize = text[0][4], text[0][5]

r = subprocess.run([cuobj, "-sass", src], capture_output=True, text=True)
sass = r.stdout
for l in sass.splitlines():
    print("SASSDUMP|" + l)
ins = []   # (ofset, metin, dongu_icinde)
seen_lab = False
for l in sass.splitlines():
    if re.match(r"\s*\.L_x_\d+:", l):
        seen_lab = True; continue
    m = re.match(r"\s*/\*([0-9a-f]{4,})\*/\s+(.*?)\s*;\s*/\*", l)
    if m:
        ins.append((int(m.group(1), 16), m.group(2), seen_lab))
print("komut sayisi", len(ins), "metin bayt", tsize, "(%d komut)" % (tsize // 16))
if not ins:
    print("cuobjdump stderr:", r.stderr[:500])

def word(off):
    return struct.unpack_from("<QQ", data, toff + off)
def put(off, lo, hi):
    struct.pack_into("<QQ", data, toff + off, lo, hi)
def ctl(hi):
    return dict(stall=(hi >> 41) & 0xF, yld=(hi >> 45) & 1, wbar=(hi >> 46) & 7, rbar=(hi >> 49) & 7, wait=(hi >> 52) & 0x3F, reuse=(hi >> 58) & 0xF)
CTLMASK = ((1 << 23) - 1) << 41

if mode == "none":
    pass
elif mode == "brk":
    # ham opkod (alt 12 bit): IMMA 0x237, NOP 0x918 (Ampere ile ayni; listeden de dogrulanir)
    txt = {x[0]: x[1] for x in ins}
    allw = [(o, word(o)) for o in range(0, tsize, 16)]
    imma = [o for o, (lo, hi) in allw if lo & 0xFFF == 0x237]
    nops = [o for o, (lo, hi) in allw if lo & 0xFFF == 0x918]
    print("IMMA sayisi", len(imma), "NOP sayisi", len(nops))
    assert imma and nops, "IMMA ya da NOP bulunamadi"
    a = (imma[len(imma) // 2], txt.get(imma[len(imma) // 2], "?"))
    assert a[1] == "?" or a[1].split()[0].startswith("IMMA"), a
    la, ha = word(a[0]); ln, hn = word(nops[0])
    c = ctl(ha)
    # NOP kodlamasi + IMMA'nin bekleme/stall'i; IMMA'nin kurdugu bariyerler kaldirilir (7 = yok)
    c2 = dict(c, wbar=7, rbar=7, reuse=0)
    hi = (hn & ~CTLMASK) | (c2["stall"] << 41) | (c2["yld"] << 45) | (7 << 46) | (7 << 49) | (c2["wait"] << 52)
    put(a[0], ln, hi)
    print("NOP yapilan: /*%04x*/ %s  kontrol %s" % (a[0], a[1], c))
elif mode == "imma8":
    # ptxas ayni warp'ta IMMA'lari 16 dongu araliklarla dizer (IMMA S15 + NOP S1). Bu varyantta IMMA S7:
    # sonuc dogru + hiz ayni -> donanim tensor hattini kendisi kisiyor (el SASS'ta aralik serbest);
    # sonuc yanlis -> 16 dongu kati kural.
    n_ = 0
    for o in range(0, tsize - 32, 16):
        lo, hi = word(o); lo1, hi1 = word(o + 16); lo2, hi2 = word(o + 32)
        if lo & 0xFFF == 0x237 and (hi >> 41) & 0xF == 15 and lo1 & 0xFFF == 0x918 and lo2 & 0xFFF == 0x237:
            put(o, lo, (hi & ~(0xF << 41)) | (7 << 41)); n_ += 1
    print("IMMA S15 -> S7:", n_)
elif mode == "hs":
    # k85: 12a0..1380'deki 15 kosullu hash komutu (@!P0 LOP3) hash olmayan adimlarda da calisiyor (her biri ~1 tensor
    # dongusu yiyor - 1.57 olcumu). Onlerine "@P0 BRA 0x1390" konur; yer icin 1230'daki NOP cikarilir (IMMA araligi 15).
    txt = {x[0]: x[1] for x in ins}
    exp = {0x1220: "IMMA.16832.S8.S8 R44, R172.ROW, R240.COL, R44", 0x1230: "NOP",
           0x1240: "IMMA.16832.S8.S8 R224, R168.ROW, R240.COL, R224", 0x1250: "SHF.R.U32.HI R240, RZ, 0x10, R248.reuse",
           0x1290: "LDSM.8.MT1616.2 R236, [R240+UR5+0x8000]", 0x12a0: "@!P0 LOP3.LUT R6, R0, R6, R27, 0x96, !PT",
           0x1380: "@!P0 LOP3.LUT R4, R6, R7, R155, 0x96, !PT", 0x1390: "IADD3 R6, PT, PT, R232, 0x3f3f3f3f, -R236",
           0x13b0: "@P0 BRA 0x14c0"}
    for o, t in exp.items():
        assert txt.get(o) == t, (hex(o), txt.get(o), t)
    for o in range(0x12a0, 0x1390, 16):   # atlanan blok: yalniz kosullu LOP3, bekleme/bariyer yok
        lo, hi = word(o); c = ctl(hi)
        assert txt[o].startswith("@!P0 LOP3") and c["wait"] == 0 and c["wbar"] == 7 and c["rbar"] == 7, hex(o)
    for o in range(0x1240, 0x12a0, 16):   # 1240..1290 bir yukari
        put(o - 16, *word(o))
    blo, bhi = word(0x13b0)
    off = (0x1390 - (0x1290 + 16)) // 4
    assert 0 < off < 256 and blo == 0x400947
    nlo = (blo & ~(0xFF << 16)) | (off << 16)
    nhi = (bhi & ~(((1 << 21) - 1) << 41)) | (5 << 41) | (1 << 45) | (7 << 46) | (7 << 49)   # S5, Y, bariyer yok, bekleme yok
    put(0x1290, nlo, nhi)
    print("hash atlama dali eklendi: /*1290*/ @P0 BRA 0x1390 (lo=%x)" % nlo)
elif mode == "capz":
    cap = [s for s in secs if sname(s).startswith(".nv.capmerc.text.")]
    assert cap, "capmerc bolumu yok"
    o, n = cap[0][4], cap[0][5]
    data[o:o + n] = bytes(n)
    print("capmerc sifirlandi:", sname(cap[0]), n, "bayt")
else:
    sys.exit("bilinmeyen mod " + mode)
open(dst, "wb").write(data)
print("yazildi", dst, mode)
