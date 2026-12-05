"""SASS yeniden siralayici (sm_120 / sm_86 cubin): IMMA iceren bloklarda sabit gecikmeli ALU komutlarini
IMMA'larin arasina dagitir. Bellek/IMMA/kontrol komutlarinin goreli sirasi degismez.
Kullanim: python sass_sched.py <girdi.cubin> <cikti.cubin> <cuobjdump> [kapasite]
Guvenlik: bagimlilik sirasi korunur; sabit gecikmeli uretici->tuketici statik mesafesi orijinalden kisa olamaz
(64 dongu ile sinirli); blok sinirlarinda da ayni kural; reuse bitleri temizlenir."""
import os, re, struct, subprocess, sys

src, dst, cuobj = sys.argv[1:4]
CAPX = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
data = bytearray(open(src, "rb").read())
shoff = struct.unpack_from("<Q", data, 0x28)[0]
shentsize, shnum, shstrndx = struct.unpack_from("<HHH", data, 0x3A)
secs = [struct.unpack_from("<IIQQQQIIQQ", data, shoff + i * shentsize) for i in range(shnum)]
stro = secs[shstrndx][4]
def sname(s):
    o = stro + s[0]; e = data.index(b"\0", o); return data[o:e].decode()
text = [s for s in secs if sname(s).startswith(".text.") and "k68" in sname(s)]
toff = text[0][4]

sass = subprocess.run([cuobj, "-sass", src], capture_output=True, text=True).stdout
ins, lab = [], False
for l in sass.splitlines():
    if re.match(r"\s*\.L_x_\d+:", l):
        lab = True; continue
    m = re.match(r"\s*/\*([0-9a-f]{4,})\*/\s+(.*?)\s*;\s*/\*", l)
    if m:
        ins.append(dict(off=int(m.group(1), 16), t=m.group(2), lab=lab)); lab = False

def word(off):
    return struct.unpack_from("<QQ", data, toff + off)
def ctl(hi):
    return dict(stall=(hi >> 41) & 0xF, yld=(hi >> 45) & 1, wbar=(hi >> 46) & 7, rbar=(hi >> 49) & 7, wait=(hi >> 52) & 0x3F, reuse=(hi >> 58) & 0xF)
def setctl(hi, c):
    hi &= ~(((1 << 21) - 1) << 41)
    return hi | (c["stall"] << 41) | (c["yld"] << 45) | (c["wbar"] << 46) | (c["rbar"] << 49) | (c["wait"] << 52) | (c["reuse"] << 58)

ALU = {"IADD3", "LOP3", "PRMT", "SHF", "MOV", "LEA", "SEL", "ISETP", "IMAD", "IABS", "VIADD", "IADD", "SHL", "SHR", "BFE", "BFI", "PLOP3", "P2R", "R2P", "FLO", "POPC", "BMSK", "LOP", "IMNMX", "VIMNMX"}
CF = {"BRA", "EXIT", "RET", "CALL", "BSSY", "BSYNC", "WARPSYNC", "BAR", "BREAK", "JMP", "JMX", "BRX", "NANOSLEEP", "YIELD", "KILL", "ERRBAR", "MEMBAR", "DEPBAR", "CCTL", "S2R", "CS2R", "S2UR"}

def regset(tok, n):
    tok = tok.strip().lstrip("-!~|").replace("|", "")
    m = re.match(r"(U?R)(\d+)", tok)
    if m and not tok.startswith(("RZ", "URZ")):
        return {"%s%d" % (m.group(1), int(m.group(2)) + j) for j in range(n)}
    m = re.match(r"(U?P)(\d)", tok)
    if m:
        return {m.group(0)}
    return set()
def analyze(t):
    guard = set()
    m = re.match(r"@!?(U?P\d)\s+", t)
    if m:
        guard = {m.group(1)}; t = t[m.end():]
    op = t.split()[0]; base = op.split(".")[0]
    rest = t[len(op):]
    args = [a.strip() for a in re.split(r",(?![^\[]*\])", rest)] if rest.strip() else []
    w = 4 if (".128" in op or op.endswith(".4")) else 2 if (".64" in op or ".WIDE" in op or op.endswith(".2")) else 1
    d, s = set(), set(guard)
    def memregs(a):
        r = set()
        for x in re.findall(r"U?R\d+(?:\.64)?", a):
            r |= regset(x, 2 if x.endswith(".64") else 1)
        return r
    if base == "IMMA":
        d = regset(args[0], 4); s |= regset(args[1], 4) | regset(args[2], 2) | regset(args[3], 4)
    elif base in ("STS", "STG", "ST", "STL", "RED", "ATOM", "ATOMS"):
        for a in args:
            s |= memregs(a) if "[" in a else regset(a, w)
    else:
        first = True
        for a in args:
            if "[" in a:
                s |= memregs(a); first = False; continue
            r = regset(a, w if first else (2 if (".WIDE" in op or ".64" in op) else 1))
            if first:
                d |= r; first = False
                continue
            # tasima/karsilastirma cikislari: ilk hedefin hemen arkasindaki P yazmaclari
            if r and all(x.startswith(("P", "UP")) for x in r) and base in ("IADD3", "LOP3", "LEA", "IMAD", "ISETP", "PLOP3") and not s - guard and len(d) < 3 and a == args[len(d)]:
                d |= r; continue
            s |= r
    return base, op, d, s

N = len(ins)
for i, x in enumerate(ins):
    lo, hi = word(x["off"])
    x["lo"], x["hi"] = lo, hi
    x["c"] = ctl(hi)
    x["base"], x["op"], x["d"], x["s"] = analyze(x["t"])
    vl = x["c"]["wbar"] != 7 or x["c"]["rbar"] != 7 or x["base"] in ("LDS", "LDSM", "LDG", "LD", "LDL", "STS", "STG", "ST", "STL", "LDGSTS", "RED", "ATOM", "ATOMS", "SHFL", "MUFU", "I2F", "F2I")
    x["fixed"] = not vl
    x["mov"] = (x["base"] in ALU) and not vl and x["c"]["wait"] == 0 and not x["t"].startswith("@") and not any(r.startswith("U") for r in x["d"])

# bloklar
blocks, cur = [], []
for i, x in enumerate(ins):
    if x["lab"] and cur:
        blocks.append(cur); cur = []
    cur.append(i)
    if x["base"] in CF:
        blocks.append(cur); cur = []
if cur:
    blocks.append(cur)

# orijinal statik zaman
t = 0
for x in ins:
    x["t0"] = t; t += max(1, x["c"]["stall"])

# gozlenen en kisa uretici->ilk tuketici mesafesi (opkod basina): derleyici gercek gecikmeden kisa yerlestirmez
LAT = {}
for bl_ in blocks:
    for k, a_ in enumerate(bl_):
        A = ins[a_]
        if not A["fixed"] or not A["d"]:
            continue
        for b_ in bl_[k + 1:]:
            if A["d"] & ins[b_]["s"]:
                d_ = ins[b_]["t0"] - A["t0"]
                kk_ = (A["base"], ins[b_]["base"])
                LAT[kk_] = min(LAT.get(kk_, 99), d_)
                break
            if A["d"] & ins[b_]["d"]:
                break
print("gozlenen gecikmeler:", dict(sorted(LAT.items())))

def deps(a, b):
    A, B = ins[a], ins[b]
    return bool(A["d"] & B["s"] or A["d"] & B["d"] or A["s"] & B["d"])

changed = 0
newo = {}
MAXBLK = int(os.environ.get("SCHED_MAXBLK", "999"))
for bl in blocks:
    if changed >= MAXBLK:
        break
    nimma = sum(1 for i in bl if ins[i]["base"] == "IMMA")
    if nimma < 8:
        continue
    skel = [i for i in bl if not ins[i]["mov"]]
    movs = [i for i in bl if ins[i]["mov"]]
    if not movs:
        continue
    pos = {i: k for k, i in enumerate(bl)}
    # her ALU icin izinli bosluk araligi (iskelet indeksleri arasinda): slot s = s. iskelet komutunun hemen arkasi (-1 = en bas)
    rng = {}
    for i in movs:
        lo_s, hi_s = -1, len(skel) - 1
        for k, j in enumerate(skel):
            hard = not ins[j]["fixed"] or ins[j]["base"] in CF or ins[j]["c"]["wait"] != 0   # bariyer bekleyenler de sinir; bellek/kontrol komutlarini asla gecme
            if pos[j] < pos[i] and (hard or deps(j, i)):
                lo_s = max(lo_s, k)
            if pos[j] > pos[i] and (hard or deps(i, j)):
                hi_s = min(hi_s, k - 1)
        rng[i] = (lo_s, hi_s)
    # ALU-ALU bagimliliklari: ust sinir geriye dogru daraltilir
    hi_eff = {}
    for x_ in reversed(movs):
        h = rng[x_][1]
        for y_ in movs:
            if pos[y_] > pos[x_] and deps(x_, y_):
                h = min(h, hi_eff[y_])
        hi_eff[x_] = h
    imma_slots = [k for k, j in enumerate(skel) if ins[j]["base"] == "IMMA"]
    cap = max(1, int(round(CAPX * len(movs) / max(1, len(imma_slots)))) + 1)
    fill = {}
    slot_of = {}
    for i in movs:
        lo_s = rng[i][0]
        for j in movs:
            if pos[j] < pos[i] and deps(j, i):
                lo_s = max(lo_s, slot_of[j])
        hi_s = hi_eff[i]
        s_ = lo_s
        while s_ < hi_s and fill.get(s_, 0) >= cap:
            s_ += 1
        slot_of[i] = s_
        fill[s_] = fill.get(s_, 0) + 1
    order = [i for i in movs if slot_of[i] == -1]
    for k, j in enumerate(skel):
        order.append(j)
        order += [i for i in movs if slot_of[i] == k]
    assert sorted(order) == sorted(bl)
    # gecerlilik: tum bagimli ciftlerin sirasi korunmus mu
    np_ = {i: k for k, i in enumerate(order)}
    for a in bl:
        for b in bl:
            if pos[a] < pos[b] and deps(a, b) and np_[a] > np_[b]:
                raise SystemExit("sira ihlali")
    if order == bl:
        continue
    # bekleme (stall) duzeltmesi: sabit gecikmeli uretici->tuketici statik mesafe >= min(orijinal, 64)
    base_t = ins[bl[0]]["t0"]
    newc = {i: dict(ins[i]["c"], reuse=0) for i in bl}
    tt, tn = 0, {}
    for k, b_ in enumerate(order):
        tn[b_] = tt
        need_t = tt
        for a_ in order[:k]:
            if ins[a_]["fixed"] and (ins[a_]["d"] & ins[b_]["s"] or ins[a_]["d"] & ins[b_]["d"]):
                need = min(ins[b_]["t0"] - ins[a_]["t0"], LAT.get((ins[a_]["base"], ins[b_]["base"]), 64)) if pos[a_] < pos[b_] else 64
                need_t = max(need_t, tn[a_] + need)
            elif ins[a_]["fixed"] and ins[a_]["s"] & ins[b_]["d"] and pos[a_] < pos[b_]:
                # WAR: okuyucu (ozellikle IMMA) yazmaci gec okuyabilir -> orijinal mesafe korunur
                need = min(ins[b_]["t0"] - ins[a_]["t0"], 64)
                need_t = max(need_t, tn[a_] + need)
        if need_t > tt:
            add = need_t - tt
            q = k - 1
            while add > 0 and q >= 0:
                p_ = order[q]
                inc = min(add, 15 - max(1, newc[p_]["stall"]))
                if inc > 0:
                    newc[p_]["stall"] = max(1, newc[p_]["stall"]) + inc; add -= inc
                q -= 1
            if add > 0:
                raise SystemExit("bekleme dagitilamadi")
            tt = 0
            for z in order[:k]:
                tn[z] = tt; tt += max(1, newc[z]["stall"])
            tn[b_] = tt
        tt += max(1, newc[b_]["stall"])
    # blok siniri: bloga onceki bloklardan gelen bagimliliklar (ilk 64 dongu) ve sonraki bloga gidenler
    tt, tn = 0, {}
    for i in order:
        tn[i] = tt; tt += max(1, newc[i]["stall"])
    end_new, end_old = tt, sum(max(1, ins[i]["c"]["stall"]) for i in bl)
    for b in order:
        rel_old = ins[b]["t0"] - base_t
        if rel_old < 64 and tn[b] < rel_old:
            # onceki bloktan gelen sabit gecikmeli girdi olabilir: blogu bastan dolgu ile kaydir
            first = order[0]
            newc[first]["stall"] = min(15, newc[first]["stall"] + (rel_old - tn[b]))
            tt, tn = 0, {}
            for i in order:
                tn[i] = tt; tt += max(1, newc[i]["stall"])
    end_new = tt
    for a in order:
        if ins[a]["fixed"] and ins[a]["d"]:
            old_gap = end_old - (ins[a]["t0"] - base_t)
            new_gap = end_new - tn[a]
            if old_gap < 64 and new_gap < old_gap:
                last = order[-1]
                newc[last]["stall"] = min(15, newc[last]["stall"] + (old_gap - new_gap))
                end_new += old_gap - new_gap
    newo[tuple(bl)] = (order, newc)
    if os.environ.get("SCHED_DEBUG"):
        for k, i in enumerate(order):
            X = ins[i]
            print("   %s%4x->%4x %-60s d=%s s=%s st=%d w=%x" % ("*" if i != bl[k] else " ", X["off"], ins[bl[k]]["off"], X["t"][:60],
                  sorted(X["d"]), sorted(X["s"]), newc[i]["stall"], newc[i]["wait"]))
    changed += 1
    print("blok @%x: %d komut, %d IMMA, %d ALU tasindi, eski %d dongu -> yeni %d dongu" % (
        ins[bl[0]]["off"], len(bl), nimma, sum(1 for k, i in enumerate(order) if i != bl[k]), end_old, end_new))
# --- tum program yeni sirada: VL ureticilerin bariyerlerini bekleme maskelerine ekle
final = []
for bl in blocks:
    if tuple(bl) in newo:
        order, newc = newo[tuple(bl)]
        final += [(i, newc[i], True) for i in order]
    else:
        final += [(i, dict(ins[i]["c"]), False) for i in bl]
pend_w, pend_r = {}, {}      # yazmac -> (bariyer, seq)
arm_seq = {}                 # bariyer -> son kurulma sirasi
waited = {}                  # bariyer -> son beklenme sirasi
added = 0
for seq, (i, c, mod) in enumerate(final):
    X = ins[i]
    need = 0
    for r in X["s"] | X["d"]:
        if r in pend_w:
            b_, sq = pend_w[r]
            if waited.get(b_, -1) <= sq:
                need |= 1 << b_
    for r in X["d"]:
        if r in pend_r:
            b_, sq = pend_r[r]
            if waited.get(b_, -1) <= sq:
                need |= 1 << b_
    if mod and os.environ.get("SCHED_DEBUG") and (need or c["wbar"] != 7 or c["rbar"] != 7 or c["wait"]):
        print("   F %4x %-40s wb=%d rb=%d wait=%x need=%x" % (X["off"], X["t"][:40], c["wbar"], c["rbar"], c["wait"], need))
    if mod and need & ~c["wait"]:
        c["wait"] |= need; added += 1
    for b_ in range(6):
        if c["wait"] >> b_ & 1:
            waited[b_] = seq
    if c["wbar"] != 7:
        arm_seq[c["wbar"]] = seq
        for r in X["d"]:
            pend_w[r] = (c["wbar"], seq)
    else:
        for r in X["d"]:
            pend_w.pop(r, None)
    if c["rbar"] != 7:
        for r in X["s"]:
            pend_r[r] = (c["rbar"], seq)
print("bekleme maskesi eklenen komut:", added)
for bl in blocks:
    if tuple(bl) not in newo:
        continue
    order, newc = newo[tuple(bl)]
    slots = [ins[i]["off"] for i in bl]
    for off, i in zip(slots, order):
        struct.pack_into("<QQ", data, toff + off, ins[i]["lo"], setctl(ins[i]["hi"], newc[i]))
open(dst, "wb").write(data)
print("degisen blok:", changed)
