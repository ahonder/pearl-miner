"""sm_120 SASS ara temsili: cuobjdump listesi -> komutlar (ofset, metin, lo, hi), okuma/yazma kumeleri, kontrol bitleri."""
import re

def parse_listing(text, func=None):
    """cuobjdump -sass ciktisi -> {fonksiyon: [(ofset, metin, lo, hi, etiket_once)]} (yalniz son arch blogu)"""
    L = text.splitlines()
    out, cur, lab = {}, None, False
    i = 0
    while i < len(L):
        l = L[i]
        m = re.match(r"\s*Function : (\S+)", l)
        if m:
            cur = m.group(1); out[cur] = []; lab = False; i += 1; continue
        if re.match(r"\s*\.L_x_\d+:", l):
            lab = True; i += 1; continue
        m = re.match(r"\s*/\*([0-9a-f]{4,})\*/\s+(.*?)\s*;\s*/\* (0x[0-9a-f]+) \*/", l)
        if m and cur is not None and i + 1 < len(L):
            m2 = re.search(r"/\* (0x[0-9a-f]+) \*/", L[i + 1])
            out[cur].append((int(m.group(1), 16), m.group(2), int(m.group(3), 16), int(m2.group(1), 16), lab))
            lab = False; i += 2; continue
        i += 1
    return out

def ctl(hi):
    return dict(stall=(hi >> 41) & 0xF, yld=(hi >> 45) & 1, wbar=(hi >> 46) & 7, rbar=(hi >> 49) & 7, wait=(hi >> 52) & 0x3F, reuse=(hi >> 58) & 0xF)

def setctl(hi, c):
    hi &= ~(((1 << 21) - 1) << 41)
    return hi | (c["stall"] << 41) | (c["yld"] << 45) | (c["wbar"] << 46) | (c["rbar"] << 49) | (c["wait"] << 52) | (c["reuse"] << 58)

def _regs(tok, n):
    tok = tok.strip()
    tok = re.sub(r"^[-!~|]+", "", tok).split(".")[0] if not tok.startswith("desc") else tok
    m = re.match(r"^(U?R)(\d+)$", tok)
    if m:
        return {"%s%d" % (m.group(1), int(m.group(2)) + j) for j in range(n)}
    m = re.match(r"^(U?P)(\d)$", tok)
    if m:
        return {tok}
    return set()

def _mem(tok):
    r = set()
    for x, w in re.findall(r"(U?R\d+)(\.64)?", tok):
        if x in ("RZ", "URZ"):
            continue
        r |= _regs(x, 2 if w else 1)
    return r

VL_OPS = {"LDS", "LDSM", "LDG", "LD", "LDL", "STS", "STG", "ST", "STL", "LDGSTS", "RED", "ATOM", "ATOMS", "SHFL", "MUFU",
          "I2F", "F2I", "S2R", "LDC", "LDCU", "BAR", "DEPBAR", "LDGDEPBAR", "S2UR", "CS2R"}
MEM_OPS = {"LDS", "LDSM", "LDG", "LD", "LDL", "STS", "STG", "ST", "STL", "LDGSTS", "RED", "ATOM", "ATOMS", "BAR", "MEMBAR", "DEPBAR", "LDGDEPBAR"}
CF_OPS = {"BRA", "EXIT", "RET", "CALL", "BSSY", "BSYNC", "WARPSYNC", "BREAK", "JMP", "JMX", "BRX", "KILL"}

def analyze(t):
    """komut metni -> (taban opkod, tam opkod, yazilan kume, okunan kume, koruyucu)"""
    guard = None
    m = re.match(r"(@!?)(U?P[T\d])\s+", t)
    s, d = set(), set()
    if m:
        guard = m.group(1) + m.group(2)
        if m.group(2) not in ("PT", "UPT"):
            s.add(m.group(2))
        t = t[m.end():]
    op = t.split()[0]
    base = op.split(".")[0]
    rest = t[len(op):].strip()
    args = [a.strip() for a in re.split(r",(?![^\[]*\])", rest)] if rest else []
    sfx = op.split(".")[1:]
    if base == "IMMA" or base == "HMMA":
        d = _regs(args[0], 4); s |= _regs(args[1], 4) | _regs(args[2], 2) | _regs(args[3], 4)
        return base, op, d, s, guard
    if base == "LDSM":
        n = {"1": 1, "2": 2, "4": 4}[sfx[-1]] * (2 if "MT1616" in op else 1)
        d = _regs(args[0], n); s |= _mem(args[1])
        return base, op, d, s, guard
    w = 4 if "128" in sfx else 2 if ("64" in sfx or "WIDE" in sfx) else 1
    if base in ("STS", "STG", "ST", "STL", "RED", "ATOMS"):
        s |= _mem(args[0]) | _regs(args[1], w)
        return base, op, d, s, guard
    if base in ("LDS", "LDG", "LD", "LDL", "LDC", "LDCU"):
        d = _regs(args[0], 2 if base.endswith("U") and "64" in sfx else w); s |= _mem(args[1]) if len(args) > 1 else set()
        return base, op, d, s, guard
    if base in ("BRA",):
        for a in args:
            s |= _regs(a, 1)
        return base, op, d, s, guard
    if base in ("BAR", "NOP", "EXIT", "DEPBAR", "LDGDEPBAR", "MEMBAR"):
        return base, op, d, s, guard
    if base == "CS2R":
        return base, op, _regs(args[0], 2 if "32" not in sfx else 1), s, guard
    if base in ("ISETP", "UISETP", "FSETP"):
        d = _regs(args[0], 1) | _regs(args[1], 1)
        for a in args[2:]:
            s |= _regs(a, 1)
        return base, op, d, s, guard
    # genel ALU: ilk islenen hedef; IADD3/LOP3 ile tasima P'leri
    if not args:
        return base, op, d, s, guard
    d = _regs(args[0], w)
    k = 1
    while k < len(args) and re.match(r"^U?P\d$", args[k]) and base in ("IADD3", "LEA", "IMAD", "LOP3", "PLOP3", "IADD"):
        d |= _regs(args[k], 1); k += 1
    while k < len(args) and args[k] in ("PT", "UPT"):
        k += 1
    for a in args[k:]:
        if "[" in a:
            s |= _mem(a)
        else:
            s |= _regs(a, 2 if ("64" in sfx and base in ("IADD", "IMAD", "MOV", "SHF")) else 1)
    return base, op, d, s, guard
