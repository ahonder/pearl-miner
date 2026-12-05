import re
class K:
    def __init__(s, path):
        s.lines = open(path, newline='').read().split('\n')
        s.ins = [i for i, l in enumerate(s.lines) if re.search(r"\[B[-0-5]{6}:R.:W.:.:S\d\d\]\s+/\*[0-9a-f]{4}\*/", l)]
    def find(s, off):
        for i in s.ins:
            if s.lines[i] is not None and '/*%04x*/' % off in s.lines[i]: return i
        raise KeyError(hex(off))
    def ctl(s, off, c):
        i = s.find(off); s.lines[i] = re.sub(r"\[B[-0-5]{6}:R.:W.:.:S\d\d\]", c, s.lines[i], 1)
    def text(s, off, t):
        i = s.find(off); s.lines[i] = re.sub(r"(/\*[0-9a-f]{4}\*/\s+).*?;", lambda m: m.group(1) + t + ' ;', s.lines[i], 1)
    def move(s, offs, after):
        blk = [s.lines[s.find(o)] for o in offs]
        for o in offs:
            i = s.find(o); s.lines[i] = None
        s.lines = [l for l in s.lines if l is not None]
        j = s.lines.index(next(l for l in s.lines if '/*%04x*/' % after in l))
        s.lines[j + 1:j + 1] = blk
        s.__init__.__func__  # noop
        s.ins = [i for i, l in enumerate(s.lines) if re.search(r"\[B[-0-5]{6}:R.:W.:.:S\d\d\]\s+/\*[0-9a-f]{4}\*/", l)]
    def save(s, path):
        # yeniden numarala
        ins = [i for i, l in enumerate(s.lines) if re.search(r"\[B[-0-5]{6}:R.:W.:.:S\d\d\]\s+/\*[0-9a-f]{4}\*/", l)]
        base = int(re.search(r"/\*([0-9a-f]{4})\*/", s.lines[ins[0]]).group(1), 16)
        for n, i in enumerate(ins):
            s.lines[i] = re.sub(r"/\*[0-9a-f]{4}\*/", '/*%04x*/' % (base + 16 * n), s.lines[i], 1)
        open(path, 'w', newline='').write('\n'.join(s.lines))
