"""Sabit dolgulu matrisler icin bellek dostu Merkle (pearl-blake3 ile bayt bayt ayni).

A ve B matrisleri sabit FILL baytlarindan olusur (A'nin ilk 8 bayti nonce). Tum veriyi RAM'e
acmak yerine yalnizca agacin hash katmanlari tutulur (yaprak basina 32 bayt) ve pay kaniti
bu katmanlardan kurulur. Katmanlar GPU'da (pearl_gpu.const_layers) ya da testte saf Python'la uretilir.
pearl-blake3 kurallari: yaprak = anahtarli BLAKE3 chunk CV (sayac = yaprak no), katman birlestirme
cift cift (tek kalan yukari aynen tasinir), son iki dugum ROOT bayragiyla birlesir."""
import struct

CHUNK = 1024
IV = (0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A, 0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19)
F_START, F_END, F_PARENT, F_ROOT, F_KEYED = 1, 2, 4, 8, 16
PERM = (2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8)
M32 = 0xFFFFFFFF


def _rotr(x, n):
    return ((x >> n) | (x << (32 - n))) & M32


def compress(cv, m, ctr, blen, flags):
    v = list(cv) + list(IV[:4]) + [ctr & M32, (ctr >> 32) & M32, blen, flags]
    m = list(m)

    def g(a, b, c, d, x, y):
        v[a] = (v[a] + v[b] + x) & M32; v[d] = _rotr(v[d] ^ v[a], 16)
        v[c] = (v[c] + v[d]) & M32; v[b] = _rotr(v[b] ^ v[c], 12)
        v[a] = (v[a] + v[b] + y) & M32; v[d] = _rotr(v[d] ^ v[a], 8)
        v[c] = (v[c] + v[d]) & M32; v[b] = _rotr(v[b] ^ v[c], 7)
    for r in range(7):
        g(0, 4, 8, 12, m[0], m[1]); g(1, 5, 9, 13, m[2], m[3]); g(2, 6, 10, 14, m[4], m[5]); g(3, 7, 11, 15, m[6], m[7])
        g(0, 5, 10, 15, m[8], m[9]); g(1, 6, 11, 12, m[10], m[11]); g(2, 7, 8, 13, m[12], m[13]); g(3, 4, 9, 14, m[14], m[15])
        if r < 6:
            m = [m[i] for i in PERM]
    return tuple(v[i] ^ v[i + 8] for i in range(8))


def kwords(key):
    return struct.unpack("<8I", key)


def cv_bytes(cv):
    return struct.pack("<8I", *cv)


def chunk_cv(keyw, data, counter):
    """1024 baytlik tam chunk'in anahtarli, kok olmayan CV'si."""
    cv = keyw
    for b in range(16):
        m = struct.unpack("<16I", data[b * 64:(b + 1) * 64])
        fl = F_KEYED | (F_START if b == 0 else 0) | (F_END if b == 15 else 0)
        cv = compress(cv, m, counter, 64, fl)
    return cv


def parent(keyw, l, r, root=False):
    return compress(keyw, tuple(l) + tuple(r), 0, 64, F_KEYED | F_PARENT | (F_ROOT if root else 0))


def layers_from_leaves(keyw, leaves, combine=None):
    """leaves: CV listesi (tuple). pearl-blake3 ile ayni katman listesi (son eleman [kok])."""
    layers = [list(leaves)]
    while len(layers[-1]) > 2:
        prev = layers[-1]
        nxt = [parent(keyw, prev[i], prev[i + 1]) if i + 1 < len(prev) else prev[i] for i in range(0, len(prev), 2)]
        layers.append(nxt)
    if len(layers[-1]) == 2:
        layers.append([parent(keyw, layers[-1][0], layers[-1][1], root=True)])
    return layers


class ConstTree:
    """layers: seviye listesi; her seviye CV (8 kelime tuple) listesi ya da (n,8) uint32 dizisi.
    fill: sabit bayt; leaf0: A icin nonce'lu ilk chunk (None = B)."""

    def __init__(self, key, layers, fill, leaf0=None):
        self.key = key
        self.kw = kwords(key)
        self.fill = fill & 0xFF
        self.layers = layers   # liste: tuple listesi ya da (n,8) uint32 numpy
        self.total = len(self.layers[0])
        self.leaf0 = None
        if leaf0 is not None:
            self.set_leaf0(leaf0)

    def set_leaf0(self, chunk0):
        """A: yaprak 0 degisti; 0 numarali dugumlerin yolu yeniden hesaplanir (log2 sikistirma)."""
        self.leaf0 = bytes(chunk0)
        path = [chunk_cv(self.kw, self.leaf0, 0)]
        L = self.layers
        for lv in range(1, len(self.layers)):
            below = L[lv - 1]
            if lv == len(self.layers) - 1 and len(below) == 2:
                path.append(parent(self.kw, path[-1], tuple(int(v) for v in below[1]), root=True))
            elif len(below) > 1:
                path.append(parent(self.kw, path[-1], tuple(int(v) for v in below[1])))
            else:
                path.append(path[-1])
        self.path0 = path

    def node(self, lv, i):
        if i == 0 and self.leaf0 is not None:
            return self.path0[lv]
        x = self.layers[lv][i]
        return tuple(int(v) for v in x)

    @property
    def root(self):
        return cv_bytes(self.node(len(self.layers) - 1, 0))

    def leaf_data(self, i):
        if i == 0 and self.leaf0 is not None:
            return self.leaf0
        return bytes([self.fill]) * CHUNK

    def proof(self, pm, leaf_indices):
        uniq = sorted(set(leaf_indices))
        sib = []
        cur = set(uniq)
        level_len = self.total
        lv = 0
        while level_len > 1 and cur:
            for i in sorted(cur):
                if i % 2 == 1:
                    if (i - 1) not in cur:
                        sib.append(cv_bytes(self.node(lv, i - 1)))
                elif (i + 1) not in cur and (i + 1) < level_len:
                    sib.append(cv_bytes(self.node(lv, i + 1)))
            cur = {i // 2 for i in cur}
            level_len = (level_len + 1) // 2
            lv += 1
        return pm.MerkleProof([self.leaf_data(i) for i in uniq], uniq, self.root, sib, self.total)
