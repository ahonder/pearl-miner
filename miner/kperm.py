"""k sirasi yeniden dizimi (paylasilan bellek banka cakismalarini azaltmak icin).
Ana cekirdekte her 32-k adiminda B tablosundan iki LDSM (bf ve bs satirlari) okunur; ardisik 8 serit bir dalgada okunur
ve satir c'nin 16 baytlik bankasi (c & 7) ^ warp'tir. Ayni 8'li grupta ayni bankaya dusen farkli satirlar ek dalga
demektir (rastgele siralamada grup basina ~2.5 dalga, ideal 1).
Protokol hash'i yalnizca her 128'lik k blogunun toplamini gorur: blok ICINDE k sirasi serbestce degistirilebilir, sonuc
bit bit aynidir. Bu modul her blok icin, her 8'li grupta (bf&7) ve (bs&7) olabildigince farkli olacak bir sira bulur
(8x8 renk tablosunun ardisik atama problemleriyle permutasyonlara ayrisimi). Blok 0'in ilk 8 konumu (nonce baytlari) sabit.
Sonuc pi: yeni konum j <- eski k = pi[j]. A ve B indeksleri AYNI pi ile dizilmelidir."""
import numpy as np


def _hungarian(cost):
    n = len(cost); INF = float("inf")
    u = [0.0] * (n + 1); v = [0.0] * (n + 1); p = [0] * (n + 1); way = [0] * (n + 1)
    for i in range(1, n + 1):
        p[0] = i; j0 = 0; minv = [INF] * (n + 1); used = [False] * (n + 1)
        while True:
            used[j0] = True; i0 = p[j0]; d = INF; j1 = 0
            for j in range(1, n + 1):
                if not used[j]:
                    cur = cost[i0 - 1][j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur; way[j] = j0
                    if minv[j] < d:
                        d = minv[j]; j1 = j
            for j in range(n + 1):
                if used[j]:
                    u[p[j]] += d; v[j] -= d
                else:
                    minv[j] -= d
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]; p[j0] = p[j1]; j0 = j1
            if j0 == 0:
                break
    a = [0] * n
    for j in range(1, n + 1):
        a[p[j] - 1] = j - 1
    return a


def _chunk(bx, by, fixed):
    n = len(bx); G = n // 8
    cell = [[[] for _ in range(8)] for _ in range(8)]
    for i in range(fixed, n):
        cell[bx[i]][by[i]].append(i)
    out = list(range(fixed))
    for _ in range(G - (1 if fixed else 0)):
        cnt = [[len(cell[a][b]) for b in range(8)] for a in range(8)]
        r = [sum(cnt[a]) for a in range(8)]
        c = [sum(cnt[a][b] for a in range(8)) for b in range(8)]
        cost = [[(1000.0 if cnt[a][b] == 0 else -(r[a] + c[b] + 0.01 * cnt[a][b])) for b in range(8)] for a in range(8)]
        asg = _hungarian(cost)
        grp = []; ux = set(); uy = set()
        for a in range(8):
            b = asg[a]
            if cnt[a][b] > 0:
                grp.append(cell[a][b].pop()); ux.add(a); uy.add(b)
        while len(grp) < 8:
            best = None
            for a in range(8):
                for b in range(8):
                    if cell[a][b]:
                        key = ((a in ux) + (b in uy), -(r[a] + c[b]))
                        if best is None or key < best[0]:
                            best = (key, a, b)
            _, a, b = best
            grp.append(cell[a][b].pop()); ux.add(a); uy.add(b)
        out += grp
    return out


def perm_b(bf, bs):
    """bf, bs: B'nin k uzunlugunda satir indeksleri (numpy). -> pi (int32, k)."""
    bf = np.asarray(bf).astype(np.int64); bs = np.asarray(bs).astype(np.int64)
    k = len(bf); assert k % 128 == 0
    pi = np.empty(k, dtype=np.int32)
    for c in range(k // 128):
        o = _chunk((bf[c * 128:(c + 1) * 128] & 7).tolist(), (bs[c * 128:(c + 1) * 128] & 7).tolist(), 8 if c == 0 else 0)
        pi[c * 128:(c + 1) * 128] = c * 128 + np.asarray(o, dtype=np.int32)
    return pi


def waves(bf, bs, pi=None):
    """8'li grup basina ortalama dalga (bf ve bs LDSM'leri ortalamasi; ideal 1.0)."""
    bf = np.asarray(bf); bs = np.asarray(bs)
    if pi is not None:
        bf = bf[pi]; bs = bs[pi]
    t = 0
    for g in range(0, len(bf), 8):
        for v in (bf[g:g + 8], bs[g:g + 8]):
            by = {}
            for c_ in set(v.tolist()):
                by[c_ & 7] = by.get(c_ & 7, 0) + 1
            t += max(by.values())
    return t / (len(bf) // 4)
