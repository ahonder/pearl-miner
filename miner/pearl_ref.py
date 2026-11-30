"""Pearl CPU referans madencisi (sertifika V3, rank 128).

Resmi kaynaktaki algoritmayi NumPy ile uygular ve urettigi PlainProof'u resmi
dogrulayiciya (pearl_mining.verify_plain_proof_for_cert_version) sokar.

Kullanim:  python pearl_ref.py [m] [n] [k] [kac_kanit]
"""
import sys
import time

import numpy as np
from blake3 import blake3

try:
    import pearl_mining as pm
except ImportError:
    pm = None

RANK = 128
JACKPOT = 16
ROT = 13
SEED_A = b"A_tensor" + b"\x00" * 24
SEED_B = b"B_tensor" + b"\x00" * 24
SALT_A = blake3(b"pearl/cert-v3/noise-seed/A").digest()
SALT_B = blake3(b"pearl/cert-v3/noise-seed/B").digest()
CERT_V3 = 3


def g(obj, name):
    v = getattr(obj, name)
    return v() if callable(v) else v


def bind_root(root, dim, salt):
    return blake3(root + dim.to_bytes(4, "little") + b"\x00" * 28, key=salt).digest()


def job_key(header, cfg):
    return blake3(header.to_bytes() + cfg.to_bytes()).digest()


def commitments(root_a, root_b, key, m, n):
    ra = bind_root(root_a, m, SALT_A)
    rb = bind_root(root_b, n, SALT_B)
    cb = blake3(key + rb).digest()
    ca = blake3(cb + ra).digest()
    return ca, cb


def _uniform(seed, key, rows):
    draws = (rows * RANK + 31) // 32
    out = bytearray()
    for i in range(draws):
        pre = bytearray(32)
        pre[0:4] = (1 + i).to_bytes(4, "little")
        out += blake3(bytes(pre) + seed, key=key).digest()
    raw = np.frombuffer(bytes(out), dtype=np.uint8)[: rows * RANK]
    return ((raw & 63).astype(np.int16) - 32).reshape(rows, RANK)


def _perm(seed, key, lines):
    draws = (lines * 4 + 31) // 32
    out = bytearray()
    for i in range(draws):
        pre = bytearray(32)
        pre[4:8] = (1 + i).to_bytes(4, "little")
        out += blake3(bytes(pre) + seed, key=key).digest()
    u = np.frombuffer(bytes(out), dtype="<u4")[:lines].astype(np.uint64)
    first = (u & np.uint64(RANK - 1)).astype(np.int64)
    mulhi = ((np.uint64(RANK - 1) * u) >> np.uint64(32)).astype(np.int64)
    second = first ^ (1 + mulhi)
    return first, second


def noise(key_a, key_b, m, k, n):
    al = _uniform(SEED_A, key_a, m)
    f1, s1 = _perm(SEED_A, key_a, k)
    ea = al[:, f1] - al[:, s1]
    bu = _uniform(SEED_B, key_b, n)
    f2, s2 = _perm(SEED_B, key_b, k)
    eb = (bu[:, f2] - bu[:, s2]).T
    return ea, eb


def tile_geometry(rows_pat, cols_pat, m, n):
    pr, pc = int(g(rows_pat, "period")), int(g(cols_pat, "period"))
    if m % pr or n % pc:
        raise ValueError(f"m {pr}'nin, n {pc}'nin kati olmali")
    rl = np.array(g(rows_pat, "to_list"), dtype=np.int64)
    cl = np.array(g(cols_pat, "to_list"), dtype=np.int64)
    ro = [o for o in range(pr) if rows_pat.offset_is_valid(o)]
    co = [o for o in range(pc) if cols_pat.offset_is_valid(o)]
    r0 = np.array([ib * pr + o for ib in range(m // pr) for o in ro], dtype=np.int64)
    c0 = np.array([jb * pc + o for jb in range(n // pc) for o in co], dtype=np.int64)
    return r0[:, None] + rl[None, :], c0[:, None] + cl[None, :]


def transcripts(ap, bp, RR, CC):
    m, k = ap.shape
    n = bp.shape[1]
    c = np.zeros((m, n), dtype=np.int32)
    t = np.zeros((RR.shape[0], CC.shape[0], JACKPOT), dtype=np.uint32)
    rr = RR[:, :, None, None]
    cc = CC[None, None, :, :]
    for s in range(k // RANK):
        sl = slice(s * RANK, (s + 1) * RANK)
        c += ap[:, sl].astype(np.int32) @ bp[sl, :].astype(np.int32)
        x = np.bitwise_xor.reduce(c.view(np.uint32)[rr, cc], axis=(1, 3))
        idx = s % JACKPOT
        old = t[:, :, idx]
        t[:, :, idx] = ((old << np.uint32(ROT)) | (old >> np.uint32(32 - ROT))) ^ x
    return t


def winners(t, commitment_a, bound):
    flat = t.reshape(-1, JACKPOT)
    found = []
    for i in range(flat.shape[0]):
        h = blake3(flat[i].astype("<u4").tobytes(), key=commitment_a).digest()
        if int.from_bytes(h, "little") <= bound:
            found.append(i)
    return found

def attempt(header, cfg, rng, m, n, k, bound, RR, CC):
    a = rng.integers(-64, 64, size=(m, k), dtype=np.int8)
    b = rng.integers(-64, 64, size=(k, n), dtype=np.int8)
    key = job_key(header, cfg)
    tree_a = pm.MerkleTree(pm.pad_to_chunk_boundary(a.tobytes()), key)
    tree_b = pm.MerkleTree(pm.pad_to_chunk_boundary(np.ascontiguousarray(b.T).tobytes()), key)
    ca, cb = commitments(tree_a.root, tree_b.root, key, m, n)
    ea, eb = noise(ca, cb, m, k, n)
    ap = a.astype(np.int16) + ea
    bp = b.astype(np.int16) + eb
    assert ap.min() >= -128 and ap.max() <= 127 and bp.min() >= -128 and bp.max() <= 127
    t = transcripts(ap.astype(np.int8), bp.astype(np.int8), RR, CC)
    proofs = []
    for i in winners(t, ca, bound):
        ti, tj = divmod(i, CC.shape[0])
        rows_a, cols_b = RR[ti].tolist(), CC[tj].tolist()
        mpa = tree_a.get_multileaf_proof(pm.MerkleTree.compute_leaf_indices_from_rows(rows_a, (m, k)))
        mpb = tree_b.get_multileaf_proof(pm.MerkleTree.compute_leaf_indices_from_rows(cols_b, (n, k)))
        proofs.append(
            pm.PlainProof(
                m=m, n=n, k=k, noise_rank=RANK,
                a_merkle_proof=pm.MatrixMerkleProof(proof=mpa, row_indices=rows_a),
                bt_merkle_proof=pm.MatrixMerkleProof(proof=mpb, row_indices=cols_b),
                moe=None,
            )
        )
    return proofs


def make_config(k):
    rows = pm.PeriodicPattern.from_list([0, 8, 64, 72])
    cols = pm.PeriodicPattern.from_list([0, 1, 8, 9, 32, 33, 40, 41])
    cfg = pm.MiningConfiguration(
        common_dim=k, rank=RANK, mma_type=pm.MMAType.Int7xInt7ToInt32,
        rows_pattern=rows, cols_pattern=cols, moe=None,
    )
    return cfg, rows, cols


def main():
    m = int(sys.argv[1]) if len(sys.argv) > 1 else 256
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 128
    k = int(sys.argv[3]) if len(sys.argv) > 3 else 2048
    want = int(sys.argv[4]) if len(sys.argv) > 4 else 3
    nbits = 0x1D2FFFFF
    target = (nbits & 0xFFFFFF) << (8 * ((nbits >> 24) - 3))
    cfg, rows, cols = make_config(k)
    bound = pm.penalized_target_bound(target, cfg)
    RR, CC = tile_geometry(rows, cols, m, n)
    print(f"m={m} n={n} k={k} | hash tile sayisi: {RR.shape[0] * CC.shape[0]}")
    rng = np.random.default_rng(1234)
    good = bad = 0
    for i in range(200):
        hdr = pm.IncompleteBlockHeader(
            version=0x20000000, prev_block=b"\x00" * 32,
            merkle_root=bytes([i % 250 + 1]) * 32, timestamp=0x66666666 + i, nbits=nbits,
        )
        t0 = time.time()
        proofs = attempt(hdr, cfg, rng, m, n, k, bound, RR, CC)
        dt = time.time() - t0
        for p in proofs:
            ok, msg = pm.verify_plain_proof_for_cert_version(CERT_V3, hdr, p)
            print(f"deneme {i}: {dt:.2f} sn | resmi dogrulayici: {ok} ({msg}) | "
                  f"A satirlari {list(p.a.row_indices)} | base64 {len(p.to_base64())}")
            good += bool(ok)
            bad += not ok
        if good + bad >= want:
            break
    print(f"SONUC: kabul {good}, red {bad}")


if __name__ == "__main__":
    main()
