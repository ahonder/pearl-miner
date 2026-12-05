"""Pearl GPU madencisi cekirdekleri: BLAKE3, gurultu, Merkle artimli guncelleme, kazanan kontrolu.
GEMM cekirdegi gpu_test.KERNEL8 (v8). Dogruluk olcutu pearl_ref.py + resmi dogrulayici."""
import numpy as np
import minicupy as cp

B3 = r"""
typedef unsigned int u32;
typedef unsigned long long u64;
__constant__ u32 IV[8] = {0x6A09E667u,0xBB67AE85u,0x3C6EF372u,0xA54FF53Au,0x510E527Fu,0x9B05688Cu,0x1F83D9ABu,0x5BE0CD19u};
#define F_START 1u
#define F_END 2u
#define F_PARENT 4u
#define F_ROOT 8u
#define F_KEYED 16u
__device__ __forceinline__ u32 rotr32(u32 x, int n) { return (x >> n) | (x << (32 - n)); }
#define GG(a,b,c,d,mx,my) { v[a]=v[a]+v[b]+mx; v[d]=rotr32(v[d]^v[a],16); v[c]=v[c]+v[d]; v[b]=rotr32(v[b]^v[c],12); \
                            v[a]=v[a]+v[b]+my; v[d]=rotr32(v[d]^v[a],8);  v[c]=v[c]+v[d]; v[b]=rotr32(v[b]^v[c],7); }
// cv[8], m[16] -> out[8]  (ilk 8 kelimelik cikti = v[i]^v[i+8])
__device__ __forceinline__ void b3_compress(const u32* cv, const u32* m_in, u32 ctr_lo, u32 blen, u32 flags, u32* out) {
  u32 v[16], m[16];
  #pragma unroll
  for (int i = 0; i < 8; ++i) { v[i] = cv[i]; v[i + 8] = (i < 4) ? IV[i] : 0u; }
  v[12] = ctr_lo; v[13] = 0u; v[14] = blen; v[15] = flags;
  #pragma unroll
  for (int i = 0; i < 16; ++i) m[i] = m_in[i];
  #pragma unroll
  for (int r = 0; r < 7; ++r) {
    GG(0,4,8,12,m[0],m[1]); GG(1,5,9,13,m[2],m[3]); GG(2,6,10,14,m[4],m[5]); GG(3,7,11,15,m[6],m[7]);
    GG(0,5,10,15,m[8],m[9]); GG(1,6,11,12,m[10],m[11]); GG(2,7,8,13,m[12],m[13]); GG(3,4,9,14,m[14],m[15]);
    if (r < 6) {
      u32 t[16];
      t[0]=m[2]; t[1]=m[6]; t[2]=m[3]; t[3]=m[10]; t[4]=m[7]; t[5]=m[0]; t[6]=m[4]; t[7]=m[13];
      t[8]=m[1]; t[9]=m[11]; t[10]=m[12]; t[11]=m[5]; t[12]=m[9]; t[13]=m[14]; t[14]=m[15]; t[15]=m[8];
      #pragma unroll
      for (int i = 0; i < 16; ++i) m[i] = t[i];
    }
  }
  #pragma unroll
  for (int i = 0; i < 8; ++i) out[i] = v[i] ^ v[i + 8];
}

// --- gurultu: uniform [-32,31] int8, rows*128 bayt. draw i: kelime[off]=1+i, kelime 8..15 = tohum
extern "C" __global__ void k_uniform(const u32* key, const u32* seed, int draws, signed char* out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= draws) return;
  u32 m[16], k[8], o[8];
  #pragma unroll
  for (int j = 0; j < 8; ++j) { k[j] = key[j]; m[j] = 0u; m[8 + j] = seed[j]; }
  m[0] = (u32)(1 + i);
  b3_compress(k, m, 0u, 64u, F_START | F_END | F_ROOT | F_KEYED, o);
  #pragma unroll
  for (int w = 0; w < 8; ++w)
    #pragma unroll
    for (int b = 0; b < 4; ++b)
      out[(size_t)i * 32 + w * 4 + b] = (signed char)(((o[w] >> (8 * b)) & 63u) - 32);
}
// --- permutasyon: 8 u32 / draw, kelime1 = 1+i
extern "C" __global__ void k_perm(const u32* key, const u32* seed, int draws, int lines, int* f_out, int* s_out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= draws) return;
  u32 m[16], k[8], o[8];
  #pragma unroll
  for (int j = 0; j < 8; ++j) { k[j] = key[j]; m[j] = 0u; m[8 + j] = seed[j]; }
  m[1] = (u32)(1 + i);
  b3_compress(k, m, 0u, 64u, F_START | F_END | F_ROOT | F_KEYED, o);
  #pragma unroll
  for (int w = 0; w < 8; ++w) {
    int idx = i * 8 + w;
    if (idx < lines) {
      u32 u = o[w];
      int first = (int)(u & 127u);
      int mulhi = (int)(((u64)127u * (u64)u) >> 32);
      f_out[idx] = first; s_out[idx] = first ^ (1 + mulhi);
    }
  }
}
// A'[i,j] = al[i,f[j]] - al[i,s[j]]; 4 j / thread; satir 0'in ilk 8 baytina nonce eklenir
extern "C" __global__ void k_gatherA(const signed char* al, const int* f, const int* s, int m, int k,
                                     const signed char* nb, signed char* out) {
  size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  size_t total = (size_t)m * (k >> 2);
  if (t >= total) return;
  int row = (int)(t / (k >> 2));
  int j0 = (int)(t % (k >> 2)) * 4;
  const signed char* a = al + (size_t)row * 128;
  u32 packed = 0;
  #pragma unroll
  for (int q = 0; q < 4; ++q) {
    int j = j0 + q;
    int val = (int)a[f[j]] - (int)a[s[j]];
    if (row == 0 && j < 8) val += (int)nb[j];
    packed |= ((u32)(val & 255)) << (8 * q);
  }
  *(u32*)(out + (size_t)row * k + j0) = packed;
}
// --- Merkle artimli: zero-agac + nonce. her thread bir nonce
// treekey[8], sibs[L][8] (L = seviye sayisi; son seviye ROOT), saltA[8], cb[8]; dim m
extern "C" __global__ void k_tree_nonce(const u32* treekey, const u32* sibs, int L, const u32* saltA,
                                        const u32* cb, u32 mdim, const u64* nonces, int N,
                                        u32* ca_out, u32* rootA_out) {
  int n = blockIdx.x * blockDim.x + threadIdx.x;
  if (n >= N) return;
  u64 nonce = nonces[n];
  u32 key[8], cv[8], mm[16], o[8];
  #pragma unroll
  for (int j = 0; j < 8; ++j) { key[j] = treekey[j]; cv[j] = key[j]; }
  // blok 0: 8 bayt nonce (6 bit/bayt, [-32,31])
  unsigned char nbytes[8];
  #pragma unroll
  for (int t = 0; t < 8; ++t) nbytes[t] = (unsigned char)((int)((nonce >> (6 * t)) & 63u) - 32);
  #pragma unroll
  for (int j = 0; j < 16; ++j) mm[j] = 0u;
  mm[0] = (u32)nbytes[0] | ((u32)nbytes[1] << 8) | ((u32)nbytes[2] << 16) | ((u32)nbytes[3] << 24);
  mm[1] = (u32)nbytes[4] | ((u32)nbytes[5] << 8) | ((u32)nbytes[6] << 16) | ((u32)nbytes[7] << 24);
  for (int blk = 0; blk < 16; ++blk) {
    u32 fl = F_KEYED | (blk == 0 ? F_START : 0u) | (blk == 15 ? F_END : 0u);
    b3_compress(cv, mm, 0u, 64u, fl, o);
    #pragma unroll
    for (int j = 0; j < 8; ++j) cv[j] = o[j];
    mm[0] = 0u; mm[1] = 0u;
  }
  for (int l = 0; l < L; ++l) {
    #pragma unroll
    for (int j = 0; j < 8; ++j) { mm[j] = cv[j]; mm[8 + j] = sibs[l * 8 + j]; }
    b3_compress(key, mm, 0u, 64u, F_KEYED | F_PARENT | (l == L - 1 ? F_ROOT : 0u), o);
    #pragma unroll
    for (int j = 0; j < 8; ++j) cv[j] = o[j];
  }
  #pragma unroll
  for (int j = 0; j < 8; ++j) rootA_out[n * 8 + j] = cv[j];
  // ra = keyed(saltA)(root || m || 0)
  #pragma unroll
  for (int j = 0; j < 8; ++j) mm[j] = cv[j];
  mm[8] = mdim;
  #pragma unroll
  for (int j = 9; j < 16; ++j) mm[j] = 0u;
  u32 sk[8];
  #pragma unroll
  for (int j = 0; j < 8; ++j) sk[j] = saltA[j];
  b3_compress(sk, mm, 0u, 64u, F_START | F_END | F_ROOT | F_KEYED, o);
  // ca = blake3(cb || ra)  (anahtarsiz)
  #pragma unroll
  for (int j = 0; j < 8; ++j) { mm[j] = cb[j]; mm[8 + j] = o[j]; }
  u32 iv[8];
  #pragma unroll
  for (int j = 0; j < 8; ++j) iv[j] = IV[j];
  b3_compress(iv, mm, 0u, 64u, F_START | F_END | F_ROOT, o);
  #pragma unroll
  for (int j = 0; j < 8; ++j) ca_out[n * 8 + j] = o[j];
}
// zero-agac katman indirgeme (kurulum): out[i] = parent(in[2i], in[2i+1])
extern "C" __global__ void k_parent_layer(const u32* key, const u32* in, int nout, u32* out, u32 root_flag) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= nout) return;
  u32 mm[16], k[8], o[8];
  #pragma unroll
  for (int j = 0; j < 8; ++j) { k[j] = key[j]; mm[j] = in[(size_t)(2 * i) * 8 + j]; mm[8 + j] = in[(size_t)(2 * i + 1) * 8 + j]; }
  b3_compress(k, mm, 0u, 64u, F_KEYED | F_PARENT | root_flag, o);
  #pragma unroll
  for (int j = 0; j < 8; ++j) out[(size_t)i * 8 + j] = o[j];
}
// sabit dolgulu chunk yapraklari: out[i] = anahtarli chunk CV (1024 bayt, her kelime fillw), sayac = i
extern "C" __global__ void k_const_leaves(const u32* key, u32 fillw, int N, u32* out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;
  u32 cv[8], mm[16], o[8];
  #pragma unroll
  for (int j = 0; j < 8; ++j) cv[j] = key[j];
  #pragma unroll
  for (int j = 0; j < 16; ++j) mm[j] = fillw;
  for (int blk = 0; blk < 16; ++blk) {
    u32 fl = F_KEYED | (blk == 0 ? F_START : 0u) | (blk == 15 ? F_END : 0u);
    b3_compress(cv, mm, (u32)i, 64u, fl, o);
    #pragma unroll
    for (int j = 0; j < 8; ++j) cv[j] = o[j];
  }
  #pragma unroll
  for (int j = 0; j < 8; ++j) out[(size_t)i * 8 + j] = cv[j];
}
// --- kazanan kontrolu: transcript (permute duzen) -> blake3 keyed(ca) <= bound ?
extern "C" __global__ void k_winners(const u32* tr, const u32* ca, const u32* bound, int ntiles,
                                     int* count, int* found, int maxfound) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= ntiles) return;
  int slot = tid >> 5, lane = tid & 31;
  u32 m[16], k[8], o[8];
  #pragma unroll
  for (int j = 0; j < 8; ++j) k[j] = ca[j];
  #pragma unroll
  for (int j = 0; j < 16; ++j) m[j] = tr[((size_t)slot * 16 + j) * 32 + lane];
  b3_compress(k, m, 0u, 64u, F_START | F_END | F_ROOT | F_KEYED, o);
  bool le = true;
  #pragma unroll
  for (int j = 7; j >= 0; --j) {
    if (o[j] < bound[j]) { le = true; break; }
    if (o[j] > bound[j]) { le = false; break; }
  }
  if (le) {
    int p = atomicAdd(count, 1);
    if (p < maxfound) found[p] = tid;
  }
}
"""


def words(b):
    return np.frombuffer(bytes(b), dtype="<u4").copy()


class PearlGPU:
    def __init__(self):
        self.mod = cp.RawModule(code=B3, options=("--std=c++14",))
        self.k_uniform = self.mod.get_function("k_uniform")
        self.k_perm = self.mod.get_function("k_perm")
        self.k_gatherA = self.mod.get_function("k_gatherA")
        self.k_tree_nonce = self.mod.get_function("k_tree_nonce")
        self.k_parent_layer = self.mod.get_function("k_parent_layer")
        self.k_winners = self.mod.get_function("k_winners")
        self.k_const_leaves = self.mod.get_function("k_const_leaves")

    # ---- gurultu
    def uniform(self, key_w, seed_w, rows, out=None):
        draws = rows * 4
        if out is None:
            out = cp.empty(rows * 128, dtype=cp.int8)
        self.k_uniform(((draws + 255) // 256,), (256,), (key_w, seed_w, np.int32(draws), out))
        return out

    def perm(self, key_w, seed_w, lines, f=None, s=None):
        draws = (lines * 4 + 31) // 32
        f = cp.empty(lines, dtype=cp.int32) if f is None else f
        s = cp.empty(lines, dtype=cp.int32) if s is None else s
        self.k_perm(((draws + 255) // 256,), (256,), (key_w, seed_w, np.int32(draws), np.int32(lines), f, s))
        return f, s

    def noise_A(self, ca_w, seed_w, m, k, nb_dev, al, f, s, out):
        self.uniform(ca_w, seed_w, m, al)
        self.perm(ca_w, seed_w, k, f, s)
        total = m * (k // 4)
        self.k_gatherA(((total + 255) // 256,), (256,), (al, f, s, np.int32(m), np.int32(k), nb_dev, out))
        return out

    # ---- zero-agac siblings: leaf_hashes (n,8) u32 -> sibs (L,8)
    def zero_tree_sibs(self, tree_key_w, leaf_words):
        cur = cp.asarray(leaf_words.reshape(-1, 8))
        n = cur.shape[0]
        assert n & (n - 1) == 0 and n >= 2, "yaprak sayisi 2'nin kuvveti olmali"
        sibs = []
        key = cp.asarray(tree_key_w)
        while n > 1:
            sibs.append(cp.asnumpy(cur[1]))
            nout = n // 2
            nxt = cp.empty((nout, 8), dtype=cp.uint32)
            self.k_parent_layer(((nout + 255) // 256,), (256,), (key, cur, np.int32(nout), nxt, np.uint32(8 if nout == 1 else 0)))
            cur = nxt
            n = nout
        return np.stack(sibs), cp.asnumpy(cur[0])

    # ---- sabit dolgulu matrisin tum Merkle katmanlari (pearl-blake3 ile ayni); host'ta (n,8) uint32 listesi
    def const_layers(self, tree_key_w, nleaves, fill):
        key = cp.asarray(np.asarray(tree_key_w, dtype=np.uint32))
        d = cp.empty((nleaves, 8), dtype=cp.uint32)
        fw = np.uint32((fill & 0xFF) * 0x01010101)
        self.k_const_leaves(((nleaves + 255) // 256,), (256,), (key, fw, np.int32(nleaves), d))
        cur = cp.asnumpy(d).reshape(nleaves, 8)
        layers = [cur]
        while len(cur) > 1:
            n = len(cur)
            last = n == 2
            nout = n // 2
            din = cp.asarray(np.ascontiguousarray(cur[:2 * nout]))
            dout = cp.empty((nout, 8), dtype=cp.uint32)
            self.k_parent_layer(((nout + 255) // 256,), (256,), (key, din, np.int32(nout), dout, np.uint32(8 if last else 0)))
            nxt = cp.asnumpy(dout).reshape(nout, 8)
            if n % 2:
                nxt = np.concatenate([nxt, cur[-1:]], axis=0)
            layers.append(nxt)
            cur = nxt
        return layers

    def tree_nonce(self, tree_key_w, sibs, saltA_w, cb_w, m, nonces):
        N = len(nonces)
        d_nonces = cp.asarray(np.asarray(nonces, dtype=np.uint64))
        ca = cp.empty((N, 8), dtype=cp.uint32)
        ra = cp.empty((N, 8), dtype=cp.uint32)
        self.k_tree_nonce(((N + 127) // 128,), (128,), (cp.asarray(tree_key_w), cp.asarray(sibs.reshape(-1)),
                          np.int32(sibs.shape[0]), cp.asarray(saltA_w), cp.asarray(cb_w), np.uint32(m),
                          d_nonces, np.int32(N), ca, ra))
        return ca, ra

    def winners(self, tr, ca_w, bound_w, ntiles, count, found, maxfound):
        self.k_winners(((ntiles + 255) // 256,), (256,), (tr, ca_w, bound_w, np.int32(ntiles), count, found, np.int32(maxfound)))


def nonce_bytes(nonce):
    return np.array([((nonce >> (6 * t)) & 63) - 32 for t in range(8)], dtype=np.int8)
