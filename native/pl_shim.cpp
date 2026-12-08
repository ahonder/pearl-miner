// pl_shim.cpp: llmjob CUDA cekirdeginin (github.com/super3/llmjob, MIT, (c) 2026 Shawn Wilkinson) C arayuzunu
// Python ctypes icin duz fonksiyonlara ceviren ince katman. Kazma, kanit ve rotasyon katlamasi llmjob'undur;
// stratum, dev fee, dogrulama ve gonderme bizim Python tarafindadir (miner/llm_core.py).
#include <stdint.h>
#include <string.h>
#include <stdio.h>
#include <stdlib.h>
#include <deque>
#include <vector>
#include "pearl_config.h"

struct PearlProofSide {
  std::vector<uint32_t> leaf_indices;
  std::vector<uint8_t> leaves;
  std::vector<uint8_t> siblings;
  uint8_t root[PEARL_HASH_BYTES];
  uint64_t total_leaves;
};
struct PearlSearchResult {
  uint8_t jackpot_hash[PEARL_HASH_BYTES];
  uint8_t a_seed[PEARL_HASH_BYTES];
  uint8_t b_seed[PEARL_HASH_BYTES];
  uint64_t nonce;
  uint64_t salt;
  std::vector<uint8_t> proof;
  PearlProofSide proof_a;
  PearlProofSide proof_bt;
  bool found;
};

extern "C" {
int pearl_host_select_device(const PearlProfile *profile, int requested, char *name, size_t name_len, char *err,
                             size_t err_len);
uint32_t pearl_host_card_k(const PearlProfile *profile, int device, char *note, size_t note_len);
void pearl_host_bind_thread(void *ctx);
void *pearl_host_create_checked(const PearlProfile *profile, bool check_hits, bool *untested, char *err,
                                size_t err_len);
void pearl_host_destroy(void *ctx);
void pearl_host_set_job_salted(void *ctx, const uint8_t *header, const uint8_t *target, uint64_t salt);
void pearl_host_reseed(void *ctx, uint64_t salt);
bool pearl_host_submit(void *ctx, uint64_t nonce_base, uint32_t batch, uint64_t *regions, char *err, size_t err_len);
bool pearl_host_collect(void *ctx, PearlSearchResult *out, uint64_t *attempts, char *err, size_t err_len);
bool pearl_host_next_hit(void *ctx, PearlSearchResult *out);
const char *pearl_host_fold_name(void *ctx);
bool pearl_host_tile(void *ctx, uint32_t *rows, uint32_t *n_rows, uint32_t *cols, uint32_t *n_cols);
int pearl_host_shape_count(void *ctx);
void pearl_host_shape_name(void *ctx, int i, char *buf, size_t len);
bool pearl_host_set_shape(void *ctx, int i);
}

#ifdef _WIN32
#define PLX extern "C" __declspec(dllexport)
#else
#define PLX extern "C" __attribute__((visibility("default")))
#endif

struct PlCore {
  void *ctx = nullptr;
  PearlProfile prof;
  std::deque<PearlSearchResult> hits;
};

static void put_err(char *err, int len, const char *msg) {
  if (err && len > 0) snprintf(err, (size_t)len, "%s", msg ? msg : "");
}

// Karti acar. info: [k, m, n, rows_count, cols_count, batch]; rows/cols en az 64 eleman.
PLX void *pl_open(int device, uint32_t *info, uint32_t *rows, uint32_t *cols, char *name, int name_len, char *note,
                  int note_len, char *err, int err_len) {
  PlCore *c = new PlCore();
  c->prof = PEARL_MAINNET_PROFILE;
  char e[256] = {0};
  int dev = pearl_host_select_device(&c->prof, device, name, (size_t)name_len, e, sizeof e);
  if (dev < 0) { put_err(err, err_len, e[0] ? e : "kart acilamadi"); delete c; return nullptr; }
  uint32_t k = pearl_host_card_k(&c->prof, dev, note, (size_t)note_len);
  if (k) c->prof.k = k;
  // m, n: madencinin kendi secimi (is anahtarina girmez). Rotasyon katlamasinda (k=65536) is gecisinde A ve B
  // Merkle agaclari m*k ve n*k uzerinden bastan kurulur; maliyet (m+n) ile orantili. llmjob 131072 x 262144
  // kullanir; biz yariya indiriyoruz (olculen: is kurulumu ~yari). PEARL_LLM_M / PEARL_LLM_N ile degisir.
  // Normal katlamada (k=2048) llmjob'un degerleri kalir: kucuk m,n ile tuz cok cabuk biterdi.
  if (c->prof.k >= 16384u) {   // rotasyon katlamasi: agac boyutu m*k ve n*k; kucuk k'da m,n buyuyebilir
    const char *em = getenv("PEARL_LLM_M"), *en = getenv("PEARL_LLM_N");
    const uint32_t k = c->prof.k;
    uint32_t m = em ? (uint32_t)strtoul(em, nullptr, 10) : (k == 65536u ? 65536u : 131072u);
    uint32_t n = en ? (uint32_t)strtoul(en, nullptr, 10) : (k == 16384u ? 262144u : 131072u);
    auto pow2 = [](uint32_t v) { return v && !(v & (v - 1)); };
    if (pow2(m) && m >= 4096u) c->prof.m = m;
    if (pow2(n) && n >= 4096u) c->prof.n = n;
  }
  bool untested = false;
  c->ctx = pearl_host_create_checked(&c->prof, false, &untested, e, sizeof e);
  if (!c->ctx) { put_err(err, err_len, e[0] ? e : "llmjob cekirdegi kurulamadi"); delete c; return nullptr; }
  uint32_t nr = 0, nc = 0;
  if (!pearl_host_tile(c->ctx, rows, &nr, cols, &nc)) {
    nr = PEARL_ROWS_COUNT; nc = PEARL_COLS_COUNT;
    for (uint32_t i = 0; i < nr; i++) rows[i] = PEARL_ROWS_PATTERN[i];
    for (uint32_t i = 0; i < nc; i++) cols[i] = PEARL_COLS_PATTERN[i];
  }
  info[0] = c->prof.k; info[1] = c->prof.m; info[2] = c->prof.n;
  info[3] = nr; info[4] = nc; info[5] = PEARL_BATCH_REGIONS;
  return c;
}

PLX void pl_bind(void *h) { pearl_host_bind_thread(static_cast<PlCore *>(h)->ctx); }

PLX const char *pl_fold_name(void *h) { return pearl_host_fold_name(static_cast<PlCore *>(h)->ctx); }

// target: 32 bayt, buyuk-endian (rank cezali sinir)
PLX void pl_set_job(void *h, const uint8_t *header76, const uint8_t *target32, uint64_t salt) {
  pearl_host_set_job_salted(static_cast<PlCore *>(h)->ctx, header76, target32, salt);
}

PLX void pl_reseed(void *h, uint64_t salt) { pearl_host_reseed(static_cast<PlCore *>(h)->ctx, salt); }

PLX int pl_submit(void *h, uint64_t nonce_base, uint32_t batch, uint64_t *regions, char *err, int err_len) {
  char e[256] = {0};
  if (!pearl_host_submit(static_cast<PlCore *>(h)->ctx, nonce_base, batch, regions, e, sizeof e)) {
    put_err(err, err_len, e[0] ? e : "toplu is kuyruga alinamadi");
    return 0;
  }
  return 1;
}

// En eski toplu isi okur. Donus: -1 hata, aksi halde bekleyen bulgu sayisi (pl_hit ile alinir).
PLX int pl_collect(void *h, uint64_t *attempts, char *err, int err_len) {
  PlCore *c = static_cast<PlCore *>(h);
  PearlSearchResult r;
  char e[256] = {0};
  bool found = pearl_host_collect(c->ctx, &r, attempts, e, sizeof e);
  if (e[0]) { put_err(err, err_len, e); return -1; }
  if (found) {
    c->hits.push_back(r);
    PearlSearchResult more;
    while (pearl_host_next_hit(c->ctx, &more)) c->hits.push_back(more);
  }
  return (int)c->hits.size();
}

static size_t side_bytes(const PearlProofSide &s) {
  return 4 + 4 * s.leaf_indices.size() + s.leaves.size() + 4 + s.siblings.size() + 32 + 8;
}
template <class T> static uint8_t *put(uint8_t *p, const T &v) { memcpy(p, &v, sizeof v); return p + sizeof v; }
static uint8_t *put_side(uint8_t *p, const PearlProofSide &s) {
  p = put(p, (uint32_t)s.leaf_indices.size());
  memcpy(p, s.leaf_indices.data(), 4 * s.leaf_indices.size()); p += 4 * s.leaf_indices.size();
  memcpy(p, s.leaves.data(), s.leaves.size()); p += s.leaves.size();
  p = put(p, (uint32_t)(s.siblings.size() / 32));
  memcpy(p, s.siblings.data(), s.siblings.size()); p += s.siblings.size();
  memcpy(p, s.root, 32); p += 32;
  return put(p, s.total_leaves);
}

// Siradaki bulguyu buf'a yazar: nonce u64, salt u64, jackpot[32], a_seed[32], b_seed[32], A tarafi, Bt tarafi.
// Donus: yazilan bayt; 0 bulgu yok; <0 gereken boyut (bulgu kuyrukta kalir).
PLX long long pl_hit(void *h, uint8_t *buf, long long cap) {
  PlCore *c = static_cast<PlCore *>(h);
  if (c->hits.empty()) return 0;
  const PearlSearchResult &r = c->hits.front();
  const size_t need = 16 + 96 + side_bytes(r.proof_a) + side_bytes(r.proof_bt);
  if ((long long)need > cap) return -(long long)need;
  uint8_t *p = buf;
  p = put(p, r.nonce); p = put(p, r.salt);
  memcpy(p, r.jackpot_hash, 32); p += 32;
  memcpy(p, r.a_seed, 32); p += 32;
  memcpy(p, r.b_seed, 32); p += 32;
  p = put_side(p, r.proof_a);
  p = put_side(p, r.proof_bt);
  c->hits.pop_front();
  return (long long)(p - buf);
}

// Katlama bicimleri (RTX 50: 192x256 ve 96x512); madenci her kartta ikisini olcup hizlisini secer.
PLX int pl_shape_count(void *h) { return pearl_host_shape_count(static_cast<PlCore *>(h)->ctx); }
PLX void pl_shape_name(void *h, int i, char *buf, int len) {
  pearl_host_shape_name(static_cast<PlCore *>(h)->ctx, i, buf, (size_t)len);
}
PLX int pl_set_shape(void *h, int i) { return pearl_host_set_shape(static_cast<PlCore *>(h)->ctx, i) ? 1 : 0; }

PLX void pl_close(void *h) {
  PlCore *c = static_cast<PlCore *>(h);
  if (!c) return;
  if (c->ctx) pearl_host_destroy(c->ctx);
  delete c;
}
