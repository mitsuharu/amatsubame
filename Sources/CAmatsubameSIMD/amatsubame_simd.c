#include "amatsubame_simd.h"

#include <math.h>
#include <string.h>

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#define AMATSUBAME_CAN_COMPILE_AVX2 1
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#else
#define AMATSUBAME_CAN_COMPILE_AVX2 0
#endif

static inline void cpu_relax(void) {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#if defined(_MSC_VER)
  _mm_pause();
#else
  __asm__ __volatile__("pause" ::: "memory");
#endif
#elif defined(__aarch64__) || defined(_M_ARM64)
#if defined(_MSC_VER)
  __yield();
#else
  __asm__ __volatile__("yield" ::: "memory");
#endif
#endif
}

// MARK: - クロスプラットフォーム・ロックフリースピンバリア

#if defined(_MSC_VER) && !defined(__clang__)
#include <windows.h>
static inline uint64_t atomic_load_u64(const uint64_t *p) {
  return (uint64_t)InterlockedCompareExchange64((volatile LONG64 *)p, 0, 0);
}
static inline uint64_t atomic_inc_u64(uint64_t *p) {
  return (uint64_t)InterlockedIncrement64((volatile LONG64 *)p);
}
static inline int32_t atomic_load_i32(const int32_t *p) {
  return (int32_t)InterlockedCompareExchange((volatile LONG *)p, 0, 0);
}
static inline void atomic_store_i32(int32_t *p, int32_t v) {
  InterlockedExchange((volatile LONG *)p, (LONG)v);
}
static inline void atomic_add_i32(int32_t *p, int32_t d) {
  InterlockedExchangeAdd((volatile LONG *)p, (LONG)d);
}
#else
static inline uint64_t atomic_load_u64(const uint64_t *p) {
  return __atomic_load_n(p, __ATOMIC_SEQ_CST);
}
static inline uint64_t atomic_inc_u64(uint64_t *p) {
  return __atomic_add_fetch(p, 1, __ATOMIC_SEQ_CST);
}
static inline int32_t atomic_load_i32(const int32_t *p) {
  return __atomic_load_n(p, __ATOMIC_SEQ_CST);
}
static inline void atomic_store_i32(int32_t *p, int32_t v) {
  __atomic_store_n(p, v, __ATOMIC_SEQ_CST);
}
static inline void atomic_add_i32(int32_t *p, int32_t d) {
  __atomic_add_fetch(p, d, __ATOMIC_SEQ_CST);
}
#endif

void amatsubame_barrier_init(amatsubame_barrier_state *st) {
  st->generation = 0;
  st->remaining = 0;
  st->sleeping_workers = 0;
  st->shutting_down = 0;
}

uint64_t amatsubame_barrier_publish(amatsubame_barrier_state *st, int32_t worker_count) {
  atomic_store_i32(&st->remaining, worker_count);
  return atomic_inc_u64(&st->generation);
}

int32_t amatsubame_barrier_has_sleepers(const amatsubame_barrier_state *st) {
  return atomic_load_i32(&st->sleeping_workers) > 0 ? 1 : 0;
}

void amatsubame_barrier_wait_done(const amatsubame_barrier_state *st) {
  while (atomic_load_i32(&st->remaining) > 0) {
    cpu_relax();
  }
}

void amatsubame_barrier_worker_done(amatsubame_barrier_state *st) {
  atomic_add_i32(&st->remaining, -1);
}

int32_t amatsubame_barrier_worker_spin_wait(
    const amatsubame_barrier_state *st,
    uint64_t seen_generation,
    int32_t max_spins
) {
  for (int32_t i = 0; i < max_spins; ++i) {
    if (atomic_load_u64(&st->generation) != seen_generation
        || atomic_load_i32(&st->shutting_down) != 0) {
      return 1;
    }
    cpu_relax();
  }
  return 0;
}

void amatsubame_barrier_inc_sleepers(amatsubame_barrier_state *st) {
  atomic_add_i32(&st->sleeping_workers, 1);
}

void amatsubame_barrier_dec_sleepers(amatsubame_barrier_state *st) {
  atomic_add_i32(&st->sleeping_workers, -1);
}

void amatsubame_barrier_shutdown(amatsubame_barrier_state *st) {
  atomic_store_i32(&st->shutting_down, 1);
  atomic_inc_u64(&st->generation);
}

int32_t amatsubame_barrier_is_shutdown(const amatsubame_barrier_state *st) {
  return atomic_load_i32(&st->shutting_down);
}

uint64_t amatsubame_barrier_load_gen(const amatsubame_barrier_state *st) {
  return atomic_load_u64(&st->generation);
}

// MARK: - CPUID 判定 & Q8_K 量子化

int amatsubame_simd_has_avx2(void) {
#if AMATSUBAME_CAN_COMPILE_AVX2
  static int cached = -1;
  if (cached >= 0) {
    return cached;
  }
#if defined(_MSC_VER)
  int regs1[4] = {0, 0, 0, 0};
  int regs7[4] = {0, 0, 0, 0};
  __cpuid(regs1, 1);
  __cpuidex(regs7, 7, 0);
  int has_osxsave = (regs1[2] & (1 << 27)) != 0;
  int has_avx = (regs1[2] & (1 << 28)) != 0;
  int has_fma = (regs1[2] & (1 << 12)) != 0;
  int has_f16c = (regs1[2] & (1 << 29)) != 0;
  int has_avx2 = (regs7[1] & (1 << 5)) != 0;
  cached = (has_osxsave && has_avx && has_fma && has_f16c && has_avx2) ? 1 : 0;
#else
  unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
  if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) {
    cached = 0;
    return 0;
  }
  int has_osxsave = (ecx & (1u << 27)) != 0;
  int has_avx = (ecx & (1u << 28)) != 0;
  int has_fma = (ecx & (1u << 12)) != 0;
  int has_f16c = (ecx & (1u << 29)) != 0;
  if (!(has_osxsave && has_avx && has_fma && has_f16c)) {
    cached = 0;
    return 0;
  }
  unsigned int eax7 = 0, ebx7 = 0, ecx7 = 0, edx7 = 0;
  if (!__get_cpuid_count(7, 0, &eax7, &ebx7, &ecx7, &edx7)) {
    cached = 0;
    return 0;
  }
  cached = ((ebx7 & (1u << 5)) != 0) ? 1 : 0;
#endif
  return cached;
#else
  return 0;
#endif
}

void amatsubame_quantize_row_q8_k(
    const float *x,
    amatsubame_q8_k_block *out,
    int n
) {
  int nb = n / 256;
  for (int b = 0; b < nb; ++b) {
    const float *xb = x + b * 256;
    float max_abs = 0.0f;
    for (int i = 0; i < 256; ++i) {
      float a = fabsf(xb[i]);
      if (a > max_abs) {
        max_abs = a;
      }
    }
    if (max_abs == 0.0f) {
      out[b].d = 0.0f;
      memset(out[b].qs, 0, 256);
      memset(out[b].bsums, 0, sizeof(out[b].bsums));
      continue;
    }
    float d = max_abs / 127.0f;
    float id = 127.0f / max_abs;
    out[b].d = d;
    for (int j = 0; j < 16; ++j) {
      int sum = 0;
      int base = j * 16;
      for (int k = 0; k < 16; ++k) {
        int v = (int)lrintf(xb[base + k] * id);
        if (v > 127) v = 127;
        if (v < -127) v = -127;
        out[b].qs[base + k] = (int8_t)v;
        sum += v;
      }
      out[b].bsums[j] = (int16_t)sum;
    }
  }
}

#if AMATSUBAME_CAN_COMPILE_AVX2

__attribute__((target("avx2,fma,f16c")))
static inline float fp16_to_fp32_f16c(uint16_t h) {
  __m128i v = _mm_cvtsi32_si128((int)h);
  __m128 f = _mm_cvtph_ps(v);
  return _mm_cvtss_f32(f);
}

__attribute__((target("avx2,fma,f16c")))
static inline int32_t hsum_i32_avx2(__m256i v) {
  __m128i lo = _mm256_castsi256_si128(v);
  __m128i hi = _mm256_extracti128_si256(v, 1);
  __m128i s = _mm_add_epi32(lo, hi);
  s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
  s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
  return _mm_cvtsi128_si32(s);
}

__attribute__((target("avx2,fma,f16c")))
static inline uint16_t read_u16_le(const uint8_t *p) {
  uint16_t v;
  memcpy(&v, p, sizeof(v));
  return v;
}

__attribute__((target("avx2,fma,f16c")))
static inline void get_scale_min_k4(int j, const uint8_t *scales, int *sc, int *m) {
  if (j < 4) {
    *sc = (int)(scales[j] & 63);
    *m = (int)(scales[j + 4] & 63);
  } else {
    *sc = (int)((scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4));
    *m = (int)((scales[j + 4] >> 4) | ((scales[j] >> 6) << 4));
  }
}

__attribute__((target("avx2,fma,f16c")))
static float dot_iq4_xs_q8_k_r1_avx2(
    const uint8_t *w_row,
    const amatsubame_q8_k_block *x,
    int nb
) {
  static const int8_t kvalues_iq4nl[16] = {
      -127, -104, -83, -65, -49, -35, -22, -10,
      1, 13, 25, 38, 53, 69, 89, 113
  };
  const __m128i lut128 = _mm_loadu_si128((const __m128i *)kvalues_iq4nl);
  const __m256i lut256 = _mm256_broadcastsi128_si256(lut128);
  const __m128i mask_lo = _mm_set1_epi8(0x0F);

  float acc = 0.0f;
  for (int b = 0; b < nb; ++b) {
    const uint8_t *blk = w_row + b * 136;
    const float d_w = fp16_to_fp32_f16c(read_u16_le(blk));
    const uint16_t scales_h = read_u16_le(blk + 2);
    const uint8_t *scales_l = blk + 4;
    const uint8_t *qs = blk + 8;
    const int8_t *xq = x[b].qs;

    __m256i acc32 = _mm256_setzero_si256();
    for (int ib = 0; ib < 8; ++ib) {
      int ls = ((scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0F)
               | (((scales_h >> (2 * ib)) & 0x03) << 4);
      __m256i sc_vec = _mm256_set1_epi16((int16_t)(ls - 32));
      __m128i q16 = _mm_loadu_si128((const __m128i *)(qs + ib * 16));
      __m128i lo = _mm_and_si128(q16, mask_lo);
      __m128i hi = _mm_and_si128(_mm_srli_epi16(q16, 4), mask_lo);
      __m256i w32 = _mm256_shuffle_epi8(lut256, _mm256_set_m128i(hi, lo));
      __m256i aw = _mm256_sign_epi8(w32, w32);
      __m256i q8 = _mm256_loadu_si256((const __m256i *)(xq + ib * 32));
      __m256i sq = _mm256_sign_epi8(q8, w32);
      acc32 = _mm256_add_epi32(acc32, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sq), sc_vec));
    }
    acc += (d_w * x[b].d) * (float)hsum_i32_avx2(acc32);
  }
  return acc;
}

__attribute__((target("avx2,fma,f16c")))
static void dot_iq4_xs_q8_k_avx2(
    const uint8_t *w_row,
    const amatsubame_q8_k_block *x_base,
    int nb,
    int rows,
    float *out
) {
  if (rows == 1) {
    out[0] = dot_iq4_xs_q8_k_r1_avx2(w_row, x_base, nb);
    return;
  }
  static const int8_t kvalues_iq4nl[16] = {
      -127, -104, -83, -65, -49, -35, -22, -10,
      1, 13, 25, 38, 53, 69, 89, 113
  };
  const __m128i lut128 = _mm_loadu_si128((const __m128i *)kvalues_iq4nl);
  const __m256i lut256 = _mm256_broadcastsi128_si256(lut128);
  const __m128i mask_lo = _mm_set1_epi8(0x0F);
  const __m256i ones16 = _mm256_set1_epi16(1);

  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  const amatsubame_q8_k_block *xr[4];
  for (int r = 0; r < rows; ++r) {
    xr[r] = x_base + r * nb;
  }

  for (int b = 0; b < nb; ++b) {
    const uint8_t *blk = w_row + b * 136;
    const float d_w = fp16_to_fp32_f16c(read_u16_le(blk));
    const uint16_t scales_h = read_u16_le(blk + 2);
    const uint8_t *scales_l = blk + 4;
    const uint8_t *qs = blk + 8;

    __m256i acc32[4] = {
        _mm256_setzero_si256(),
        _mm256_setzero_si256(),
        _mm256_setzero_si256(),
        _mm256_setzero_si256()
    };

    for (int ib = 0; ib < 8; ++ib) {
      int ls = ((scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0F)
               | (((scales_h >> (2 * ib)) & 0x03) << 4);
      __m256i sc_vec = _mm256_set1_epi16((int16_t)(ls - 32));

      __m128i q16 = _mm_loadu_si128((const __m128i *)(qs + ib * 16));
      __m128i lo = _mm_and_si128(q16, mask_lo);
      __m128i hi = _mm_and_si128(_mm_srli_epi16(q16, 4), mask_lo);
      __m256i idx = _mm256_set_m128i(hi, lo);
      __m256i w32 = _mm256_shuffle_epi8(lut256, idx);
      __m256i aw = _mm256_sign_epi8(w32, w32);

      int q_off = ib * 32;
      for (int r = 0; r < rows; ++r) {
        __m256i q8 = _mm256_loadu_si256((const __m256i *)(xr[r][b].qs + q_off));
        __m256i sq = _mm256_sign_epi8(q8, w32);
        __m256i p16 = _mm256_maddubs_epi16(aw, sq);
        // madd_epi16 で (ls - 32) を掛けながら int32 へ一括累積し、hsum をブロック末尾の 1 回に減らす。
        acc32[r] = _mm256_add_epi32(acc32[r], _mm256_madd_epi16(p16, sc_vec));
      }
    }

    (void)ones16;
    for (int r = 0; r < rows; ++r) {
      acc[r] += (d_w * xr[r][b].d) * (float)hsum_i32_avx2(acc32[r]);
    }
  }

  for (int r = 0; r < rows; ++r) {
    out[r] = acc[r];
  }
}

__attribute__((target("avx2,fma,f16c")))
static float dot_q4_k_q8_k_r1_avx2(
    const uint8_t *w_row,
    const amatsubame_q8_k_block *x,
    int nb
) {
  const __m256i mask_lo = _mm256_set1_epi8(0x0F);
  float acc = 0.0f;
  for (int b = 0; b < nb; ++b) {
    const uint8_t *blk = w_row + b * 144;
    const float d_w = fp16_to_fp32_f16c(read_u16_le(blk));
    const float dmin_w = fp16_to_fp32_f16c(read_u16_le(blk + 2));
    const uint8_t *scales = blk + 4;
    const uint8_t *qs = blk + 16;
    const int8_t *xq = x[b].qs;
    const int16_t *bs = x[b].bsums;

    __m256i pos_vec = _mm256_setzero_si256();
    int32_t min_sum = 0;
    for (int sp = 0; sp < 4; ++sp) {
      int sc1, m1, sc2, m2;
      get_scale_min_k4(sp * 2, scales, &sc1, &m1);
      get_scale_min_k4(sp * 2 + 1, scales, &sc2, &m2);
      __m256i sc1_v = _mm256_set1_epi16((int16_t)sc1);
      __m256i sc2_v = _mm256_set1_epi16((int16_t)sc2);
      __m256i q32 = _mm256_loadu_si256((const __m256i *)(qs + sp * 32));
      __m256i q_lo = _mm256_and_si256(q32, mask_lo);
      __m256i q_hi = _mm256_and_si256(_mm256_srli_epi16(q32, 4), mask_lo);
      __m256i x_lo = _mm256_loadu_si256((const __m256i *)(xq + sp * 64));
      __m256i x_hi = _mm256_loadu_si256((const __m256i *)(xq + sp * 64 + 32));
      pos_vec = _mm256_add_epi32(
          pos_vec, _mm256_madd_epi16(_mm256_maddubs_epi16(q_lo, x_lo), sc1_v));
      pos_vec = _mm256_add_epi32(
          pos_vec, _mm256_madd_epi16(_mm256_maddubs_epi16(q_hi, x_hi), sc2_v));
      int32_t bs1 = (int32_t)bs[sp * 4] + (int32_t)bs[sp * 4 + 1];
      int32_t bs2 = (int32_t)bs[sp * 4 + 2] + (int32_t)bs[sp * 4 + 3];
      min_sum += m1 * bs1 + m2 * bs2;
    }
    acc += x[b].d * (d_w * (float)hsum_i32_avx2(pos_vec) - dmin_w * (float)min_sum);
  }
  return acc;
}

__attribute__((target("avx2,fma,f16c")))
static void dot_q4_k_q8_k_avx2(
    const uint8_t *w_row,
    const amatsubame_q8_k_block *x_base,
    int nb,
    int rows,
    float *out
) {
  if (rows == 1) {
    out[0] = dot_q4_k_q8_k_r1_avx2(w_row, x_base, nb);
    return;
  }
  const __m256i mask_lo = _mm256_set1_epi8(0x0F);

  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  const amatsubame_q8_k_block *xr[4];
  for (int r = 0; r < rows; ++r) {
    xr[r] = x_base + r * nb;
  }

  for (int b = 0; b < nb; ++b) {
    const uint8_t *blk = w_row + b * 144;
    const float d_w = fp16_to_fp32_f16c(read_u16_le(blk));
    const float dmin_w = fp16_to_fp32_f16c(read_u16_le(blk + 2));
    const uint8_t *scales = blk + 4;
    const uint8_t *qs = blk + 16;

    __m256i pos_vec[4] = {
        _mm256_setzero_si256(),
        _mm256_setzero_si256(),
        _mm256_setzero_si256(),
        _mm256_setzero_si256()
    };
    int32_t min_sum[4] = {0, 0, 0, 0};

    for (int sp = 0; sp < 4; ++sp) {
      int sc1, m1, sc2, m2;
      get_scale_min_k4(sp * 2, scales, &sc1, &m1);
      get_scale_min_k4(sp * 2 + 1, scales, &sc2, &m2);
      __m256i sc1_v = _mm256_set1_epi16((int16_t)sc1);
      __m256i sc2_v = _mm256_set1_epi16((int16_t)sc2);

      __m256i q32 = _mm256_loadu_si256((const __m256i *)(qs + sp * 32));
      __m256i q_lo = _mm256_and_si256(q32, mask_lo);
      __m256i q_hi = _mm256_and_si256(_mm256_srli_epi16(q32, 4), mask_lo);

      int q_off = sp * 64;
      int bs_off = sp * 4;
      for (int r = 0; r < rows; ++r) {
        __m256i x_lo = _mm256_loadu_si256((const __m256i *)(xr[r][b].qs + q_off));
        __m256i x_hi = _mm256_loadu_si256((const __m256i *)(xr[r][b].qs + q_off + 32));
        pos_vec[r] = _mm256_add_epi32(
            pos_vec[r], _mm256_madd_epi16(_mm256_maddubs_epi16(q_lo, x_lo), sc1_v));
        pos_vec[r] = _mm256_add_epi32(
            pos_vec[r], _mm256_madd_epi16(_mm256_maddubs_epi16(q_hi, x_hi), sc2_v));
        int32_t bs1 = (int32_t)xr[r][b].bsums[bs_off] + (int32_t)xr[r][b].bsums[bs_off + 1];
        int32_t bs2 = (int32_t)xr[r][b].bsums[bs_off + 2] + (int32_t)xr[r][b].bsums[bs_off + 3];
        min_sum[r] += m1 * bs1 + m2 * bs2;
      }
    }

    for (int r = 0; r < rows; ++r) {
      acc[r] += xr[r][b].d * (d_w * (float)hsum_i32_avx2(pos_vec[r]) - dmin_w * (float)min_sum[r]);
    }
  }

  for (int r = 0; r < rows; ++r) {
    out[r] = acc[r];
  }
}

__attribute__((target("avx2,fma,f16c")))
static float dot_q5_k_q8_k_r1_avx2(
    const uint8_t *w_row,
    const amatsubame_q8_k_block *x,
    int nb
) {
  const __m256i mask_lo = _mm256_set1_epi8(0x0F);
  const __m256i bit16 = _mm256_set1_epi8(16);
  float acc = 0.0f;
  for (int b = 0; b < nb; ++b) {
    const uint8_t *blk = w_row + b * 176;
    const float d_w = fp16_to_fp32_f16c(read_u16_le(blk));
    const float dmin_w = fp16_to_fp32_f16c(read_u16_le(blk + 2));
    const uint8_t *scales = blk + 4;
    const __m256i qh = _mm256_loadu_si256((const __m256i *)(blk + 16));
    const uint8_t *ql = blk + 48;
    const int8_t *xq = x[b].qs;
    const int16_t *bs = x[b].bsums;

    __m256i pos_vec = _mm256_setzero_si256();
    int32_t min_sum = 0;
    uint8_t u1 = 1;
    uint8_t u2 = 2;
    for (int sp = 0; sp < 4; ++sp) {
      int sc1, m1, sc2, m2;
      get_scale_min_k4(sp * 2, scales, &sc1, &m1);
      get_scale_min_k4(sp * 2 + 1, scales, &sc2, &m2);
      __m256i sc1_v = _mm256_set1_epi16((int16_t)sc1);
      __m256i sc2_v = _mm256_set1_epi16((int16_t)sc2);
      __m256i q32 = _mm256_loadu_si256((const __m256i *)(ql + sp * 32));
      __m256i m_u1 = _mm256_set1_epi8((char)u1);
      __m256i m_u2 = _mm256_set1_epi8((char)u2);
      __m256i hi1 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, m_u1), m_u1), bit16);
      __m256i hi2 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, m_u2), m_u2), bit16);
      __m256i q_lo = _mm256_or_si256(_mm256_and_si256(q32, mask_lo), hi1);
      __m256i q_hi = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q32, 4), mask_lo), hi2);
      __m256i x_lo = _mm256_loadu_si256((const __m256i *)(xq + sp * 64));
      __m256i x_hi = _mm256_loadu_si256((const __m256i *)(xq + sp * 64 + 32));
      pos_vec = _mm256_add_epi32(
          pos_vec, _mm256_madd_epi16(_mm256_maddubs_epi16(q_lo, x_lo), sc1_v));
      pos_vec = _mm256_add_epi32(
          pos_vec, _mm256_madd_epi16(_mm256_maddubs_epi16(q_hi, x_hi), sc2_v));
      int32_t bs1 = (int32_t)bs[sp * 4] + (int32_t)bs[sp * 4 + 1];
      int32_t bs2 = (int32_t)bs[sp * 4 + 2] + (int32_t)bs[sp * 4 + 3];
      min_sum += m1 * bs1 + m2 * bs2;
      u1 <<= 2;
      u2 <<= 2;
    }
    acc += x[b].d * (d_w * (float)hsum_i32_avx2(pos_vec) - dmin_w * (float)min_sum);
  }
  return acc;
}

__attribute__((target("avx2,fma,f16c")))
static void dot_q5_k_q8_k_avx2(
    const uint8_t *w_row,
    const amatsubame_q8_k_block *x_base,
    int nb,
    int rows,
    float *out
) {
  if (rows == 1) {
    out[0] = dot_q5_k_q8_k_r1_avx2(w_row, x_base, nb);
    return;
  }
  const __m256i mask_lo = _mm256_set1_epi8(0x0F);
  const __m256i bit16 = _mm256_set1_epi8(16);

  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  const amatsubame_q8_k_block *xr[4];
  for (int r = 0; r < rows; ++r) {
    xr[r] = x_base + r * nb;
  }

  for (int b = 0; b < nb; ++b) {
    const uint8_t *blk = w_row + b * 176;
    const float d_w = fp16_to_fp32_f16c(read_u16_le(blk));
    const float dmin_w = fp16_to_fp32_f16c(read_u16_le(blk + 2));
    const uint8_t *scales = blk + 4;
    const __m256i qh = _mm256_loadu_si256((const __m256i *)(blk + 16));
    const uint8_t *ql = blk + 48;

    __m256i pos_vec[4] = {
        _mm256_setzero_si256(),
        _mm256_setzero_si256(),
        _mm256_setzero_si256(),
        _mm256_setzero_si256()
    };
    int32_t min_sum[4] = {0, 0, 0, 0};

    uint8_t u1 = 1;
    uint8_t u2 = 2;
    for (int sp = 0; sp < 4; ++sp) {
      int sc1, m1, sc2, m2;
      get_scale_min_k4(sp * 2, scales, &sc1, &m1);
      get_scale_min_k4(sp * 2 + 1, scales, &sc2, &m2);
      __m256i sc1_v = _mm256_set1_epi16((int16_t)sc1);
      __m256i sc2_v = _mm256_set1_epi16((int16_t)sc2);

      __m256i q32 = _mm256_loadu_si256((const __m256i *)(ql + sp * 32));
      __m256i m_u1 = _mm256_set1_epi8((char)u1);
      __m256i m_u2 = _mm256_set1_epi8((char)u2);
      __m256i hi1 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, m_u1), m_u1), bit16);
      __m256i hi2 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, m_u2), m_u2), bit16);
      __m256i q_lo = _mm256_or_si256(_mm256_and_si256(q32, mask_lo), hi1);
      __m256i q_hi = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q32, 4), mask_lo), hi2);

      int q_off = sp * 64;
      int bs_off = sp * 4;
      for (int r = 0; r < rows; ++r) {
        __m256i x_lo = _mm256_loadu_si256((const __m256i *)(xr[r][b].qs + q_off));
        __m256i x_hi = _mm256_loadu_si256((const __m256i *)(xr[r][b].qs + q_off + 32));
        pos_vec[r] = _mm256_add_epi32(
            pos_vec[r], _mm256_madd_epi16(_mm256_maddubs_epi16(q_lo, x_lo), sc1_v));
        pos_vec[r] = _mm256_add_epi32(
            pos_vec[r], _mm256_madd_epi16(_mm256_maddubs_epi16(q_hi, x_hi), sc2_v));
        int32_t bs1 = (int32_t)xr[r][b].bsums[bs_off] + (int32_t)xr[r][b].bsums[bs_off + 1];
        int32_t bs2 = (int32_t)xr[r][b].bsums[bs_off + 2] + (int32_t)xr[r][b].bsums[bs_off + 3];
        min_sum[r] += m1 * bs1 + m2 * bs2;
      }

      u1 <<= 2;
      u2 <<= 2;
    }

    for (int r = 0; r < rows; ++r) {
      acc[r] += xr[r][b].d * (d_w * (float)hsum_i32_avx2(pos_vec[r]) - dmin_w * (float)min_sum[r]);
    }
  }

  for (int r = 0; r < rows; ++r) {
    out[r] = acc[r];
  }
}

__attribute__((target("avx2,fma,f16c")))
static void dot_q6_k_q8_k_avx2(
    const uint8_t *w_row,
    const amatsubame_q8_k_block *x_base,
    int nb,
    int rows,
    float *out
) {
  const __m256i mask_lo4 = _mm256_set1_epi8(0x0F);
  const __m256i mask_hi2 = _mm256_set1_epi8(0x30);
  const __m128i ones16_128 = _mm_set1_epi16(1);

  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  const amatsubame_q8_k_block *xr[4];
  for (int r = 0; r < rows; ++r) {
    xr[r] = x_base + r * nb;
  }

  for (int b = 0; b < nb; ++b) {
    const uint8_t *blk = w_row + b * 210;
    const uint8_t *ql = blk;
    const uint8_t *qh = blk + 128;
    const int8_t *sc = (const int8_t *)(blk + 192);
    const float d_w = fp16_to_fp32_f16c(read_u16_le(blk + 208));

    int32_t sum_i[4] = {0, 0, 0, 0};

    for (int h = 0; h < 2; ++h) {
      __m256i ql0 = _mm256_loadu_si256((const __m256i *)(ql));
      __m256i ql32 = _mm256_loadu_si256((const __m256i *)(ql + 32));
      __m256i qhv = _mm256_loadu_si256((const __m256i *)(qh));

      __m256i q1 = _mm256_or_si256(
          _mm256_and_si256(ql0, mask_lo4),
          _mm256_and_si256(_mm256_slli_epi16(qhv, 4), mask_hi2));
      __m256i q2 = _mm256_or_si256(
          _mm256_and_si256(ql32, mask_lo4),
          _mm256_and_si256(_mm256_slli_epi16(qhv, 2), mask_hi2));
      __m256i q3 = _mm256_or_si256(
          _mm256_and_si256(_mm256_srli_epi16(ql0, 4), mask_lo4),
          _mm256_and_si256(qhv, mask_hi2));
      __m256i q4 = _mm256_or_si256(
          _mm256_and_si256(_mm256_srli_epi16(ql32, 4), mask_lo4),
          _mm256_and_si256(_mm256_srli_epi16(qhv, 2), mask_hi2));

      __m256i q_arr[4] = {q1, q2, q3, q4};
      int x_base_off = h * 128;
      int bs_base = h * 8;

      for (int r = 0; r < rows; ++r) {
        const int8_t *xq = xr[r][b].qs + x_base_off;
        const int16_t *bs = xr[r][b].bsums + bs_base;
        for (int g = 0; g < 4; ++g) {
          __m256i xv = _mm256_loadu_si256((const __m256i *)(xq + g * 32));
          __m256i p16 = _mm256_maddubs_epi16(q_arr[g], xv);
          __m128i lo16 = _mm256_castsi256_si128(p16);
          __m128i hi16 = _mm256_extracti128_si256(p16, 1);
          __m128i lo32 = _mm_madd_epi16(lo16, ones16_128);
          __m128i hi32 = _mm_madd_epi16(hi16, ones16_128);
          lo32 = _mm_add_epi32(lo32, _mm_shuffle_epi32(lo32, _MM_SHUFFLE(1, 0, 3, 2)));
          lo32 = _mm_add_epi32(lo32, _mm_shuffle_epi32(lo32, _MM_SHUFFLE(2, 3, 0, 1)));
          hi32 = _mm_add_epi32(hi32, _mm_shuffle_epi32(hi32, _MM_SHUFFLE(1, 0, 3, 2)));
          hi32 = _mm_add_epi32(hi32, _mm_shuffle_epi32(hi32, _MM_SHUFFLE(2, 3, 0, 1)));
          int32_t d_lo = _mm_cvtsi128_si32(lo32) - 32 * (int32_t)bs[g * 2];
          int32_t d_hi = _mm_cvtsi128_si32(hi32) - 32 * (int32_t)bs[g * 2 + 1];
          sum_i[r] += (int32_t)sc[g * 2] * d_lo + (int32_t)sc[g * 2 + 1] * d_hi;
        }
      }

      ql += 64;
      qh += 32;
      sc += 8;
    }

    for (int r = 0; r < rows; ++r) {
      acc[r] += (d_w * xr[r][b].d) * (float)sum_i[r];
    }
  }

  for (int r = 0; r < rows; ++r) {
    out[r] = acc[r];
  }
}

__attribute__((target("avx2,fma,f16c")))
static void dot_q8_0_q8_k_avx2(
    const uint8_t *w_row,
    const amatsubame_q8_k_block *x_base,
    int nb,
    int rows,
    float *out
) {
  const __m256i ones16 = _mm256_set1_epi16(1);
  float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
  const amatsubame_q8_k_block *xr[4];
  for (int r = 0; r < rows; ++r) {
    xr[r] = x_base + r * nb;
  }

  for (int b = 0; b < nb; ++b) {
    for (int sub = 0; sub < 8; ++sub) {
      const uint8_t *blk = w_row + (b * 8 + sub) * 34;
      const float d_w = fp16_to_fp32_f16c(read_u16_le(blk));
      __m256i w32 = _mm256_loadu_si256((const __m256i *)(blk + 2));
      __m256i aw = _mm256_sign_epi8(w32, w32);
      int q_off = sub * 32;
      for (int r = 0; r < rows; ++r) {
        __m256i q8 = _mm256_loadu_si256((const __m256i *)(xr[r][b].qs + q_off));
        __m256i sq = _mm256_sign_epi8(q8, w32);
        __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sq), ones16);
        acc[r] += (d_w * xr[r][b].d) * (float)hsum_i32_avx2(p32);
      }
    }
  }

  for (int r = 0; r < rows; ++r) {
    out[r] = acc[r];
  }
}

__attribute__((target("avx2,fma,f16c")))
static inline void dispatch_avx2_dot(
    int format_id,
    const uint8_t *w_row,
    const amatsubame_q8_k_block *x_q8k_base,
    int n_blocks,
    int rows,
    float *out_vals
) {
  switch (format_id) {
    case 1:
      dot_iq4_xs_q8_k_avx2(w_row, x_q8k_base, n_blocks, rows, out_vals);
      return;
    case 2:
      dot_q4_k_q8_k_avx2(w_row, x_q8k_base, n_blocks, rows, out_vals);
      return;
    case 3:
      dot_q5_k_q8_k_avx2(w_row, x_q8k_base, n_blocks, rows, out_vals);
      return;
    case 4:
      dot_q6_k_q8_k_avx2(w_row, x_q8k_base, n_blocks, rows, out_vals);
      return;
    case 5:
      dot_q8_0_q8_k_avx2(w_row, x_q8k_base, n_blocks, rows, out_vals);
      return;
    default:
      for (int r = 0; r < rows; ++r) out_vals[r] = 0.0f;
      return;
  }
}

#endif // AMATSUBAME_CAN_COMPILE_AVX2

void amatsubame_avx2_dot_rows_q8_k(
    int format_id,
    const uint8_t *w_row,
    const amatsubame_q8_k_block *x_q8k_base,
    int n_blocks,
    int rows,
    float *out_vals
) {
#if AMATSUBAME_CAN_COMPILE_AVX2
  dispatch_avx2_dot(format_id, w_row, x_q8k_base, n_blocks, rows, out_vals);
#else
  (void)format_id;
  (void)w_row;
  (void)x_q8k_base;
  (void)n_blocks;
  for (int r = 0; r < rows; ++r) {
    out_vals[r] = 0.0f;
  }
#endif
}

#if AMATSUBAME_CAN_COMPILE_AVX2
__attribute__((target("avx2,fma,f16c")))
#endif
void amatsubame_avx2_moe_wave1_range(
    const amatsubame_moe_job_c *jobs,
    const amatsubame_q8_k_block *hidden_q8k,
    const amatsubame_q8_k_block *gathered_q8k,
    float *acts,
    int32_t moe_inter_size,
    int32_t h_blocks_per_row,
    int32_t start_task,
    int32_t end_task
) {
#if AMATSUBAME_CAN_COMPILE_AVX2
  for (int32_t task = start_task; task < end_task; ++task) {
    int32_t e_idx = task / moe_inter_size;
    int32_t o = task - e_idx * moe_inter_size;
    const amatsubame_moe_job_c *j = &jobs[e_idx];
    const uint8_t *gate_row = j->gate_ptr + (size_t)o * (size_t)j->gate_row_bytes;
    const uint8_t *up_row = j->up_ptr + (size_t)o * (size_t)j->up_row_bytes;
    if (o + 1 < moe_inter_size) {
      _mm_prefetch((const char *)(gate_row + j->gate_row_bytes), _MM_HINT_T0);
      _mm_prefetch((const char *)(up_row + j->up_row_bytes), _MM_HINT_T0);
    }
    float *act_dst = acts + j->act_offset;
    int32_t b_count = j->token_count;

    if (b_count == 1) {
      const amatsubame_q8_k_block *xq = hidden_q8k + (size_t)j->single_token_index * h_blocks_per_row;
      float gv = 0.0f, uv = 0.0f;
      dispatch_avx2_dot(j->gate_fmt, gate_row, xq, h_blocks_per_row, 1, &gv);
      dispatch_avx2_dot(j->up_fmt, up_row, xq, h_blocks_per_row, 1, &uv);
      act_dst[o] = (gv / (1.0f + expf(-gv))) * uv;
    } else {
      const amatsubame_q8_k_block *xq_base =
          gathered_q8k + (size_t)j->gather_row_start * h_blocks_per_row;
      float g_tmp[4], u_tmp[4];
      for (int32_t r = 0; r < b_count; r += 4) {
        int32_t chunk = (b_count - r < 4) ? (b_count - r) : 4;
        const amatsubame_q8_k_block *xq = xq_base + (size_t)r * h_blocks_per_row;
        dispatch_avx2_dot(j->gate_fmt, gate_row, xq, h_blocks_per_row, chunk, g_tmp);
        dispatch_avx2_dot(j->up_fmt, up_row, xq, h_blocks_per_row, chunk, u_tmp);
        for (int32_t c = 0; c < chunk; ++c) {
          float gv = g_tmp[c];
          act_dst[(r + c) * moe_inter_size + o] = (gv / (1.0f + expf(-gv))) * u_tmp[c];
        }
      }
    }
  }
#else
  (void)jobs; (void)hidden_q8k; (void)gathered_q8k; (void)acts;
  (void)moe_inter_size; (void)h_blocks_per_row; (void)start_task; (void)end_task;
#endif
}

#if AMATSUBAME_CAN_COMPILE_AVX2
__attribute__((target("avx2,fma,f16c")))
#endif
void amatsubame_avx2_moe_wave2_range(
    const amatsubame_moe_job_c *jobs,
    int32_t expert_count,
    const int32_t *token_indices,
    const float *token_weights,
    const amatsubame_q8_k_block *acts_q8k,
    float *accum,
    int32_t hidden_size,
    int32_t moe_inter_size,
    int32_t i_blocks_per_row,
    int32_t start_d,
    int32_t end_d
) {
#if AMATSUBAME_CAN_COMPILE_AVX2
  // エキスパート外側・d 内側ループにすることで各エキスパート重みを完全シーケンシャル読み出しにする。
  for (int32_t e = 0; e < expert_count; ++e) {
    const amatsubame_moe_job_c *j = &jobs[e];
    const amatsubame_q8_k_block *expert_aq =
        acts_q8k + (size_t)(j->act_offset / moe_inter_size) * i_blocks_per_row;
    int32_t b_count = j->token_count;

    if (b_count == 1) {
      float *acc_row = accum + (size_t)j->single_token_index * hidden_size;
      float w_scale = j->single_token_weight;
      for (int32_t d = start_d; d < end_d; ++d) {
        const uint8_t *down_row = j->down_ptr + (size_t)d * (size_t)j->down_row_bytes;
        if (d + 1 < end_d) {
          _mm_prefetch((const char *)(down_row + j->down_row_bytes), _MM_HINT_T0);
        }
        float val = 0.0f;
        dispatch_avx2_dot(j->down_fmt, down_row, expert_aq, i_blocks_per_row, 1, &val);
        acc_row[d] += val * w_scale;
      }
    } else {
      float out_tmp[4];
      for (int32_t d = start_d; d < end_d; ++d) {
        const uint8_t *down_row = j->down_ptr + (size_t)d * (size_t)j->down_row_bytes;
        if (d + 1 < end_d) {
          _mm_prefetch((const char *)(down_row + j->down_row_bytes), _MM_HINT_T0);
        }
        for (int32_t r = 0; r < b_count; r += 4) {
          int32_t chunk = (b_count - r < 4) ? (b_count - r) : 4;
          dispatch_avx2_dot(
              j->down_fmt, down_row, expert_aq + (size_t)r * i_blocks_per_row,
              i_blocks_per_row, chunk, out_tmp);
          for (int32_t c = 0; c < chunk; ++c) {
            int32_t tok = token_indices[j->token_offset + r + c];
            accum[(size_t)tok * hidden_size + d] += out_tmp[c] * token_weights[j->token_offset + r + c];
          }
        }
      }
    }
  }
#else
  (void)jobs; (void)expert_count; (void)token_indices; (void)token_weights;
  (void)acts_q8k; (void)accum; (void)hidden_size; (void)moe_inter_size;
  (void)i_blocks_per_row; (void)start_d; (void)end_d;
#endif
}
