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
static inline int32_t atomic_fetch_add_i32(int32_t *p, int32_t d) {
  return (int32_t)InterlockedExchangeAdd((volatile LONG *)p, (LONG)d);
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
static inline int32_t atomic_fetch_add_i32(int32_t *p, int32_t d) {
  return __atomic_fetch_add(p, d, __ATOMIC_RELAXED);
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
static void quantize_row_q8_k_avx2(
    const float *x,
    amatsubame_q8_k_block *out,
    int n
) {
  const __m256 sign_mask = _mm256_set1_ps(-0.0f);
  const __m256i v_min = _mm256_set1_epi32(-127);
  const __m256i v_max = _mm256_set1_epi32(127);
  int nb = n / 256;
  for (int b = 0; b < nb; ++b) {
    const float *xb = x + b * 256;
    __m256 vmax0 = _mm256_setzero_ps();
    __m256 vmax1 = _mm256_setzero_ps();
    __m256 vmax2 = _mm256_setzero_ps();
    __m256 vmax3 = _mm256_setzero_ps();
    for (int i = 0; i < 256; i += 32) {
      vmax0 = _mm256_max_ps(vmax0, _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(xb + i)));
      vmax1 = _mm256_max_ps(vmax1, _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(xb + i + 8)));
      vmax2 = _mm256_max_ps(vmax2, _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(xb + i + 16)));
      vmax3 = _mm256_max_ps(vmax3, _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(xb + i + 24)));
    }
    __m256 vmax = _mm256_max_ps(_mm256_max_ps(vmax0, vmax1), _mm256_max_ps(vmax2, vmax3));
    __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
    m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
    m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
    float max_abs = _mm_cvtss_f32(m128);
    if (max_abs == 0.0f) {
      out[b].d = 0.0f;
      memset(out[b].qs, 0, 256);
      memset(out[b].bsums, 0, sizeof(out[b].bsums));
      continue;
    }
    float d = max_abs / 127.0f;
    float id = 127.0f / max_abs;
    out[b].d = d;
    __m256 vid = _mm256_set1_ps(id);
    for (int j = 0; j < 16; ++j) {
      int base = j * 16;
      __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xb + base), vid));
      __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(xb + base + 8), vid));
      i0 = _mm256_min_epi32(_mm256_max_epi32(i0, v_min), v_max);
      i1 = _mm256_min_epi32(_mm256_max_epi32(i1, v_min), v_max);
      out[b].bsums[j] = (int16_t)hsum_i32_avx2(_mm256_add_epi32(i0, i1));
      // 128-bit パックを使うことで 256-bit 横断レーン並べ替えを不要化し、要素順をそのまま維持する。
      __m128i p16_0 = _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1));
      __m128i p16_1 = _mm_packs_epi32(_mm256_castsi256_si128(i1), _mm256_extracti128_si256(i1, 1));
      __m128i p8 = _mm_packs_epi16(p16_0, p16_1);
      _mm_storeu_si128((__m128i *)(out[b].qs + base), p8);
    }
  }
}

#endif // AMATSUBAME_CAN_COMPILE_AVX2

void amatsubame_quantize_row_q8_k(
    const float *x,
    amatsubame_q8_k_block *out,
    int n
) {
#if AMATSUBAME_CAN_COMPILE_AVX2
  if (amatsubame_simd_has_avx2()) {
    quantize_row_q8_k_avx2(x, out, n);
    return;
  }
#endif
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

// MARK: - 単一行特化（Decode r=1）カーネル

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
static float dot_q6_k_q8_k_r1_avx2(
    const uint8_t *w_row,
    const amatsubame_q8_k_block *x,
    int nb
) {
  const __m256i mask_lo4 = _mm256_set1_epi8(0x0F);
  const __m256i mask_hi2 = _mm256_set1_epi8(0x30);

  float acc = 0.0f;
  for (int b = 0; b < nb; ++b) {
    const uint8_t *blk = w_row + b * 210;
    const uint8_t *ql = blk;
    const uint8_t *qh = blk + 128;
    const int8_t *sc = (const int8_t *)(blk + 192);
    const float d_w = fp16_to_fp32_f16c(read_u16_le(blk + 208));
    const int8_t *xq = x[b].qs;
    const int16_t *bs = x[b].bsums;

    __m256i pos_vec = _mm256_setzero_si256();
    int32_t min_sum = 0;
    for (int h = 0; h < 2; ++h) {
      __m256i ql0 = _mm256_loadu_si256((const __m256i *)(ql));
      __m256i ql32 = _mm256_loadu_si256((const __m256i *)(ql + 32));
      __m256i qhv = _mm256_loadu_si256((const __m256i *)(qh));

      __m256i q_arr[4];
      q_arr[0] = _mm256_or_si256(
          _mm256_and_si256(ql0, mask_lo4),
          _mm256_and_si256(_mm256_slli_epi16(qhv, 4), mask_hi2));
      q_arr[1] = _mm256_or_si256(
          _mm256_and_si256(ql32, mask_lo4),
          _mm256_and_si256(_mm256_slli_epi16(qhv, 2), mask_hi2));
      q_arr[2] = _mm256_or_si256(
          _mm256_and_si256(_mm256_srli_epi16(ql0, 4), mask_lo4),
          _mm256_and_si256(qhv, mask_hi2));
      q_arr[3] = _mm256_or_si256(
          _mm256_and_si256(_mm256_srli_epi16(ql32, 4), mask_lo4),
          _mm256_and_si256(_mm256_srli_epi16(qhv, 2), mask_hi2));

      int x_off = h * 128;
      int bs_off = h * 8;
      for (int g = 0; g < 4; ++g) {
        __m256i xv = _mm256_loadu_si256((const __m256i *)(xq + x_off + g * 32));
        __m256i p16 = _mm256_maddubs_epi16(q_arr[g], xv);
        // 低位 128-bit に sc[2g]、高位 128-bit に sc[2g+1] を並べて一括乗算し、hsum をブロック末尾の 1 回へ削減。
        __m256i scv = _mm256_set_m128i(
            _mm_set1_epi16((int16_t)sc[g * 2 + 1]),
            _mm_set1_epi16((int16_t)sc[g * 2]));
        pos_vec = _mm256_add_epi32(pos_vec, _mm256_madd_epi16(p16, scv));
        min_sum += (int32_t)sc[g * 2] * (int32_t)bs[bs_off + g * 2]
                   + (int32_t)sc[g * 2 + 1] * (int32_t)bs[bs_off + g * 2 + 1];
      }
      ql += 64;
      qh += 32;
      sc += 8;
    }
    acc += (d_w * x[b].d) * (float)(hsum_i32_avx2(pos_vec) - 32 * min_sum);
  }
  return acc;
}

__attribute__((target("avx2,fma,f16c")))
static float dot_q8_0_q8_k_r1_avx2(
    const uint8_t *w_row,
    const amatsubame_q8_k_block *x,
    int nb
) {
  const __m256i ones16 = _mm256_set1_epi16(1);
  float acc = 0.0f;
  for (int b = 0; b < nb; ++b) {
    const int8_t *xq = x[b].qs;
    const float xd = x[b].d;
    for (int sub = 0; sub < 8; ++sub) {
      const uint8_t *blk = w_row + (b * 8 + sub) * 34;
      const float d_w = fp16_to_fp32_f16c(read_u16_le(blk));
      __m256i w32 = _mm256_loadu_si256((const __m256i *)(blk + 2));
      __m256i aw = _mm256_sign_epi8(w32, w32);
      __m256i q8 = _mm256_loadu_si256((const __m256i *)(xq + sub * 32));
      __m256i sq = _mm256_sign_epi8(q8, w32);
      __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sq), ones16);
      acc += (d_w * xd) * (float)hsum_i32_avx2(p32);
    }
  }
  return acc;
}

// MARK: - マルチトークン・バッチ GEMM カーネル（重みスーパーブロック 1 回展開＋4 行 YMM アンロール）

// Q4_K / Q5_K 共通の展開済み 256 要素ブロック（unsigned 0..31）に対する 4 行アンロール内積コア。
__attribute__((target("avx2,fma,f16c")))
static inline void dot_u8_k4_batch_block(
    const uint8_t *q_dec,
    const int16_t *sc_arr,
    const int32_t *m_arr,
    float d_w,
    float dmin_w,
    const amatsubame_q8_k_block *const *x_ptrs,
    int b,
    int rows,
    float *out
) {
  int r = 0;
  for (; r + 4 <= rows; r += 4) {
    const amatsubame_q8_k_block *x0 = x_ptrs[r] + b;
    const amatsubame_q8_k_block *x1 = x_ptrs[r + 1] + b;
    const amatsubame_q8_k_block *x2 = x_ptrs[r + 2] + b;
    const amatsubame_q8_k_block *x3 = x_ptrs[r + 3] + b;

    __m256i pos0 = _mm256_setzero_si256();
    __m256i pos1 = _mm256_setzero_si256();
    __m256i pos2 = _mm256_setzero_si256();
    __m256i pos3 = _mm256_setzero_si256();
    int32_t min0 = 0, min1 = 0, min2 = 0, min3 = 0;

    for (int s = 0; s < 8; ++s) {
      __m256i qw = _mm256_load_si256((const __m256i *)(q_dec + s * 32));
      __m256i scv = _mm256_set1_epi16(sc_arr[s]);
      int32_t mv = m_arr[s];
      int q_off = s * 32;
      int bs_off = s * 2;

      pos0 = _mm256_add_epi32(
          pos0, _mm256_madd_epi16(
                    _mm256_maddubs_epi16(qw, _mm256_loadu_si256((const __m256i *)(x0->qs + q_off))),
                    scv));
      pos1 = _mm256_add_epi32(
          pos1, _mm256_madd_epi16(
                    _mm256_maddubs_epi16(qw, _mm256_loadu_si256((const __m256i *)(x1->qs + q_off))),
                    scv));
      pos2 = _mm256_add_epi32(
          pos2, _mm256_madd_epi16(
                    _mm256_maddubs_epi16(qw, _mm256_loadu_si256((const __m256i *)(x2->qs + q_off))),
                    scv));
      pos3 = _mm256_add_epi32(
          pos3, _mm256_madd_epi16(
                    _mm256_maddubs_epi16(qw, _mm256_loadu_si256((const __m256i *)(x3->qs + q_off))),
                    scv));

      min0 += mv * ((int32_t)x0->bsums[bs_off] + (int32_t)x0->bsums[bs_off + 1]);
      min1 += mv * ((int32_t)x1->bsums[bs_off] + (int32_t)x1->bsums[bs_off + 1]);
      min2 += mv * ((int32_t)x2->bsums[bs_off] + (int32_t)x2->bsums[bs_off + 1]);
      min3 += mv * ((int32_t)x3->bsums[bs_off] + (int32_t)x3->bsums[bs_off + 1]);
    }

    out[r] += x0->d * (d_w * (float)hsum_i32_avx2(pos0) - dmin_w * (float)min0);
    out[r + 1] += x1->d * (d_w * (float)hsum_i32_avx2(pos1) - dmin_w * (float)min1);
    out[r + 2] += x2->d * (d_w * (float)hsum_i32_avx2(pos2) - dmin_w * (float)min2);
    out[r + 3] += x3->d * (d_w * (float)hsum_i32_avx2(pos3) - dmin_w * (float)min3);
  }
  for (; r < rows; ++r) {
    const amatsubame_q8_k_block *xr = x_ptrs[r] + b;
    __m256i pos = _mm256_setzero_si256();
    int32_t min_s = 0;
    for (int s = 0; s < 8; ++s) {
      __m256i qw = _mm256_load_si256((const __m256i *)(q_dec + s * 32));
      __m256i scv = _mm256_set1_epi16(sc_arr[s]);
      int q_off = s * 32;
      int bs_off = s * 2;
      pos = _mm256_add_epi32(
          pos, _mm256_madd_epi16(
                   _mm256_maddubs_epi16(qw, _mm256_loadu_si256((const __m256i *)(xr->qs + q_off))),
                   scv));
      min_s += m_arr[s] * ((int32_t)xr->bsums[bs_off] + (int32_t)xr->bsums[bs_off + 1]);
    }
    out[r] += xr->d * (d_w * (float)hsum_i32_avx2(pos) - dmin_w * (float)min_s);
  }
}

__attribute__((target("avx2,fma,f16c")))
static void dot_iq4_xs_q8_k_batch_avx2(
    const uint8_t *w_row,
    const amatsubame_q8_k_block *const *x_ptrs,
    int nb,
    int rows,
    float *out
) {
  if (rows == 1) {
    out[0] = dot_iq4_xs_q8_k_r1_avx2(w_row, x_ptrs[0], nb);
    return;
  }
  static const int8_t kvalues_iq4nl[16] = {
      -127, -104, -83, -65, -49, -35, -22, -10,
      1, 13, 25, 38, 53, 69, 89, 113
  };
  const __m128i lut128 = _mm_loadu_si128((const __m128i *)kvalues_iq4nl);
  const __m256i lut256 = _mm256_broadcastsi128_si256(lut128);
  const __m128i mask_lo = _mm_set1_epi8(0x0F);

  memset(out, 0, (size_t)rows * sizeof(float));

  int8_t w_dec[256] __attribute__((aligned(32)));
  uint8_t aw_dec[256] __attribute__((aligned(32)));
  int16_t sc_arr[8];

  for (int b = 0; b < nb; ++b) {
    const uint8_t *blk = w_row + b * 136;
    const float d_w = fp16_to_fp32_f16c(read_u16_le(blk));
    const uint16_t scales_h = read_u16_le(blk + 2);
    const uint8_t *scales_l = blk + 4;
    const uint8_t *qs = blk + 8;

    for (int ib = 0; ib < 8; ++ib) {
      int ls = ((scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0F)
               | (((scales_h >> (2 * ib)) & 0x03) << 4);
      sc_arr[ib] = (int16_t)(ls - 32);
      __m128i q16 = _mm_loadu_si128((const __m128i *)(qs + ib * 16));
      __m128i lo = _mm_and_si128(q16, mask_lo);
      __m128i hi = _mm_and_si128(_mm_srli_epi16(q16, 4), mask_lo);
      __m256i w32 = _mm256_shuffle_epi8(lut256, _mm256_set_m128i(hi, lo));
      __m256i aw = _mm256_sign_epi8(w32, w32);
      _mm256_store_si256((__m256i *)(w_dec + ib * 32), w32);
      _mm256_store_si256((__m256i *)(aw_dec + ib * 32), aw);
    }

    int r = 0;
    for (; r + 4 <= rows; r += 4) {
      const amatsubame_q8_k_block *x0 = x_ptrs[r] + b;
      const amatsubame_q8_k_block *x1 = x_ptrs[r + 1] + b;
      const amatsubame_q8_k_block *x2 = x_ptrs[r + 2] + b;
      const amatsubame_q8_k_block *x3 = x_ptrs[r + 3] + b;

      __m256i acc0 = _mm256_setzero_si256();
      __m256i acc1 = _mm256_setzero_si256();
      __m256i acc2 = _mm256_setzero_si256();
      __m256i acc3 = _mm256_setzero_si256();

      for (int ib = 0; ib < 8; ++ib) {
        int q_off = ib * 32;
        __m256i w32 = _mm256_load_si256((const __m256i *)(w_dec + q_off));
        __m256i aw = _mm256_load_si256((const __m256i *)(aw_dec + q_off));
        __m256i scv = _mm256_set1_epi16(sc_arr[ib]);

        __m256i sq0 = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(x0->qs + q_off)), w32);
        __m256i sq1 = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(x1->qs + q_off)), w32);
        __m256i sq2 = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(x2->qs + q_off)), w32);
        __m256i sq3 = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(x3->qs + q_off)), w32);

        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sq0), scv));
        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sq1), scv));
        acc2 = _mm256_add_epi32(acc2, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sq2), scv));
        acc3 = _mm256_add_epi32(acc3, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sq3), scv));
      }

      out[r] += (d_w * x0->d) * (float)hsum_i32_avx2(acc0);
      out[r + 1] += (d_w * x1->d) * (float)hsum_i32_avx2(acc1);
      out[r + 2] += (d_w * x2->d) * (float)hsum_i32_avx2(acc2);
      out[r + 3] += (d_w * x3->d) * (float)hsum_i32_avx2(acc3);
    }
    for (; r < rows; ++r) {
      const amatsubame_q8_k_block *xr = x_ptrs[r] + b;
      __m256i acc = _mm256_setzero_si256();
      for (int ib = 0; ib < 8; ++ib) {
        int q_off = ib * 32;
        __m256i w32 = _mm256_load_si256((const __m256i *)(w_dec + q_off));
        __m256i aw = _mm256_load_si256((const __m256i *)(aw_dec + q_off));
        __m256i scv = _mm256_set1_epi16(sc_arr[ib]);
        __m256i sq = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(xr->qs + q_off)), w32);
        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sq), scv));
      }
      out[r] += (d_w * xr->d) * (float)hsum_i32_avx2(acc);
    }
  }
}

__attribute__((target("avx2,fma,f16c")))
static void dot_q4_k_q8_k_batch_avx2(
    const uint8_t *w_row,
    const amatsubame_q8_k_block *const *x_ptrs,
    int nb,
    int rows,
    float *out
) {
  if (rows == 1) {
    out[0] = dot_q4_k_q8_k_r1_avx2(w_row, x_ptrs[0], nb);
    return;
  }
  const __m256i mask_lo = _mm256_set1_epi8(0x0F);
  memset(out, 0, (size_t)rows * sizeof(float));

  uint8_t q_dec[256] __attribute__((aligned(32)));
  int16_t sc_arr[8];
  int32_t m_arr[8];

  for (int b = 0; b < nb; ++b) {
    const uint8_t *blk = w_row + b * 144;
    const float d_w = fp16_to_fp32_f16c(read_u16_le(blk));
    const float dmin_w = fp16_to_fp32_f16c(read_u16_le(blk + 2));
    const uint8_t *scales = blk + 4;
    const uint8_t *qs = blk + 16;

    for (int sp = 0; sp < 4; ++sp) {
      int sc1, m1, sc2, m2;
      get_scale_min_k4(sp * 2, scales, &sc1, &m1);
      get_scale_min_k4(sp * 2 + 1, scales, &sc2, &m2);
      sc_arr[sp * 2] = (int16_t)sc1;
      sc_arr[sp * 2 + 1] = (int16_t)sc2;
      m_arr[sp * 2] = (int32_t)m1;
      m_arr[sp * 2 + 1] = (int32_t)m2;

      __m256i q32 = _mm256_loadu_si256((const __m256i *)(qs + sp * 32));
      _mm256_store_si256((__m256i *)(q_dec + sp * 64), _mm256_and_si256(q32, mask_lo));
      _mm256_store_si256(
          (__m256i *)(q_dec + sp * 64 + 32),
          _mm256_and_si256(_mm256_srli_epi16(q32, 4), mask_lo));
    }

    dot_u8_k4_batch_block(q_dec, sc_arr, m_arr, d_w, dmin_w, x_ptrs, b, rows, out);
  }
}

__attribute__((target("avx2,fma,f16c")))
static void dot_q5_k_q8_k_batch_avx2(
    const uint8_t *w_row,
    const amatsubame_q8_k_block *const *x_ptrs,
    int nb,
    int rows,
    float *out
) {
  if (rows == 1) {
    out[0] = dot_q5_k_q8_k_r1_avx2(w_row, x_ptrs[0], nb);
    return;
  }
  const __m256i mask_lo = _mm256_set1_epi8(0x0F);
  const __m256i bit16 = _mm256_set1_epi8(16);
  memset(out, 0, (size_t)rows * sizeof(float));

  uint8_t q_dec[256] __attribute__((aligned(32)));
  int16_t sc_arr[8];
  int32_t m_arr[8];

  for (int b = 0; b < nb; ++b) {
    const uint8_t *blk = w_row + b * 176;
    const float d_w = fp16_to_fp32_f16c(read_u16_le(blk));
    const float dmin_w = fp16_to_fp32_f16c(read_u16_le(blk + 2));
    const uint8_t *scales = blk + 4;
    const __m256i qh = _mm256_loadu_si256((const __m256i *)(blk + 16));
    const uint8_t *ql = blk + 48;

    uint8_t u1 = 1;
    uint8_t u2 = 2;
    for (int sp = 0; sp < 4; ++sp) {
      int sc1, m1, sc2, m2;
      get_scale_min_k4(sp * 2, scales, &sc1, &m1);
      get_scale_min_k4(sp * 2 + 1, scales, &sc2, &m2);
      sc_arr[sp * 2] = (int16_t)sc1;
      sc_arr[sp * 2 + 1] = (int16_t)sc2;
      m_arr[sp * 2] = (int32_t)m1;
      m_arr[sp * 2 + 1] = (int32_t)m2;

      __m256i q32 = _mm256_loadu_si256((const __m256i *)(ql + sp * 32));
      __m256i m_u1 = _mm256_set1_epi8((char)u1);
      __m256i m_u2 = _mm256_set1_epi8((char)u2);
      __m256i hi1 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, m_u1), m_u1), bit16);
      __m256i hi2 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, m_u2), m_u2), bit16);
      _mm256_store_si256(
          (__m256i *)(q_dec + sp * 64),
          _mm256_or_si256(_mm256_and_si256(q32, mask_lo), hi1));
      _mm256_store_si256(
          (__m256i *)(q_dec + sp * 64 + 32),
          _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q32, 4), mask_lo), hi2));
      u1 <<= 2;
      u2 <<= 2;
    }

    dot_u8_k4_batch_block(q_dec, sc_arr, m_arr, d_w, dmin_w, x_ptrs, b, rows, out);
  }
}

__attribute__((target("avx2,fma,f16c")))
static void dot_q6_k_q8_k_batch_avx2(
    const uint8_t *w_row,
    const amatsubame_q8_k_block *const *x_ptrs,
    int nb,
    int rows,
    float *out
) {
  if (rows == 1) {
    out[0] = dot_q6_k_q8_k_r1_avx2(w_row, x_ptrs[0], nb);
    return;
  }
  const __m256i mask_lo4 = _mm256_set1_epi8(0x0F);
  const __m256i mask_hi2 = _mm256_set1_epi8(0x30);
  memset(out, 0, (size_t)rows * sizeof(float));

  uint8_t q_dec[256] __attribute__((aligned(32)));

  for (int b = 0; b < nb; ++b) {
    const uint8_t *blk = w_row + b * 210;
    const uint8_t *ql = blk;
    const uint8_t *qh = blk + 128;
    const int8_t *sc = (const int8_t *)(blk + 192);
    const float d_w = fp16_to_fp32_f16c(read_u16_le(blk + 208));

    for (int h = 0; h < 2; ++h) {
      __m256i ql0 = _mm256_loadu_si256((const __m256i *)(ql));
      __m256i ql32 = _mm256_loadu_si256((const __m256i *)(ql + 32));
      __m256i qhv = _mm256_loadu_si256((const __m256i *)(qh));

      int off = h * 128;
      _mm256_store_si256(
          (__m256i *)(q_dec + off),
          _mm256_or_si256(
              _mm256_and_si256(ql0, mask_lo4),
              _mm256_and_si256(_mm256_slli_epi16(qhv, 4), mask_hi2)));
      _mm256_store_si256(
          (__m256i *)(q_dec + off + 32),
          _mm256_or_si256(
              _mm256_and_si256(ql32, mask_lo4),
              _mm256_and_si256(_mm256_slli_epi16(qhv, 2), mask_hi2)));
      _mm256_store_si256(
          (__m256i *)(q_dec + off + 64),
          _mm256_or_si256(
              _mm256_and_si256(_mm256_srli_epi16(ql0, 4), mask_lo4),
              _mm256_and_si256(qhv, mask_hi2)));
      _mm256_store_si256(
          (__m256i *)(q_dec + off + 96),
          _mm256_or_si256(
              _mm256_and_si256(_mm256_srli_epi16(ql32, 4), mask_lo4),
              _mm256_and_si256(_mm256_srli_epi16(qhv, 2), mask_hi2)));

      ql += 64;
      qh += 32;
    }

    int r = 0;
    for (; r + 4 <= rows; r += 4) {
      const amatsubame_q8_k_block *x0 = x_ptrs[r] + b;
      const amatsubame_q8_k_block *x1 = x_ptrs[r + 1] + b;
      const amatsubame_q8_k_block *x2 = x_ptrs[r + 2] + b;
      const amatsubame_q8_k_block *x3 = x_ptrs[r + 3] + b;

      __m256i pos0 = _mm256_setzero_si256();
      __m256i pos1 = _mm256_setzero_si256();
      __m256i pos2 = _mm256_setzero_si256();
      __m256i pos3 = _mm256_setzero_si256();
      int32_t min0 = 0, min1 = 0, min2 = 0, min3 = 0;

      for (int g = 0; g < 8; ++g) {
        int q_off = g * 32;
        int bs_off = g * 2;
        __m256i qw = _mm256_load_si256((const __m256i *)(q_dec + q_off));
        int32_t s0 = (int32_t)sc[bs_off];
        int32_t s1 = (int32_t)sc[bs_off + 1];
        __m256i scv = _mm256_set_m128i(_mm_set1_epi16((int16_t)s1), _mm_set1_epi16((int16_t)s0));

        pos0 = _mm256_add_epi32(
            pos0, _mm256_madd_epi16(
                      _mm256_maddubs_epi16(qw, _mm256_loadu_si256((const __m256i *)(x0->qs + q_off))),
                      scv));
        pos1 = _mm256_add_epi32(
            pos1, _mm256_madd_epi16(
                      _mm256_maddubs_epi16(qw, _mm256_loadu_si256((const __m256i *)(x1->qs + q_off))),
                      scv));
        pos2 = _mm256_add_epi32(
            pos2, _mm256_madd_epi16(
                      _mm256_maddubs_epi16(qw, _mm256_loadu_si256((const __m256i *)(x2->qs + q_off))),
                      scv));
        pos3 = _mm256_add_epi32(
            pos3, _mm256_madd_epi16(
                      _mm256_maddubs_epi16(qw, _mm256_loadu_si256((const __m256i *)(x3->qs + q_off))),
                      scv));

        min0 += s0 * (int32_t)x0->bsums[bs_off] + s1 * (int32_t)x0->bsums[bs_off + 1];
        min1 += s0 * (int32_t)x1->bsums[bs_off] + s1 * (int32_t)x1->bsums[bs_off + 1];
        min2 += s0 * (int32_t)x2->bsums[bs_off] + s1 * (int32_t)x2->bsums[bs_off + 1];
        min3 += s0 * (int32_t)x3->bsums[bs_off] + s1 * (int32_t)x3->bsums[bs_off + 1];
      }

      out[r] += (d_w * x0->d) * (float)(hsum_i32_avx2(pos0) - 32 * min0);
      out[r + 1] += (d_w * x1->d) * (float)(hsum_i32_avx2(pos1) - 32 * min1);
      out[r + 2] += (d_w * x2->d) * (float)(hsum_i32_avx2(pos2) - 32 * min2);
      out[r + 3] += (d_w * x3->d) * (float)(hsum_i32_avx2(pos3) - 32 * min3);
    }
    for (; r < rows; ++r) {
      const amatsubame_q8_k_block *xr = x_ptrs[r] + b;
      __m256i pos = _mm256_setzero_si256();
      int32_t min_s = 0;
      for (int g = 0; g < 8; ++g) {
        int q_off = g * 32;
        int bs_off = g * 2;
        __m256i qw = _mm256_load_si256((const __m256i *)(q_dec + q_off));
        int32_t s0 = (int32_t)sc[bs_off];
        int32_t s1 = (int32_t)sc[bs_off + 1];
        __m256i scv = _mm256_set_m128i(_mm_set1_epi16((int16_t)s1), _mm_set1_epi16((int16_t)s0));
        pos = _mm256_add_epi32(
            pos, _mm256_madd_epi16(
                     _mm256_maddubs_epi16(qw, _mm256_loadu_si256((const __m256i *)(xr->qs + q_off))),
                     scv));
        min_s += s0 * (int32_t)xr->bsums[bs_off] + s1 * (int32_t)xr->bsums[bs_off + 1];
      }
      out[r] += (d_w * xr->d) * (float)(hsum_i32_avx2(pos) - 32 * min_s);
    }
  }
}

__attribute__((target("avx2,fma,f16c")))
static void dot_q8_0_q8_k_batch_avx2(
    const uint8_t *w_row,
    const amatsubame_q8_k_block *const *x_ptrs,
    int nb,
    int rows,
    float *out
) {
  if (rows == 1) {
    out[0] = dot_q8_0_q8_k_r1_avx2(w_row, x_ptrs[0], nb);
    return;
  }
  const __m256i ones16 = _mm256_set1_epi16(1);
  memset(out, 0, (size_t)rows * sizeof(float));

  for (int b = 0; b < nb; ++b) {
    for (int sub = 0; sub < 8; ++sub) {
      const uint8_t *blk = w_row + (b * 8 + sub) * 34;
      const float d_w = fp16_to_fp32_f16c(read_u16_le(blk));
      __m256i w32 = _mm256_loadu_si256((const __m256i *)(blk + 2));
      __m256i aw = _mm256_sign_epi8(w32, w32);
      int q_off = sub * 32;

      int r = 0;
      for (; r + 4 <= rows; r += 4) {
        const amatsubame_q8_k_block *x0 = x_ptrs[r] + b;
        const amatsubame_q8_k_block *x1 = x_ptrs[r + 1] + b;
        const amatsubame_q8_k_block *x2 = x_ptrs[r + 2] + b;
        const amatsubame_q8_k_block *x3 = x_ptrs[r + 3] + b;

        __m256i p0 = _mm256_madd_epi16(
            _mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(x0->qs + q_off)), w32)),
            ones16);
        __m256i p1 = _mm256_madd_epi16(
            _mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(x1->qs + q_off)), w32)),
            ones16);
        __m256i p2 = _mm256_madd_epi16(
            _mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(x2->qs + q_off)), w32)),
            ones16);
        __m256i p3 = _mm256_madd_epi16(
            _mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(x3->qs + q_off)), w32)),
            ones16);

        out[r] += (d_w * x0->d) * (float)hsum_i32_avx2(p0);
        out[r + 1] += (d_w * x1->d) * (float)hsum_i32_avx2(p1);
        out[r + 2] += (d_w * x2->d) * (float)hsum_i32_avx2(p2);
        out[r + 3] += (d_w * x3->d) * (float)hsum_i32_avx2(p3);
      }
      for (; r < rows; ++r) {
        const amatsubame_q8_k_block *xr = x_ptrs[r] + b;
        __m256i sq = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(xr->qs + q_off)), w32);
        __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sq), ones16);
        out[r] += (d_w * xr->d) * (float)hsum_i32_avx2(p32);
      }
    }
  }
}

__attribute__((target("avx2,fma,f16c")))
static float dot_q2_k_q8_k_r1_avx2(
    const uint8_t *w_row,
    const amatsubame_q8_k_block *x,
    int nb
) {
  const __m256i mask3 = _mm256_set1_epi8(3);
  float acc = 0.0f;
  for (int b = 0; b < nb; ++b) {
    const uint8_t *blk = w_row + b * 84;
    const uint8_t *scales = blk;
    const uint8_t *qs = blk + 16;
    const float d_w = fp16_to_fp32_f16c(read_u16_le(blk + 80));
    const float dmin_w = fp16_to_fp32_f16c(read_u16_le(blk + 82));
    const int8_t *xq = x[b].qs;
    const int16_t *bs = x[b].bsums;

    __m256i pos_vec = _mm256_setzero_si256();
    int32_t min_sum = 0;
    int is = 0;
    for (int half = 0; half < 2; ++half) {
      __m256i q32 = _mm256_loadu_si256((const __m256i *)(qs + half * 32));
      for (int j = 0; j < 4; ++j) {
        int shift = j * 2;
        uint8_t s0 = scales[is];
        uint8_t s1 = scales[is + 1];
        __m256i sc_v = _mm256_set_m128i(
            _mm_set1_epi16((int16_t)(s1 & 0x0F)),
            _mm_set1_epi16((int16_t)(s0 & 0x0F))
        );
        __m256i q2 = _mm256_and_si256(_mm256_srli_epi16(q32, shift), mask3);
        __m256i xv = _mm256_loadu_si256((const __m256i *)(xq + (half * 4 + j) * 32));
        pos_vec = _mm256_add_epi32(
            pos_vec, _mm256_madd_epi16(_mm256_maddubs_epi16(q2, xv), sc_v));
        min_sum += (int32_t)(s0 >> 4) * (int32_t)bs[is]
                   + (int32_t)(s1 >> 4) * (int32_t)bs[is + 1];
        is += 2;
      }
    }
    acc += x[b].d * (d_w * (float)hsum_i32_avx2(pos_vec) - dmin_w * (float)min_sum);
  }
  return acc;
}

__attribute__((target("avx2,fma,f16c")))
static void dot_q2_k_q8_k_batch_avx2(
    const uint8_t *w_row,
    const amatsubame_q8_k_block *const *x_ptrs,
    int nb,
    int rows,
    float *out
) {
  if (rows == 1) {
    out[0] = dot_q2_k_q8_k_r1_avx2(w_row, x_ptrs[0], nb);
    return;
  }
  const __m256i mask3 = _mm256_set1_epi8(3);
  memset(out, 0, (size_t)rows * sizeof(float));

  for (int b = 0; b < nb; ++b) {
    const uint8_t *blk = w_row + b * 84;
    const uint8_t *scales = blk;
    const uint8_t *qs = blk + 16;
    const float d_w = fp16_to_fp32_f16c(read_u16_le(blk + 80));
    const float dmin_w = fp16_to_fp32_f16c(read_u16_le(blk + 82));

    __m256i q_unpacked[8];
    __m256i sc_vecs[8];
    int32_t m_vals[16];
    int is = 0;
    for (int half = 0; half < 2; ++half) {
      __m256i q32 = _mm256_loadu_si256((const __m256i *)(qs + half * 32));
      for (int j = 0; j < 4; ++j) {
        int g = half * 4 + j;
        uint8_t s0 = scales[is];
        uint8_t s1 = scales[is + 1];
        q_unpacked[g] = _mm256_and_si256(_mm256_srli_epi16(q32, j * 2), mask3);
        sc_vecs[g] = _mm256_set_m128i(
            _mm_set1_epi16((int16_t)(s1 & 0x0F)),
            _mm_set1_epi16((int16_t)(s0 & 0x0F))
        );
        m_vals[is] = (int32_t)(s0 >> 4);
        m_vals[is + 1] = (int32_t)(s1 >> 4);
        is += 2;
      }
    }

    int r = 0;
    for (; r + 4 <= rows; r += 4) {
      const amatsubame_q8_k_block *x0 = x_ptrs[r] + b;
      const amatsubame_q8_k_block *x1 = x_ptrs[r + 1] + b;
      const amatsubame_q8_k_block *x2 = x_ptrs[r + 2] + b;
      const amatsubame_q8_k_block *x3 = x_ptrs[r + 3] + b;
      __m256i p0 = _mm256_setzero_si256();
      __m256i p1 = _mm256_setzero_si256();
      __m256i p2 = _mm256_setzero_si256();
      __m256i p3 = _mm256_setzero_si256();
      int32_t ms0 = 0, ms1 = 0, ms2 = 0, ms3 = 0;
      for (int g = 0; g < 8; ++g) {
        __m256i q2 = q_unpacked[g];
        __m256i sv = sc_vecs[g];
        int off = g * 32;
        p0 = _mm256_add_epi32(p0, _mm256_madd_epi16(_mm256_maddubs_epi16(q2, _mm256_loadu_si256((const __m256i *)(x0->qs + off))), sv));
        p1 = _mm256_add_epi32(p1, _mm256_madd_epi16(_mm256_maddubs_epi16(q2, _mm256_loadu_si256((const __m256i *)(x1->qs + off))), sv));
        p2 = _mm256_add_epi32(p2, _mm256_madd_epi16(_mm256_maddubs_epi16(q2, _mm256_loadu_si256((const __m256i *)(x2->qs + off))), sv));
        p3 = _mm256_add_epi32(p3, _mm256_madd_epi16(_mm256_maddubs_epi16(q2, _mm256_loadu_si256((const __m256i *)(x3->qs + off))), sv));
        int bi = g * 2;
        int32_t m0 = m_vals[bi], m1 = m_vals[bi + 1];
        ms0 += m0 * (int32_t)x0->bsums[bi] + m1 * (int32_t)x0->bsums[bi + 1];
        ms1 += m0 * (int32_t)x1->bsums[bi] + m1 * (int32_t)x1->bsums[bi + 1];
        ms2 += m0 * (int32_t)x2->bsums[bi] + m1 * (int32_t)x2->bsums[bi + 1];
        ms3 += m0 * (int32_t)x3->bsums[bi] + m1 * (int32_t)x3->bsums[bi + 1];
      }
      out[r] += x0->d * (d_w * (float)hsum_i32_avx2(p0) - dmin_w * (float)ms0);
      out[r + 1] += x1->d * (d_w * (float)hsum_i32_avx2(p1) - dmin_w * (float)ms1);
      out[r + 2] += x2->d * (d_w * (float)hsum_i32_avx2(p2) - dmin_w * (float)ms2);
      out[r + 3] += x3->d * (d_w * (float)hsum_i32_avx2(p3) - dmin_w * (float)ms3);
    }
    for (; r < rows; ++r) {
      const amatsubame_q8_k_block *xr = x_ptrs[r] + b;
      __m256i pr = _mm256_setzero_si256();
      int32_t msr = 0;
      for (int g = 0; g < 8; ++g) {
        int off = g * 32;
        pr = _mm256_add_epi32(pr, _mm256_madd_epi16(_mm256_maddubs_epi16(q_unpacked[g], _mm256_loadu_si256((const __m256i *)(xr->qs + off))), sc_vecs[g]));
        int bi = g * 2;
        msr += m_vals[bi] * (int32_t)xr->bsums[bi] + m_vals[bi + 1] * (int32_t)xr->bsums[bi + 1];
      }
      out[r] += xr->d * (d_w * (float)hsum_i32_avx2(pr) - dmin_w * (float)msr);
    }
  }
}

__attribute__((target("avx2,fma,f16c")))
static float dot_q3_k_q8_k_r1_avx2(
    const uint8_t *w_row,
    const amatsubame_q8_k_block *x,
    int nb
) {
  const __m256i mask3 = _mm256_set1_epi8(3);
  const __m256i zero = _mm256_setzero_si256();
  const __m256i four = _mm256_set1_epi8(4);
  const uint32_t kmask1 = 0x03030303u;
  const uint32_t kmask2 = 0x0f0f0f0fu;

  float acc = 0.0f;
  for (int b = 0; b < nb; ++b) {
    const uint8_t *blk = w_row + b * 110;
    const __m256i hm32 = _mm256_loadu_si256((const __m256i *)blk);
    const uint8_t *qs = blk + 32;
    const float d_w = fp16_to_fp32_f16c(read_u16_le(blk + 108));
    const int8_t *xq = x[b].qs;

    uint32_t aux[4];
    memcpy(aux, blk + 96, 12);
    uint32_t tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
    aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
    const int8_t *scales = (const int8_t *)aux;

    __m256i acc32 = _mm256_setzero_si256();
    int is = 0;
    for (int half = 0; half < 2; ++half) {
      __m256i q32 = _mm256_loadu_si256((const __m256i *)(qs + half * 32));
      for (int j = 0; j < 4; ++j) {
        int g = half * 4 + j;
        __m256i q2 = _mm256_and_si256(_mm256_srli_epi16(q32, j * 2), mask3);
        __m256i m_vec = _mm256_set1_epi8((char)(1u << g));
        __m256i h_zero = _mm256_cmpeq_epi8(_mm256_and_si256(hm32, m_vec), zero);
        __m256i w32 = _mm256_sub_epi8(q2, _mm256_and_si256(h_zero, four));
        __m256i aw = _mm256_sign_epi8(w32, w32);
        __m256i xv = _mm256_loadu_si256((const __m256i *)(xq + g * 32));
        __m256i sq = _mm256_sign_epi8(xv, w32);
        __m256i sc_v = _mm256_set_m128i(
            _mm_set1_epi16((int16_t)(scales[is + 1] - 32)),
            _mm_set1_epi16((int16_t)(scales[is] - 32))
        );
        acc32 = _mm256_add_epi32(
            acc32, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sq), sc_v));
        is += 2;
      }
    }
    acc += (d_w * x[b].d) * (float)hsum_i32_avx2(acc32);
  }
  return acc;
}

__attribute__((target("avx2,fma,f16c")))
static void dot_q3_k_q8_k_batch_avx2(
    const uint8_t *w_row,
    const amatsubame_q8_k_block *const *x_ptrs,
    int nb,
    int rows,
    float *out
) {
  if (rows == 1) {
    out[0] = dot_q3_k_q8_k_r1_avx2(w_row, x_ptrs[0], nb);
    return;
  }
  const __m256i mask3 = _mm256_set1_epi8(3);
  const __m256i zero = _mm256_setzero_si256();
  const __m256i four = _mm256_set1_epi8(4);
  const uint32_t kmask1 = 0x03030303u;
  const uint32_t kmask2 = 0x0f0f0f0fu;
  memset(out, 0, (size_t)rows * sizeof(float));

  for (int b = 0; b < nb; ++b) {
    const uint8_t *blk = w_row + b * 110;
    const __m256i hm32 = _mm256_loadu_si256((const __m256i *)blk);
    const uint8_t *qs = blk + 32;
    const float d_w = fp16_to_fp32_f16c(read_u16_le(blk + 108));

    uint32_t aux[4];
    memcpy(aux, blk + 96, 12);
    uint32_t tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
    aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
    const int8_t *scales = (const int8_t *)aux;

    __m256i w_signed[8];
    __m256i w_abs[8];
    __m256i sc_vecs[8];
    int is = 0;
    for (int half = 0; half < 2; ++half) {
      __m256i q32 = _mm256_loadu_si256((const __m256i *)(qs + half * 32));
      for (int j = 0; j < 4; ++j) {
        int g = half * 4 + j;
        __m256i q2 = _mm256_and_si256(_mm256_srli_epi16(q32, j * 2), mask3);
        __m256i m_vec = _mm256_set1_epi8((char)(1u << g));
        __m256i h_zero = _mm256_cmpeq_epi8(_mm256_and_si256(hm32, m_vec), zero);
        __m256i w32 = _mm256_sub_epi8(q2, _mm256_and_si256(h_zero, four));
        w_signed[g] = w32;
        w_abs[g] = _mm256_sign_epi8(w32, w32);
        sc_vecs[g] = _mm256_set_m128i(
            _mm_set1_epi16((int16_t)(scales[is + 1] - 32)),
            _mm_set1_epi16((int16_t)(scales[is] - 32))
        );
        is += 2;
      }
    }

    int r = 0;
    for (; r + 4 <= rows; r += 4) {
      const amatsubame_q8_k_block *x0 = x_ptrs[r] + b;
      const amatsubame_q8_k_block *x1 = x_ptrs[r + 1] + b;
      const amatsubame_q8_k_block *x2 = x_ptrs[r + 2] + b;
      const amatsubame_q8_k_block *x3 = x_ptrs[r + 3] + b;
      __m256i p0 = _mm256_setzero_si256();
      __m256i p1 = _mm256_setzero_si256();
      __m256i p2 = _mm256_setzero_si256();
      __m256i p3 = _mm256_setzero_si256();
      for (int g = 0; g < 8; ++g) {
        __m256i w32 = w_signed[g];
        __m256i aw = w_abs[g];
        __m256i sv = sc_vecs[g];
        int off = g * 32;
        p0 = _mm256_add_epi32(p0, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(x0->qs + off)), w32)), sv));
        p1 = _mm256_add_epi32(p1, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(x1->qs + off)), w32)), sv));
        p2 = _mm256_add_epi32(p2, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(x2->qs + off)), w32)), sv));
        p3 = _mm256_add_epi32(p3, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(x3->qs + off)), w32)), sv));
      }
      out[r] += (d_w * x0->d) * (float)hsum_i32_avx2(p0);
      out[r + 1] += (d_w * x1->d) * (float)hsum_i32_avx2(p1);
      out[r + 2] += (d_w * x2->d) * (float)hsum_i32_avx2(p2);
      out[r + 3] += (d_w * x3->d) * (float)hsum_i32_avx2(p3);
    }
    for (; r < rows; ++r) {
      const amatsubame_q8_k_block *xr = x_ptrs[r] + b;
      __m256i pr = _mm256_setzero_si256();
      for (int g = 0; g < 8; ++g) {
        int off = g * 32;
        __m256i sq = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(xr->qs + off)), w_signed[g]);
        pr = _mm256_add_epi32(pr, _mm256_madd_epi16(_mm256_maddubs_epi16(w_abs[g], sq), sc_vecs[g]));
      }
      out[r] += (d_w * xr->d) * (float)hsum_i32_avx2(pr);
    }
  }
}

__attribute__((target("avx2,fma,f16c")))
static inline int32_t iq_block_bytes(int format_id) {
  switch (format_id) {
    case 8: return 66;   // IQ2_XXS
    case 9: return 74;   // IQ2_XS
    case 10: return 82;  // IQ2_S
    case 11: return 98;  // IQ3_XXS
    case 12: return 110; // IQ3_S
    default: return 0;
  }
}

// 8 ビット符号マスク（bit j == 1 で負）から 8 バイトの符号（+1 / -1）を int8x8 へ展開する。
static inline uint64_t expand_sign8_mask(uint8_t s) {
  uint64_t out = 0;
  for (int j = 0; j < 8; ++j) {
    uint64_t byteVal = (s & (1u << j)) ? 0xFFULL : 0x01ULL;
    out |= (byteVal << (j * 8));
  }
  return out;
}

__attribute__((target("avx2,fma,f16c")))
static float unpack_iq_superblock_avx2(
    int format_id,
    const uint8_t *blk,
    __m256i w_abs[8],
    __m256i w_sign[8],
    __m256i sc_vecs[8]
) {
  const float d_w = fp16_to_fp32_f16c(read_u16_le(blk));
  uint64_t abs64[4];
  uint64_t sgn64[4];

  if (format_id == 8) {
    // IQ2_XXS: d(2) + qs(64)
    for (int ib32 = 0; ib32 < 8; ++ib32) {
      uint32_t aux0, aux1;
      memcpy(&aux0, blk + 2 + ib32 * 8, 4);
      memcpy(&aux1, blk + 6 + ib32 * 8, 4);
      int16_t sc = (int16_t)(1 + 2 * (int)(aux1 >> 28));
      sc_vecs[ib32] = _mm256_set1_epi16(sc);
      for (int l = 0; l < 4; ++l) {
        abs64[l] = amatsubame_iq2xxs_grid[(aux0 >> (l * 8)) & 0xFFu];
        uint8_t s = amatsubame_ksigns_iq2xs[(aux1 >> (7 * l)) & 127u];
        sgn64[l] = expand_sign8_mask(s);
      }
      w_abs[ib32] = _mm256_loadu_si256((const __m256i *)abs64);
      w_sign[ib32] = _mm256_loadu_si256((const __m256i *)sgn64);
    }
    return d_w * 0.125f;
  } else if (format_id == 9) {
    // IQ2_XS: d(2) + qs(64) + scales(8)
    for (int ib32 = 0; ib32 < 8; ++ib32) {
      uint8_t scb = blk[66 + ib32];
      int16_t sc0 = (int16_t)(1 + 2 * (int)(scb & 0x0Fu));
      int16_t sc1 = (int16_t)(1 + 2 * (int)(scb >> 4));
      sc_vecs[ib32] = _mm256_set_m128i(_mm_set1_epi16(sc1), _mm_set1_epi16(sc0));
      for (int l = 0; l < 4; ++l) {
        uint16_t q16 = read_u16_le(blk + 2 + (4 * ib32 + l) * 2);
        abs64[l] = amatsubame_iq2xs_grid[q16 & 511u];
        uint8_t s = amatsubame_ksigns_iq2xs[q16 >> 9];
        sgn64[l] = expand_sign8_mask(s);
      }
      w_abs[ib32] = _mm256_loadu_si256((const __m256i *)abs64);
      w_sign[ib32] = _mm256_loadu_si256((const __m256i *)sgn64);
    }
    return d_w * 0.125f;
  } else if (format_id == 10) {
    // IQ2_S: d(2) + qs(64: 32 grid + 32 signs) + qh(8) + scales(8)
    const uint8_t *qs = blk + 2;
    const uint8_t *signs = blk + 34;
    const uint8_t *qh = blk + 66;
    const uint8_t *scales = blk + 74;
    for (int ib32 = 0; ib32 < 8; ++ib32) {
      uint8_t scb = scales[ib32];
      int16_t sc0 = (int16_t)(1 + 2 * (int)(scb & 0x0Fu));
      int16_t sc1 = (int16_t)(1 + 2 * (int)(scb >> 4));
      sc_vecs[ib32] = _mm256_set_m128i(_mm_set1_epi16(sc1), _mm_set1_epi16(sc0));
      uint32_t qhb = qh[ib32];
      for (int l = 0; l < 4; ++l) {
        uint32_t gidx = (uint32_t)qs[ib32 * 4 + l] | ((qhb << (8 - 2 * l)) & 0x300u);
        abs64[l] = amatsubame_iq2s_grid[gidx];
        sgn64[l] = expand_sign8_mask(signs[ib32 * 4 + l]);
      }
      w_abs[ib32] = _mm256_loadu_si256((const __m256i *)abs64);
      w_sign[ib32] = _mm256_loadu_si256((const __m256i *)sgn64);
    }
    return d_w * 0.125f;
  } else if (format_id == 11) {
    // IQ3_XXS: d(2) + qs(64) + scales_and_signs(32)
    const uint8_t *qs = blk + 2;
    const uint8_t *ss = blk + 66;
    for (int ib32 = 0; ib32 < 8; ++ib32) {
      uint32_t aux32;
      memcpy(&aux32, ss + ib32 * 4, 4);
      int16_t sc = (int16_t)(1 + 2 * (int)(aux32 >> 28));
      sc_vecs[ib32] = _mm256_set1_epi16(sc);
      for (int l = 0; l < 4; ++l) {
        uint32_t g1 = amatsubame_iq3xxs_grid[qs[ib32 * 8 + 2 * l + 0]];
        uint32_t g2 = amatsubame_iq3xxs_grid[qs[ib32 * 8 + 2 * l + 1]];
        abs64[l] = (uint64_t)g1 | ((uint64_t)g2 << 32);
        uint8_t s = amatsubame_ksigns_iq2xs[(aux32 >> (7 * l)) & 127u];
        sgn64[l] = expand_sign8_mask(s);
      }
      w_abs[ib32] = _mm256_loadu_si256((const __m256i *)abs64);
      w_sign[ib32] = _mm256_loadu_si256((const __m256i *)sgn64);
    }
    return d_w * 0.25f;
  } else {
    // IQ3_S: d(2) + qs(64) + qh(8) + signs(32) + scales(4)
    const uint8_t *qs = blk + 2;
    const uint8_t *qh = blk + 66;
    const uint8_t *signs = blk + 74;
    const uint8_t *scales = blk + 106;
    for (int ib32 = 0; ib32 < 8; ++ib32) {
      uint8_t scb = scales[ib32 >> 1];
      int16_t sc = (int16_t)(1 + 2 * (int)((ib32 & 1) ? (scb >> 4) : (scb & 0x0Fu)));
      sc_vecs[ib32] = _mm256_set1_epi16(sc);
      uint32_t qhb = qh[ib32];
      for (int l = 0; l < 4; ++l) {
        uint32_t g1 = amatsubame_iq3s_grid[(uint32_t)qs[ib32 * 8 + 2 * l + 0] | ((qhb << (8 - 2 * l)) & 256u)];
        uint32_t g2 = amatsubame_iq3s_grid[(uint32_t)qs[ib32 * 8 + 2 * l + 1] | ((qhb << (7 - 2 * l)) & 256u)];
        abs64[l] = (uint64_t)g1 | ((uint64_t)g2 << 32);
        sgn64[l] = expand_sign8_mask(signs[ib32 * 4 + l]);
      }
      w_abs[ib32] = _mm256_loadu_si256((const __m256i *)abs64);
      w_sign[ib32] = _mm256_loadu_si256((const __m256i *)sgn64);
    }
    return d_w;
  }
}

__attribute__((target("avx2,fma,f16c")))
static void dot_iq_q8_k_batch_avx2(
    int format_id,
    const uint8_t *w_row,
    const amatsubame_q8_k_block *const *x_ptrs,
    int nb,
    int rows,
    float *out
) {
  const int blk_bytes = iq_block_bytes(format_id);
  memset(out, 0, (size_t)rows * sizeof(float));

  for (int b = 0; b < nb; ++b) {
    __m256i w_abs[8];
    __m256i w_sign[8];
    __m256i sc_vecs[8];
    float d_eff = unpack_iq_superblock_avx2(
        format_id, w_row + b * blk_bytes, w_abs, w_sign, sc_vecs);

    int r = 0;
    for (; r + 4 <= rows; r += 4) {
      const amatsubame_q8_k_block *x0 = x_ptrs[r] + b;
      const amatsubame_q8_k_block *x1 = x_ptrs[r + 1] + b;
      const amatsubame_q8_k_block *x2 = x_ptrs[r + 2] + b;
      const amatsubame_q8_k_block *x3 = x_ptrs[r + 3] + b;
      __m256i p0 = _mm256_setzero_si256();
      __m256i p1 = _mm256_setzero_si256();
      __m256i p2 = _mm256_setzero_si256();
      __m256i p3 = _mm256_setzero_si256();
      for (int g = 0; g < 8; ++g) {
        __m256i aw = w_abs[g];
        __m256i sw = w_sign[g];
        __m256i sv = sc_vecs[g];
        int off = g * 32;
        p0 = _mm256_add_epi32(p0, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(x0->qs + off)), sw)), sv));
        p1 = _mm256_add_epi32(p1, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(x1->qs + off)), sw)), sv));
        p2 = _mm256_add_epi32(p2, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(x2->qs + off)), sw)), sv));
        p3 = _mm256_add_epi32(p3, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(x3->qs + off)), sw)), sv));
      }
      out[r] += (d_eff * x0->d) * (float)hsum_i32_avx2(p0);
      out[r + 1] += (d_eff * x1->d) * (float)hsum_i32_avx2(p1);
      out[r + 2] += (d_eff * x2->d) * (float)hsum_i32_avx2(p2);
      out[r + 3] += (d_eff * x3->d) * (float)hsum_i32_avx2(p3);
    }
    for (; r < rows; ++r) {
      const amatsubame_q8_k_block *xr = x_ptrs[r] + b;
      __m256i pr = _mm256_setzero_si256();
      for (int g = 0; g < 8; ++g) {
        int off = g * 32;
        __m256i sq = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(xr->qs + off)), w_sign[g]);
        pr = _mm256_add_epi32(pr, _mm256_madd_epi16(_mm256_maddubs_epi16(w_abs[g], sq), sc_vecs[g]));
      }
      out[r] += (d_eff * xr->d) * (float)hsum_i32_avx2(pr);
    }
  }
}

__attribute__((target("avx2,fma,f16c")))
static void dot_q8_k_q8_k_batch_avx2(
    const uint8_t *w_row,
    const amatsubame_q8_k_block *const *x_ptrs,
    int nb,
    int rows,
    float *out
) {
  const __m256i ones16 = _mm256_set1_epi16(1);
  memset(out, 0, (size_t)rows * sizeof(float));

  for (int b = 0; b < nb; ++b) {
    const uint8_t *blk = w_row + b * 292;
    float d_w;
    memcpy(&d_w, blk, sizeof(float));
    const int8_t *wq = (const int8_t *)(blk + 4);

    __m256i w_signed[8];
    __m256i w_abs[8];
    for (int g = 0; g < 8; ++g) {
      __m256i wv = _mm256_loadu_si256((const __m256i *)(wq + g * 32));
      w_signed[g] = wv;
      w_abs[g] = _mm256_sign_epi8(wv, wv);
    }

    for (int r = 0; r < rows; ++r) {
      const amatsubame_q8_k_block *xr = x_ptrs[r] + b;
      __m256i acc32 = _mm256_setzero_si256();
      for (int g = 0; g < 8; ++g) {
        __m256i xv = _mm256_loadu_si256((const __m256i *)(xr->qs + g * 32));
        __m256i sq = _mm256_sign_epi8(xv, w_signed[g]);
        acc32 = _mm256_add_epi32(acc32, _mm256_madd_epi16(_mm256_maddubs_epi16(w_abs[g], sq), ones16));
      }
      out[r] += (d_w * xr->d) * (float)hsum_i32_avx2(acc32);
    }
  }
}

__attribute__((target("avx2,fma,f16c")))
static void dot_ultralow_q8_k_batch_avx2(
    int format_id,
    const uint8_t *w_row,
    const amatsubame_q8_k_block *const *x_ptrs,
    int nb,
    int rows,
    float *out
) {
  static const uint8_t pow3[5] = {1, 3, 9, 27, 81};
  const int blk_bytes = (format_id == 14) ? 50
                        : (format_id == 15) ? 56
                        : (format_id == 16) ? 54
                                            : 66;
  memset(out, 0, (size_t)rows * sizeof(float));

  int8_t w_buf[256] __attribute__((aligned(32)));
  __m256i w_signed[8];
  __m256i w_abs[8];
  __m256i sc_vecs[8];

  for (int b = 0; b < nb; ++b) {
    const uint8_t *blk = w_row + b * blk_bytes;
    float d_eff = 0.0f;

    if (format_id == 14) {
      // IQ1_S: w = dl * (q + delta) = (d * 0.125) * sc_i16 * (8*q + delta_i8)
      const float d_w = fp16_to_fp32_f16c(read_u16_le(blk));
      d_eff = d_w * 0.125f;
      for (int ib = 0; ib < 8; ++ib) {
        uint16_t qh = read_u16_le(blk + 34 + ib * 2);
        int16_t sc = (int16_t)(2 * ((qh >> 12) & 7u) + 1);
        int8_t delta_i8 = (qh & 0x8000u) ? (int8_t)-1 : (int8_t)1;
        sc_vecs[ib] = _mm256_set1_epi16(sc);
        for (int l = 0; l < 4; ++l) {
          uint32_t idx = (uint32_t)blk[2 + ib * 4 + l] | (((uint32_t)(qh >> (3 * l)) & 7u) << 8);
          uint64_t g64 = amatsubame_iq1s_grid[idx];
          for (int j = 0; j < 8; ++j) {
            int8_t qv = (int8_t)((g64 >> (j * 8)) & 0xFFu);
            w_buf[ib * 32 + l * 8 + j] = (int8_t)(qv * 8 + delta_i8);
          }
        }
      }
    } else if (format_id == 15) {
      // IQ1_M: 4-bit scale nibbles packed across 4 uint16 words at blk + 48
      uint16_t sc0 = read_u16_le(blk + 48);
      uint16_t sc1 = read_u16_le(blk + 50);
      uint16_t sc2 = read_u16_le(blk + 52);
      uint16_t sc3 = read_u16_le(blk + 54);
      uint16_t sc_words[4] = {sc0, sc1, sc2, sc3};
      uint16_t scale_bits = (uint16_t)((sc0 >> 12) | ((sc1 >> 8) & 0x00F0u)
                                       | ((sc2 >> 4) & 0x0F00u) | (sc3 & 0xF000u));
      const float d_w = fp16_to_fp32_f16c(scale_bits);
      d_eff = d_w * 0.125f;
      for (int ib = 0; ib < 8; ++ib) {
        uint16_t sw = sc_words[ib >> 1];
        int shift = 6 * (ib & 1);
        int16_t sc_lo = (int16_t)(2 * ((sw >> shift) & 7u) + 1);
        int16_t sc_hi = (int16_t)(2 * ((sw >> (shift + 3)) & 7u) + 1);
        sc_vecs[ib] = _mm256_set_m128i(_mm_set1_epi16(sc_hi), _mm_set1_epi16(sc_lo));
        uint8_t qh0 = blk[32 + ib * 2];
        uint8_t qh1 = blk[32 + ib * 2 + 1];
        uint32_t idxs[4] = {
            (uint32_t)blk[ib * 4 + 0] | (((uint32_t)(qh0 & 7u)) << 8),
            (uint32_t)blk[ib * 4 + 1] | (((uint32_t)((qh0 >> 4) & 7u)) << 8),
            (uint32_t)blk[ib * 4 + 2] | (((uint32_t)(qh1 & 7u)) << 8),
            (uint32_t)blk[ib * 4 + 3] | (((uint32_t)((qh1 >> 4) & 7u)) << 8)
        };
        int8_t deltas[4] = {
            (qh0 & 0x08u) ? (int8_t)-1 : (int8_t)1,
            (qh0 & 0x80u) ? (int8_t)-1 : (int8_t)1,
            (qh1 & 0x08u) ? (int8_t)-1 : (int8_t)1,
            (qh1 & 0x80u) ? (int8_t)-1 : (int8_t)1
        };
        for (int l = 0; l < 4; ++l) {
          uint64_t g64 = amatsubame_iq1s_grid[idxs[l]];
          int8_t dlt = deltas[l];
          for (int j = 0; j < 8; ++j) {
            int8_t qv = (int8_t)((g64 >> (j * 8)) & 0xFFu);
            w_buf[ib * 32 + l * 8 + j] = (int8_t)(qv * 8 + dlt);
          }
        }
      }
    } else if (format_id == 16) {
      // TQ1_0: qs[48] + qh[4] + half d
      d_eff = fp16_to_fp32_f16c(read_u16_le(blk + 52));
      const __m256i ones16 = _mm256_set1_epi16(1);
      for (int ib = 0; ib < 8; ++ib) {
        sc_vecs[ib] = ones16;
      }
      int pos = 0;
      for (int n = 0; n < 5; ++n) {
        for (int m = 0; m < 32; ++m) {
          uint8_t q = (uint8_t)(blk[m] * pow3[n]);
          int16_t xi = (int16_t)(((uint16_t)q * 3u) >> 8);
          w_buf[pos++] = (int8_t)(xi - 1);
        }
      }
      for (int n = 0; n < 5; ++n) {
        for (int m = 0; m < 16; ++m) {
          uint8_t q = (uint8_t)(blk[32 + m] * pow3[n]);
          int16_t xi = (int16_t)(((uint16_t)q * 3u) >> 8);
          w_buf[pos++] = (int8_t)(xi - 1);
        }
      }
      for (int n = 0; n < 4; ++n) {
        for (int m = 0; m < 4; ++m) {
          uint8_t q = (uint8_t)(blk[48 + m] * pow3[n]);
          int16_t xi = (int16_t)(((uint16_t)q * 3u) >> 8);
          w_buf[pos++] = (int8_t)(xi - 1);
        }
      }
    } else {
      // TQ2_0: qs[64] + half d
      d_eff = fp16_to_fp32_f16c(read_u16_le(blk + 64));
      const __m256i ones16 = _mm256_set1_epi16(1);
      for (int ib = 0; ib < 8; ++ib) {
        sc_vecs[ib] = ones16;
      }
      int pos = 0;
      for (int half = 0; half < 2; ++half) {
        const uint8_t *qbase = blk + half * 32;
        for (int l = 0; l < 4; ++l) {
          int shift = l * 2;
          for (int m = 0; m < 32; ++m) {
            w_buf[pos++] = (int8_t)((int)((qbase[m] >> shift) & 3u) - 1);
          }
        }
      }
    }

    for (int g = 0; g < 8; ++g) {
      __m256i wv = _mm256_load_si256((const __m256i *)(w_buf + g * 32));
      w_signed[g] = wv;
      w_abs[g] = _mm256_sign_epi8(wv, wv);
    }

    int r = 0;
    for (; r + 4 <= rows; r += 4) {
      const amatsubame_q8_k_block *x0 = x_ptrs[r] + b;
      const amatsubame_q8_k_block *x1 = x_ptrs[r + 1] + b;
      const amatsubame_q8_k_block *x2 = x_ptrs[r + 2] + b;
      const amatsubame_q8_k_block *x3 = x_ptrs[r + 3] + b;
      __m256i p0 = _mm256_setzero_si256();
      __m256i p1 = _mm256_setzero_si256();
      __m256i p2 = _mm256_setzero_si256();
      __m256i p3 = _mm256_setzero_si256();
      for (int g = 0; g < 8; ++g) {
        __m256i aw = w_abs[g];
        __m256i sw = w_signed[g];
        __m256i sv = sc_vecs[g];
        int off = g * 32;
        p0 = _mm256_add_epi32(p0, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(x0->qs + off)), sw)), sv));
        p1 = _mm256_add_epi32(p1, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(x1->qs + off)), sw)), sv));
        p2 = _mm256_add_epi32(p2, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(x2->qs + off)), sw)), sv));
        p3 = _mm256_add_epi32(p3, _mm256_madd_epi16(_mm256_maddubs_epi16(aw, _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(x3->qs + off)), sw)), sv));
      }
      out[r] += (d_eff * x0->d) * (float)hsum_i32_avx2(p0);
      out[r + 1] += (d_eff * x1->d) * (float)hsum_i32_avx2(p1);
      out[r + 2] += (d_eff * x2->d) * (float)hsum_i32_avx2(p2);
      out[r + 3] += (d_eff * x3->d) * (float)hsum_i32_avx2(p3);
    }
    for (; r < rows; ++r) {
      const amatsubame_q8_k_block *xr = x_ptrs[r] + b;
      __m256i pr = _mm256_setzero_si256();
      for (int g = 0; g < 8; ++g) {
        int off = g * 32;
        __m256i sq = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(xr->qs + off)), w_signed[g]);
        pr = _mm256_add_epi32(pr, _mm256_madd_epi16(_mm256_maddubs_epi16(w_abs[g], sq), sc_vecs[g]));
      }
      out[r] += (d_eff * xr->d) * (float)hsum_i32_avx2(pr);
    }
  }
}

__attribute__((target("avx2,fma,f16c")))
static inline float e8m0_to_fp32_half_c(uint8_t x) {
  uint32_t bits = (x < 2) ? (0x00200000u << x) : ((uint32_t)(x - 1u) << 23);
  float f;
  memcpy(&f, &bits, sizeof(f));
  return f;
}

__attribute__((target("avx2,fma,f16c")))
static inline float ue4m3_to_fp32_half_c(uint8_t x) {
  if (x == 0 || x == 0x7Fu) {
    return 0.0f;
  }
  uint32_t exp = (uint32_t)((x >> 3) & 0x0Fu);
  uint32_t man = (uint32_t)(x & 0x07u);
  float raw;
  if (exp == 0) {
    raw = (float)man * (1.0f / 512.0f);
  } else {
    uint32_t bits = ((exp + 120u) << 23) | (man << 20);
    memcpy(&raw, &bits, sizeof(raw));
  }
  return raw * 0.5f;
}

__attribute__((target("avx2,fma,f16c")))
static void dot_fp4_q8_k_batch_avx2(
    int format_id,
    const uint8_t *w_row,
    const amatsubame_q8_k_block *const *x_ptrs,
    int nb,
    int rows,
    float *out
) {
  static const int8_t kvalues_fp4[16] = {
      0, 1, 2, 3, 4, 6, 8, 12,
      0, -1, -2, -3, -4, -6, -8, -12
  };
  const __m128i lut128 = _mm_loadu_si128((const __m128i *)kvalues_fp4);
  const __m256i lut256 = _mm256_broadcastsi128_si256(lut128);
  const __m128i mask_lo = _mm_set1_epi8(0x0F);
  const __m256i ones16 = _mm256_set1_epi16(1);
  memset(out, 0, (size_t)rows * sizeof(float));

  if (format_id == 18) {
    // MXFP4: 8 ブロック（各 32 要素 = 17 B）で 1 Q8_K スーパーブロック（256 要素）に対応。
    __m256i w_signed[8];
    __m256i w_abs[8];
    float d_sub[8];
    for (int b = 0; b < nb; ++b) {
      for (int s = 0; s < 8; ++s) {
        const uint8_t *blk = w_row + (b * 8 + s) * 17;
        d_sub[s] = e8m0_to_fp32_half_c(blk[0]);
        __m128i q16 = _mm_loadu_si128((const __m128i *)(blk + 1));
        __m128i lo = _mm_and_si128(q16, mask_lo);
        __m128i hi = _mm_and_si128(_mm_srli_epi16(q16, 4), mask_lo);
        __m256i w32 = _mm256_shuffle_epi8(lut256, _mm256_set_m128i(hi, lo));
        w_signed[s] = w32;
        w_abs[s] = _mm256_sign_epi8(w32, w32);
      }
      for (int r = 0; r < rows; ++r) {
        const amatsubame_q8_k_block *xr = x_ptrs[r] + b;
        float b_acc = 0.0f;
        for (int s = 0; s < 8; ++s) {
          __m256i x32 = _mm256_loadu_si256((const __m256i *)(xr->qs + s * 32));
          __m256i sq = _mm256_sign_epi8(x32, w_signed[s]);
          __m256i p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(w_abs[s], sq), ones16);
          b_acc += d_sub[s] * (float)hsum_i32_avx2(p32);
        }
        out[r] += xr->d * b_acc;
      }
    }
  } else {
    // NVFP4: 4 ブロック（各 64 要素 = 36 B = 4 x 16 要素サブブロック）で 1 Q8_K（256 要素）。
    __m128i w_signed[16];
    __m128i w_abs[16];
    float d_sub[16];
    const __m128i ones16_128 = _mm_set1_epi16(1);
    for (int b = 0; b < nb; ++b) {
      for (int nb64 = 0; nb64 < 4; ++nb64) {
        const uint8_t *blk = w_row + (b * 4 + nb64) * 36;
        for (int sb = 0; sb < 4; ++sb) {
          int idx = nb64 * 4 + sb;
          d_sub[idx] = ue4m3_to_fp32_half_c(blk[sb]);
          uint64_t q8_u64;
          memcpy(&q8_u64, blk + 4 + sb * 8, 8);
          __m128i q8 = _mm_cvtsi64_si128((long long)q8_u64);
          __m128i lo = _mm_and_si128(q8, mask_lo);
          __m128i hi = _mm_and_si128(_mm_srli_epi16(q8, 4), mask_lo);
          __m128i nibs16 = _mm_unpacklo_epi64(lo, hi);
          __m128i w16 = _mm_shuffle_epi8(lut128, nibs16);
          w_signed[idx] = w16;
          w_abs[idx] = _mm_sign_epi8(w16, w16);
        }
      }
      for (int r = 0; r < rows; ++r) {
        const amatsubame_q8_k_block *xr = x_ptrs[r] + b;
        float b_acc = 0.0f;
        for (int s = 0; s < 16; ++s) {
          __m128i x16 = _mm_loadu_si128((const __m128i *)(xr->qs + s * 16));
          __m128i sq = _mm_sign_epi8(x16, w_signed[s]);
          __m128i p32 = _mm_madd_epi16(_mm_maddubs_epi16(w_abs[s], sq), ones16_128);
          __m128i s1 = _mm_add_epi32(p32, _mm_shuffle_epi32(p32, _MM_SHUFFLE(1, 0, 3, 2)));
          s1 = _mm_add_epi32(s1, _mm_shuffle_epi32(s1, _MM_SHUFFLE(2, 3, 0, 1)));
          b_acc += d_sub[s] * (float)_mm_cvtsi128_si32(s1);
        }
        out[r] += xr->d * b_acc;
      }
    }
  }
}

__attribute__((target("avx2,fma,f16c")))
static inline void dispatch_avx2_dot_batch(
    int format_id,
    const uint8_t *w_row,
    const amatsubame_q8_k_block *const *x_ptrs,
    int n_blocks,
    int rows,
    float *out_vals
) {
  switch (format_id) {
    case 1:
      dot_iq4_xs_q8_k_batch_avx2(w_row, x_ptrs, n_blocks, rows, out_vals);
      return;
    case 2:
      dot_q4_k_q8_k_batch_avx2(w_row, x_ptrs, n_blocks, rows, out_vals);
      return;
    case 3:
      dot_q5_k_q8_k_batch_avx2(w_row, x_ptrs, n_blocks, rows, out_vals);
      return;
    case 4:
      dot_q6_k_q8_k_batch_avx2(w_row, x_ptrs, n_blocks, rows, out_vals);
      return;
    case 5:
      dot_q8_0_q8_k_batch_avx2(w_row, x_ptrs, n_blocks, rows, out_vals);
      return;
    case 6:
      dot_q2_k_q8_k_batch_avx2(w_row, x_ptrs, n_blocks, rows, out_vals);
      return;
    case 7:
      dot_q3_k_q8_k_batch_avx2(w_row, x_ptrs, n_blocks, rows, out_vals);
      return;
    case 8:
    case 9:
    case 10:
    case 11:
    case 12:
      dot_iq_q8_k_batch_avx2(format_id, w_row, x_ptrs, n_blocks, rows, out_vals);
      return;
    case 13:
      dot_q8_k_q8_k_batch_avx2(w_row, x_ptrs, n_blocks, rows, out_vals);
      return;
    case 14:
    case 15:
    case 16:
    case 17:
      dot_ultralow_q8_k_batch_avx2(format_id, w_row, x_ptrs, n_blocks, rows, out_vals);
      return;
    case 18:
    case 19:
      dot_fp4_q8_k_batch_avx2(format_id, w_row, x_ptrs, n_blocks, rows, out_vals);
      return;
    default:
      memset(out_vals, 0, (size_t)rows * sizeof(float));
      return;
  }
}

#endif // AMATSUBAME_CAN_COMPILE_AVX2

#define AMATSUBAME_BATCH_TILE 256
#define AMATSUBAME_WAVE1_CHUNK_ROWS 32

void amatsubame_avx2_dot_rows_q8_k(
    int format_id,
    const uint8_t *w_row,
    const amatsubame_q8_k_block *x_q8k_base,
    int n_blocks,
    int rows,
    float *out_vals
) {
#if AMATSUBAME_CAN_COMPILE_AVX2
  const amatsubame_q8_k_block *ptrs[AMATSUBAME_BATCH_TILE];
  for (int r0 = 0; r0 < rows; r0 += AMATSUBAME_BATCH_TILE) {
    int count = (rows - r0 < AMATSUBAME_BATCH_TILE) ? (rows - r0) : AMATSUBAME_BATCH_TILE;
    for (int i = 0; i < count; ++i) {
      ptrs[i] = x_q8k_base + (size_t)(r0 + i) * (size_t)n_blocks;
    }
    dispatch_avx2_dot_batch(format_id, w_row, ptrs, n_blocks, count, out_vals + r0);
  }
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
void amatsubame_avx2_moe_wave1_dynamic(
    const amatsubame_moe_job_c *jobs,
    int32_t expert_count,
    const int32_t *token_indices,
    const amatsubame_q8_k_block *hidden_q8k,
    float *acts,
    int32_t moe_inter_size,
    int32_t h_blocks_per_row,
    int32_t *next_chunk_counter
) {
#if AMATSUBAME_CAN_COMPILE_AVX2
  const int32_t chunks_per_expert =
      (moe_inter_size + AMATSUBAME_WAVE1_CHUNK_ROWS - 1) / AMATSUBAME_WAVE1_CHUNK_ROWS;
  const int32_t total_chunks = expert_count * chunks_per_expert;
  const amatsubame_q8_k_block *x_ptrs[AMATSUBAME_BATCH_TILE];
  float g_tmp[AMATSUBAME_BATCH_TILE];
  float u_tmp[AMATSUBAME_BATCH_TILE];

  while (1) {
    int32_t chunk_id = atomic_fetch_add_i32(next_chunk_counter, 1);
    if (chunk_id >= total_chunks) {
      break;
    }
    int32_t e_idx = chunk_id / chunks_per_expert;
    int32_t local_chunk = chunk_id - e_idx * chunks_per_expert;
    int32_t o_start = local_chunk * AMATSUBAME_WAVE1_CHUNK_ROWS;
    int32_t o_end = o_start + AMATSUBAME_WAVE1_CHUNK_ROWS;
    if (o_end > moe_inter_size) {
      o_end = moe_inter_size;
    }

    const amatsubame_moe_job_c *j = &jobs[e_idx];
    float *act_dst = acts + j->act_offset;
    int32_t b_count = j->token_count;

    if (b_count == 1) {
      const amatsubame_q8_k_block *xq =
          hidden_q8k + (size_t)j->single_token_index * (size_t)h_blocks_per_row;
      for (int32_t o = o_start; o < o_end; ++o) {
        const uint8_t *gate_row = j->gate_ptr + (size_t)o * (size_t)j->gate_row_bytes;
        const uint8_t *up_row = j->up_ptr + (size_t)o * (size_t)j->up_row_bytes;
        if (o + 1 < o_end) {
          _mm_prefetch((const char *)(gate_row + j->gate_row_bytes), _MM_HINT_T0);
          _mm_prefetch((const char *)(up_row + j->up_row_bytes), _MM_HINT_T0);
        }
        float gv = 0.0f, uv = 0.0f;
        dispatch_avx2_dot_batch(j->gate_fmt, gate_row, &xq, h_blocks_per_row, 1, &gv);
        dispatch_avx2_dot_batch(j->up_fmt, up_row, &xq, h_blocks_per_row, 1, &uv);
        act_dst[o] = (gv / (1.0f + expf(-gv))) * uv;
      }
    } else if (b_count <= AMATSUBAME_BATCH_TILE) {
      // 32 行チャンクあたり 1 回だけトークンポインタ列を構築し、重み行ごとに全トークンを一括処理する。
      for (int32_t r = 0; r < b_count; ++r) {
        int32_t tok = token_indices[j->token_offset + r];
        x_ptrs[r] = hidden_q8k + (size_t)tok * (size_t)h_blocks_per_row;
      }
      for (int32_t o = o_start; o < o_end; ++o) {
        const uint8_t *gate_row = j->gate_ptr + (size_t)o * (size_t)j->gate_row_bytes;
        const uint8_t *up_row = j->up_ptr + (size_t)o * (size_t)j->up_row_bytes;
        if (o + 1 < o_end) {
          _mm_prefetch((const char *)(gate_row + j->gate_row_bytes), _MM_HINT_T0);
          _mm_prefetch((const char *)(up_row + j->up_row_bytes), _MM_HINT_T0);
        }
        dispatch_avx2_dot_batch(j->gate_fmt, gate_row, x_ptrs, h_blocks_per_row, b_count, g_tmp);
        dispatch_avx2_dot_batch(j->up_fmt, up_row, x_ptrs, h_blocks_per_row, b_count, u_tmp);
        for (int32_t r = 0; r < b_count; ++r) {
          float gv = g_tmp[r];
          act_dst[(size_t)r * (size_t)moe_inter_size + o] = (gv / (1.0f + expf(-gv))) * u_tmp[r];
        }
      }
    } else {
      for (int32_t r0 = 0; r0 < b_count; r0 += AMATSUBAME_BATCH_TILE) {
        int32_t tile = (b_count - r0 < AMATSUBAME_BATCH_TILE)
                           ? (b_count - r0)
                           : AMATSUBAME_BATCH_TILE;
        for (int32_t r = 0; r < tile; ++r) {
          int32_t tok = token_indices[j->token_offset + r0 + r];
          x_ptrs[r] = hidden_q8k + (size_t)tok * (size_t)h_blocks_per_row;
        }
        for (int32_t o = o_start; o < o_end; ++o) {
          const uint8_t *gate_row = j->gate_ptr + (size_t)o * (size_t)j->gate_row_bytes;
          const uint8_t *up_row = j->up_ptr + (size_t)o * (size_t)j->up_row_bytes;
          dispatch_avx2_dot_batch(j->gate_fmt, gate_row, x_ptrs, h_blocks_per_row, tile, g_tmp);
          dispatch_avx2_dot_batch(j->up_fmt, up_row, x_ptrs, h_blocks_per_row, tile, u_tmp);
          for (int32_t r = 0; r < tile; ++r) {
            float gv = g_tmp[r];
            act_dst[(size_t)(r0 + r) * (size_t)moe_inter_size + o] =
                (gv / (1.0f + expf(-gv))) * u_tmp[r];
          }
        }
      }
    }
  }
#else
  (void)jobs; (void)expert_count; (void)token_indices; (void)hidden_q8k;
  (void)acts; (void)moe_inter_size; (void)h_blocks_per_row; (void)next_chunk_counter;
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
  const amatsubame_q8_k_block *a_ptrs[AMATSUBAME_BATCH_TILE];
  float out_tmp[AMATSUBAME_BATCH_TILE];

  // エキスパート外側・d 内側ループにすることで各エキスパート重みを完全シーケンシャル読み出しにする。
  for (int32_t e = 0; e < expert_count; ++e) {
    const amatsubame_moe_job_c *j = &jobs[e];
    const amatsubame_q8_k_block *expert_aq =
        acts_q8k + (size_t)(j->act_offset / moe_inter_size) * (size_t)i_blocks_per_row;
    int32_t b_count = j->token_count;

    if (b_count == 1) {
      float *acc_row = accum + (size_t)j->single_token_index * (size_t)hidden_size;
      float w_scale = j->single_token_weight;
      for (int32_t d = start_d; d < end_d; ++d) {
        const uint8_t *down_row = j->down_ptr + (size_t)d * (size_t)j->down_row_bytes;
        if (d + 2 < end_d) {
          _mm_prefetch((const char *)(down_row + 2 * (size_t)j->down_row_bytes), _MM_HINT_T0);
        }
        float val = 0.0f;
        dispatch_avx2_dot_batch(j->down_fmt, down_row, &expert_aq, i_blocks_per_row, 1, &val);
        acc_row[d] += val * w_scale;
      }
    } else if (b_count <= AMATSUBAME_BATCH_TILE) {
      for (int32_t r = 0; r < b_count; ++r) {
        a_ptrs[r] = expert_aq + (size_t)r * (size_t)i_blocks_per_row;
      }
      const int32_t *tok_base = token_indices + j->token_offset;
      const float *w_base = token_weights + j->token_offset;
      for (int32_t d = start_d; d < end_d; ++d) {
        const uint8_t *down_row = j->down_ptr + (size_t)d * (size_t)j->down_row_bytes;
        if (d + 2 < end_d) {
          _mm_prefetch((const char *)(down_row + 2 * (size_t)j->down_row_bytes), _MM_HINT_T0);
        }
        dispatch_avx2_dot_batch(j->down_fmt, down_row, a_ptrs, i_blocks_per_row, b_count, out_tmp);
        for (int32_t r = 0; r < b_count; ++r) {
          accum[(size_t)tok_base[r] * (size_t)hidden_size + d] += out_tmp[r] * w_base[r];
        }
      }
    } else {
      const int32_t *tok_base = token_indices + j->token_offset;
      const float *w_base = token_weights + j->token_offset;
      for (int32_t r0 = 0; r0 < b_count; r0 += AMATSUBAME_BATCH_TILE) {
        int32_t tile = (b_count - r0 < AMATSUBAME_BATCH_TILE)
                           ? (b_count - r0)
                           : AMATSUBAME_BATCH_TILE;
        for (int32_t r = 0; r < tile; ++r) {
          a_ptrs[r] = expert_aq + (size_t)(r0 + r) * (size_t)i_blocks_per_row;
        }
        for (int32_t d = start_d; d < end_d; ++d) {
          const uint8_t *down_row = j->down_ptr + (size_t)d * (size_t)j->down_row_bytes;
          dispatch_avx2_dot_batch(j->down_fmt, down_row, a_ptrs, i_blocks_per_row, tile, out_tmp);
          for (int32_t r = 0; r < tile; ++r) {
            accum[(size_t)tok_base[r0 + r] * (size_t)hidden_size + d] +=
                out_tmp[r] * w_base[r0 + r];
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
