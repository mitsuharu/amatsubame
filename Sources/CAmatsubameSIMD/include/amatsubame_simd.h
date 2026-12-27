#ifndef AMATSUBAME_SIMD_H
#define AMATSUBAME_SIMD_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// GGML Q8_K 互換の 256 要素アクティベーション量子化ブロック（292 バイト）。
typedef struct {
  float d;
  int8_t qs[256];
  int16_t bsums[16];
} amatsubame_q8_k_block;

// Wave 1 / Wave 2 を 1 回の C 呼び出しでまとめて実行するための POD 記述子。
typedef struct {
  const uint8_t *gate_ptr;
  const uint8_t *up_ptr;
  const uint8_t *down_ptr;
  int32_t gate_fmt;
  int32_t up_fmt;
  int32_t down_fmt;
  int32_t gate_row_bytes;
  int32_t up_row_bytes;
  int32_t down_row_bytes;
  int32_t token_offset;
  int32_t token_count;
  int32_t single_token_index;
  float single_token_weight;
  int32_t act_offset;
  int32_t gather_row_start;
} amatsubame_moe_job_c;

// 低レイテンシ・スピン後スリープ用アトミックバリア状態（キャッシュライン分離で偽共有を排除）。
typedef struct {
  uint64_t generation;
  int32_t shutting_down;
  uint8_t _pad0[52];
  int32_t remaining;
  uint8_t _pad1[60];
  int32_t sleeping_workers;
  uint8_t _pad2[60];
} amatsubame_barrier_state;

void amatsubame_barrier_init(amatsubame_barrier_state *st);
uint64_t amatsubame_barrier_publish(amatsubame_barrier_state *st, int32_t worker_count);
int32_t amatsubame_barrier_has_sleepers(const amatsubame_barrier_state *st);
void amatsubame_barrier_wait_done(const amatsubame_barrier_state *st);
void amatsubame_barrier_worker_done(amatsubame_barrier_state *st);
// スピン上限内に世代が更新されれば 1、タイムアウトしてスリープすべきなら 0 を返す。
int32_t amatsubame_barrier_worker_spin_wait(
    const amatsubame_barrier_state *st,
    uint64_t seen_generation,
    int32_t max_spins
);
void amatsubame_barrier_inc_sleepers(amatsubame_barrier_state *st);
void amatsubame_barrier_dec_sleepers(amatsubame_barrier_state *st);
void amatsubame_barrier_shutdown(amatsubame_barrier_state *st);
int32_t amatsubame_barrier_is_shutdown(const amatsubame_barrier_state *st);
uint64_t amatsubame_barrier_load_gen(const amatsubame_barrier_state *st);

// 実行時 CPUID により AVX2 + FMA + F16C が利用可能か判定する（非対応環境では 0 を返す）。
int amatsubame_simd_has_avx2(void);

// Float32 ベクトル x[n]（n は 256 の倍数）を Q8_K ブロック列へ量子化する（AVX2 対応時は SIMD 高速経路）。
void amatsubame_quantize_row_q8_k(
    const float *x,
    amatsubame_q8_k_block *out,
    int n
);

// 公式 GGML IQ2_* / IQ3_* グリッド LUT（CPU / AVX2 / Vulkan 17 KiB GPU バッファの単一情報源）。
// Swift 側で巨大タプル変換を避けるためポインタアクセサ経由で公開する。
extern const uint8_t amatsubame_ksigns_iq2xs[128];
extern const uint64_t amatsubame_iq2xxs_grid[256];
extern const uint64_t amatsubame_iq2xs_grid[512];
extern const uint64_t amatsubame_iq2s_grid[1024];
extern const uint32_t amatsubame_iq3xxs_grid[256];
extern const uint32_t amatsubame_iq3s_grid[512];
extern const uint64_t amatsubame_iq1s_grid[2048];
extern const uint32_t amatsubame_iq_grid_packed_u32[8448];
const uint8_t *amatsubame_ksigns_iq2xs_ptr(void);
const uint64_t *amatsubame_iq2xxs_grid_ptr(void);
const uint64_t *amatsubame_iq2xs_grid_ptr(void);
const uint64_t *amatsubame_iq2s_grid_ptr(void);
const uint32_t *amatsubame_iq3xxs_grid_ptr(void);
const uint32_t *amatsubame_iq3s_grid_ptr(void);
const uint64_t *amatsubame_iq1s_grid_ptr(void);
const uint32_t *amatsubame_iq_grid_packed_u32_ptr(void);
size_t amatsubame_iq_grid_packed_u32_count(void);

// 単一出力行 w と 1..N 本の連続 Q8_K 入力行（stride = n_blocks）の融合バッチ内積を計算する。
// format_id: 1=IQ4_XS, 2=Q4_K, 3=Q5_K, 4=Q6_K, 5=Q8_0, 6=Q2_K, 7=Q3_K,
//            8=IQ2_XXS, 9=IQ2_XS, 10=IQ2_S, 11=IQ3_XXS, 12=IQ3_S,
//            13=Q8_K, 14=IQ1_S, 15=IQ1_M, 16=TQ1_0, 17=TQ2_0
void amatsubame_avx2_dot_rows_q8_k(
    int format_id,
    const uint8_t *w_row,
    const amatsubame_q8_k_block *x_q8k_base,
    int n_blocks,
    int rows,
    float *out_vals
);

// Wave 1（全ミスエキスパートの Gate + Up + SiLU*Mul）を動的チャンク配分で C 内で一括実行する。
// hidden_q8k と token_indices から直接参照するため、gatheredInputs / gatheredQ8K の重複量子化を不要化する。
void amatsubame_avx2_moe_wave1_dynamic(
    const amatsubame_moe_job_c *jobs,
    int32_t expert_count,
    const int32_t *token_indices,
    const amatsubame_q8_k_block *hidden_q8k,
    float *acts,
    int32_t moe_inter_size,
    int32_t h_blocks_per_row,
    int32_t *next_chunk_counter
);

// Wave 2（全ミスエキスパートの Down + 重み付き累算）のスレッド担当範囲 [start_d, end_d) を C 内で一括実行する。
// 各出力行の重みスーパーブロックを 1 回だけ展開し、全担当トークン（4 行アンロール）へ共有する。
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
);

#ifdef __cplusplus
}
#endif

#endif // AMATSUBAME_SIMD_H
