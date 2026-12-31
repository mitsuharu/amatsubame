# 153: Prefill 高頻度補助カーネルの 128-bit `vec4` ベクトル化（`hc_sigmoid_mul_reduce`・`silu_mul_tiles`・`split_q_gate`）

Phase 35-1（Milestone 30 第 1 弾）では、Phase 34 完了後のプロファイルで残存していた **高帯域・高頻度のスカラー `float[]` Prefill 補助カーネル 3 本** を 128-bit `vec4`（`LDG.E.128` / `STG.E.128`）へ昇格し、メモリ命令数とロック取得回数を削減しました。

---

## 1. なぜスカラー `float[]` の補助カーネルがボトルネックになっていたか

Prefill（`seqLen > 4`）では、主要行列積（CoopMat）や RMSNorm・要素演算は既に `vec4` / `uvec4` 化されていましたが、次の 3 本の補助カーネルがスカラー `float[]`（32-bit `LDG.E.32` / `STG.E.32`）のまま残っていました。

| カーネル | 呼出頻度（40 層・1 チャンク `seq=256`） | 読込・書込データ量 / チャンク | 旧実装の課題 |
| --- | ---: | ---: | --- |
| `hc_sigmoid_mul_reduce` | **80 回**（`pp4096` で 1,280 回） | 18.0 MiB × 80 = **1.44 GB**（`pp4096` で **23.04 GB**） | 32-bit スカラー読込・書込、動的 `for (s < hcCount)` ループ、末尾 `sum / float(hcCount)` 除算、3 回の個別 `lookupAllocation` ロック |
| `silu_mul_tiles_{16,32}` | **40 回**（`pp4096` で 640 回） | Gate + Up + Act タイル行 | 1 スレッド 4 要素処理なのに 12 回の 32-bit スカラー読込・書込、毎行 `fullVec` 分岐、1 行逐次実行で `exp()` レイテンシ露出 |
| `split_q_gate` | フォールバック経路 | QGate → Q + Gate | 32-bit スカラー転送、3 回の個別 `lookupAllocation` ロック |

---

## 2. 設計と実装

### 2.1 `hc_sigmoid_mul_reduce_vec4`（`hcCount == 4` 完全アンロール＋128-bit `vec4`）

`hiddenSize % 4 == 0` かつ `logits` / `normed` / `output` の `byteOffset % 16 == 0` のとき `-DVEC4_IO` 変種（`hc_sigmoid_mul_reduce_vec4`）を選択します。

$$
y_{t, d} = \frac{1}{H} \sum_{s=0}^{H-1} \frac{n_{t, s, d}}{1 + \exp(-u_{t, s, d})}
$$

- **128-bit 転送**: 1 スレッドが 4 要素（`vec4`）を担当し、`groupCountX` を `ceil((hiddenSize/4)/256)` へ 1/4 化（`hiddenSize = 2048` なら `2 WG/行`・遊休スレッド 0）。
- **`hcCount == 4` 専用展開**: Qwen4 標準の 4 ストリームを完全アンロールし、8 本の `LDG.E.128`（`u0..u3`, `n0..n3`）を連続発行してメモリレイテンシを隠蔽しつつ、ループ制御と `1 / hcCount` 除算を `* 0.25` へ置換しました。
- **単一ロック**: `device.lookupBuffers(logits.buffer, normed.buffer, output.buffer)` でバッファ解決ロックを 3 回→1 回へ統合しました。

### 2.2 `silu_mul_tiles_{16,32}_vec4`（128-bit `vec4`＋2 行アンロール MLP）

`silu_mul_tiles` は既に `local_size_x = 128`・1 スレッド 4 要素（`512` 要素/WG = Qwen4 `interDim` に完全一致）のため、`moe_group_tiles_split` 側の間接ディスパッチ引数 `siluGroupsX` を一切変更せず `-DVEC4_IO` を導入できます。

- **12 スカラー命令 → 3 本の 128-bit 命令**: `gateData4` / `upData4` の 2 本の `LDG.E.128` と `actData4` の 1 本の `STG.E.128` に統合し、`fullVec` 分岐を撤廃しました。
- **2 行アンロール**: `for (; r + 1 < rCount; r += 2)` で 2 行分の `LDG.E.128` を先行発行し、1 行目の `exp()` / 除算の実行レイテンシと次行のメモリ読込をオーバーラップしました（奇数行の端数は末尾 `if (r < rCount)` で安全に処理）。

### 2.3 `split_q_gate_vec4`

`headDim % 4 == 0` かつ 0 オフセット時に `split_q_gate_vec4` を選択し、128-bit `vec4` 転送＋単一ロック `lookupBuffers` へ統一しました。

---

## 3. 実測結果（Windows 11 + 2× RTX 5060 Ti 16 GB・Release クリーン計測）

| 条件 | Phase 34-4 (`main`) | Phase 35-1（本 PR） | 差分 / 備考 |
| --- | ---: | ---: | --- |
| **`1× UD-IQ2_M` `pp256`** | `92.27 ms` (`2,774.4 tok/s`) | **`91.45 ms` (`2,799.3 tok/s`)** | **`-0.82 ms`・初の 92 ms 切り / ~2,800 tok/s!!** |
| **`1× UD-IQ2_M` `pp2048`** | `685.40 ms` (`2,988.0 tok/s`) | **`684.37 ms` (`2,992.5 tok/s`)** | **`-1.03 ms`・単機過去最速更新!!** |
| **`1× UD-IQ2_M` `pp64`** | `40.94 ms` (`1,563.4 tok/s`) | `40.97 ms` (`1,562.3 tok/s`) | 同等・8/8 ビット一致 |
| **`2× UD-Q4_K_M` `pp64`** *(19/21 分割)* | `57.52 ms` (`1,112.8 tok/s`) | **`47.98 ms` (`1,333.8 tok/s`)** | **19/21 配置で 48 ms 切り・8/8 ビット一致** |

- すべての検証条件で `generated_tokens` は 100% ビット一致。
- Vulkan Validation Layer 有効化テスト（`hcCount == 4` / `hcCount == 3` / 非ゼロ 16B オフセット / 非整列フォールバック、`silu_mul_tiles` 奇数行端数、`split_q_gate` 整列・非整列）すべて 0 エラーで通過。

---

## 4. 併せて実施した Phase 35 初期 A/B 排除記録

本 PR に先立つボトルネック調査で、以下の 3 案は Blackwell（RTX 5060 Ti）実機 A/B により不採用を確定しました。

1. **`linear_q8_0_coopmat` / `coopmat32` `w8` 4→1 `LDG` + `SHFL` 統合**: 4 レーンが ~17 KiB 離れた 4 行を同時ロードするアドレス発散により **`+5〜+10 ms` 悪化** → 不採用。
2. **`gqa_attention_gqa8_coopmat_sparse` 25 KiB SMEM 圧縮（`sP` の `sS` エイリアス）**: カーネルが SMEM ではなくレジスタ（~100–128 regs/thread）律速のため **0.0% 横ばい** → 不採用。
3. **`linear_kquant_grouped_gate_up_dp4a_2col` `col0↔col1` ピンポン先読み**: Blackwell 8-way LSU バッチを阻害し **`+1.2〜+2.4 ms` 悪化** → 不採用。
