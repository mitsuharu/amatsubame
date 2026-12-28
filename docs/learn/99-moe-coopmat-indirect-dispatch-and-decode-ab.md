# MoE Prefill CoopMat の `vkCmdDispatchIndirect` 化・直接スキャッタと Decode A/B 実測知見

Phase 21-2 の Decode A/B 検証（細長 `Q8_0` 並列度・`hc_up` 4 列化・GPU 0 早期 kick 調整）で現行 `main` のハードウェア最適点を実証したうえで、Phase 21-3 では MoE Prefill CoopMat（`moe_group_tiles_16` / `moe_group_tiles_32`＋`linear_*_moe*_coopmat*`）を **`vkCmdDispatchIndirect`** による実タイル数ディスパッチへ刷新し、あわせて `moe_group_tiles_16` の共有メモリを `15 KiB → 3 KiB` へ削減（直接スキャッタ化＋旧 2,048 スロット上限撤廃）しました。

---

## 1. Phase 21-2: Decode A/B 実測で判明した現行カーネルの最適点

2× RTX 5060 Ti 16 GB（36 SM / GPU、`UD-Q4_K_M`, `f16` KV, Release クリーン条件）で、プロファイル上位の Decode 3 項目に対して実機 A/B 計測を行いました。

| 検証案 | 狙い | 実測結果（vs 現行 `main`: `tg64 = 87.39 tok/s`, `MTP d=3 = 140.67 tok/s`） | 採否と原因 |
| --- | --- | --- | --- |
| `hc_up_sigmoid_mul_mean_q8_0_4warp` 4 列/WG 化 | 入力再利用を 2→4 列へ倍増 | `tg64: 85.9–86.2 tok/s` / `MTP: 127.0 tok/s`（劣化） | **不採用**: 4 列同時累算の VGPR 増加で SM 占有率が低下し、`MTP` 4 行共有時のスピルが増えた |
| `linear_q8_0_vec1_2col_vec4[260×8192]` 128 スレッド化（4 ワープ） | WG サイズ半減で SM 充填を滑らかに | `tg64: 85.9–86.0 tok/s` / `MTP: 125.8 tok/s`（劣化） | **不採用**: 総ワープ数が `1,040 → 520` へ半減し、GDDR7 レイテンシ隠蔽力が不足 |
| GPU 0 早期 kick 無効化（`submits=1`） / `kickOffset=2` | WDDM サブミット回数削減 / 先行投入調整 | `submits=1`: `78.5–80.7 tok/s`（`-7〜9 tok/s`）<br>`kickOffset=2`: `83.8–84.5 tok/s`（`MTP` のみ `144.1`） | **不採用**: `kickOffset=4`（先頭 5 層後に先行投入）が CPU コマンド記録と GPU 実行の完全オーバーラップ最適点 |

また、Prefill `seqLen=256` における `TILE_M16` vs `TILE_M32`（`moe_group_tiles_16` vs `32`）もクリーン A/B 計測しました：
- `TILE_M32`（現行 `useTile32 = seqLen >= 128 || totalSlots > 2048`）: `pp256 = 141.3 ms`, `pp2048 = 700.4 ms`, `pp4096 = 1,407.2 ms`
- `TILE_M16` 強制: `pp256 = 145.5 ms`（`+4.2 ms`）, `pp2048 = 715.6 ms`（`+15.2 ms`）, `pp4096 = 1,421.6 ms`（`+14.4 ms`）
- 特に後半層の `q6_k` では 17〜32 行が集まる人気 Expert が `TILE_M16` だと 2 タイル分割され重み帯域が 2 倍になるため、**`useTile32 = seqLen >= 128 || totalSlots > 2048` の維持が最適**と確認できました。

---

## 2. Phase 21-3: `vkCmdDispatchIndirect` と直接スキャッタ `moe_group_tiles_16`

### 2.1 背景：保守的上限 `maxTiles` による空ワークグループ発火

MoE Prefill のエキスパート・グルーピングでは、各トークンの Top-8 ルーティング結果に応じて実際に生成されるタイル数 `totalTiles` が動的に変わります。従来の `vkCmdDispatch` では CPU 側が `totalTiles` を知らないため、最悪ケースの数学的上界

$$
\mathrm{maxTiles} = \min\!\left(S \cdot K,\ \left\lfloor \frac{S \cdot K + (M - 1) E}{M} \right\rfloor\right)
$$

（$S=256, K=8, E=256, M=32$ なら `maxTiles = 312`）を毎回そのまま発火していました。

しかし実モデルの後半層や長いプロンプトではルーティングが一部 Expert へ集中するため、実際の `totalTiles` は `180〜260` 程度まで減ります。さらに `moe_group_tiles_16.comp` には旧実装の `shared uint sSortedSlots[2048]`（`8 KiB`、合計 SMEM `15 KiB`）が残っており、2,048 スロット超の入力へ対応できませんでした。

### 2.2 ヘッダ埋め込み `VkDispatchIndirectCommand` と選択的 `DRAW_INDIRECT_BIT` バリア

`tilesBuf` の先頭レコード（80 B / 144 B）の未使用スロットをそのまま `VkDispatchIndirectCommand`（12 B × 2）として活用し、追加バッファ確保をゼロに抑えました。

```text
tiles[0]    = totalTiles
tiles[1..3] = { gateGroupsX, 1, totalTiles }   // offset  4 B: Gate+Up 間接ディスパッチ引数
tiles[4..6] = { downGroupsX, 1, totalTiles }   // offset 16 B: Down    間接ディスパッチ引数
```

また、同期面では次を徹底しました：

1. **全 `.storage` バッファへの `VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT` 付与**: `VulkanDevice+MemoryAndTransfer.swift` で付与（追加メモリ 0 B）。
2. **選択的 `DRAW_INDIRECT_BIT` バリア**: `VulkanDevice+Commands.swift` の `recordBatchedPushDispatch` / `recordBatchedCompute` で、`indirectBuffer` が直近の `dirtyWriteBuffers`（または `hasPendingTransferWrite`）に含まれる場合のみ `VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT` を発行します。
   - `moe_group_tiles` → `Gate+Up`（1 回目）: `tilesBuf` が dirty なので `COMPUTE_SHADER -> COMPUTE_SHADER | DRAW_INDIRECT` を発行。
   - `Gate+Up` → `Down`（2 回目）: `tilesBuf` は変更されていないため通常の `COMPUTE_SHADER -> COMPUTE_SHADER` のみとなり、コマンドプロセッサの不要なフロントエンド停止を回避。
3. **`moe_group_tiles_16.comp` の直接スキャッタ化**: `moe_group_tiles_32.comp` と同様に `sCursor[256]` への `atomicAdd` で `tilesBuf` の確定位置へ直接書き出す方式へ刷新し、SMEM を `15 KiB → 3 KiB` へ削減しつつ旧 2,048 スロット上限を撤廃しました。

---

## 3. 実測結果（2× / 1× RTX 5060 Ti・Release クリーン条件）

### 3.1 `AMATSUBAME_GPU_TIMING=1` による GPU 0 / GPU 1 カーネル時間（`UD-Q4_K_M`, `pp256` Run 2）

| 項目 | Phase 21-1 (`vkCmdDispatch`) | Phase 21-3 (`vkCmdDispatchIndirect`) | 差分 |
| --- | ---: | ---: | ---: |
| **GPU 0 (`0..<22` 層) 合計** | `78.08 ms` | **`77.07 ms`** | **`-1.01 ms`** |
| **GPU 1 (`22..<40` 層) 合計** | `64.32 ms` | **`62.08 ms`** | **`-2.24 ms`** |
| **両 GPU 合計カーネル時間** | `142.40 ms` | **`139.15 ms`** | **`-3.25 ms / chunk`** |

後半層（GPU 1）ほどルーティング集中度が強く、同じ `linear_q4_k_moe_gate_up_coopmat32` でも `pp2560` では GPU 0 が `0.974 ms/層` に対し GPU 1 は `0.757 ms/層`（`-22%`）まで短縮されました。

### 3.2 クリーン Release ベンチマーク

- **1× RTX 5060 Ti 16 GB（`UD-IQ2_M`, 全層常駐, `f16` KV）**:
  - `pp256`: `1,633.5 → 1,673.7 tok/s`（`152.96 ms`, **+2.5%**）
  - `pp2048`: `1,686.2 → 1,771.2 tok/s`（`1,156.26 ms`, **+5.0%, `-58.3 ms`**）
- **2× RTX 5060 Ti 16 GB（`UD-Q4_K_M`, `f16` KV）**:
  - `pp4096`: `1,407.2 → 1,398.75 ms`（**`2,928.34 tok/s`**、1.40 秒切り・`llama.cpp` Vulkan 比 **141.4%**）
  - `pp256`: `141.56 ms`（`1,808.37 tok/s`）、`pp2048`: `704.64 ms`（`2,906.45 tok/s`）、`tg64`: `86.94 tok/s`、`MTP d=3`: `139.52 tok/s`（出力トークン 100% ビット一致）
- **Vulkan Validation Layer 検証**: `Phase21IndirectDispatchTests`（300×8=2,400 スロット直接スキャッタ・極端偏り Tile16/Tile32 間接ディスパッチ）＋`Phase18Chunk512Tests`（4,096 スロット）＋`Phase20FP4FusedMoETests`＋`VulkanFastPathTests` すべて 0 エラーで通過。

### 3.3 次フェーズ（Phase 21-4）への決定的な示唆

`pp256` / `pp2560` の GPU タイムスタンプにより、2× RTX 5060 Ti の現行 `22/18` 分割では **GPU 0 (`77.07 ms`) vs GPU 1 (`62.08 ms`) の `15.0 ms`（24.1%）ものパイプライン不均衡**（`pp2560` では `771.2 ms` vs `604.5 ms` = `166.7 ms` 遊休）が残っていることが明確になりました。次 PR（Phase 21-4）では Decode 性能を一切落とさずにこの 2× GPU Prefill 負荷均衡を解消します。
