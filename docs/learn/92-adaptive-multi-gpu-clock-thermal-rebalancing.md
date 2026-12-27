# 92. マルチ GPU クロック・サーマル実態に応じた動的層境界再配分（Minimax DP）

Phase 19-5 では、Windows WDDM の片側 GPU クロック張り付き（例: GPU 0 が `2,850 MHz` に対し GPU 1 が `1,530 MHz` で頭打ちになる現象）や、サーマル／電力スロットル、異種 GPU 混在環境において、**空き VRAM 制約を厳守しつつボトルネックステージの待ち時間を最小化する適応マルチ GPU 層配分**を実装しました。

---

## 1. 課題：なぜ「空き VRAM 比率だけの分割」では足りないか

パイプライン並列（層分割）の 1 ステップ所要時間は、すべてのステージの**最大値（ボトルネック）**で決まります。

$$
T_{\text{step}} = \max_{k \in \{0, \dots, S-1\}} T_k = \max_{k} \left( L_k \cdot t_k \right)
$$

ここで $L_k$ はステージ $k$ に割り当てた層数、$t_k$ はステージ $k$ の 1 層あたり実効時間です。同一 VRAM（16 GB × 2）の GPU 2 枚に 20 層ずつ配置しても、GPU 1 の SM クロックが半減（$t_1 \approx 1.83\, t_0$）すると GPU 0 は毎トークン待ち状態となり、Decode スループットが大幅に低下します。

---

## 2. `nvidia-smi` 12 列拡張とアイドル P8 誤判定の防止

`SystemTelemetryCollector` のクエリを以下の 12 列へ拡張しました（旧ドライバでは 9 列へ自動フォールバックし、CSV パーサも 7/8/9/12 列すべて後方互換）。

```text
index,name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit,uuid,clocks.current.sm,clocks.max.sm,clocks_event_reasons.active
```

### アイドル P8 保護の重要性

2× RTX 5060 Ti 実機で計測すると、アイドル時は `utilization = 0%`, `sm_clock = 180 MHz / 3,090 MHz`, `clocks_event_reasons.active = 0x400 (DisplayClockSetting)` となります。単純に `sm_clock / max_sm_clock` を掛けるとアイドル GPU を誤って「性能 6%」と誤判定してしまいます。

そこで `GPUHardwareMetrics.effectivePerformanceScore` では以下の 3 段階ルールを採用しています。

1. **稼働中クロック比の反映**: `utilization >= 25%` または NVML スロットル発生中（`SwPowerCap 0x04 | HwSlowdown 0x08 | SwThermal 0x20 | HwThermal 0x40 | HwPowerBrake 0x80` = マスク `0xEC`）の場合のみ `clamp(smClock / maxSmClock, 0.25, 1.0)` を適用。
2. **高温ガード**: $80^\circ\text{C}$ 以上で $\times 0.90$、$85^\circ\text{C}$ 以上で $\times 0.80$。
3. **非 NVIDIA / 健全 GPU 保護**: テレメトリ未取得（AMD / Intel Arc の Vulkan 列挙等）および健全・アイドル GPU は必ず `1.0` を返し、従来の空き VRAM 比率分割と完全一致します。

---

## 3. 実測ステージ時間による大域最適 Minimax DP（`rebalanceForMeasuredTimings`）

実際のベンチマーク／推論で観測されたステージ別ステップ時間 $T_k^{\text{meas}}$ から $t_k = T_k^{\text{meas}} / L_k$ を算出し、連続層区間 $[b_k, b_{k+1})$ を VRAM 上限 $C_k$ の範囲内で最適化する動的計画法を実装しました。

$$
\text{dp}[k][i] = \min_{\substack{p < i \\ \text{bytes}(p, i) \le C_k}} \max\!\Big(\text{dp}[k - 1][p],\ (i - p) \cdot t_k\Big)
$$

- ステージ数 $S \le 8$、層数 $L \le 128$ の範囲で計算量は $O(S L^2)$（数マイクロ秒）と極めて軽量です。
- 離散層粒度・先頭/末尾オーバーヘッド（`headBytes` / `tailBytes`）・各 GPU の VRAM 上限（`workspaceReserve` 控除後）をすべて同時に満たす**大域最適解**を 1 回の計算で導出します。
- 例: 40 層・2× 16 GB で `GPU 0 = 6.0 ms` / `GPU 1 = 11.0 ms` の非対称が発生した場合、20:20 → **26:14** へ 6 層シフトし、予測ボトルネックを `11.0 ms → 7.8 ms`（不均衡 `45% → 1.3%`）へ改善します。
