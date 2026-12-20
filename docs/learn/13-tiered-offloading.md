# 13. 3 階層オフロードと MoE エキスパート LRU キャッシュ

PR #14 では、12 GB VRAM（RTX 4070）＋ 64 GB RAM ＋ NVMe SSD というコンシューマ向け構成で、合計約 36.24 GB（`UD-Q4_K_XL`）の `Qwen4-35B-A3B` を動かすための階層オフロード基盤（`OffloadPolicy`, `ExpertLRUCache`, `OffloadManager`, `EngramHostLoader`）を実装しました。

---

## 1. なぜ単純な「レイヤー単位オフロード」では遅いのか

密モデル（Dense LLM）では「先頭 $L_{\text{gpu}}$ 層を GPU、残りを CPU」に分けるのが定石ですが、**Sparse MoE + Engram** の `Qwen4-35B-A3B` では重みの性質が極端に偏っています。

| 重みカテゴリ | Q4 実測容量 | 1 トークンあたりのアクセス量 | 最適配置ティア |
| --- | --- | --- | --- |
| 常駐重み（Attention / GatedDeltaNet / HC / Router / Shared Expert / `lm_head`） | 約 2.8 GB | 毎トークン 100% 参照 | **Tier 0: VRAM 常駐** |
| 推論状態（30 層 SSM 60 MB + 10 層 GQA KV キャッシュ） | 約 0.8 GB（@32K） | 毎トークン更新 | **Tier 0: VRAM 常駐** |
| **Engram / PLE テーブル**（Layer 1 のみ） | **約 11.52 GB** | **わずか 16 行（約 2 KB）** | **Tier 1: RAM / mmap（ゼロ VRAM）** |
| **Routed MoE Experts**（40 層 × 256 = 10,240 個） | **約 21 GB** | 各層 Top-8（全体の 3.1%） | **VRAM スラブキャッシュ + RAM** |

レイヤー単位で切るのではなく、**「常駐すべき薄い共通層をすべて VRAM に載せ、巨大だが疎にしか読まれない Engram と Cold Expert だけをホスト側に逃がす」** ことで、RTX 4070（安全上限 10.0 GB）に推論の核を完全に収められます。

---

## 2. Engram（PLE）ゼロ VRAM 戦略（`EngramHostLoader`）

Layer 1 の Engram テーブルは約 20.5B パラメータ（`UD-Q4_K_XL` の `IQ4_NL` で 11.52 GB）ですが、1 トークン生成時に読むのは 2-gram × 8 ヘッド + 3-gram × 8 ヘッドの **計 16 行だけ** です。

- 1 行（128 次元）の `IQ4_NL` サイズはわずか $4 \times 18 = 72$ バイト（16 行合計で **1,152 バイト**）。
- `EngramHostLoader` はテーブル全体を `mmap` / RAM のみに保持し（`vramBytesAllocated == 0`）、二分探索（$O(\log S)$）で対象シャードを特定して該当 1 行のバイト列だけを `GGMLDequantizer.dequantizeRow` でオンザフライ展開します。
- GPU へ転送するのは展開後の 1 ベクトル（`[2048]` FP32 = 8 KB）のみのため、**11.52 GB の VRAM を丸ごと節約しつつレイテンシ影響は数マイクロ秒** に収まります。

---

## 3. MoE エキスパート VRAM スラブプールと LRU キャッシュ

RTX 4070 の VRAM 安全上限 10.0 GB から常駐重み・KV・SSM・ワークスペース予約（約 4.5 GB）を引くと、約 **5.5 GB** を MoE エキスパート用キャッシュに使えます。

1 エキスパート（`gate_up_proj [1024, 2048]` + `down_proj [2048, 512]`）の Q4 サイズは約 2.0〜2.1 MB のため、**約 2,500〜2,800 エキスパート分の固定長スラブ（`DeviceBuffer`）** を起動時に事前確保できます。

```text
VRAM Slab Pool (固定長 N スラブ)
┌──────────┬──────────┬──────────┬─────┬──────────┐
│ Slab 0   │ Slab 1   │ Slab 2   │ ... │ Slab N-1 │
│ L0:E12   │ L5:E104  │ L3:E8    │     │ (free)   │
│ pin = 1  │ pin = 0  │ pin = 2  │     │ pin = 0  │
└──────────┴──────────┴──────────┴─────┴──────────┘
  ▲ 実行中     ▲ 退避候補    ▲ 複数タスク共有中
```

### 3.1 並行安全性と 3 つの防御機構

1. **ピン参照カウント（Pin Refcount）**:
   - `acquireExpert` はスラブの `pinCount` をインクリメントして返します。`pinCount > 0` のスラブは LRU 末尾にあっても退避されません（GPU カーネル実行中や DMA 転送中に別エキスパートで上書きされる事故を構造的に防ぎます）。
   - `withExpert` RAII ヘルパを使うことで、例外発生時にも `defer` で確実に `unpin` されます。
2. **Singleflight 合流（`NSCondition`）**:
   - 複数タスクが同時に同じコールドエキスパートを要求した場合、最初の 1 タスクだけが `loading` 状態でスラブを確保して DMA 転送を行い、後続タスクはロックを解放した状態で完了通知（`broadcast`）を待ちます。重複 DMA や書きかけメモリの参照を防ぎます。
3. **3 つのミス戦略（`ExpertMissStrategy`）**:
   - `.dmaToVRAM`: ミス時は必ず VRAM スラブへロードする厳格モード（全スラブピン留め時は `noEvictableSlab` エラー）。
   - `.dmaWithCPUFallback`: 通常は VRAM へ DMA ロードし、全スラブがピン留め中で退避できない瞬間だけ安全に CPU 実行へ逃がす標準モード。
   - `.hybridCPUFallback`: `preloadExpert` で常駐させたホットエキスパートのみ VRAM で実行し、ミスしたコールドエキスパートは PCIe 転送待ちを避けて Ryzen CPU（AVX2）で直接計算するハイブリッドモード。

---

## 4. 次フェーズ（Phase 3: `VulkanBackend`）への接続

PR #14 では `CPUBackend` を使って VRAM スラブプールと並行競合をシミュレーション検証しました。Phase 3 の PR #15〜#18 では、この `OffloadManager` の背後の `ComputeBackend` をそのまま `VulkanBackend` に差し替えるだけで、RTX 4070 実機での非同期 DMA + ハイブリッド CPU 実行へ移行できます。
