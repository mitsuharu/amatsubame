import AmatsubameCore
import Foundation

public struct DiagnosticAppInfo: Sendable, Codable, Equatable {
  public let name: String
  public let version: String
  public let commit: String?
  public let os: String
  public let architecture: String
  public let updateChannel: String

  enum CodingKeys: String, CodingKey {
    case name
    case version
    case commit
    case os
    case architecture
    case updateChannel = "update_channel"
  }

  public init(
    name: String = AmatsubameInfo.name,
    version: String = AmatsubameInfo.version,
    commit: String? = nil,
    os: String = DiagnosticReportBuilder.platformOSName(),
    architecture: String = DiagnosticReportBuilder.platformArchitecture(),
    updateChannel: String = "stable"
  ) {
    self.name = name
    self.version = version
    self.commit = commit
    self.os = os
    self.architecture = architecture
    self.updateChannel = updateChannel
  }
}

public struct DiagnosticSessionInfo: Sendable, Codable, Equatable {
  public let status: String
  public let loadedModelId: String?
  public let backend: String
  public let lastError: String?
  public let engine: EngineLoadSettings

  enum CodingKeys: String, CodingKey {
    case status
    case loadedModelId = "loaded_model_id"
    case backend
    case lastError = "last_error"
    case engine
  }

  public init(
    status: String,
    loadedModelId: String?,
    backend: String,
    lastError: String?,
    engine: EngineLoadSettings
  ) {
    self.status = status
    self.loadedModelId = loadedModelId
    self.backend = backend
    self.lastError = lastError
    self.engine = engine
  }
}

public struct DiagnosticReportBundle: Sendable, Codable, Equatable {
  public let generatedAtEpochSec: Int
  public let app: DiagnosticAppInfo
  public let session: DiagnosticSessionInfo?
  public let metrics: ServerMetricsSnapshot
  public let hardware: SystemHardwareSnapshot
  public let dmaMBPerSec: Double
  public let diagnostics: [String]
  public let history: [MonitorSamplePoint]

  enum CodingKeys: String, CodingKey {
    case generatedAtEpochSec = "generated_at_epoch_sec"
    case app
    case session
    case metrics
    case hardware
    case dmaMBPerSec = "dma_mb_per_sec"
    case diagnostics
    case history
  }

  public init(
    generatedAtEpochSec: Int = Int(Date().timeIntervalSince1970),
    app: DiagnosticAppInfo,
    session: DiagnosticSessionInfo?,
    metrics: ServerMetricsSnapshot,
    hardware: SystemHardwareSnapshot,
    dmaMBPerSec: Double,
    diagnostics: [String],
    history: [MonitorSamplePoint]
  ) {
    self.generatedAtEpochSec = generatedAtEpochSec
    self.app = app
    self.session = session
    self.metrics = metrics
    self.hardware = hardware
    self.dmaMBPerSec = dmaMBPerSec
    self.diagnostics = diagnostics
    self.history = history
  }
}

// GitHub Issue 報告や性能・不具合調査向けに、プライバシー配慮（ホームパス・ユーザー名マスク済み）の
// 診断レポート（JSON / Markdown）を生成するビルダー。
public enum DiagnosticReportBuilder {
  public static func platformOSName() -> String {
    #if os(Windows)
      return "Windows (\(ProcessInfo.processInfo.operatingSystemVersionString))"
    #elseif os(Linux)
      return "Linux (\(ProcessInfo.processInfo.operatingSystemVersionString))"
    #elseif os(macOS)
      return "macOS (\(ProcessInfo.processInfo.operatingSystemVersionString))"
    #else
      return ProcessInfo.processInfo.operatingSystemVersionString
    #endif
  }

  public static func platformArchitecture() -> String {
    #if arch(x86_64)
      return "x86_64"
    #elseif arch(arm64)
      return "arm64"
    #else
      return "unknown"
    #endif
  }

  // エラーメッセージ等に含まれるユーザーホームパスを `~` へ置換し、ユーザー名漏洩を防ぐ。
  public static func redactHomePaths(
    _ text: String,
    homePath: String = FileManager.default.homeDirectoryForCurrentUser.path
  ) -> String {
    guard !text.isEmpty, !homePath.isEmpty else { return text }
    var out = text
    let trimmed =
      homePath.hasSuffix("/") || homePath.hasSuffix("\\")
      ? String(homePath.dropLast())
      : homePath
    let slashForm = trimmed.replacingOccurrences(of: "\\", with: "/")
    let backslashForm = trimmed.replacingOccurrences(of: "/", with: "\\")
    for candidate in Set([trimmed, slashForm, backslashForm]) where !candidate.isEmpty {
      out = out.replacingOccurrences(of: candidate, with: "~")
    }
    return out
  }

  public static func analyzeDiagnostics(
    metrics: ServerMetricsSnapshot,
    hardware: SystemHardwareSnapshot,
    lastError: String?
  ) -> [String] {
    var notes: [String] = []
    if let err = lastError, !err.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
      notes.append("直近エラー: \(redactHomePaths(err))")
    }
    if let offload = metrics.offload, offload.cpuFallbacks > 0 {
      notes.append(
        "MoE CPU フォールバックが発生しています（累計 \(offload.cpuFallbacks) 回）。"
          + "KV 精度の f16 化や使用 GPU の追加を検討してください。"
      )
    }
    for (idx, gpu) in hardware.gpus.enumerated() {
      let label = "GPU \(gpu.index ?? idx) (\(gpu.name))"
      if let temp = gpu.temperatureC, temp >= 85.0 {
        notes.append(
          String(
            format: "%@ の温度が高めです（%.1f °C）。サーマルスロットリングに注意してください。",
            label, temp
          )
        )
      }
      if let used = gpu.vramUsedBytes, let total = gpu.vramTotalBytes, total > 0 {
        let ratio = Double(used) / Double(total)
        if ratio >= 0.95 {
          notes.append(
            String(
              format: "%@ の VRAM 使用率が %.1f%% に達しています（OOM リスク）。",
              label, ratio * 100.0
            )
          )
        }
      }
    }
    if notes.isEmpty {
      notes.append("現時点で異常なボトルネックやエラーは検出されていません。")
    }
    return notes
  }

  public static func build(
    dashboard: MonitorDashboardSnapshot,
    about: AppAboutInfo,
    sessionState: ModelSessionState?
  ) -> DiagnosticReportBundle {
    let appInfo = DiagnosticAppInfo(
      name: AmatsubameInfo.name,
      version: about.version,
      commit: about.currentCommit,
      updateChannel: about.updateChannel.rawValue
    )
    let sessionInfo: DiagnosticSessionInfo? = sessionState.map { st in
      DiagnosticSessionInfo(
        status: st.status,
        loadedModelId: st.loadedModelId,
        backend: st.backend,
        lastError: st.lastError.map { redactHomePaths($0) },
        engine: st.activeSettings
      )
    }
    let notes = analyzeDiagnostics(
      metrics: dashboard.metrics,
      hardware: dashboard.hardware,
      lastError: sessionState?.lastError
    )
    return DiagnosticReportBundle(
      app: appInfo,
      session: sessionInfo,
      metrics: dashboard.metrics,
      hardware: dashboard.hardware,
      dmaMBPerSec: dashboard.dmaMBPerSec,
      diagnostics: notes,
      history: dashboard.history
    )
  }

  public static func renderMarkdown(_ bundle: DiagnosticReportBundle) -> String {
    let iso = ISO8601DateFormatter()
    let ts = iso.string(from: Date(timeIntervalSince1970: TimeInterval(bundle.generatedAtEpochSec)))
    var lines: [String] = []
    lines.append("# amatsubame 診断レポート")
    lines.append("")
    lines.append("- **生成日時**: \(ts)")
    let commitPart = bundle.app.commit.map { " (`\(String($0.prefix(8)))`)" } ?? ""
    lines.append(
      "- **バージョン**: `v\(bundle.app.version)`\(commitPart) · channel: `\(bundle.app.updateChannel)`"
    )
    lines.append("- **OS / Arch**: `\(bundle.app.os)` / `\(bundle.app.architecture)`")
    let modelName = bundle.metrics.model.isEmpty ? "(未読み込み)" : bundle.metrics.model
    lines.append("- **モデル**: `\(modelName)`")
    lines.append(
      "- **バックエンド**: `\(bundle.metrics.backend)` (tier: `\(bundle.metrics.kernelTier)`)"
    )
    if let session = bundle.session {
      let eng = session.engine
      lines.append(
        "- **エンジン設定**: `backend=\(eng.backend)`, `kv=\(eng.kvPrecision)` (page=\(eng.kvPageSize)), "
          + "`miss=\(eng.missStrategy)`, `speculative=\(eng.speculative)` (draft=\(eng.draftTokens))"
      )
    }

    lines.append("")
    lines.append("## 自動診断メモ")
    lines.append("")
    for note in bundle.diagnostics {
      lines.append("- \(note)")
    }

    lines.append("")
    lines.append("## ハードウェア状態")
    lines.append("")
    let hw = bundle.hardware
    let cpuStr = hw.cpuUsagePercent.map { String(format: "%.1f%%", $0) } ?? "--"
    let ramUsedStr = hw.ramUsedBytes.map(formatGiB) ?? "--"
    let ramTotalStr = formatGiB(hw.ramTotalBytes)
    let rssStr = (hw.processRSSBytes ?? bundle.metrics.hostRSSBytes).map(formatMiB) ?? "--"
    lines.append(
      "- **CPU**: \(hw.cpuCoreCount) threads · 使用率 \(cpuStr)"
    )
    lines.append("- **メモリ**: RAM \(ramUsedStr) / \(ramTotalStr) · Process RSS \(rssStr)")
    if hw.gpus.isEmpty {
      lines.append("- **GPU**: 検出なし（CPU または `nvidia-smi` 未使用環境）")
    } else {
      lines.append("")
      lines.append("| GPU | 使用率 | VRAM | 温度 | 消費電力 |")
      lines.append("| --- | ---: | ---: | ---: | ---: |")
      for (i, g) in hw.gpus.enumerated() {
        let idx = g.index ?? i
        let util = g.utilizationPercent.map { String(format: "%.0f%%", $0) } ?? "--"
        let vram: String
        if let u = g.vramUsedBytes, let t = g.vramTotalBytes, t > 0 {
          let pct = Double(u) / Double(t) * 100.0
          vram = String(format: "%@ / %@ (%.0f%%)", formatGiB(u), formatGiB(t), pct)
        } else {
          vram = "--"
        }
        let temp = g.temperatureC.map { String(format: "%.0f °C", $0) } ?? "--"
        let power: String
        if let p = g.powerWatts, let lim = g.powerLimitWatts, lim > 0 {
          power = String(format: "%.1f / %.0f W", p, lim)
        } else if let p = g.powerWatts {
          power = String(format: "%.1f W", p)
        } else {
          power = "--"
        }
        lines.append("| GPU \(idx): \(g.name) | \(util) | \(vram) | \(temp) | \(power) |")
      }
    }

    let m = bundle.metrics
    lines.append("")
    lines.append("## 推論パフォーマンス & キャッシュ統計")
    lines.append("")
    lines.append(
      String(
        format: "- **Decode**: 直近 `%.2f tok/s` · Peak `%.2f tok/s` · 状態 `%@`",
        m.lastDecodeTokensPerSec, m.peakDecodeTokensPerSec, m.currentPhase
      )
    )
    lines.append(
      String(
        format: "- **Prefill / TTFT**: `%.1f tok/s` · TTFT `%.1f ms`",
        m.lastPrefillTokensPerSec, m.lastTTFTMs
      )
    )
    lines.append(
      "- **KV キャッシュ**: `\(m.kvPrecision.uppercased())` · `\(formatMiB(m.lastKVCacheBytes))`"
    )
    if let offload = m.offload {
      lines.append(
        String(
          format: "- **MoE Expert LRU Cache**: ヒット率 `%.1f%%` (hit %llu / miss %llu / "
            + "CPU fallback %llu) · 累計 DMA `%@`",
          offload.hitRate * 100.0, offload.cacheHits, offload.cacheMisses,
          offload.cpuFallbacks, formatMiB(offload.bytesTransferredToVRAM)
        )
      )
    }
    if let pc = m.promptCache {
      lines.append(
        String(
          format: "- **Prompt Cache**: hit `%llu` / miss `%llu` (live %llu, rollback %llu) · "
            + "トークン再利用率 `%.1f%%` (累計 %llu tok) · チェックポイント `%d` 点 (`%@`)",
          pc.hits, pc.misses, pc.liveHits, pc.checkpointHits,
          pc.tokenReuseRate * 100.0, pc.totalReusedTokens,
          pc.checkpointCount, formatMiB(pc.checkpointBytes)
        )
      )
    }
    if let sp = m.sparse {
      lines.append(
        String(
          format: "- **Sparse Attention**: sparse `%d` / dense `%d` (KV 読込率 `%.1f%%`)",
          sp.sparseQueries, sp.denseQueries, sp.kvReadRatio * 100.0
        )
      )
    }

    if !m.recentRequests.isEmpty {
      lines.append("")
      lines.append("## 直近リクエスト履歴（最大 20 件）")
      lines.append("")
      lines.append("| モデル | Prompt | Cached | Gen | TTFT | Prefill | Decode | 終了 |")
      lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
      for r in m.recentRequests {
        lines.append(
          String(
            format: "| %@ | %d | %d | %d | %.1f ms | %.1f tok/s | %.2f tok/s | %@ |",
            r.model, r.promptTokens, r.cachedPromptTokens, r.completionTokens,
            r.ttftMs, r.prefillTokensPerSec, r.decodeTokensPerSec, r.finishReason
          )
        )
      }
    }

    lines.append("")
    lines.append("> 会話本文およびユーザー名を含むローカルパスは含まれていません。")
    lines.append("")
    return lines.joined(separator: "\n")
  }

  public static func reportFilename(format: String, epochSec: Int) -> String {
    let ext = (format == "json") ? "json" : "md"
    let fmt = DateFormatter()
    fmt.locale = Locale(identifier: "en_US_POSIX")
    fmt.timeZone = TimeZone(secondsFromGMT: 0)
    fmt.dateFormat = "yyyyMMdd-HHmmss"
    let stamp = fmt.string(from: Date(timeIntervalSince1970: TimeInterval(epochSec)))
    return "amatsubame-diagnostic-\(stamp).\(ext)"
  }

  private static func formatGiB(_ bytes: UInt64) -> String {
    String(format: "%.2f GiB", Double(bytes) / (1024.0 * 1024.0 * 1024.0))
  }

  private static func formatMiB(_ bytes: UInt64) -> String {
    String(format: "%.1f MiB", Double(bytes) / (1024.0 * 1024.0))
  }
}
