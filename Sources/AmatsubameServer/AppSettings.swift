import AmatsubameCore

import AmatsubameModel

// 推論エンジン読み込み時に適用する設定（Studio UI・CLI・永続化設定で共有）。
import Foundation

// チャット UI の既定サンプリング設定。

// ユーザーが名前を付けて保存・切替できる推論パラメータプリセット。

// アップデートチャネル（安定版リリース / main 追従開発版）。

// モデルパスごとに前回使ったエンジン設定・mmproj・推奨サンプリングプリセットを自動記憶するプロファイル。

// チャット入力欄の送信ショートカット設定。

// 画像添付時のクライアント側リサイズ解像度モード（軽量 512 / 標準 1024 / 高精細 1536）。

// ~/.amatsubame/config.json に永続化するアプリ全体設定。

// スレッドセーフな設定読み書きストア。

// Windows NTFS では直前の書き込み直後に Defender / Indexer が短時間ハンドルを保持し、
// `.atomic` 置換（MoveFileExW）が一時的に ERROR_SHARING_VIOLATION (Win32 code 32) で失敗することがある。
// 短時間の指数バックオフ再試行を行い、最終試行でもロック中の場合は直接上書きへフォールバックする。
public struct EngineLoadSettings: Sendable, Codable, Equatable {
  public var backend: String
  public var gpuUUIDs: [String]?
  public var offloadSlabs: Int?
  public var missStrategy: String
  public var kvPrecision: String
  public var kvPageSize: Int
  public var speculative: Bool
  public var draftTokens: Int

  enum CodingKeys: String, CodingKey {
    case backend
    case gpuUUIDs = "gpu_uuids"
    case offloadSlabs = "offload_slabs"
    case missStrategy = "miss_strategy"
    case kvPrecision = "kv_precision"
    case kvPageSize = "kv_page_size"
    case speculative
    case draftTokens = "draft_tokens"
  }

  public init(
    backend: String = "auto",
    gpuUUIDs: [String]? = nil,
    offloadSlabs: Int? = nil,
    missStrategy: String = "hybrid-warmup",
    kvPrecision: String = "f32",
    kvPageSize: Int = 16,
    speculative: Bool = false,
    draftTokens: Int = 3
  ) {
    self.backend = backend
    self.gpuUUIDs = gpuUUIDs
    self.offloadSlabs = offloadSlabs
    self.missStrategy = missStrategy
    self.kvPrecision = kvPrecision
    self.kvPageSize = max(1, kvPageSize)
    self.speculative = speculative
    self.draftTokens = max(1, draftTokens)
  }

  func validateGPUSelection() throws {
    if backend.lowercased() != "cpu" && gpuUUIDs?.isEmpty == true {
      throw ModelError.invalidSamplingParameter("使用する GPU を 1 台以上選択してください。")
    }
  }
}
public struct DefaultSamplingSettings: Sendable, Codable, Equatable {
  public var temperature: Float
  public var topP: Float
  public var topK: Int
  public var minP: Float
  public var presencePenalty: Float
  public var frequencyPenalty: Float
  public var repetitionPenalty: Float
  public var maxTokens: Int
  public var reasoningEffort: String
  public var systemPrompt: String

  enum CodingKeys: String, CodingKey {
    case temperature
    case topP = "top_p"
    case topK = "top_k"
    case minP = "min_p"
    case presencePenalty = "presence_penalty"
    case frequencyPenalty = "frequency_penalty"
    case repetitionPenalty = "repetition_penalty"
    case maxTokens = "max_tokens"
    case reasoningEffort = "reasoning_effort"
    case systemPrompt = "system_prompt"
  }

  // Qwen4-35B-A3B 公式 Thinking モード推奨値（temperature=1.0, top_p=0.95, top_k=20, min_p=0.0）に、
  // <think> 思考＋回答が途中切れしない max_tokens=4096 を組み合わせた既定値。
  public static let recommended = DefaultSamplingSettings()

  public init(
    temperature: Float = 1.0,
    topP: Float = 0.95,
    topK: Int = 20,
    minP: Float = 0.0,
    presencePenalty: Float = 0.0,
    frequencyPenalty: Float = 0.0,
    repetitionPenalty: Float = 1.0,
    maxTokens: Int = 4096,
    reasoningEffort: String = "high",
    systemPrompt: String = ""
  ) {
    self.temperature = temperature
    self.topP = topP
    self.topK = topK
    self.minP = minP
    self.presencePenalty = presencePenalty
    self.frequencyPenalty = frequencyPenalty
    self.repetitionPenalty = repetitionPenalty
    self.maxTokens = max(1, maxTokens)
    self.reasoningEffort = reasoningEffort
    self.systemPrompt = systemPrompt
  }

  // 既存の config.json（ペナルティ項目未保存）との後方互換性を維持する。
  public init(from decoder: Decoder) throws {
    let c = try decoder.container(keyedBy: CodingKeys.self)
    self.temperature = try c.decodeIfPresent(Float.self, forKey: .temperature) ?? 1.0
    self.topP = try c.decodeIfPresent(Float.self, forKey: .topP) ?? 0.95
    self.topK = try c.decodeIfPresent(Int.self, forKey: .topK) ?? 20
    self.minP = try c.decodeIfPresent(Float.self, forKey: .minP) ?? 0.0
    self.presencePenalty = try c.decodeIfPresent(Float.self, forKey: .presencePenalty) ?? 0.0
    self.frequencyPenalty = try c.decodeIfPresent(Float.self, forKey: .frequencyPenalty) ?? 0.0
    self.repetitionPenalty = try c.decodeIfPresent(Float.self, forKey: .repetitionPenalty) ?? 1.0
    self.maxTokens = max(1, try c.decodeIfPresent(Int.self, forKey: .maxTokens) ?? 4096)
    self.reasoningEffort = try c.decodeIfPresent(String.self, forKey: .reasoningEffort) ?? "high"
    self.systemPrompt = try c.decodeIfPresent(String.self, forKey: .systemPrompt) ?? ""
  }
}
public struct SamplingPreset: Sendable, Codable, Equatable {
  public var id: String
  public var name: String
  public var sampling: DefaultSamplingSettings

  public init(
    id: String = UUID().uuidString.lowercased(),
    name: String,
    sampling: DefaultSamplingSettings
  ) {
    self.id = id
    self.name = name
    self.sampling = sampling
  }
}
public enum UpdateChannel: String, Sendable, Codable, Equatable, CaseIterable {
  case stable
  case nightly

  public init?(parsing raw: String) {
    switch raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
    case "stable", "release":
      self = .stable
    case "nightly", "main":
      self = .nightly
    default:
      return nil
    }
  }
}
public struct ModelProfileSettings: Sendable, Codable, Equatable {
  public var engine: EngineLoadSettings
  public var mmprojPath: String?
  public var samplingPresetId: String?
  public var updatedAt: Int

  enum CodingKeys: String, CodingKey {
    case engine
    case mmprojPath = "mmproj_path"
    case samplingPresetId = "sampling_preset_id"
    case updatedAt = "updated_at"
  }

  public init(
    engine: EngineLoadSettings = EngineLoadSettings(),
    mmprojPath: String? = nil,
    samplingPresetId: String? = nil,
    updatedAt: Int = Int(Date().timeIntervalSince1970)
  ) {
    self.engine = engine
    self.mmprojPath = mmprojPath
    self.samplingPresetId = samplingPresetId
    self.updatedAt = updatedAt
  }

  public init(from decoder: Decoder) throws {
    let c = try decoder.container(keyedBy: CodingKeys.self)
    self.engine =
      try c.decodeIfPresent(EngineLoadSettings.self, forKey: .engine) ?? EngineLoadSettings()
    self.mmprojPath = try c.decodeIfPresent(String.self, forKey: .mmprojPath)
    self.samplingPresetId = try c.decodeIfPresent(String.self, forKey: .samplingPresetId)
    self.updatedAt =
      try c.decodeIfPresent(Int.self, forKey: .updatedAt) ?? Int(Date().timeIntervalSince1970)
  }
}
public enum ChatSendShortcut: String, Sendable, Codable, Equatable, CaseIterable {
  case ctrlEnter = "ctrl_enter"
  case shiftEnter = "shift_enter"
  case enter = "enter"
}
public enum ImageResizeMode: String, Sendable, Codable, Equatable, CaseIterable {
  case light
  case standard
  case high
}
public struct AppSettings: Sendable, Codable, Equatable {
  public var modelsDirs: [String]
  public var downloadDir: String
  public var engine: EngineLoadSettings
  public var sampling: DefaultSamplingSettings
  public var samplingPresets: [SamplingPreset]
  public var modelProfiles: [String: ModelProfileSettings]
  public var lastLoadedModelPath: String?
  public var updateChannel: UpdateChannel
  public var sendShortcut: ChatSendShortcut
  public var imageResizeMode: ImageResizeMode
  public var rag: LocalRAGSettings

  enum CodingKeys: String, CodingKey {
    case modelsDirs = "models_dirs"
    case downloadDir = "download_dir"
    case engine
    case sampling
    case samplingPresets = "sampling_presets"
    case modelProfiles = "model_profiles"
    case lastLoadedModelPath = "last_loaded_model_path"
    case updateChannel = "update_channel"
    case sendShortcut = "send_shortcut"
    case imageResizeMode = "image_resize_mode"
    case rag
  }

  public init(
    modelsDirs: [String] = AppSettings.defaultModelsDirs(),
    downloadDir: String? = nil,
    engine: EngineLoadSettings = EngineLoadSettings(),
    sampling: DefaultSamplingSettings = DefaultSamplingSettings(),
    samplingPresets: [SamplingPreset] = [],
    modelProfiles: [String: ModelProfileSettings] = [:],
    lastLoadedModelPath: String? = nil,
    updateChannel: UpdateChannel = .stable,
    sendShortcut: ChatSendShortcut = .ctrlEnter,
    imageResizeMode: ImageResizeMode = .standard,
    rag: LocalRAGSettings = LocalRAGSettings()
  ) {
    let cleaned = Self.deduplicatePaths(modelsDirs)
    let fallbackDir = Self.defaultUserModelsDir()
    self.modelsDirs = cleaned.isEmpty ? [fallbackDir] : cleaned
    if let downloadDir, !downloadDir.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty {
      self.downloadDir = downloadDir
    } else {
      self.downloadDir = self.modelsDirs.first ?? fallbackDir
    }
    self.engine = engine
    self.sampling = sampling
    self.samplingPresets = samplingPresets
    self.modelProfiles = Self.normalizeModelProfiles(modelProfiles)
    self.lastLoadedModelPath = lastLoadedModelPath.map(Self.normalizePathKey)
    self.updateChannel = updateChannel
    self.sendShortcut = sendShortcut
    self.imageResizeMode = imageResizeMode
    self.rag = rag
  }

  public init(from decoder: Decoder) throws {
    let container = try decoder.container(keyedBy: CodingKeys.self)
    let fallbackDirs = Self.defaultModelsDirs()
    let rawDirs = try container.decodeIfPresent([String].self, forKey: .modelsDirs) ?? fallbackDirs
    let cleaned = Self.deduplicatePaths(rawDirs)
    let resolvedDirs = cleaned.isEmpty ? [Self.defaultUserModelsDir()] : cleaned
    self.modelsDirs = resolvedDirs
    if let dl = try container.decodeIfPresent(String.self, forKey: .downloadDir),
      !dl.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    {
      self.downloadDir = dl
    } else {
      self.downloadDir = resolvedDirs.first ?? Self.defaultUserModelsDir()
    }
    self.engine =
      try container.decodeIfPresent(EngineLoadSettings.self, forKey: .engine)
      ?? EngineLoadSettings()
    self.sampling =
      try container.decodeIfPresent(DefaultSamplingSettings.self, forKey: .sampling)
      ?? DefaultSamplingSettings()
    self.samplingPresets =
      try container.decodeIfPresent([SamplingPreset].self, forKey: .samplingPresets) ?? []
    let rawProfiles =
      try container.decodeIfPresent([String: ModelProfileSettings].self, forKey: .modelProfiles)
      ?? [:]
    self.modelProfiles = Self.normalizeModelProfiles(rawProfiles)
    self.lastLoadedModelPath = try container.decodeIfPresent(
      String.self, forKey: .lastLoadedModelPath
    ).map(Self.normalizePathKey)
    self.updateChannel =
      try container.decodeIfPresent(UpdateChannel.self, forKey: .updateChannel) ?? .stable
    self.sendShortcut =
      try container.decodeIfPresent(ChatSendShortcut.self, forKey: .sendShortcut) ?? .ctrlEnter
    self.imageResizeMode =
      try container.decodeIfPresent(ImageResizeMode.self, forKey: .imageResizeMode) ?? .standard
    self.rag =
      try container.decodeIfPresent(LocalRAGSettings.self, forKey: .rag) ?? LocalRAGSettings()
  }

  public static func defaultConfigURL() -> URL {
    if let envPath = ProcessInfo.processInfo.environment["AMATSUBAME_CONFIG_PATH"],
      !envPath.isEmpty
    {
      return URL(fileURLWithPath: envPath)
    }
    let home = FileManager.default.homeDirectoryForCurrentUser
    return home.appendingPathComponent(".amatsubame").appendingPathComponent("config.json")
  }

  public static func defaultUserModelsDir() -> String {
    if let envDir = ProcessInfo.processInfo.environment["AMATSUBAME_MODELS_DIR"],
      !envDir.isEmpty
    {
      return envDir
    }
    let home = FileManager.default.homeDirectoryForCurrentUser
    return home.appendingPathComponent(".amatsubame").appendingPathComponent("models").path
  }

  public static func defaultModelsDirs(extraDirs: [String] = []) -> [String] {
    var dirs: [String] = []
    dirs.append(contentsOf: extraDirs)
    if let envDir = ProcessInfo.processInfo.environment["AMATSUBAME_MODELS_DIR"],
      !envDir.isEmpty
    {
      for part in envDir.split(separator: ":").map(String.init) where !part.isEmpty {
        dirs.append(part)
      }
    }
    dirs.append(defaultUserModelsDir())
    return deduplicatePaths(dirs)
  }

  // Windows の `\` / `/` 混在や末尾スラッシュ差異を吸収して一貫したキーへ正規化する。
  public static func normalizePathKey(_ raw: String) -> String {
    let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
    guard !trimmed.isEmpty else { return "" }
    let expanded = (trimmed as NSString).expandingTildeInPath
    var normalized = expanded.replacingOccurrences(of: "\\", with: "/")
    while normalized.count > 1 && normalized.hasSuffix("/") {
      // Windows ドライブ直下 ("C:/") は末尾スラッシュを保持する。
      if normalized.count == 3,
        let second = normalized.dropFirst().first, second == ":"
      {
        break
      }
      normalized.removeLast()
    }
    if normalized.count >= 2 {
      let chars = Array(normalized)
      if chars[1] == ":", chars[0].isASCII && chars[0].isLetter {
        normalized = String(chars[0]).uppercased() + String(normalized.dropFirst())
      }
    }
    return normalized
  }

  // 分割 GGUF シャードファイル名（例: `*-00001-of-00002.gguf`）かどうかを純文字列操作で判定する。
  // Linux 上でも Windows 形式パス（`C:/...`）を相対 URL 化せず一貫して扱えるようにする。
  public static func isSplitShardGGUFPath(_ path: String) -> Bool {
    splitShardStemPrefix(of: path) != nil
  }

  public static func parentPathKey(of rawPath: String) -> String? {
    let normalized = normalizePathKey(rawPath)
    guard let slash = normalized.lastIndex(of: "/") else { return nil }
    if slash == normalized.startIndex {
      return normalized.count > 1 ? "/" : nil
    }
    let prefix = String(normalized[..<slash])
    // Windows ドライブ直下 ("C:") は "C:/" として返す。
    if prefix.count == 2, prefix.last == ":" {
      return prefix + "/"
    }
    return normalizePathKey(prefix)
  }

  private static func splitShardStemPrefix(of rawPath: String) -> String? {
    let normalized = normalizePathKey(rawPath)
    let fileName: Substring
    if let slash = normalized.lastIndex(of: "/") {
      fileName = normalized[normalized.index(after: slash)...]
    } else {
      fileName = normalized[...]
    }
    guard let dot = fileName.lastIndex(of: ".") else { return nil }
    let ext = fileName[fileName.index(after: dot)...].lowercased()
    guard ext == "gguf" || ext == "gguf_file" else { return nil }
    let stem = fileName[..<dot]
    guard let ofRange = stem.range(of: "-of-", options: .backwards) else { return nil }
    let totalStr = stem[ofRange.upperBound...]
    let beforeOf = stem[..<ofRange.lowerBound]
    guard let idxDash = beforeOf.lastIndex(of: "-") else { return nil }
    let idxStr = beforeOf[beforeOf.index(after: idxDash)...]
    guard idxStr.count >= 4, totalStr.count >= 4,
      idxStr.allSatisfy(\.isNumber), totalStr.allSatisfy(\.isNumber),
      idxDash > beforeOf.startIndex
    else { return nil }
    return String(beforeOf[..<idxDash]).lowercased()
  }

  private static func mergeTwoProfiles(
    _ a: ModelProfileSettings,
    _ b: ModelProfileSettings
  ) -> ModelProfileSettings {
    let newer = a.updatedAt >= b.updatedAt ? a : b
    let older = a.updatedAt >= b.updatedAt ? b : a
    return ModelProfileSettings(
      engine: newer.engine,
      mmprojPath: newer.mmprojPath ?? older.mmprojPath,
      samplingPresetId: newer.samplingPresetId ?? older.samplingPresetId,
      updatedAt: max(newer.updatedAt, older.updatedAt)
    )
  }

  // `\` / `/` の表記揺れ・Windows 大文字小文字差・同一モデルの親ディレクトリ vs 分割シャード指定で
  // 二重登録された model_profiles を最新 updatedAt 優先で自動統合する。
  public static func normalizeModelProfiles(
    _ profiles: [String: ModelProfileSettings]
  ) -> [String: ModelProfileSettings] {
    var byLookupKey: [String: (canonicalKey: String, profile: ModelProfileSettings)] = [:]
    for (rawKey, profile) in profiles {
      let key = normalizePathKey(rawKey)
      guard !key.isEmpty else { continue }
      #if os(Windows)
        let lookup = key.lowercased()
      #else
        let lookup = key
      #endif
      if let existing = byLookupKey[lookup] {
        let preferredKey =
          profile.updatedAt >= existing.profile.updatedAt ? key : existing.canonicalKey
        byLookupKey[lookup] = (preferredKey, mergeTwoProfiles(profile, existing.profile))
      } else {
        byLookupKey[lookup] = (key, profile)
      }
    }

    // 同一親ディレクトリ配下に 1 組だけの分割シャードキーと親ディレクトリキーが並存する場合は
    // Studio モデルカードと一致する親ディレクトリキーへ統合する。
    struct ShardCandidate {
      let lookup: String
      let parentCanonical: String
      let parentLookup: String
      let stemPrefix: String
    }
    var shardCandidates: [ShardCandidate] = []
    for (lookup, item) in byLookupKey {
      guard let prefix = splitShardStemPrefix(of: item.canonicalKey),
        let parentCanonical = parentPathKey(of: item.canonicalKey),
        !parentCanonical.isEmpty, parentCanonical != item.canonicalKey
      else { continue }
      #if os(Windows)
        let parentLookup = parentCanonical.lowercased()
      #else
        let parentLookup = parentCanonical
      #endif
      shardCandidates.append(
        ShardCandidate(
          lookup: lookup,
          parentCanonical: parentCanonical,
          parentLookup: parentLookup,
          stemPrefix: prefix
        )
      )
    }

    var prefixesByParent: [String: Set<String>] = [:]
    for cand in shardCandidates {
      prefixesByParent[cand.parentLookup, default: []].insert(cand.stemPrefix)
    }

    for cand in shardCandidates {
      guard prefixesByParent[cand.parentLookup]?.count == 1,
        let parentEntry = byLookupKey[cand.parentLookup],
        let shardEntry = byLookupKey[cand.lookup]
      else { continue }
      byLookupKey[cand.parentLookup] = (
        parentEntry.canonicalKey,
        mergeTwoProfiles(parentEntry.profile, shardEntry.profile)
      )
      byLookupKey.removeValue(forKey: cand.lookup)
    }

    var merged: [String: ModelProfileSettings] = [:]
    for (_, item) in byLookupKey {
      merged[item.canonicalKey] = item.profile
    }
    return merged
  }

  public static func deduplicatePaths(_ paths: [String]) -> [String] {
    var seen: Set<String> = []
    var result: [String] = []
    for raw in paths {
      let normalized = normalizePathKey(raw)
      guard !normalized.isEmpty else { continue }
      #if os(Windows)
        let dedupKey = normalized.lowercased()
      #else
        let dedupKey = normalized
      #endif
      if seen.insert(dedupKey).inserted {
        result.append(normalized)
      }
    }
    return result
  }
}
public final class AppSettingsStore: Sendable {
  public let configURL: URL
  private let cached: LockedBox<AppSettings>

  public init(
    configURL: URL = AppSettings.defaultConfigURL(),
    extraModelsDirs: [String] = [],
    initialEngineOverrides: EngineLoadSettings? = nil
  ) {
    self.configURL = configURL
    var loaded: AppSettings
    if let data = try? Data(contentsOf: configURL),
      let decoded = try? JSONDecoder().decode(AppSettings.self, from: data)
    {
      loaded = decoded
    } else {
      loaded = AppSettings(modelsDirs: AppSettings.defaultModelsDirs(extraDirs: extraModelsDirs))
    }

    if !extraModelsDirs.isEmpty {
      let merged = AppSettings.deduplicatePaths(extraModelsDirs + loaded.modelsDirs)
      loaded.modelsDirs = merged
      if !merged.isEmpty,
        !FileManager.default.fileExists(atPath: loaded.downloadDir)
      {
        loaded.downloadDir = merged[0]
      }
    }
    if let overrides = initialEngineOverrides {
      loaded.engine = overrides
    }
    self.cached = LockedBox(loaded)
  }

  public func current() -> AppSettings {
    cached.read()
  }

  @discardableResult
  public func update(_ newSettings: AppSettings) throws -> AppSettings {
    try cached.withLock { current in
      let sanitized = try Self.sanitizeAndWrite(newSettings, to: configURL)
      current = sanitized
      return sanitized
    }
  }

  // 設定の読み取り・変更・ディスク保存を単一ロック内で原子的に実行し、
  // バックグラウンドモデル読込と UI 設定保存の競合によるロストアップデートを防ぐ。
  @discardableResult
  public func mutate(_ transform: (inout AppSettings) throws -> Void) throws -> AppSettings {
    try cached.withLock { current in
      var draft = current
      try transform(&draft)
      let sanitized = try Self.sanitizeAndWrite(draft, to: configURL)
      current = sanitized
      return sanitized
    }
  }

  private static func sanitizeAndWrite(
    _ newSettings: AppSettings,
    to configURL: URL
  ) throws -> AppSettings {
    try newSettings.engine.validateGPUSelection()
    var sanitized = newSettings
    sanitized.modelsDirs = AppSettings.deduplicatePaths(newSettings.modelsDirs)
    if sanitized.modelsDirs.isEmpty {
      sanitized.modelsDirs = [AppSettings.defaultUserModelsDir()]
    }
    let dlTrimmed = sanitized.downloadDir.trimmingCharacters(in: .whitespacesAndNewlines)
    sanitized.downloadDir =
      dlTrimmed.isEmpty
      ? (sanitized.modelsDirs.first ?? AppSettings.defaultUserModelsDir())
      : AppSettings.normalizePathKey(dlTrimmed)
    sanitized.modelProfiles = AppSettings.normalizeModelProfiles(newSettings.modelProfiles)
    sanitized.lastLoadedModelPath = newSettings.lastLoadedModelPath.map(
      AppSettings.normalizePathKey
    )
    sanitized.engine.kvPageSize = max(1, sanitized.engine.kvPageSize)
    sanitized.engine.draftTokens = max(1, sanitized.engine.draftTokens)
    sanitized.sampling.maxTokens = max(1, sanitized.sampling.maxTokens)
    sanitized.samplingPresets = newSettings.samplingPresets.compactMap { preset in
      let trimmedName = preset.name.trimmingCharacters(in: .whitespacesAndNewlines)
      guard !trimmedName.isEmpty else { return nil }
      var cleanedSampling = preset.sampling
      cleanedSampling.maxTokens = max(1, cleanedSampling.maxTokens)
      let trimmedId = preset.id.trimmingCharacters(in: .whitespacesAndNewlines)
      return SamplingPreset(
        id: trimmedId.isEmpty ? UUID().uuidString.lowercased() : trimmedId,
        name: trimmedName,
        sampling: cleanedSampling
      )
    }

    let encoder = JSONEncoder()
    if #available(macOS 10.15, *) {
      encoder.outputFormatting = [.prettyPrinted, .sortedKeys, .withoutEscapingSlashes]
    } else {
      encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
    }
    let data = try encoder.encode(sanitized)

    let dir = configURL.deletingLastPathComponent()
    try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
    try writeDataAtomicallyResilient(data, to: configURL)
    return sanitized
  }
}
internal func writeDataAtomicallyResilient(_ data: Data, to url: URL) throws {
  let maxAttempts = 5
  var lastError: (any Error)? = nil
  for attempt in 0..<maxAttempts {
    do {
      try data.write(to: url, options: [.atomic])
      return
    } catch {
      lastError = error
      #if os(Windows)
        Thread.sleep(forTimeInterval: Double(attempt + 1) * 0.004)
      #else
        break
      #endif
    }
  }
  #if os(Windows)
    do {
      try data.write(to: url, options: [])
      return
    } catch {
      lastError = error
    }
  #endif
  if let lastError {
    throw lastError
  }
}
