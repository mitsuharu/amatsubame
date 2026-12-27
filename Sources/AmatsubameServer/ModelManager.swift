import AmatsubameCore

import AmatsubameModel

import AmatsubameWeights

import Foundation

// MARK: - ローカルモデル一覧・動的セッション管理 DTO

#if canImport(Darwin)
  import Darwin
#elseif canImport(Glibc)
  import Glibc
#endif

// MARK: - 動的モデルセッション＆ダウンロードマネージャ

public struct LocalModelEntry: Sendable, Codable, Equatable {
  public let id: String
  public let name: String
  public let path: String
  public let format: String
  public let fileCount: Int
  public let totalBytes: UInt64
  public let quantHint: String?
  public let architecture: String?
  public let isSupported: Bool
  public let isLoaded: Bool
  public let hasVision: Bool
  public let mmprojPath: String?

  enum CodingKeys: String, CodingKey {
    case id
    case name
    case path
    case format
    case fileCount = "file_count"
    case totalBytes = "total_bytes"
    case quantHint = "quant_hint"
    case architecture
    case isSupported = "is_supported"
    case isLoaded = "is_loaded"
    case hasVision = "has_vision"
    case mmprojPath = "mmproj_path"
  }

  public init(
    id: String,
    name: String,
    path: String,
    format: String,
    fileCount: Int,
    totalBytes: UInt64,
    quantHint: String? = nil,
    architecture: String? = nil,
    isSupported: Bool = true,
    isLoaded: Bool = false,
    hasVision: Bool = false,
    mmprojPath: String? = nil
  ) {
    self.id = id
    self.name = name
    self.path = path
    self.format = format
    self.fileCount = fileCount
    self.totalBytes = totalBytes
    self.quantHint = quantHint
    self.architecture = architecture
    self.isSupported = isSupported
    self.isLoaded = isLoaded
    self.hasVision = hasVision
    self.mmprojPath = mmprojPath
  }

  public init(from decoder: any Decoder) throws {
    let c = try decoder.container(keyedBy: CodingKeys.self)
    self.id = try c.decode(String.self, forKey: .id)
    self.name = try c.decode(String.self, forKey: .name)
    self.path = try c.decode(String.self, forKey: .path)
    self.format = try c.decode(String.self, forKey: .format)
    self.fileCount = try c.decode(Int.self, forKey: .fileCount)
    self.totalBytes = try c.decode(UInt64.self, forKey: .totalBytes)
    self.quantHint = try c.decodeIfPresent(String.self, forKey: .quantHint)
    self.architecture = try c.decodeIfPresent(String.self, forKey: .architecture)
    self.isSupported = try c.decodeIfPresent(Bool.self, forKey: .isSupported) ?? true
    self.isLoaded = try c.decodeIfPresent(Bool.self, forKey: .isLoaded) ?? false
    self.hasVision = try c.decodeIfPresent(Bool.self, forKey: .hasVision) ?? false
    self.mmprojPath = try c.decodeIfPresent(String.self, forKey: .mmprojPath)
  }
}
public struct ModelLoadRequest: Sendable, Codable, Equatable {
  public let path: String
  public let modelName: String?
  public let plePath: String?
  public let mmprojPath: String?
  public let configPath: String?
  public let engine: EngineLoadSettings?

  enum CodingKeys: String, CodingKey {
    case path
    case modelName = "model_name"
    case plePath = "ple_path"
    case mmprojPath = "mmproj_path"
    case configPath = "config_path"
    case engine
  }

  public init(
    path: String,
    modelName: String? = nil,
    plePath: String? = nil,
    mmprojPath: String? = nil,
    configPath: String? = nil,
    engine: EngineLoadSettings? = nil
  ) {
    self.path = path
    self.modelName = modelName
    self.plePath = plePath
    self.mmprojPath = mmprojPath
    self.configPath = configPath
    self.engine = engine
  }
}
public struct ModelSessionState: Sendable, Codable, Equatable {
  public let status: String
  public let loadedModelId: String?
  public let loadedModelPath: String?
  public let backend: String
  public let supportsVision: Bool
  public let loadingMessage: String?
  public let loadingProgress: Double?
  public let lastError: String?
  public let activeSettings: EngineLoadSettings
  public let serverHost: String
  public let serverPort: UInt16
  public let lanAddresses: [String]

  enum CodingKeys: String, CodingKey {
    case status
    case loadedModelId = "loaded_model_id"
    case loadedModelPath = "loaded_model_path"
    case backend
    case supportsVision = "supports_vision"
    case loadingMessage = "loading_message"
    case loadingProgress = "loading_progress"
    case lastError = "last_error"
    case activeSettings = "active_settings"
    case serverHost = "server_host"
    case serverPort = "server_port"
    case lanAddresses = "lan_addresses"
  }

  public init(
    status: String,
    loadedModelId: String?,
    loadedModelPath: String?,
    backend: String,
    supportsVision: Bool = false,
    loadingMessage: String?,
    loadingProgress: Double? = nil,
    lastError: String?,
    activeSettings: EngineLoadSettings,
    serverHost: String,
    serverPort: UInt16,
    lanAddresses: [String]
  ) {
    self.status = status
    self.loadedModelId = loadedModelId
    self.loadedModelPath = loadedModelPath
    self.backend = backend
    self.supportsVision = supportsVision
    self.loadingMessage = loadingMessage
    self.loadingProgress = loadingProgress
    self.lastError = lastError
    self.activeSettings = activeSettings
    self.serverHost = serverHost
    self.serverPort = serverPort
    self.lanAddresses = lanAddresses
  }
}
public enum ModelSessionError: Error, Sendable, Equatable, CustomStringConvertible {
  case noModelLoaded
  case alreadyLoading
  case modelNotFound(String)
  case loaderUnavailable

  public var description: String {
    switch self {
    case .noModelLoaded:
      return "No model is currently loaded. Open the Studio UI (/) or POST /api/models/load first."
    case .alreadyLoading:
      return "Another model load operation is already in progress."
    case .modelNotFound(let path):
      return "Model path does not exist: '\(path)'."
    case .loaderUnavailable:
      return "Dynamic model loader is not configured on this server."
    }
  }
}
public final class ModelSessionManager: ChatInferenceBackend, @unchecked Sendable {
  public typealias LoadProgressHandler = @Sendable (_ progress: Double, _ message: String) -> Void
  public typealias BackendLoader =
    @Sendable (_ request: ModelLoadRequest, _ settings: EngineLoadSettings) throws ->
    any ChatInferenceBackend
  public typealias ProgressBackendLoader =
    @Sendable (
      _ request: ModelLoadRequest,
      _ settings: EngineLoadSettings,
      _ reportProgress: @escaping LoadProgressHandler
    ) throws -> any ChatInferenceBackend

  public let settingsStore: AppSettingsStore
  public let hfTransport: any HuggingFaceTransport

  private let loader: ProgressBackendLoader?
  private let stateLock = NSLock()
  private let downloadLock = NSLock()

  private var activeBackend: (any ChatInferenceBackend)?
  private var loadedModelPath: String?
  private var status: String = "idle"
  private var loadingMessage: String?
  private var loadingProgress: Double?
  private var lastError: String?
  private var activeEngineSettings: EngineLoadSettings
  private var serverHost: String
  private var serverPort: UInt16

  private final class ActiveDownload: @unchecked Sendable {
    var snapshot: DownloadTaskSnapshot
    var cancelled = false
    let startTime = ProcessInfo.processInfo.systemUptime

    init(snapshot: DownloadTaskSnapshot) {
      self.snapshot = snapshot
    }
  }
  private var downloads: [String: ActiveDownload] = [:]
  private var downloadOrder: [String] = []

  public init(
    initialBackend: (any ChatInferenceBackend)? = nil,
    initialModelPath: String? = nil,
    settingsStore: AppSettingsStore = AppSettingsStore(),
    hfTransport: any HuggingFaceTransport = DefaultHuggingFaceTransport(),
    serverHost: String = "127.0.0.1",
    serverPort: UInt16 = 8080,
    loader: BackendLoader? = nil,
    progressLoader: ProgressBackendLoader? = nil
  ) {
    self.settingsStore = settingsStore
    self.hfTransport = hfTransport
    if let progressLoader {
      self.loader = progressLoader
    } else if let loader {
      self.loader = { req, eng, _ in try loader(req, eng) }
    } else {
      self.loader = nil
    }
    self.activeBackend = initialBackend
    self.loadedModelPath = initialModelPath.map(Self.canonicalProfilePath(for:))
    self.status = initialBackend == nil ? "idle" : "ready"
    self.activeEngineSettings = settingsStore.current().engine
    self.serverHost = serverHost
    self.serverPort = serverPort
  }

  public func setServerBinding(host: String, port: UInt16) {
    stateLock.lock()
    serverHost = host
    serverPort = port
    stateLock.unlock()
  }

  // MARK: - ChatInferenceBackend 準拠

  public var modelId: String {
    stateLock.lock()
    defer { stateLock.unlock() }
    return activeBackend?.modelId ?? ""
  }

  public var backendDescription: String {
    stateLock.lock()
    defer { stateLock.unlock() }
    return activeBackend?.backendDescription ?? "standby"
  }

  public var hasLoadedModel: Bool {
    stateLock.lock()
    defer { stateLock.unlock() }
    return activeBackend != nil
  }

  public var supportsVision: Bool {
    stateLock.lock()
    defer { stateLock.unlock() }
    return activeBackend?.supportsVision ?? false
  }

  public func validateChatRequest(_ request: ChatCompletionRequest) throws {
    stateLock.lock()
    let backend = activeBackend
    stateLock.unlock()
    guard let backend else {
      throw ModelSessionError.noModelLoaded
    }
    try backend.validateChatRequest(request)
  }

  public func streamChatCompletion(
    request: ChatCompletionRequest,
    onEvent: (GenerationEvent) throws -> Bool
  ) throws -> GenerationSummary {
    try streamChatCompletion(request: request, cancellationToken: nil, onEvent: onEvent)
  }

  public func streamChatCompletion(
    request: ChatCompletionRequest,
    cancellationToken: InferenceCancellationToken?,
    onEvent: (GenerationEvent) throws -> Bool
  ) throws -> GenerationSummary {
    stateLock.lock()
    let backend = activeBackend
    stateLock.unlock()
    guard let backend else {
      throw ModelSessionError.noModelLoaded
    }
    return try backend.streamChatCompletion(
      request: request,
      cancellationToken: cancellationToken,
      onEvent: onEvent
    )
  }

  public func metricsSnapshot() -> ServerMetricsSnapshot {
    stateLock.lock()
    let backend = activeBackend
    let kvPrec = activeEngineSettings.kvPrecision
    stateLock.unlock()
    if let backend {
      return backend.metricsSnapshot()
    }
    return ServerMetricsSnapshot(
      model: "",
      backend: "standby",
      kernelTier: "standby",
      kvPrecision: kvPrec
    )
  }

  // MARK: - セッション状態・動的 Load / Unload

  public func sessionState() -> ModelSessionState {
    stateLock.lock()
    let st = status
    let mId = activeBackend?.modelId
    let mPath = loadedModelPath
    let bDesc = activeBackend?.backendDescription ?? "standby"
    let hasVision = activeBackend?.supportsVision ?? false
    let lMsg = loadingMessage
    let lProg = loadingProgress
    let err = lastError
    let eng = activeEngineSettings
    let host = serverHost
    let port = serverPort
    stateLock.unlock()

    return ModelSessionState(
      status: st,
      loadedModelId: mId,
      loadedModelPath: mPath,
      backend: bDesc,
      supportsVision: hasVision,
      loadingMessage: lMsg,
      loadingProgress: lProg,
      lastError: err,
      activeSettings: eng,
      serverHost: host,
      serverPort: port,
      lanAddresses: Self.discoverLANIPv4Addresses()
    )
  }

  @discardableResult
  public func unloadModel() -> ModelSessionState {
    stateLock.lock()
    activeBackend = nil
    loadedModelPath = nil
    status = "idle"
    loadingMessage = nil
    loadingProgress = nil
    lastError = nil
    stateLock.unlock()
    return sessionState()
  }

  // モデル読み込みを開始する。asyncLoad == true の場合はバックグラウンドスレッドで実行し、
  // UI や他エンドポイントをブロックしない。
  @discardableResult
  public func loadModel(request: ModelLoadRequest, asyncLoad: Bool = true) throws
    -> ModelSessionState
  {
    guard let loader else {
      throw ModelSessionError.loaderUnavailable
    }
    let expandedPath = (request.path as NSString).expandingTildeInPath
    guard FileManager.default.fileExists(atPath: expandedPath) else {
      throw ModelSessionError.modelNotFound(expandedPath)
    }

    let canonicalModelPath = Self.canonicalProfilePath(for: expandedPath)
    let exactNormalizedPath = AppSettings.normalizePathKey(
      URL(fileURLWithPath: expandedPath).standardizedFileURL.path
    )
    let currentSettings = settingsStore.current()
    let savedProfile = Self.lookupSavedProfile(
      canonicalKey: canonicalModelPath,
      exactKey: exactNormalizedPath,
      in: currentSettings.modelProfiles
    )
    let resolvedSettings = request.engine ?? savedProfile?.engine ?? currentSettings.engine
    let resolvedMMProjPath = request.mmprojPath ?? savedProfile?.mmprojPath
    // 不正な選択のために稼働中のモデルを破棄しない。
    try resolvedSettings.validateGPUSelection()
    let normalizedReq = ModelLoadRequest(
      path: expandedPath,
      modelName: request.modelName,
      plePath: request.plePath,
      mmprojPath: resolvedMMProjPath,
      configPath: request.configPath,
      engine: resolvedSettings
    )

    stateLock.lock()
    if status == "loading" {
      stateLock.unlock()
      throw ModelSessionError.alreadyLoading
    }
    // 12 GB VRAM などの GPU で新モデル読み込み前に旧モデルの VRAM スラブを確実に解放する。
    activeBackend = nil
    loadedModelPath = nil
    status = "loading"
    loadingMessage =
      "Loading \(URL(fileURLWithPath: expandedPath).lastPathComponent) (\(resolvedSettings.backend))..."
    loadingProgress = 0.02
    lastError = nil
    activeEngineSettings = resolvedSettings
    stateLock.unlock()

    let work: @Sendable () -> Void = { [weak self] in
      guard let self else { return }
      do {
        let modelLeaf = URL(fileURLWithPath: expandedPath).lastPathComponent
        let progressCallback: LoadProgressHandler = { [weak self] frac, detail in
          guard let self else { return }
          let clamped = min(0.99, max(0.0, frac))
          self.stateLock.lock()
          if self.status == "loading" {
            self.loadingProgress = clamped
            self.loadingMessage = "Loading \(modelLeaf): \(detail)"
          }
          self.stateLock.unlock()
        }
        let newBackend = try loader(normalizedReq, resolvedSettings, progressCallback)
        self.stateLock.lock()
        self.activeBackend = newBackend
        self.loadedModelPath = canonicalModelPath
        self.status = "ready"
        self.loadingMessage = nil
        self.loadingProgress = nil
        self.lastError = nil
        self.activeEngineSettings = resolvedSettings
        self.stateLock.unlock()

        _ = try? self.settingsStore.mutate { updated in
          updated.engine = resolvedSettings
          updated.lastLoadedModelPath = canonicalModelPath
          let priorPreset =
            Self.lookupSavedProfile(
              canonicalKey: canonicalModelPath,
              exactKey: exactNormalizedPath,
              in: updated.modelProfiles
            )?.samplingPresetId
          updated.modelProfiles[canonicalModelPath] = ModelProfileSettings(
            engine: resolvedSettings,
            mmprojPath: resolvedMMProjPath,
            samplingPresetId: priorPreset
          )
          if exactNormalizedPath != canonicalModelPath {
            updated.modelProfiles.removeValue(forKey: exactNormalizedPath)
          }
        }
      } catch {
        self.stateLock.lock()
        self.activeBackend = nil
        self.loadedModelPath = nil
        self.status = "error"
        self.loadingMessage = nil
        self.loadingProgress = nil
        self.lastError = "\(error)"
        self.stateLock.unlock()
      }
    }

    if asyncLoad {
      Thread.detachNewThread(work)
    } else {
      work()
    }
    return sessionState()
  }

  // MARK: - ローカルモデル探索

  // 専用サブフォルダ内の分割シャード指定（`.../UD-Q4_K_M/Model-00001-of-00002.gguf`）を
  // Studio モデルカードと一致する親ディレクトリパスへ正規化する（同フォルダに複数モデルがある場合はファイルパスを維持）。
  public static func canonicalProfilePath(for rawPath: String) -> String {
    let url = URL(fileURLWithPath: (rawPath as NSString).expandingTildeInPath).standardizedFileURL
    let normalized = AppSettings.normalizePathKey(url.path)
    guard AppSettings.isSplitShardGGUFPath(normalized) else {
      return normalized
    }
    let parentURL = url.deletingLastPathComponent().standardizedFileURL
    if countDistinctMainGGUFGroups(in: parentURL) == 1 {
      return AppSettings.normalizePathKey(parentURL.path)
    }
    return normalized
  }

  private static func countDistinctMainGGUFGroups(in dirURL: URL) -> Int {
    guard
      let entries = try? FileManager.default.contentsOfDirectory(
        at: dirURL,
        includingPropertiesForKeys: nil
      )
    else { return 0 }
    let mainFiles = entries.filter { entry in
      let ext = entry.pathExtension.lowercased()
      guard ext == "gguf" || ext == "gguf_file" else { return false }
      let low = entry.lastPathComponent.lowercased()
      return !low.contains("mmproj") && !low.contains("engram") && !low.hasPrefix("ple")
    }.sorted { $0.lastPathComponent < $1.lastPathComponent }
    guard !mainFiles.isEmpty else { return 0 }
    var visited: Set<String> = []
    var groups = 0
    for file in mainFiles {
      let key = file.standardizedFileURL.path
      if visited.contains(key) { continue }
      let resolved = GGUFWeightStore.inspectSplitShards(for: file).resolved
      for member in resolved {
        visited.insert(member.standardizedFileURL.path)
      }
      groups += 1
    }
    return groups
  }

  private static func lookupSavedProfile(
    canonicalKey: String,
    exactKey: String,
    in profiles: [String: ModelProfileSettings]
  ) -> ModelProfileSettings? {
    var candidates: [ModelProfileSettings] = []
    var keysToCheck = [canonicalKey, exactKey]
    if AppSettings.isSplitShardGGUFPath(exactKey),
      let parent = AppSettings.parentPathKey(of: exactKey),
      !parent.isEmpty
    {
      keysToCheck.append(parent)
    }
    for target in keysToCheck {
      if let direct = profiles[target] {
        candidates.append(direct)
        continue
      }
      #if os(Windows)
        let low = target.lowercased()
        for (k, v) in profiles where k.lowercased() == low {
          candidates.append(v)
        }
      #endif
    }
    return candidates.max(by: { $0.updatedAt < $1.updatedAt })
  }

  // 分割シャードファイル指定（`*-00001-of-00002.gguf`）から見やすいモデル表示名を得る。
  public static func displayModelName(for path: String) -> String {
    let url = URL(fileURLWithPath: path)
    let ext = url.pathExtension.lowercased()
    guard ext == "gguf" || ext == "gguf_file" else {
      return url.lastPathComponent
    }
    let stem = url.deletingPathExtension().lastPathComponent
    if let ofRange = stem.range(of: "-of-", options: .backwards) {
      let totalStr = stem[ofRange.upperBound...]
      let beforeOf = stem[..<ofRange.lowerBound]
      if let idxDash = beforeOf.lastIndex(of: "-") {
        let idxStr = beforeOf[beforeOf.index(after: idxDash)...]
        if idxStr.count >= 4, totalStr.count >= 4,
          idxStr.allSatisfy(\.isNumber), totalStr.allSatisfy(\.isNumber)
        {
          let prefix = String(beforeOf[..<idxDash])
          if !prefix.isEmpty { return prefix }
        }
      }
    }
    return stem
  }

  public func scanLocalModels() -> [LocalModelEntry] {
    let settings = settingsStore.current()
    stateLock.lock()
    let rawLoadedPath = loadedModelPath
    stateLock.unlock()

    let currentLoadedPath = rawLoadedPath.map {
      AppSettings.normalizePathKey(URL(fileURLWithPath: $0).standardizedFileURL.path)
    }
    let currentLoadedURL = currentLoadedPath.map { URL(fileURLWithPath: $0) }
    let currentLoadedIsGGUFFile: Bool = {
      guard let ext = currentLoadedURL?.pathExtension.lowercased() else { return false }
      return ext == "gguf" || ext == "gguf_file"
    }()
    let currentLoadedParentDir: String? =
      currentLoadedIsGGUFFile
      ? currentLoadedURL.map {
        AppSettings.normalizePathKey($0.deletingLastPathComponent().standardizedFileURL.path)
      }
      : nil
    let currentLoadedShards: Set<String> = {
      guard currentLoadedIsGGUFFile, let url = currentLoadedURL else { return [] }
      return Set(
        GGUFWeightStore.resolveSplitShardURLs(for: url).map {
          AppSettings.normalizePathKey($0.standardizedFileURL.path)
        }
      )
    }()

    var entries: [LocalModelEntry] = []
    var seenPaths: Set<String> = []
    var fileEntryIndexByParentDir: [String: Int] = [:]
    var loadedMatched = false
    let fm = FileManager.default

    func addEntry(_ entry: LocalModelEntry) {
      let url = URL(fileURLWithPath: entry.path).standardizedFileURL
      let canonical = AppSettings.normalizePathKey(url.path)
      guard seenPaths.insert(canonical).inserted else { return }
      let ext = url.pathExtension.lowercased()
      let isGGUFFile = (ext == "gguf" || ext == "gguf_file")
      if isGGUFFile {
        let parentKey = AppSettings.normalizePathKey(
          url.deletingLastPathComponent().standardizedFileURL.path
        )
        // 親ディレクトリが既にモデルカードとして登録済みなら重複追加しない。
        if seenPaths.contains(parentKey) {
          if entry.isLoaded { loadedMatched = true }
          return
        }
        fileEntryIndexByParentDir[parentKey] = entries.count
      } else if let prevIdx = fileEntryIndexByParentDir[canonical] {
        // 先に同ディレクトリ直下のシャードファイルが登録されていた場合はディレクトリ版へ統合する。
        let mergedLoaded = entries[prevIdx].isLoaded || entry.isLoaded
        if mergedLoaded { loadedMatched = true }
        entries[prevIdx] = LocalModelEntry(
          id: entry.id,
          name: entry.name,
          path: entry.path,
          format: entry.format,
          fileCount: entry.fileCount,
          totalBytes: entry.totalBytes,
          quantHint: entry.quantHint,
          architecture: entry.architecture,
          isSupported: entry.isSupported,
          isLoaded: mergedLoaded,
          hasVision: entry.hasVision || entries[prevIdx].hasVision,
          mmprojPath: entry.mmprojPath ?? entries[prevIdx].mmprojPath
        )
        return
      }
      if entry.isLoaded { loadedMatched = true }
      entries.append(entry)
    }

    func inspectDirectory(_ dirURL: URL, depth: Int) {
      guard depth <= 2 else { return }
      guard
        let children = try? fm.contentsOfDirectory(
          at: dirURL,
          includingPropertiesForKeys: [.isDirectoryKey, .fileSizeKey],
          options: [.skipsHiddenFiles]
        )
      else {
        return
      }

      var ggufFiles: [URL] = []
      var safetensorsFiles: [URL] = []
      var hasConfigJSON = false
      var subdirs: [URL] = []

      for child in children {
        var isDir: ObjCBool = false
        guard fm.fileExists(atPath: child.path, isDirectory: &isDir) else { continue }
        if isDir.boolValue {
          subdirs.append(child)
        } else {
          let ext = child.pathExtension.lowercased()
          if ext == "gguf" {
            ggufFiles.append(child)
          } else if ext == "safetensors" {
            safetensorsFiles.append(child)
          } else if child.lastPathComponent == "config.json" {
            hasConfigJSON = true
          }
        }
      }

      let mainGGUFs = ggufFiles.filter {
        !$0.lastPathComponent.lowercased().contains("mmproj")
      }.sorted { $0.lastPathComponent < $1.lastPathComponent }
      let singleGroupInSubdir: Bool = {
        guard depth > 0, !mainGGUFs.isEmpty else { return false }
        var visited: Set<String> = []
        var groups = 0
        for file in mainGGUFs {
          let low = file.lastPathComponent.lowercased()
          if low.contains("engram") || low.hasPrefix("ple") { continue }
          let p = file.standardizedFileURL.path
          if visited.contains(p) { continue }
          for member in GGUFWeightStore.inspectSplitShards(for: file).resolved {
            visited.insert(member.standardizedFileURL.path)
          }
          groups += 1
        }
        return groups <= 1
      }()

      if singleGroupInSubdir {
        let total = mainGGUFs.reduce(UInt64(0)) { acc, file in
          acc + Self.fileSize(at: file)
        }
        let canonical = AppSettings.normalizePathKey(dirURL.standardizedFileURL.path)
        let name = dirURL.lastPathComponent
        let arch = Self.peekGGUFArchitecture(at: mainGGUFs[0])
        let splitCheck = GGUFWeightStore.inspectSplitShards(for: mainGGUFs[0])
        let hasMissingShards = !splitCheck.missing.isEmpty
        let effectiveArch =
          hasMissingShards
          ? "incomplete-shards (missing \(splitCheck.missing.count)/\(splitCheck.expectedTotal))"
          : arch
        let mmprojURL = Qwen4VisionEncoder.discoverMMProjURL(near: dirURL)
        let isLoadedMatch =
          canonical == currentLoadedPath
          || (currentLoadedIsGGUFFile && canonical == currentLoadedParentDir)
        addEntry(
          LocalModelEntry(
            id: canonical,
            name: name,
            path: canonical,
            format: "gguf",
            fileCount: mainGGUFs.count,
            totalBytes: total,
            quantHint: Self.extractQuantHint(from: name)
              ?? Self.extractQuantHint(from: mainGGUFs[0].lastPathComponent),
            architecture: effectiveArch,
            isSupported: !hasMissingShards && Self.isSupportedArchitecture(arch),
            isLoaded: isLoadedMatch,
            hasVision: mmprojURL != nil,
            mmprojPath: mmprojURL?.path
          )
        )
        return
      } else if !mainGGUFs.isEmpty {
        // ルート直下または同一サブフォルダ内に複数の独立 GGUF モデルが混在する場合（分割シャードはモデル単位で統合）
        var visitedSplitFiles: Set<String> = []
        for file in ggufFiles.sorted(by: { $0.lastPathComponent < $1.lastPathComponent }) {
          if file.lastPathComponent.lowercased().contains("mmproj") { continue }
          let canonical = file.standardizedFileURL.path
          if visitedSplitFiles.contains(canonical) { continue }
          let inspection = GGUFWeightStore.inspectSplitShards(for: file)
          let shards = inspection.resolved
          let hasMissingShards = !inspection.missing.isEmpty
          for shard in shards {
            visitedSplitFiles.insert(shard.standardizedFileURL.path)
          }
          let primary = shards.first ?? file
          let primaryCanonical = AppSettings.normalizePathKey(primary.standardizedFileURL.path)
          let name = Self.displayModelName(for: primary.path)
          let total = shards.reduce(UInt64(0)) { acc, s in acc + Self.fileSize(at: s) }
          let arch = Self.peekGGUFArchitecture(at: primary)
          let effectiveArch =
            hasMissingShards
            ? "incomplete-shards (missing \(inspection.missing.count)/\(inspection.expectedTotal))"
            : arch
          let mmprojURL = Qwen4VisionEncoder.discoverMMProjURL(near: primary)
          let isLoadedMatch =
            primaryCanonical == currentLoadedPath
            || currentLoadedShards.contains(primaryCanonical)
          addEntry(
            LocalModelEntry(
              id: primaryCanonical,
              name: name,
              path: primaryCanonical,
              format: "gguf",
              fileCount: shards.count,
              totalBytes: total,
              quantHint: Self.extractQuantHint(from: name),
              architecture: effectiveArch,
              isSupported: !hasMissingShards && Self.isSupportedArchitecture(arch),
              isLoaded: isLoadedMatch,
              hasVision: mmprojURL != nil,
              mmprojPath: mmprojURL?.path
            )
          )
        }
      }

      if hasConfigJSON && !safetensorsFiles.isEmpty && depth > 0 {
        let total = safetensorsFiles.reduce(UInt64(0)) { acc, file in
          acc + Self.fileSize(at: file)
        }
        let canonical = AppSettings.normalizePathKey(dirURL.standardizedFileURL.path)
        let name = dirURL.lastPathComponent
        let arch = Self.peekConfigArchitecture(at: dirURL.appendingPathComponent("config.json"))
        let mmprojURL = Qwen4VisionEncoder.discoverMMProjURL(near: dirURL)
        addEntry(
          LocalModelEntry(
            id: canonical,
            name: name,
            path: canonical,
            format: "safetensors",
            fileCount: safetensorsFiles.count,
            totalBytes: total,
            quantHint: Self.extractQuantHint(from: name),
            architecture: arch,
            isSupported: Self.isSupportedArchitecture(arch),
            isLoaded: canonical == currentLoadedPath,
            hasVision: mmprojURL != nil,
            mmprojPath: mmprojURL?.path
          )
        )
        return
      }

      for sub in subdirs.sorted(by: { $0.lastPathComponent < $1.lastPathComponent }) {
        inspectDirectory(sub, depth: depth + 1)
      }
    }

    for dirPath in settings.modelsDirs {
      let url = URL(fileURLWithPath: dirPath)
      var isDir: ObjCBool = false
      if fm.fileExists(atPath: url.path, isDirectory: &isDir), isDir.boolValue {
        inspectDirectory(url, depth: 0)
      }
    }

    // ロード済みモデルが探索ディレクトリ外にあっても一覧に表示する。
    // シャードファイル起動時に親ディレクトリカードと既に紐付いた場合は重複追加しない。
    if let loadedPath = currentLoadedPath, !loadedMatched, !seenPaths.contains(loadedPath) {
      let loadedURL = URL(fileURLWithPath: loadedPath)
      let displayName = Self.displayModelName(for: loadedPath)
      let shards =
        currentLoadedIsGGUFFile
        ? GGUFWeightStore.resolveSplitShardURLs(for: loadedURL)
        : [loadedURL]
      let total = shards.reduce(UInt64(0)) { acc, s in acc + Self.fileSize(at: s) }
      addEntry(
        LocalModelEntry(
          id: loadedPath,
          name: displayName,
          path: loadedPath,
          format: currentLoadedIsGGUFFile ? "gguf" : "directory",
          fileCount: shards.count,
          totalBytes: total,
          quantHint: Self.extractQuantHint(from: displayName),
          isLoaded: true
        )
      )
    }

    return entries.sorted { lhs, rhs in
      if lhs.isLoaded != rhs.isLoaded { return lhs.isLoaded }
      if lhs.isSupported != rhs.isSupported { return lhs.isSupported }
      let lhsQwen = lhs.name.lowercased().contains("qwen4")
      let rhsQwen = rhs.name.lowercased().contains("qwen4")
      if lhsQwen != rhsQwen { return lhsQwen }
      return lhs.name.localizedCaseInsensitiveCompare(rhs.name) == .orderedAscending
    }
  }

  // MARK: - Hugging Face 検索・ファイル一覧・バックグラウンドダウンロード

  public func searchHuggingFace(query: String, limit: Int = 12) throws -> [HuggingFaceRepoSummary] {
    try hfTransport.searchGGUFModels(query: query, limit: limit)
  }

  public func listHuggingFaceFiles(repoId: String) throws -> HuggingFaceRepoFilesResponse {
    let entries = try hfTransport.listGGUFFiles(repoId: repoId)
    let groups = HuggingFacePathHelper.groupFiles(entries)
    return HuggingFaceRepoFilesResponse(repoId: repoId, groups: groups, files: entries)
  }

  public func listDownloads() -> [DownloadTaskSnapshot] {
    downloadLock.lock()
    defer { downloadLock.unlock() }
    return downloadOrder.reversed().compactMap { downloads[$0]?.snapshot }
  }

  @discardableResult
  public func cancelDownload(id: String) -> DownloadTaskSnapshot? {
    downloadLock.lock()
    defer { downloadLock.unlock() }
    guard let task = downloads[id] else { return nil }
    task.cancelled = true
    if task.snapshot.status == "queued" || task.snapshot.status == "downloading" {
      task.snapshot = DownloadTaskSnapshot(
        id: task.snapshot.id,
        repoId: task.snapshot.repoId,
        files: task.snapshot.files,
        destinationDir: task.snapshot.destinationDir,
        status: "cancelled",
        bytesDownloaded: task.snapshot.bytesDownloaded,
        totalBytes: task.snapshot.totalBytes,
        speedBytesPerSec: 0,
        currentFile: task.snapshot.currentFile,
        completedFiles: task.snapshot.completedFiles,
        totalFiles: task.snapshot.totalFiles,
        errorMessage: "Cancelled by user."
      )
    }
    return task.snapshot
  }

  public func startDownload(request: ModelDownloadRequest, asyncDownload: Bool = true) throws
    -> DownloadTaskSnapshot
  {
    guard HuggingFacePathHelper.isValidRepoId(request.repoId) else {
      throw ModelDownloadError.invalidRepoId(request.repoId)
    }
    guard !request.files.isEmpty else {
      throw ModelDownloadError.emptyFileList
    }
    for file in request.files {
      guard HuggingFacePathHelper.isSafeRelativePath(file) else {
        throw ModelDownloadError.unsafePath(file)
      }
    }

    let settings = settingsStore.current()
    let baseDirPath =
      request.destinationDir.flatMap {
        let t = $0.trimmingCharacters(in: .whitespacesAndNewlines)
        return t.isEmpty ? nil : (t as NSString).expandingTildeInPath
      } ?? settings.downloadDir

    let defaultFolder: String = {
      let repoLeaf = request.repoId.split(separator: "/").last.map(String.init) ?? "model"
      if let first = request.files.first {
        let group = HuggingFacePathHelper.inferGroupName(for: first)
        if group.lowercased().contains(repoLeaf.lowercased()) {
          return group
        }
        return "\(repoLeaf)-\(group)"
      }
      return repoLeaf
    }()
    let folderName =
      request.folderName.flatMap {
        let t = $0.trimmingCharacters(in: .whitespacesAndNewlines)
        return t.isEmpty ? nil : t
      } ?? defaultFolder

    guard HuggingFacePathHelper.isSafeFolderName(folderName) else {
      throw ModelDownloadError.unsafePath(folderName)
    }

    let destURL = URL(fileURLWithPath: baseDirPath).appendingPathComponent(folderName)
    let taskId = "dl-\(UUID().uuidString.prefix(8).lowercased())"
    let initial = DownloadTaskSnapshot(
      id: taskId,
      repoId: request.repoId,
      files: request.files,
      destinationDir: destURL.path,
      status: "queued",
      bytesDownloaded: 0,
      totalBytes: 0,
      speedBytesPerSec: 0,
      currentFile: request.files.first,
      completedFiles: 0,
      totalFiles: request.files.count,
      errorMessage: nil
    )

    let active = ActiveDownload(snapshot: initial)
    downloadLock.lock()
    downloads[taskId] = active
    downloadOrder.append(taskId)
    downloadLock.unlock()

    let worker: @Sendable () -> Void = { [weak self] in
      guard let self else { return }
      self.runDownloadJob(
        taskId: taskId,
        request: request,
        destURL: destURL
      )
    }

    if asyncDownload {
      Thread.detachNewThread(worker)
    } else {
      worker()
    }
    return initial
  }

  private func runDownloadJob(
    taskId: String,
    request: ModelDownloadRequest,
    destURL: URL
  ) {
    // 事前にファイル合計サイズを取得できる場合は進捗バーの分母に設定する。
    let knownSizes: [String: UInt64] = {
      guard let listed = try? hfTransport.listGGUFFiles(repoId: request.repoId) else { return [:] }
      var map: [String: UInt64] = [:]
      for entry in listed { map[entry.path] = entry.sizeBytes }
      return map
    }()
    let knownTotalBytes: UInt64 = request.files.reduce(0) { $0 + (knownSizes[$1] ?? 0) }
    var completedBytesBeforeCurrentFile: UInt64 = 0
    var completedFileCount = 0

    updateDownload(taskId: taskId) { active in
      active.snapshot = DownloadTaskSnapshot(
        id: taskId,
        repoId: request.repoId,
        files: request.files,
        destinationDir: destURL.path,
        status: "downloading",
        bytesDownloaded: 0,
        totalBytes: knownTotalBytes,
        speedBytesPerSec: 0,
        currentFile: request.files.first,
        completedFiles: 0,
        totalFiles: request.files.count,
        errorMessage: nil
      )
    }

    do {
      try FileManager.default.createDirectory(at: destURL, withIntermediateDirectories: true)

      for remotePath in request.files {
        if isDownloadCancelled(taskId: taskId) {
          throw ModelDownloadError.cancelled
        }
        let leafName = URL(fileURLWithPath: remotePath).lastPathComponent
        let targetFileURL = destURL.appendingPathComponent(leafName)
        let priorBytes = completedBytesBeforeCurrentFile
        let priorCompleted = completedFileCount

        try hfTransport.downloadFile(
          repoId: request.repoId,
          remotePath: remotePath,
          to: targetFileURL,
          token: request.token,
          shouldCancel: { [weak self] in
            self?.isDownloadCancelled(taskId: taskId) ?? true
          },
          onProgress: { [weak self] fileDownloaded, fileExpected in
            guard let self else { return }
            self.updateDownload(taskId: taskId) { active in
              let totalDownloaded = priorBytes + fileDownloaded
              let computedTotal = max(knownTotalBytes, priorBytes + fileExpected, totalDownloaded)
              let elapsed = max(0.05, ProcessInfo.processInfo.systemUptime - active.startTime)
              let speed = Double(totalDownloaded) / elapsed
              active.snapshot = DownloadTaskSnapshot(
                id: taskId,
                repoId: request.repoId,
                files: request.files,
                destinationDir: destURL.path,
                status: active.cancelled ? "cancelled" : "downloading",
                bytesDownloaded: totalDownloaded,
                totalBytes: computedTotal,
                speedBytesPerSec: speed,
                currentFile: leafName,
                completedFiles: priorCompleted,
                totalFiles: request.files.count,
                errorMessage: nil
              )
            }
          }
        )

        completedBytesBeforeCurrentFile += Self.fileSize(at: targetFileURL)
        completedFileCount += 1
      }

      updateDownload(taskId: taskId) { active in
        let elapsed = max(0.05, ProcessInfo.processInfo.systemUptime - active.startTime)
        active.snapshot = DownloadTaskSnapshot(
          id: taskId,
          repoId: request.repoId,
          files: request.files,
          destinationDir: destURL.path,
          status: "completed",
          bytesDownloaded: completedBytesBeforeCurrentFile,
          totalBytes: max(knownTotalBytes, completedBytesBeforeCurrentFile),
          speedBytesPerSec: Double(completedBytesBeforeCurrentFile) / elapsed,
          currentFile: nil,
          completedFiles: completedFileCount,
          totalFiles: request.files.count,
          errorMessage: nil
        )
      }
    } catch ModelDownloadError.cancelled {
      updateDownload(taskId: taskId) { active in
        active.snapshot = DownloadTaskSnapshot(
          id: taskId,
          repoId: request.repoId,
          files: request.files,
          destinationDir: destURL.path,
          status: "cancelled",
          bytesDownloaded: active.snapshot.bytesDownloaded,
          totalBytes: active.snapshot.totalBytes,
          speedBytesPerSec: 0,
          currentFile: active.snapshot.currentFile,
          completedFiles: completedFileCount,
          totalFiles: request.files.count,
          errorMessage: "Cancelled by user."
        )
      }
    } catch {
      updateDownload(taskId: taskId) { active in
        active.snapshot = DownloadTaskSnapshot(
          id: taskId,
          repoId: request.repoId,
          files: request.files,
          destinationDir: destURL.path,
          status: "failed",
          bytesDownloaded: active.snapshot.bytesDownloaded,
          totalBytes: active.snapshot.totalBytes,
          speedBytesPerSec: 0,
          currentFile: active.snapshot.currentFile,
          completedFiles: completedFileCount,
          totalFiles: request.files.count,
          errorMessage: "\(error)"
        )
      }
    }
  }

  private func isDownloadCancelled(taskId: String) -> Bool {
    downloadLock.lock()
    defer { downloadLock.unlock() }
    return downloads[taskId]?.cancelled ?? true
  }

  private func updateDownload(taskId: String, mutate: (ActiveDownload) -> Void) {
    downloadLock.lock()
    if let active = downloads[taskId] {
      mutate(active)
    }
    downloadLock.unlock()
  }

  // MARK: - ユーティリティ

  // 現在 amatsubame が推論グラフ実装済みのモデルアーキテクチャを判定する。
  // アーキテクチャ未記載（テスト用の最小ダミー GGUF 等）は読み込み試行を許可する。
  public static func isSupportedArchitecture(_ architecture: String?) -> Bool {
    guard let raw = architecture?.trimmingCharacters(in: .whitespacesAndNewlines).lowercased(),
      !raw.isEmpty
    else {
      return true
    }
    return raw.hasPrefix("qwen4")
  }

  // GGUF ファイル先頭 128 KB から general.architecture 文字列を高速に覗き見する（実モデルでも <1ms）。
  public static func peekGGUFArchitecture(at url: URL) -> String? {
    guard let handle = try? FileHandle(forReadingFrom: url) else { return nil }
    defer { handle.closeFile() }
    let head = handle.readData(ofLength: 128 * 1024)
    guard head.count >= 24 else { return nil }
    // GGUF マジック "GGUF"
    guard head[0] == 0x47, head[1] == 0x47, head[2] == 0x55, head[3] == 0x46 else { return nil }
    let keyBytes = Data("general.architecture".utf8)
    guard let keyRange = head.range(of: keyBytes) else { return nil }
    let pos = keyRange.upperBound
    // value_type (UInt32 = 8: string) + str_len (UInt64)
    guard pos + 12 <= head.count else { return nil }
    let vtype = head.withUnsafeBytes { raw -> UInt32 in
      raw.loadUnaligned(fromByteOffset: pos, as: UInt32.self).littleEndian
    }
    guard vtype == 8 else { return nil }
    let strLen = head.withUnsafeBytes { raw -> UInt64 in
      raw.loadUnaligned(fromByteOffset: pos + 4, as: UInt64.self).littleEndian
    }
    guard strLen > 0, strLen <= 128, pos + 12 + Int(strLen) <= head.count else { return nil }
    let valData = head[(pos + 12)..<(pos + 12 + Int(strLen))]
    return String(data: valData, encoding: .utf8)
  }

  private static func peekConfigArchitecture(at configURL: URL) -> String? {
    struct PartialConfig: Decodable {
      let modelType: String?
      enum CodingKeys: String, CodingKey {
        case modelType = "model_type"
      }
    }
    guard let data = try? Data(contentsOf: configURL),
      let decoded = try? JSONDecoder().decode(PartialConfig.self, from: data)
    else {
      return nil
    }
    return decoded.modelType
  }

  private static func fileSize(at url: URL) -> UInt64 {
    (try? FileManager.default.attributesOfItem(atPath: url.path)[.size] as? UInt64) ?? 0
  }

  private static func extractQuantHint(from name: String) -> String? {
    let patterns = [
      #"UD-Q\d_K_[A-Z]+"#,
      #"IQ\d_[A-Z]+"#,
      #"Q\d_K_[A-Z]+"#,
      #"Q\d_0"#,
      #"FP8"#,
      #"BF16"#,
      #"F16"#,
    ]
    for pattern in patterns {
      if let range = name.range(of: pattern, options: [.regularExpression, .caseInsensitive]) {
        return String(name[range]).uppercased()
      }
    }
    return nil
  }

  public static func discoverLANIPv4Addresses() -> [String] {
    #if os(Linux) || canImport(Darwin)
      var ifaddrPtr: UnsafeMutablePointer<ifaddrs>?
      guard getifaddrs(&ifaddrPtr) == 0, let first = ifaddrPtr else { return [] }
      defer { freeifaddrs(first) }

      var results: [String] = []
      var seen: Set<String> = []
      var cursor: UnsafeMutablePointer<ifaddrs>? = first
      while let current = cursor {
        let flags = Int(current.pointee.ifa_flags)
        let isUp = (flags & Int(IFF_UP)) != 0
        let isLoopback = (flags & Int(IFF_LOOPBACK)) != 0
        if isUp && !isLoopback, let addr = current.pointee.ifa_addr,
          addr.pointee.sa_family == sa_family_t(AF_INET)
        {
          var addrIn = addr.withMemoryRebound(to: sockaddr_in.self, capacity: 1) { $0.pointee }
          var buf = [CChar](repeating: 0, count: Int(INET_ADDRSTRLEN))
          if inet_ntop(AF_INET, &addrIn.sin_addr, &buf, socklen_t(INET_ADDRSTRLEN)) != nil {
            let ip = buf.withUnsafeBufferPointer { ptr -> String in
              guard let base = ptr.baseAddress else { return "" }
              return String(cString: base)
            }
            if !ip.isEmpty && !ip.hasPrefix("127.") && seen.insert(ip).inserted {
              results.append(ip)
            }
          }
        }
        cursor = current.pointee.ifa_next
      }
      return results.sorted()
    #else
      return []
    #endif
  }
}
