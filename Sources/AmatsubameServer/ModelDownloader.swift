import Foundation

#if canImport(FoundationNetworking)
  import FoundationNetworking
#endif

// MARK: - Hugging Face モデル検索・プリセット・ダウンロード関連型

public struct RecommendedModelPreset: Sendable, Codable, Equatable {
  public let id: String
  public let title: String
  public let repoId: String
  public let quantTag: String
  public let description: String
  public let estimatedSizeLabel: String
  public let hardwareNote: String

  enum CodingKeys: String, CodingKey {
    case id
    case title
    case repoId = "repo_id"
    case quantTag = "quant_tag"
    case description
    case estimatedSizeLabel = "estimated_size_label"
    case hardwareNote = "hardware_note"
  }

  public init(
    id: String,
    title: String,
    repoId: String,
    quantTag: String,
    description: String,
    estimatedSizeLabel: String,
    hardwareNote: String
  ) {
    self.id = id
    self.title = title
    self.repoId = repoId
    self.quantTag = quantTag
    self.description = description
    self.estimatedSizeLabel = estimatedSizeLabel
    self.hardwareNote = hardwareNote
  }

  public static let defaults: [RecommendedModelPreset] = [
    RecommendedModelPreset(
      id: "qwen4-35b-a3b-ud-q4-k-m",
      title: "Qwen4-35B-A3B (UD-Q4_K_M 推奨)",
      repoId: "unsloth/Qwen4-35B-A3B-GGUF",
      quantTag: "UD-Q4_K_M",
      description:
        "Unsloth Dynamic Q4_K_M。RTX 4070 (12 GB VRAM) + 64 GB RAM での実測 37〜45 tok/s 確認済み。",
      estimatedSizeLabel: "約 32.8 GiB",
      hardwareNote: "VRAM 12 GB + RAM 48〜64 GB 推奨"
    ),
    RecommendedModelPreset(
      id: "qwen4-35b-a3b-ud-q4-k-xl",
      title: "Qwen4-35B-A3B (UD-Q4_K_XL 高精度)",
      repoId: "unsloth/Qwen4-35B-A3B-GGUF",
      quantTag: "UD-Q4_K_XL",
      description: "重要層を高精度に保った Dynamic Q4_K_XL 版。コーディング・エージェント用途向け。",
      estimatedSizeLabel: "約 35 GiB",
      hardwareNote: "VRAM 12 GB+ / RAM 64 GB 推奨"
    ),
    RecommendedModelPreset(
      id: "qwen4-35b-a3b-ud-q2-k-xl",
      title: "Qwen4-35B-A3B (UD-Q2_K_XL 軽量)",
      repoId: "unsloth/Qwen4-35B-A3B-GGUF",
      quantTag: "UD-Q2_K_XL",
      description: "容量を抑えた軽量版。ストレージや RAM 容量に制約がある環境向け。",
      estimatedSizeLabel: "約 18〜22 GiB",
      hardwareNote: "VRAM 8〜12 GB + RAM 32 GB 目安"
    ),
  ]
}

public struct HuggingFaceRepoSummary: Sendable, Codable, Equatable {
  public let id: String
  public let downloads: Int
  public let likes: Int
  public let lastModified: String?

  enum CodingKeys: String, CodingKey {
    case id
    case downloads
    case likes
    case lastModified = "last_modified"
  }

  public init(id: String, downloads: Int = 0, likes: Int = 0, lastModified: String? = nil) {
    self.id = id
    self.downloads = downloads
    self.likes = likes
    self.lastModified = lastModified
  }
}

public struct HuggingFaceFileEntry: Sendable, Codable, Equatable {
  public let path: String
  public let sizeBytes: UInt64
  public let groupName: String

  enum CodingKeys: String, CodingKey {
    case path
    case sizeBytes = "size_bytes"
    case groupName = "group_name"
  }

  public init(path: String, sizeBytes: UInt64, groupName: String) {
    self.path = path
    self.sizeBytes = sizeBytes
    self.groupName = groupName
  }
}

public struct HuggingFaceFileGroup: Sendable, Codable, Equatable {
  public let groupName: String
  public let files: [String]
  public let totalBytes: UInt64

  enum CodingKeys: String, CodingKey {
    case groupName = "group_name"
    case files
    case totalBytes = "total_bytes"
  }

  public init(groupName: String, files: [String], totalBytes: UInt64) {
    self.groupName = groupName
    self.files = files
    self.totalBytes = totalBytes
  }
}

public struct HuggingFaceRepoFilesResponse: Sendable, Codable, Equatable {
  public let repoId: String
  public let groups: [HuggingFaceFileGroup]
  public let files: [HuggingFaceFileEntry]

  enum CodingKeys: String, CodingKey {
    case repoId = "repo_id"
    case groups
    case files
  }

  public init(
    repoId: String,
    groups: [HuggingFaceFileGroup],
    files: [HuggingFaceFileEntry]
  ) {
    self.repoId = repoId
    self.groups = groups
    self.files = files
  }
}

public struct ModelDownloadRequest: Sendable, Codable, Equatable {
  public let repoId: String
  public let files: [String]
  public let folderName: String?
  public let destinationDir: String?
  public let token: String?

  enum CodingKeys: String, CodingKey {
    case repoId = "repo_id"
    case files
    case folderName = "folder_name"
    case destinationDir = "destination_dir"
    case token
  }

  public init(
    repoId: String,
    files: [String],
    folderName: String? = nil,
    destinationDir: String? = nil,
    token: String? = nil
  ) {
    self.repoId = repoId
    self.files = files
    self.folderName = folderName
    self.destinationDir = destinationDir
    self.token = token
  }
}

public struct DownloadTaskSnapshot: Sendable, Codable, Equatable {
  public let id: String
  public let repoId: String
  public let files: [String]
  public let destinationDir: String
  public let status: String
  public let bytesDownloaded: UInt64
  public let totalBytes: UInt64
  public let speedBytesPerSec: Double
  public let currentFile: String?
  public let completedFiles: Int
  public let totalFiles: Int
  public let errorMessage: String?

  enum CodingKeys: String, CodingKey {
    case id
    case repoId = "repo_id"
    case files
    case destinationDir = "destination_dir"
    case status
    case bytesDownloaded = "bytes_downloaded"
    case totalBytes = "total_bytes"
    case speedBytesPerSec = "speed_bytes_per_sec"
    case currentFile = "current_file"
    case completedFiles = "completed_files"
    case totalFiles = "total_files"
    case errorMessage = "error_message"
  }

  public init(
    id: String,
    repoId: String,
    files: [String],
    destinationDir: String,
    status: String,
    bytesDownloaded: UInt64 = 0,
    totalBytes: UInt64 = 0,
    speedBytesPerSec: Double = 0,
    currentFile: String? = nil,
    completedFiles: Int = 0,
    totalFiles: Int = 0,
    errorMessage: String? = nil
  ) {
    self.id = id
    self.repoId = repoId
    self.files = files
    self.destinationDir = destinationDir
    self.status = status
    self.bytesDownloaded = bytesDownloaded
    self.totalBytes = totalBytes
    self.speedBytesPerSec = speedBytesPerSec
    self.currentFile = currentFile
    self.completedFiles = completedFiles
    self.totalFiles = totalFiles
    self.errorMessage = errorMessage
  }
}

public enum ModelDownloadError: Error, Sendable, Equatable, CustomStringConvertible {
  case invalidRepoId(String)
  case unsafePath(String)
  case emptyFileList
  case httpStatus(Int, String)
  case networkFailure(String)
  case cancelled

  public var description: String {
    switch self {
    case .invalidRepoId(let repo):
      return "Invalid Hugging Face repository id '\(repo)'."
    case .unsafePath(let p):
      return "Unsafe path rejected: '\(p)'."
    case .emptyFileList:
      return "At least one file must be selected for download."
    case .httpStatus(let code, let body):
      return "Hugging Face API returned HTTP \(code): \(body)"
    case .networkFailure(let reason):
      return "Network error: \(reason)"
    case .cancelled:
      return "Download cancelled."
    }
  }
}

// テスト時に外部ネットワークへ依存せず差し替え可能な Hugging Face 通信抽象化。
public protocol HuggingFaceTransport: Sendable {
  func searchGGUFModels(query: String, limit: Int) throws -> [HuggingFaceRepoSummary]
  func listGGUFFiles(repoId: String) throws -> [HuggingFaceFileEntry]
  func downloadFile(
    repoId: String,
    remotePath: String,
    to destinationURL: URL,
    token: String?,
    shouldCancel: @Sendable @escaping () -> Bool,
    onProgress:
      @Sendable @escaping (_ downloadedBytes: UInt64, _ expectedTotalBytes: UInt64) -> Void
  ) throws
}

// MARK: - ヘルパ（リポジトリ名・パス検証・シャードグルーピング）

public enum HuggingFacePathHelper {
  public static func isValidRepoId(_ repoId: String) -> Bool {
    let parts = repoId.split(separator: "/")
    guard parts.count == 2 else { return false }
    let allowed = CharacterSet.alphanumerics.union(CharacterSet(charactersIn: "._-"))
    return parts.allSatisfy { part in
      !part.isEmpty && part != "." && part != ".."
        && part.unicodeScalars.allSatisfy { allowed.contains($0) }
    }
  }

  public static func isSafeRelativePath(_ relativePath: String) -> Bool {
    guard !relativePath.isEmpty,
      !relativePath.hasPrefix("/"),
      !relativePath.hasPrefix("\\"),
      !relativePath.contains("\0")
    else {
      return false
    }
    let components = relativePath.split(whereSeparator: { $0 == "/" || $0 == "\\" })
    guard !components.isEmpty else { return false }
    return components.allSatisfy { $0 != "." && $0 != ".." }
  }

  public static func isSafeFolderName(_ name: String) -> Bool {
    guard !name.isEmpty,
      name != ".",
      name != "..",
      !name.contains("/"),
      !name.contains("\\"),
      !name.contains("\0")
    else {
      return false
    }
    return true
  }

  // 分割 GGUF（例: UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf）を
  // 同一バリアント名（例: UD-Q4_K_M または Qwen4-35B-A3B-UD-Q4_K_M）へまとめる。
  public static func inferGroupName(for remotePath: String) -> String {
    let parts = remotePath.split(separator: "/").map(String.init)
    if parts.count >= 2 {
      return parts[0]
    }
    var base = parts.last ?? remotePath
    if base.hasSuffix(".gguf") {
      base = String(base.dropLast(5))
    }
    if let range = base.range(of: #"-\d{5}-of-\d{5}$"#, options: .regularExpression) {
      base = String(base[..<range.lowerBound])
    }
    return base
  }

  public static func groupFiles(_ entries: [HuggingFaceFileEntry]) -> [HuggingFaceFileGroup] {
    var grouped: [String: (files: [String], total: UInt64)] = [:]
    for entry in entries {
      var bucket = grouped[entry.groupName] ?? ([], 0)
      bucket.files.append(entry.path)
      bucket.total += entry.sizeBytes
      grouped[entry.groupName] = bucket
    }
    return grouped.keys.sorted().map { name in
      let bucket = grouped[name]!
      return HuggingFaceFileGroup(
        groupName: name,
        files: bucket.files.sorted(),
        totalBytes: bucket.total
      )
    }
  }
}

// MARK: - 本番 URLSession ベース Hugging Face トランスポート（Linux / macOS / Windows 共通）

public final class DefaultHuggingFaceTransport: HuggingFaceTransport, @unchecked Sendable {
  public init() {}

  public func searchGGUFModels(query: String, limit: Int = 12) throws -> [HuggingFaceRepoSummary] {
    let trimmed = query.trimmingCharacters(in: .whitespacesAndNewlines)
    let encodedQuery =
      trimmed.addingPercentEncoding(withAllowedCharacters: .urlQueryAllowed) ?? "Qwen4"
    let clampedLimit = max(1, min(limit, 30))
    let urlString =
      "https://huggingface.co/api/models?search=\(encodedQuery)&filter=gguf&sort=downloads&direction=-1&limit=\(clampedLimit)"
    guard let url = URL(string: urlString) else {
      throw ModelDownloadError.networkFailure("Invalid search URL.")
    }

    let data = try fetchJSON(url: url, token: nil)
    struct RawHFModel: Decodable {
      let id: String
      let downloads: Int?
      let likes: Int?
      let lastModified: String?
    }
    let decoded = try JSONDecoder().decode([RawHFModel].self, from: data)
    return decoded.map {
      HuggingFaceRepoSummary(
        id: $0.id,
        downloads: $0.downloads ?? 0,
        likes: $0.likes ?? 0,
        lastModified: $0.lastModified
      )
    }
  }

  public func listGGUFFiles(repoId: String) throws -> [HuggingFaceFileEntry] {
    guard HuggingFacePathHelper.isValidRepoId(repoId) else {
      throw ModelDownloadError.invalidRepoId(repoId)
    }
    let urlString = "https://huggingface.co/api/models/\(repoId)/tree/main?recursive=true"
    guard let url = URL(string: urlString) else {
      throw ModelDownloadError.invalidRepoId(repoId)
    }

    let data = try fetchJSON(url: url, token: nil)
    struct RawTreeItem: Decodable {
      let type: String?
      let path: String
      let size: UInt64?
      let lfs: RawLFS?
      struct RawLFS: Decodable {
        let size: UInt64?
      }
    }
    let items = try JSONDecoder().decode([RawTreeItem].self, from: data)
    var entries: [HuggingFaceFileEntry] = []
    for item in items {
      guard item.type == nil || item.type == "file" else { continue }
      guard item.path.lowercased().hasSuffix(".gguf") else { continue }
      guard HuggingFacePathHelper.isSafeRelativePath(item.path) else { continue }
      let bytes = item.lfs?.size ?? item.size ?? 0
      entries.append(
        HuggingFaceFileEntry(
          path: item.path,
          sizeBytes: bytes,
          groupName: HuggingFacePathHelper.inferGroupName(for: item.path)
        )
      )
    }
    return entries.sorted { $0.path < $1.path }
  }

  public func downloadFile(
    repoId: String,
    remotePath: String,
    to destinationURL: URL,
    token: String?,
    shouldCancel: @Sendable @escaping () -> Bool,
    onProgress:
      @Sendable @escaping (_ downloadedBytes: UInt64, _ expectedTotalBytes: UInt64) -> Void
  ) throws {
    guard HuggingFacePathHelper.isValidRepoId(repoId) else {
      throw ModelDownloadError.invalidRepoId(repoId)
    }
    guard HuggingFacePathHelper.isSafeRelativePath(remotePath) else {
      throw ModelDownloadError.unsafePath(remotePath)
    }
    let encodedPath =
      remotePath.split(separator: "/")
      .map { segment in
        String(segment).addingPercentEncoding(withAllowedCharacters: .urlPathAllowed)
          ?? String(segment)
      }
      .joined(separator: "/")
    guard let url = URL(string: "https://huggingface.co/\(repoId)/resolve/main/\(encodedPath)")
    else {
      throw ModelDownloadError.networkFailure("Invalid download URL.")
    }

    let parentDir = destinationURL.deletingLastPathComponent()
    try FileManager.default.createDirectory(at: parentDir, withIntermediateDirectories: true)
    let partURL = destinationURL.appendingPathExtension("part")

    // .part ファイルが存在すれば途中再開（HTTP Range）を試みる。
    var resumeOffset: UInt64 = 0
    if let attrs = try? FileManager.default.attributesOfItem(atPath: partURL.path),
      let existingSize = attrs[.size] as? UInt64,
      existingSize > 0
    {
      resumeOffset = existingSize
    }

    var request = URLRequest(url: url)
    request.httpMethod = "GET"
    request.setValue("amatsubame/0.1", forHTTPHeaderField: "User-Agent")
    let effectiveToken = token ?? ProcessInfo.processInfo.environment["HF_TOKEN"]
    if let effectiveToken, !effectiveToken.isEmpty {
      request.setValue("Bearer \(effectiveToken)", forHTTPHeaderField: "Authorization")
    }
    if resumeOffset > 0 {
      request.setValue("bytes=\(resumeOffset)-", forHTTPHeaderField: "Range")
    }

    let delegate = StreamingFileDownloadDelegate(
      partURL: partURL,
      initialOffset: resumeOffset,
      shouldCancel: shouldCancel,
      onProgress: onProgress
    )
    let config = URLSessionConfiguration.ephemeral
    config.timeoutIntervalForRequest = 60
    config.timeoutIntervalForResource = 60 * 60 * 12
    let session = URLSession(configuration: config, delegate: delegate, delegateQueue: nil)
    defer { session.invalidateAndCancel() }

    let task = session.dataTask(with: request)
    task.resume()
    delegate.waitForCompletion()

    if shouldCancel() {
      throw ModelDownloadError.cancelled
    }
    if let err = delegate.error {
      throw err
    }

    if FileManager.default.fileExists(atPath: destinationURL.path) {
      try FileManager.default.removeItem(at: destinationURL)
    }
    try FileManager.default.moveItem(at: partURL, to: destinationURL)
  }

  private func fetchJSON(url: URL, token: String?) throws -> Data {
    var request = URLRequest(url: url)
    request.httpMethod = "GET"
    request.timeoutInterval = 20
    request.setValue("amatsubame/0.1", forHTTPHeaderField: "User-Agent")
    let effectiveToken = token ?? ProcessInfo.processInfo.environment["HF_TOKEN"]
    if let effectiveToken, !effectiveToken.isEmpty {
      request.setValue("Bearer \(effectiveToken)", forHTTPHeaderField: "Authorization")
    }

    final class FetchBox: @unchecked Sendable {
      var data: Data?
      var response: URLResponse?
      var error: (any Error)?
    }
    let box = FetchBox()
    let sem = DispatchSemaphore(value: 0)
    let task = URLSession.shared.dataTask(with: request) { data, response, error in
      box.data = data
      box.response = response
      box.error = error
      sem.signal()
    }
    task.resume()
    sem.wait()

    if let error = box.error {
      throw ModelDownloadError.networkFailure(error.localizedDescription)
    }
    if let http = box.response as? HTTPURLResponse, !(200...299).contains(http.statusCode) {
      let bodyText = box.data.flatMap { String(data: $0, encoding: .utf8) } ?? ""
      throw ModelDownloadError.httpStatus(http.statusCode, String(bodyText.prefix(200)))
    }
    guard let data = box.data else {
      throw ModelDownloadError.networkFailure("Empty response body.")
    }
    return data
  }
}

private final class StreamingFileDownloadDelegate: NSObject, URLSessionDataDelegate,
  @unchecked Sendable
{
  private let partURL: URL
  private let initialOffset: UInt64
  private let shouldCancel: @Sendable () -> Bool
  private let onProgress: @Sendable (UInt64, UInt64) -> Void
  private let semaphore = DispatchSemaphore(value: 0)
  private var fileHandle: FileHandle?
  private var writtenBytes: UInt64 = 0
  private var expectedTotalBytes: UInt64 = 0
  private(set) var error: (any Error)?

  init(
    partURL: URL,
    initialOffset: UInt64,
    shouldCancel: @Sendable @escaping () -> Bool,
    onProgress: @Sendable @escaping (UInt64, UInt64) -> Void
  ) {
    self.partURL = partURL
    self.initialOffset = initialOffset
    self.shouldCancel = shouldCancel
    self.onProgress = onProgress
  }

  func waitForCompletion() {
    semaphore.wait()
  }

  func urlSession(
    _ session: URLSession,
    dataTask: URLSessionDataTask,
    didReceive response: URLResponse,
    completionHandler: @escaping (URLSession.ResponseDisposition) -> Void
  ) {
    if shouldCancel() {
      error = ModelDownloadError.cancelled
      completionHandler(.cancel)
      return
    }
    guard let http = response as? HTTPURLResponse else {
      error = ModelDownloadError.networkFailure("Unexpected non-HTTP response.")
      completionHandler(.cancel)
      return
    }
    guard http.statusCode == 200 || http.statusCode == 206 else {
      error = ModelDownloadError.httpStatus(http.statusCode, "Failed to download file.")
      completionHandler(.cancel)
      return
    }

    let isResume = (http.statusCode == 206 && initialOffset > 0)
    do {
      if isResume {
        let handle = try FileHandle(forWritingTo: partURL)
        handle.seekToEndOfFile()
        fileHandle = handle
        writtenBytes = initialOffset
      } else {
        _ = FileManager.default.createFile(atPath: partURL.path, contents: nil)
        fileHandle = try FileHandle(forWritingTo: partURL)
        writtenBytes = 0
      }
    } catch let fsErr {
      error = ModelDownloadError.networkFailure("Cannot open output file: \(fsErr)")
      completionHandler(.cancel)
      return
    }

    let contentLen = response.expectedContentLength > 0 ? UInt64(response.expectedContentLength) : 0
    expectedTotalBytes = contentLen > 0 ? (writtenBytes + contentLen) : 0
    onProgress(writtenBytes, expectedTotalBytes)
    completionHandler(.allow)
  }

  func urlSession(_ session: URLSession, dataTask: URLSessionDataTask, didReceive data: Data) {
    if shouldCancel() {
      error = ModelDownloadError.cancelled
      dataTask.cancel()
      return
    }
    guard let handle = fileHandle else { return }
    handle.write(data)
    writtenBytes += UInt64(data.count)
    onProgress(writtenBytes, max(expectedTotalBytes, writtenBytes))
  }

  func urlSession(
    _ session: URLSession, task: URLSessionTask, didCompleteWithError err: (any Error)?
  ) {
    fileHandle?.closeFile()
    fileHandle = nil
    if error == nil, let err {
      if shouldCancel() {
        error = ModelDownloadError.cancelled
      } else {
        error = ModelDownloadError.networkFailure(err.localizedDescription)
      }
    }
    semaphore.signal()
  }
}
