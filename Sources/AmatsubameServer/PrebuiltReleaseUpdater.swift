import AmatsubameCore
import Foundation

#if canImport(FoundationNetworking)
  import FoundationNetworking
#endif

// MARK: - 外部依存ゼロの RFC 6234 SHA-256 実装（Linux / Windows / macOS 共通）

public enum PureSHA256 {
  private static let k: [UInt32] = [
    0x428a_2f98, 0x7137_4491, 0xb5c0_fbcf, 0xe9b5_dba5, 0x3956_c25b, 0x59f1_11f1, 0x923f_82a4,
    0xab1c_5ed5, 0xd807_aa98, 0x1283_5b01, 0x2431_85be, 0x550c_7dc3, 0x72be_5d74, 0x80de_b1fe,
    0x9bdc_06a7, 0xc19b_f174, 0xe49b_69c1, 0xefbe_4786, 0x0fc1_9dc6, 0x240c_a1cc, 0x2de9_2c6f,
    0x4a74_84aa, 0x5cb0_a9dc, 0x76f9_88da, 0x983e_5152, 0xa831_c66d, 0xb003_27c8, 0xbf59_7fc7,
    0xc6e0_0bf3, 0xd5a7_9147, 0x06ca_6351, 0x1429_2967, 0x27b7_0a85, 0x2e1b_2138, 0x4d2c_6dfc,
    0x5338_0d13, 0x650a_7354, 0x766a_0abb, 0x81c2_c92e, 0x9272_2c85, 0xa2bf_e8a1, 0xa81a_664b,
    0xc24b_8b70, 0xc76c_51a3, 0xd192_e819, 0xd699_0624, 0xf40e_3585, 0x106a_a070, 0x19a4_c116,
    0x1e37_6c08, 0x2748_774c, 0x34b0_bcb5, 0x391c_0cb3, 0x4ed8_aa4a, 0x5b9c_ca4f, 0x682e_6ff3,
    0x748f_82ee, 0x78a5_636f, 0x84c8_7814, 0x8cc7_0208, 0x90be_fffa, 0xa450_6ceb, 0xbef9_a3f7,
    0xc671_78f2,
  ]

  @inline(__always)
  private static func rotr(_ x: UInt32, _ n: UInt32) -> UInt32 {
    (x >> n) | (x << (32 - n))
  }

  public static func digest(of data: Data) -> [UInt8] {
    var h0: UInt32 = 0x6a09_e667
    var h1: UInt32 = 0xbb67_ae85
    var h2: UInt32 = 0x3c6e_f372
    var h3: UInt32 = 0xa54f_f53a
    var h4: UInt32 = 0x510e_527f
    var h5: UInt32 = 0x9b05_688c
    var h6: UInt32 = 0x1f83_d9ab
    var h7: UInt32 = 0x5be0_cd19

    let originalByteLen = data.count
    let bitLen = UInt64(originalByteLen) &* 8
    var padded = [UInt8](data)
    padded.append(0x80)
    while (padded.count % 64) != 56 {
      padded.append(0x00)
    }
    for shift in stride(from: 56, through: 0, by: -8) {
      padded.append(UInt8((bitLen >> UInt64(shift)) & 0xFF))
    }

    var w = [UInt32](repeating: 0, count: 64)
    padded.withUnsafeBufferPointer { buf in
      guard let base = buf.baseAddress else { return }
      var offset = 0
      while offset < padded.count {
        for i in 0..<16 {
          let j = offset + i * 4
          w[i] =
            (UInt32(base[j]) << 24)
            | (UInt32(base[j + 1]) << 16)
            | (UInt32(base[j + 2]) << 8)
            | UInt32(base[j + 3])
        }
        for i in 16..<64 {
          let s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3)
          let s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10)
          w[i] = w[i - 16] &+ s0 &+ w[i - 7] &+ s1
        }

        var a = h0
        var b = h1
        var c = h2
        var d = h3
        var e = h4
        var f = h5
        var g = h6
        var h = h7

        for i in 0..<64 {
          let sigma1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)
          let ch = (e & f) ^ ((~e) & g)
          let temp1 = h &+ sigma1 &+ ch &+ k[i] &+ w[i]
          let sigma0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)
          let maj = (a & b) ^ (a & c) ^ (b & c)
          let temp2 = sigma0 &+ maj

          h = g
          g = f
          f = e
          e = d &+ temp1
          d = c
          c = b
          b = a
          a = temp1 &+ temp2
        }

        h0 = h0 &+ a
        h1 = h1 &+ b
        h2 = h2 &+ c
        h3 = h3 &+ d
        h4 = h4 &+ e
        h5 = h5 &+ f
        h6 = h6 &+ g
        h7 = h7 &+ h
        offset += 64
      }
    }

    var out = [UInt8]()
    out.reserveCapacity(32)
    for word in [h0, h1, h2, h3, h4, h5, h6, h7] {
      out.append(UInt8((word >> 24) & 0xFF))
      out.append(UInt8((word >> 16) & 0xFF))
      out.append(UInt8((word >> 8) & 0xFF))
      out.append(UInt8(word & 0xFF))
    }
    return out
  }

  public static func hexDigest(of data: Data) -> String {
    let hexChars: [UInt8] = Array("0123456789abcdef".utf8)
    let raw = digest(of: data)
    var out = [UInt8]()
    out.reserveCapacity(64)
    for b in raw {
      out.append(hexChars[Int(b >> 4)])
      out.append(hexChars[Int(b & 0x0F)])
    }
    return String(decoding: out, as: UTF8.self)
  }
}

// MARK: - プリビルドバイナリ直接置換アップデータ

public enum PrebuiltReleasePlatform: String, Sendable, Equatable {
  case linux
  case windows
  case macos

  public static var current: PrebuiltReleasePlatform {
    #if os(Windows)
      return .windows
    #elseif os(Linux)
      return .linux
    #else
      return .macos
    #endif
  }

  public var binaryFileName: String {
    self == .windows ? "amatsubame.exe" : "amatsubame"
  }

  public var archiveExtension: String {
    self == .windows ? "zip" : "tar.gz"
  }

  public var defaultArchitecture: String {
    self == .macos ? "arm64" : "x86_64"
  }

  public var supportsPrebuiltAsset: Bool {
    true
  }
}

public enum PrebuiltUpdateError: Error, Sendable, Equatable, CustomStringConvertible {
  case invalidReleaseTag(String)
  case unsupportedPlatform(String)
  case latestReleaseUnavailable
  case downloadFailed(url: String, statusCode: Int, reason: String)
  case checksumEntryNotFound(assetName: String)
  case checksumMismatch(assetName: String, expected: String, actual: String)
  case extractionFailed(String)
  case binaryNotFoundInArchive(String)
  case installFailed(String)

  public var description: String {
    switch self {
    case .invalidReleaseTag(let tag):
      return "Invalid stable release tag '\(tag)'. Expected vX.Y.Z."
    case .unsupportedPlatform(let p):
      return "Prebuilt binary updates are not published for platform '\(p)' yet."
    case .latestReleaseUnavailable:
      return "Could not resolve the latest stable release tag from GitHub Releases."
    case .downloadFailed(let url, let code, let reason):
      return "Failed to download \(url) (status \(code)): \(reason)"
    case .checksumEntryNotFound(let asset):
      return "Asset '\(asset)' was not listed in SHA256SUMS.txt."
    case .checksumMismatch(let asset, let expected, let actual):
      return
        "SHA-256 verification failed for '\(asset)': expected \(expected), got \(actual)."
    case .extractionFailed(let reason):
      return "Failed to extract prebuilt archive: \(reason)"
    case .binaryNotFoundInArchive(let name):
      return "Extracted prebuilt archive does not contain '\(name)'."
    case .installFailed(let reason):
      return "Failed to swap installed binary payload: \(reason)"
    }
  }
}

public protocol PrebuiltAssetFetcher: Sendable {
  func fetchLatestReleaseTag(repository: String) throws -> String
  func fetchData(from url: URL) throws -> Data
}

public struct URLSessionPrebuiltAssetFetcher: PrebuiltAssetFetcher {
  public init() {}

  private struct ReleaseTagResponse: Decodable {
    let tagName: String
    enum CodingKeys: String, CodingKey {
      case tagName = "tag_name"
    }
  }

  public func fetchLatestReleaseTag(repository: String) throws -> String {
    guard let url = URL(string: "https://api.github.com/repos/\(repository)/releases/latest")
    else {
      throw PrebuiltUpdateError.latestReleaseUnavailable
    }
    let data = try fetchData(from: url, accept: "application/vnd.github+json")
    guard let decoded = try? JSONDecoder().decode(ReleaseTagResponse.self, from: data),
      DefaultAppUpdateTransport.isValidReleaseTag(decoded.tagName)
    else {
      throw PrebuiltUpdateError.latestReleaseUnavailable
    }
    return decoded.tagName
  }

  public func fetchData(from url: URL) throws -> Data {
    try fetchData(from: url, accept: nil)
  }

  private func fetchData(from url: URL, accept: String?) throws -> Data {
    var req = URLRequest(url: url)
    req.timeoutInterval = 120
    req.setValue("amatsubame/\(AmatsubameInfo.version)", forHTTPHeaderField: "User-Agent")
    if let accept {
      req.setValue(accept, forHTTPHeaderField: "Accept")
    }

    final class Box: @unchecked Sendable {
      var data: Data?
      var statusCode: Int = 0
      var error: (any Error)?
    }
    let box = Box()
    let sem = DispatchSemaphore(value: 0)
    let task = URLSession.shared.dataTask(with: req) { data, response, error in
      box.data = data
      box.statusCode = (response as? HTTPURLResponse)?.statusCode ?? 0
      box.error = error
      sem.signal()
    }
    task.resume()
    sem.wait()

    if let err = box.error {
      throw PrebuiltUpdateError.downloadFailed(
        url: url.absoluteString, statusCode: box.statusCode, reason: "\(err)")
    }
    guard box.statusCode == 200, let data = box.data else {
      throw PrebuiltUpdateError.downloadFailed(
        url: url.absoluteString,
        statusCode: box.statusCode,
        reason: "HTTP status \(box.statusCode)"
      )
    }
    return data
  }
}

public struct PrebuiltUpdateResult: Sendable, Equatable {
  public let tag: String
  public let assetName: String
  public let verifiedSHA256: String
  public let installDirectory: String
  public let updatedItems: [String]
}

public enum PrebuiltReleaseUpdater {
  public static let defaultRepository = "mitsuharu/amatsubame"

  public static func assetFileName(
    tag: String,
    platform: PrebuiltReleasePlatform = .current,
    arch: String? = nil
  ) -> String? {
    guard DefaultAppUpdateTransport.isValidReleaseTag(tag) else { return nil }
    guard platform.supportsPrebuiltAsset else { return nil }
    let resolvedArch = arch ?? platform.defaultArchitecture
    return "amatsubame-\(tag)-\(platform.rawValue)-\(resolvedArch).\(platform.archiveExtension)"
  }

  public static func downloadURLs(
    repository: String = defaultRepository,
    tag: String,
    platform: PrebuiltReleasePlatform = .current,
    arch: String? = nil
  ) -> (archiveURL: URL, checksumsURL: URL, assetName: String)? {
    guard let assetName = assetFileName(tag: tag, platform: platform, arch: arch) else {
      return nil
    }
    let base = "https://github.com/\(repository)/releases/download/\(tag)"
    guard
      let archiveURL = URL(string: "\(base)/\(assetName)"),
      let checksumsURL = URL(string: "\(base)/SHA256SUMS.txt")
    else {
      return nil
    }
    return (archiveURL, checksumsURL, assetName)
  }

  // `sha256sum` 出力（"<64hex>  <filename>" または "<64hex> *<filename>"）をファイル名 -> 小文字 64 桁 hex へ解析する。
  public static func parseSHA256Sums(_ text: String) -> [String: String] {
    var result: [String: String] = [:]
    for rawLine in text.split(whereSeparator: \.isNewline) {
      let trimmed = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
      guard !trimmed.isEmpty, !trimmed.hasPrefix("#") else { continue }
      let parts = trimmed.split(maxSplits: 1, whereSeparator: \.isWhitespace)
      guard parts.count == 2 else { continue }
      let hash = String(parts[0]).lowercased()
      guard hash.count == 64, hash.allSatisfy(\.isHexDigit) else { continue }
      var fileName = String(parts[1]).trimmingCharacters(in: .whitespaces)
      if fileName.hasPrefix("*") {
        fileName.removeFirst()
      }
      let baseName = URL(fileURLWithPath: fileName).lastPathComponent
      result[baseName] = hash
    }
    return result
  }

  public static func performUpdate(
    tag requestedTag: String? = nil,
    installDirectory: URL,
    platform: PrebuiltReleasePlatform = .current,
    arch: String? = nil,
    repository: String = defaultRepository,
    fetcher: any PrebuiltAssetFetcher = URLSessionPrebuiltAssetFetcher()
  ) throws -> PrebuiltUpdateResult {
    guard platform.supportsPrebuiltAsset else {
      throw PrebuiltUpdateError.unsupportedPlatform(platform.rawValue)
    }

    let tag: String
    if let requestedTag {
      guard DefaultAppUpdateTransport.isValidReleaseTag(requestedTag) else {
        throw PrebuiltUpdateError.invalidReleaseTag(requestedTag)
      }
      tag = requestedTag
    } else {
      tag = try fetcher.fetchLatestReleaseTag(repository: repository)
    }

    let resolvedArch = arch ?? platform.defaultArchitecture
    guard
      let urls = downloadURLs(
        repository: repository, tag: tag, platform: platform, arch: resolvedArch)
    else {
      throw PrebuiltUpdateError.unsupportedPlatform("\(platform.rawValue)-\(resolvedArch)")
    }

    let sumsData = try fetcher.fetchData(from: urls.checksumsURL)
    let sumsText = String(decoding: sumsData, as: UTF8.self)
    let sumsMap = parseSHA256Sums(sumsText)
    guard let expectedHash = sumsMap[urls.assetName] else {
      throw PrebuiltUpdateError.checksumEntryNotFound(assetName: urls.assetName)
    }

    let archiveData = try fetcher.fetchData(from: urls.archiveURL)
    let actualHash = PureSHA256.hexDigest(of: archiveData)
    guard actualHash == expectedHash else {
      throw PrebuiltUpdateError.checksumMismatch(
        assetName: urls.assetName,
        expected: expectedHash,
        actual: actualHash
      )
    }

    let fm = FileManager.default
    let workDir = fm.temporaryDirectory.appendingPathComponent(
      "amatsubame-prebuilt-\(UUID().uuidString)"
    )
    let stageDir = workDir.appendingPathComponent("stage")
    let archivePath = workDir.appendingPathComponent(urls.assetName)
    defer { try? fm.removeItem(at: workDir) }

    try fm.createDirectory(at: stageDir, withIntermediateDirectories: true)
    try archiveData.write(to: archivePath, options: .atomic)
    try extractArchive(archivePath, to: stageDir, platform: platform)

    let binaryName = platform.binaryFileName
    let stagedBinary = stageDir.appendingPathComponent(binaryName)
    guard fm.fileExists(atPath: stagedBinary.path) else {
      throw PrebuiltUpdateError.binaryNotFoundInArchive(binaryName)
    }

    let updated = try installExtractedPayload(
      from: stageDir,
      into: installDirectory,
      platform: platform
    )

    return PrebuiltUpdateResult(
      tag: tag,
      assetName: urls.assetName,
      verifiedSHA256: actualHash,
      installDirectory: installDirectory.path,
      updatedItems: updated
    )
  }

  private static func nativeFileSystemPath(_ url: URL) -> String {
    url.withUnsafeFileSystemRepresentation { ptr in
      ptr.map { String(cString: $0) } ?? url.path
    }
  }

  public static func extractArchive(
    _ archiveURL: URL,
    to destinationDir: URL,
    platform: PrebuiltReleasePlatform = .current
  ) throws {
    let proc = Process()
    let pipe = Pipe()
    proc.standardOutput = pipe
    proc.standardError = pipe
    let archivePath = nativeFileSystemPath(archiveURL)
    let destPath = nativeFileSystemPath(destinationDir)
    if platform == .windows {
      #if os(Windows)
        let systemTar = "C:\\Windows\\System32\\tar.exe"
        if FileManager.default.fileExists(atPath: systemTar) {
          // Windows 10/11・Server 2019+ 標準の bsdtar は .zip を高速かつ厳密な終了コードで展開できる。
          proc.executableURL = URL(fileURLWithPath: systemTar)
          proc.arguments = ["-xf", archivePath, "-C", destPath]
        } else {
          proc.executableURL = URL(
            fileURLWithPath: "C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe")
          let escapedArchive = archivePath.replacingOccurrences(of: "'", with: "''")
          let escapedDest = destPath.replacingOccurrences(of: "'", with: "''")
          proc.arguments = [
            "-NoProfile", "-NonInteractive", "-Command",
            "$ErrorActionPreference = 'Stop'; Expand-Archive -LiteralPath '\(escapedArchive)' -DestinationPath '\(escapedDest)' -Force",
          ]
        }
      #else
        proc.executableURL = URL(fileURLWithPath: "/usr/bin/env")
        proc.arguments = ["unzip", "-q", "-o", archivePath, "-d", destPath]
      #endif
    } else {
      proc.executableURL = URL(fileURLWithPath: "/usr/bin/env")
      proc.arguments = ["tar", "-xzf", archivePath, "-C", destPath]
    }
    do {
      try proc.run()
    } catch {
      throw PrebuiltUpdateError.extractionFailed("\(error)")
    }
    let out = String(decoding: pipe.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
    proc.waitUntilExit()
    guard proc.terminationStatus == 0 else {
      throw PrebuiltUpdateError.extractionFailed(
        "extractor exited with code \(proc.terminationStatus): \(out.trimmingCharacters(in: .whitespacesAndNewlines))"
      )
    }
  }

  // ステージング済みペイロードを導入先ディレクトリへ安全に置換配置する。
  // 途中失敗時はバックアップから旧版を自動復元する。Windows で実行中の .exe は .old リネームで回避する。
  public static func installExtractedPayload(
    from stageDir: URL,
    into installDir: URL,
    platform: PrebuiltReleasePlatform = .current
  ) throws -> [String] {
    let fm = FileManager.default
    try fm.createDirectory(at: installDir, withIntermediateDirectories: true)

    let stagedNames = try fm.contentsOfDirectory(atPath: stageDir.path).sorted()
    let backupDir = installDir.appendingPathComponent(
      ".amatsubame-update-backup-\(UUID().uuidString)")
    try fm.createDirectory(at: backupDir, withIntermediateDirectories: true)

    var backedUp: [(name: String, backupURL: URL, wasRenamedOld: Bool)] = []
    var placed: [String] = []

    do {
      for name in stagedNames {
        let src = stageDir.appendingPathComponent(name)
        let dst = installDir.appendingPathComponent(name)
        if fm.fileExists(atPath: dst.path) {
          if platform == .windows && name.lowercased() == "amatsubame.exe" {
            // Windows では実行中の .exe でも同一ボリューム上のリネーム（.old）なら成功する。
            let oldURL = installDir.appendingPathComponent("amatsubame.exe.old")
            if fm.fileExists(atPath: oldURL.path) {
              try? fm.removeItem(at: oldURL)
            }
            try fm.moveItem(at: dst, to: oldURL)
            backedUp.append((name: name, backupURL: oldURL, wasRenamedOld: true))
          } else {
            let bak = backupDir.appendingPathComponent(name)
            try fm.moveItem(at: dst, to: bak)
            backedUp.append((name: name, backupURL: bak, wasRenamedOld: false))
          }
        }
        try fm.moveItem(at: src, to: dst)
        if platform != .windows && name == "amatsubame" {
          try? fm.setAttributes([.posixPermissions: 0o755], ofItemAtPath: dst.path)
        }
        placed.append(name)
      }
      try? fm.removeItem(at: backupDir)
      return placed
    } catch {
      // ロールバック: 新規配置分を除去し、退避した旧版を元の場所へ戻す。
      for name in placed {
        try? fm.removeItem(at: installDir.appendingPathComponent(name))
      }
      for entry in backedUp {
        let dst = installDir.appendingPathComponent(entry.name)
        try? fm.moveItem(at: entry.backupURL, to: dst)
      }
      try? fm.removeItem(at: backupDir)
      throw PrebuiltUpdateError.installFailed("\(error)")
    }
  }
}
