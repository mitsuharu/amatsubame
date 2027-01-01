import AmatsubameCore
import AmatsubameServer
import Foundation
import Testing

private final class MockPrebuiltFetcher: PrebuiltAssetFetcher, @unchecked Sendable {
  let latestTag: String
  let responses: [String: Data]

  init(latestTag: String, responses: [String: Data]) {
    self.latestTag = latestTag
    self.responses = responses
  }

  func fetchLatestReleaseTag(repository: String) throws -> String {
    latestTag
  }

  func fetchData(from url: URL) throws -> Data {
    if let data = responses[url.absoluteString] {
      return data
    }
    throw PrebuiltUpdateError.downloadFailed(
      url: url.absoluteString,
      statusCode: 404,
      reason: "Mock 404"
    )
  }
}

@Suite("Phase 17-5: Prebuilt Self-Update & Package Distribution Preparation Tests")
struct Phase17PrebuiltUpdateAndPackagingTests {
  private func repoRootURL() -> URL {
    URL(fileURLWithPath: #filePath)
      .deletingLastPathComponent()
      .deletingLastPathComponent()
      .deletingLastPathComponent()
  }

  @Test("PureSHA256 が RFC 6234 標準テストベクタと完全一致する")
  func pureSHA256StandardVectors() {
    #expect(
      PureSHA256.hexDigest(of: Data())
        == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    )
    #expect(
      PureSHA256.hexDigest(of: Data("abc".utf8))
        == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )
    #expect(
      PureSHA256.hexDigest(
        of: Data("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq".utf8)
      )
        == "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
    )
  }

  @Test("SHA256SUMS.txt 解析とアセット名・ダウンロード URL 生成が正確である")
  func sha256SumsParsingAndAssetURLs() throws {
    let sums = """
      # comment line
      0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef  amatsubame-v1.0.0-linux-x86_64.tar.gz
      FEDCBA9876543210FEDCBA9876543210FEDCBA9876543210FEDCBA9876543210 *dist/amatsubame-v1.0.0-windows-x86_64.zip
      invalid-short-hash  ignored.bin
      """
    let parsed = PrebuiltReleaseUpdater.parseSHA256Sums(sums)
    #expect(
      parsed["amatsubame-v1.0.0-linux-x86_64.tar.gz"]
        == "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
    )
    #expect(
      parsed["amatsubame-v1.0.0-windows-x86_64.zip"]
        == "fedcba9876543210fedcba9876543210fedcba9876543210fedcba9876543210"
    )
    #expect(parsed["ignored.bin"] == nil)

    let linuxURLs = try #require(
      PrebuiltReleaseUpdater.downloadURLs(tag: "v1.0.0", platform: .linux)
    )
    #expect(linuxURLs.assetName == "amatsubame-v1.0.0-linux-x86_64.tar.gz")
    #expect(
      linuxURLs.archiveURL.absoluteString
        == "https://github.com/mitsuharu/amatsubame/releases/download/v1.0.0/amatsubame-v1.0.0-linux-x86_64.tar.gz"
    )
    #expect(
      linuxURLs.checksumsURL.absoluteString
        == "https://github.com/mitsuharu/amatsubame/releases/download/v1.0.0/SHA256SUMS.txt"
    )

    let winURLs = try #require(
      PrebuiltReleaseUpdater.downloadURLs(tag: "v1.0.0", platform: .windows)
    )
    #expect(winURLs.assetName == "amatsubame-v1.0.0-windows-x86_64.zip")

    let macURLs = try #require(
      PrebuiltReleaseUpdater.downloadURLs(tag: "v1.0.0", platform: .macos)
    )
    #expect(macURLs.assetName == "amatsubame-v1.0.0-macos-arm64.tar.gz")
    #expect(PrebuiltReleaseUpdater.downloadURLs(tag: "invalid", platform: .linux) == nil)
  }

  private func nativePath(_ url: URL) -> String {
    url.withUnsafeFileSystemRepresentation { ptr in
      ptr.map { String(cString: $0) } ?? url.path
    }
  }

  private func createTestArchive(
    payloadDir: URL,
    archiveURL: URL,
    platform: PrebuiltReleasePlatform
  ) throws {
    let proc = Process()
    let payloadPath = nativePath(payloadDir)
    let archivePath = nativePath(archiveURL)
    if platform == .windows {
      #if os(Windows)
        let systemTar = "C:\\Windows\\System32\\tar.exe"
        if FileManager.default.fileExists(atPath: systemTar) {
          proc.executableURL = URL(fileURLWithPath: systemTar)
          proc.arguments = ["-a", "-cf", archivePath, "-C", payloadPath, "."]
        } else {
          proc.executableURL = URL(
            fileURLWithPath: "C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe")
          let srcGlob = nativePath(payloadDir.appendingPathComponent("*")).replacingOccurrences(
            of: "'", with: "''")
          let dst = archivePath.replacingOccurrences(of: "'", with: "''")
          proc.arguments = [
            "-NoProfile", "-NonInteractive", "-Command",
            "$ErrorActionPreference = 'Stop'; Compress-Archive -Path '\(srcGlob)' -DestinationPath '\(dst)' -Force",
          ]
        }
      #else
        proc.executableURL = URL(fileURLWithPath: "/usr/bin/env")
        proc.currentDirectoryURL = payloadDir
        proc.arguments = ["zip", "-qr", archivePath, "."]
      #endif
    } else {
      proc.executableURL = URL(fileURLWithPath: "/usr/bin/env")
      proc.arguments = ["tar", "-czf", archivePath, "-C", payloadPath, "."]
    }
    try proc.run()
    proc.waitUntilExit()
    #expect(proc.terminationStatus == 0)
  }

  @Test("PrebuiltReleaseUpdater が SHA-256 検証付きで安全にバイナリ置換し改ざん時は旧版を無傷で保護する")
  func prebuiltDirectUpdateSuccessAndTamperRejection() throws {
    let platform = PrebuiltReleasePlatform.current
    guard platform.supportsPrebuiltAsset else { return }

    let fm = FileManager.default
    let work = fm.temporaryDirectory.appendingPathComponent(
      "amatsubame-upd-test-\(UUID().uuidString)")
    defer { try? fm.removeItem(at: work) }

    let installDir = work.appendingPathComponent("install")
    let payloadDir = work.appendingPathComponent("payload")
    try fm.createDirectory(at: installDir, withIntermediateDirectories: true)
    try fm.createDirectory(at: payloadDir, withIntermediateDirectories: true)

    let binName = platform.binaryFileName
    try Data("old-binary-v0.1.5".utf8).write(to: installDir.appendingPathComponent(binName))
    try Data("0000000000000000000000000000000000000000\n".utf8).write(
      to: installDir.appendingPathComponent("amatsubame.commit")
    )

    try Data("new-binary-v1.0.0".utf8).write(to: payloadDir.appendingPathComponent(binName))
    try Data("1111111111111111111111111111111111111111\n".utf8).write(
      to: payloadDir.appendingPathComponent("amatsubame.commit")
    )

    let urls = try #require(PrebuiltReleaseUpdater.downloadURLs(tag: "v1.0.0", platform: platform))
    let archiveURL = work.appendingPathComponent(urls.assetName)
    try createTestArchive(payloadDir: payloadDir, archiveURL: archiveURL, platform: platform)
    let archiveData = try Data(contentsOf: archiveURL)
    let realHash = PureSHA256.hexDigest(of: archiveData)

    // 1. 改ざんチェックサム時は一切展開・置換せず旧バイナリをそのまま保護する
    let badSums = "\(String(repeating: "a", count: 64))  \(urls.assetName)\n"
    let badFetcher = MockPrebuiltFetcher(
      latestTag: "v1.0.0",
      responses: [
        urls.checksumsURL.absoluteString: Data(badSums.utf8),
        urls.archiveURL.absoluteString: archiveData,
      ]
    )
    do {
      _ = try PrebuiltReleaseUpdater.performUpdate(
        tag: nil,
        installDirectory: installDir,
        platform: platform,
        fetcher: badFetcher
      )
      Issue.record("Expected checksumMismatch error")
    } catch let err as PrebuiltUpdateError {
      if case .checksumMismatch(let asset, _, _) = err {
        #expect(asset == urls.assetName)
      } else {
        Issue.record("Unexpected PrebuiltUpdateError: \(err)")
      }
    }
    let unchangedBin = try String(
      contentsOf: installDir.appendingPathComponent(binName), encoding: .utf8)
    #expect(unchangedBin == "old-binary-v0.1.5")

    // 2. 正当な SHA-256 ではアーカイブを検証・展開しバイナリと commit を原子的置換する
    let goodSums = "\(realHash)  \(urls.assetName)\n"
    let goodFetcher = MockPrebuiltFetcher(
      latestTag: "v1.0.0",
      responses: [
        urls.checksumsURL.absoluteString: Data(goodSums.utf8),
        urls.archiveURL.absoluteString: archiveData,
      ]
    )
    let result = try PrebuiltReleaseUpdater.performUpdate(
      tag: nil,
      installDirectory: installDir,
      platform: platform,
      fetcher: goodFetcher
    )
    #expect(result.tag == "v1.0.0")
    #expect(result.verifiedSHA256 == realHash)
    let updatedBin = try String(
      contentsOf: installDir.appendingPathComponent(binName), encoding: .utf8)
    let updatedCommit = try String(
      contentsOf: installDir.appendingPathComponent("amatsubame.commit"), encoding: .utf8
    ).trimmingCharacters(in: .whitespacesAndNewlines)
    #expect(updatedBin == "new-binary-v1.0.0")
    #expect(updatedCommit == "1111111111111111111111111111111111111111")
  }

  @Test("v1.0.0 配布準備スクリプト（winget / Homebrew / Ubuntu .deb）が正しいテンプレートとマニフェストを生成する")
  func packagingGeneratorsProduceValidArtifacts() throws {
    let root = repoRootURL()
    let fm = FileManager.default
    let work = fm.temporaryDirectory.appendingPathComponent(
      "amatsubame-pkg-test-\(UUID().uuidString)")
    defer { try? fm.removeItem(at: work) }
    try fm.createDirectory(at: work, withIntermediateDirectories: true)

    // 必須テンプレートファイルの存在確認
    #expect(fm.fileExists(atPath: root.appendingPathComponent("Packaging/README.md").path))
    #expect(
      fm.fileExists(atPath: root.appendingPathComponent("Packaging/deb/control.template").path))
    #expect(
      fm.fileExists(atPath: root.appendingPathComponent("Packaging/deb/amatsubame.desktop").path))
    #expect(
      fm.fileExists(
        atPath: root.appendingPathComponent("Packaging/homebrew/amatsubame.rb.template").path)
    )

    let dummyLinuxHash = "1111111111111111111111111111111111111111111111111111111111111111"
    let dummyWinHash = "2222222222222222222222222222222222222222222222222222222222222222"
    let sumsFile = work.appendingPathComponent("SHA256SUMS.txt")
    try Data(
      """
      \(dummyLinuxHash)  amatsubame-v1.0.0-linux-x86_64.tar.gz
      \(dummyWinHash)  amatsubame-v1.0.0-windows-x86_64.zip
      """.utf8
    ).write(to: sumsFile)

    #if os(Windows)
      // Windows: winget マニフェスト 4 ファイルの生成と中身を検証
      let wingetOut = work.appendingPathComponent("winget")
      let ps = Process()
      ps.executableURL = URL(
        fileURLWithPath: "C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe")
      ps.arguments = [
        "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
        "-File", root.appendingPathComponent("Scripts/generate-winget-manifest.ps1").path,
        "-Version", "1.0.0",
        "-Sha256File", sumsFile.path,
        "-OutDir", wingetOut.path,
      ]
      try ps.run()
      ps.waitUntilExit()
      #expect(ps.terminationStatus == 0)

      let manifestDir = wingetOut.appendingPathComponent("manifests/m/mitsuharu/amatsubame/1.0.0")
      let installerYaml = try String(
        contentsOf: manifestDir.appendingPathComponent("mitsuharu.amatsubame.installer.yaml"),
        encoding: .utf8
      )
      #expect(installerYaml.contains("PackageVersion: 1.0.0"))
      #expect(installerYaml.contains("InstallerSha256: \(dummyWinHash.uppercased())"))
      #expect(installerYaml.contains("amatsubame-v1.0.0-windows-x86_64.zip"))
      #expect(
        fm.fileExists(
          atPath: manifestDir.appendingPathComponent("mitsuharu.amatsubame.locale.ja-JP.yaml").path)
      )
    #else
      // Linux / macOS: Homebrew Formula と Debian パッケージステージングを検証
      let formulaOut = work.appendingPathComponent("amatsubame.rb")
      let brewProc = Process()
      brewProc.executableURL = URL(fileURLWithPath: "/usr/bin/env")
      brewProc.arguments = [
        "bash",
        root.appendingPathComponent("Scripts/generate-homebrew-formula.sh").path,
        "--version", "1.0.0",
        "--sha256-file", sumsFile.path,
        "--out-file", formulaOut.path,
      ]
      try brewProc.run()
      brewProc.waitUntilExit()
      #expect(brewProc.terminationStatus == 0)

      let formulaText = try String(contentsOf: formulaOut, encoding: .utf8)
      #expect(formulaText.contains(#"version "1.0.0""#))
      #expect(formulaText.contains(#"sha256 "\#(dummyLinuxHash)""#))
      #expect(formulaText.contains("amatsubame-v1.0.0-linux-x86_64.tar.gz"))

      // Debian .deb ステージング検証（Ubuntu 上では実 .deb ビルドまで検証）
      let fakeBinDir = work.appendingPathComponent("fake-linux-bin")
      try fm.createDirectory(at: fakeBinDir, withIntermediateDirectories: true)
      try Data("#!/bin/sh\necho amatsubame 1.0.0\n".utf8).write(
        to: fakeBinDir.appendingPathComponent("amatsubame")
      )
      let debOut = work.appendingPathComponent("deb-out")
      let debProc = Process()
      debProc.executableURL = URL(fileURLWithPath: "/usr/bin/env")
      debProc.arguments = [
        "bash",
        root.appendingPathComponent("Scripts/build-deb.sh").path,
        "--tag", "v1.0.0",
        "--source-dir", fakeBinDir.path,
        "--out-dir", debOut.path,
        "--stage-only",
      ]
      try debProc.run()
      debProc.waitUntilExit()
      #expect(debProc.terminationStatus == 0)

      let controlPath = debOut.appendingPathComponent("amatsubame_1.0.0_amd64_stage/DEBIAN/control")
      let controlText = try String(contentsOf: controlPath, encoding: .utf8)
      #expect(controlText.contains("Package: amatsubame"))
      #expect(controlText.contains("Version: 1.0.0"))
      #expect(controlText.contains("Architecture: amd64"))
    #endif
  }
}
