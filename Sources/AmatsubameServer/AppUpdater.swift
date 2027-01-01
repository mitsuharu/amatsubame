import AmatsubameCore
import Foundation

// MARK: - アプリ情報 & アップデート API DTO

#if canImport(FoundationNetworking)
  import FoundationNetworking
#endif

// テスト時に外部通信やプロセス実行を差し替えられるアップデートトランスポートプロトコル。

// MARK: - 本番実装（GitHub Releases API + ローカル Git リポジトリ / Scripts/install.sh --update）

// MARK: - スレッドセーフなアップデート状態マネージャ

public struct AppAboutInfo: Sendable, Codable, Equatable {
  public let name: String
  public let version: String
  public let targetModel: String
  public let license: String
  public let summary: String
  public let repositoryURL: String
  public let releasesURL: String
  public let issuesURL: String
  public let configPath: String
  public let installRepoRoot: String?
  public let currentCommit: String?
  public let canSelfUpdate: Bool
  public let updateChannel: UpdateChannel
  public let distributionChannel: AmatsubameDistributionChannel
  public let storeUpdateGuidance: String?

  enum CodingKeys: String, CodingKey {
    case name
    case version
    case targetModel = "target_model"
    case license
    case summary
    case repositoryURL = "repository_url"
    case releasesURL = "releases_url"
    case issuesURL = "issues_url"
    case configPath = "config_path"
    case installRepoRoot = "install_repo_root"
    case currentCommit = "current_commit"
    case canSelfUpdate = "can_self_update"
    case updateChannel = "update_channel"
    case distributionChannel = "distribution_channel"
    case storeUpdateGuidance = "store_update_guidance"
  }

  public init(
    name: String = AmatsubameInfo.name,
    version: String = AmatsubameInfo.version,
    targetModel: String = AmatsubameInfo.targetModel,
    license: String = AmatsubameInfo.license,
    summary: String = AmatsubameInfo.summary,
    repositoryURL: String = AmatsubameInfo.repositoryURL,
    releasesURL: String = AmatsubameInfo.releasesURL,
    issuesURL: String = AmatsubameInfo.issuesURL,
    configPath: String,
    installRepoRoot: String?,
    currentCommit: String?,
    canSelfUpdate: Bool,
    updateChannel: UpdateChannel = .stable,
    distributionChannel: AmatsubameDistributionChannel = .standalone,
    storeUpdateGuidance: String? = nil
  ) {
    self.name = name
    self.version = version
    self.targetModel = targetModel
    self.license = license
    self.summary = summary
    self.repositoryURL = repositoryURL
    self.releasesURL = releasesURL
    self.issuesURL = issuesURL
    self.configPath = configPath
    self.installRepoRoot = installRepoRoot
    self.currentCommit = currentCommit
    self.canSelfUpdate = canSelfUpdate
    self.updateChannel = updateChannel
    self.distributionChannel = distributionChannel
    self.storeUpdateGuidance = storeUpdateGuidance
  }
}
public struct UpdateCheckResult: Sendable, Codable, Equatable {
  public let channel: UpdateChannel
  public let currentVersion: String
  public let currentCommit: String?
  public let latestReleaseTag: String?
  public let latestCommit: String?
  public let targetRef: String?
  public let updateAvailable: Bool
  public let statusMessage: String
  public let releaseURL: String

  enum CodingKeys: String, CodingKey {
    case channel
    case currentVersion = "current_version"
    case currentCommit = "current_commit"
    case latestReleaseTag = "latest_release_tag"
    case latestCommit = "latest_commit"
    case targetRef = "target_ref"
    case updateAvailable = "update_available"
    case statusMessage = "status_message"
    case releaseURL = "release_url"
  }

  public init(
    channel: UpdateChannel = .stable,
    currentVersion: String = AmatsubameInfo.version,
    currentCommit: String? = nil,
    latestReleaseTag: String? = nil,
    latestCommit: String? = nil,
    targetRef: String? = nil,
    updateAvailable: Bool,
    statusMessage: String,
    releaseURL: String = AmatsubameInfo.releasesURL
  ) {
    self.channel = channel
    self.currentVersion = currentVersion
    self.currentCommit = currentCommit
    self.latestReleaseTag = latestReleaseTag
    self.latestCommit = latestCommit
    self.targetRef = targetRef
    self.updateAvailable = updateAvailable
    self.statusMessage = statusMessage
    self.releaseURL = releaseURL
  }
}
public struct UpdateJobState: Sendable, Codable, Equatable {
  public let status: String
  public let startedAtEpochSec: Int?
  public let finishedAtEpochSec: Int?
  public let exitCode: Int32?
  public let message: String
  public let log: String

  enum CodingKeys: String, CodingKey {
    case status
    case startedAtEpochSec = "started_at_epoch_sec"
    case finishedAtEpochSec = "finished_at_epoch_sec"
    case exitCode = "exit_code"
    case message
    case log
  }

  public init(
    status: String = "idle",
    startedAtEpochSec: Int? = nil,
    finishedAtEpochSec: Int? = nil,
    exitCode: Int32? = nil,
    message: String = "",
    log: String = ""
  ) {
    self.status = status
    self.startedAtEpochSec = startedAtEpochSec
    self.finishedAtEpochSec = finishedAtEpochSec
    self.exitCode = exitCode
    self.message = message
    self.log = log
  }
}
public protocol AppUpdateTransport: Sendable {
  func resolveInstallRepoRoot() -> String?
  func readCurrentCommit(repoRoot: String) -> String?
  func checkForUpdate(repoRoot: String?, channel: UpdateChannel) -> UpdateCheckResult
  func runUpdate(repoRoot: String, channel: UpdateChannel, targetRef: String?) -> (
    exitCode: Int32, log: String
  )
}
public final class DefaultAppUpdateTransport: AppUpdateTransport, @unchecked Sendable {
  private let installedCommit: String?

  public init(executable: URL? = Bundle.main.executableURL) {
    let marker = executable?.deletingLastPathComponent().appendingPathComponent("amatsubame.commit")
    let value = marker.flatMap { try? String(contentsOf: $0, encoding: .utf8) }?
      .trimmingCharacters(in: .whitespacesAndNewlines)
    installedCommit = value.flatMap { $0.count == 40 && $0.allSatisfy(\.isHexDigit) ? $0 : nil }
  }

  private struct InstallMeta: Decodable {
    let repoRoot: String?
    enum CodingKeys: String, CodingKey {
      case repoRoot = "repo_root"
    }
  }

  public func resolveInstallRepoRoot() -> String? {
    var home = FileManager.default.homeDirectoryForCurrentUser
    #if os(Windows)
      // install.ps1 と同じユーザープロファイルを参照する。
      if let profile = ProcessInfo.processInfo.environment["USERPROFILE"], !profile.isEmpty {
        home = URL(fileURLWithPath: profile)
      }
    #endif
    let metaURL =
      home
      .appendingPathComponent(".amatsubame")
      .appendingPathComponent("install.json")
    if let data = try? Data(contentsOf: metaURL),
      let meta = try? JSONDecoder().decode(InstallMeta.self, from: data),
      let root = meta.repoRoot,
      !root.isEmpty,
      FileManager.default.fileExists(atPath: root)
    {
      return root
    }
    let cwd = FileManager.default.currentDirectoryPath
    let probe = URL(fileURLWithPath: cwd).appendingPathComponent("Scripts/install.sh")
    if FileManager.default.fileExists(atPath: probe.path) {
      return cwd
    }
    return nil
  }

  public func readCurrentCommit(repoRoot: String) -> String? {
    installedCommit
  }

  func needsInstall(remote: String?) -> Bool {
    guard let remote else { return false }
    return installedCommit != remote
  }

  public func checkForUpdate(
    repoRoot: String?,
    channel: UpdateChannel = .stable
  ) -> UpdateCheckResult {
    let currentCommit = repoRoot.flatMap { readCurrentCommit(repoRoot: $0) }
    var latestTag: String?
    var releaseURL = AmatsubameInfo.releasesURL
    var latestCommit: String?
    var targetRef: String?
    var hasUpdate = false
    var notes: [String] = []

    // 1. GitHub Releases API から最新安定リリースタグを確認（未リリース 404 は正常扱い）
    if let rel = fetchLatestGitHubRelease() {
      latestTag = rel.tagName
      if let html = rel.htmlURL, !html.isEmpty {
        releaseURL = html
      }
    }

    switch channel {
    case .stable:
      if let repoRoot {
        _ = runGit(["fetch", "--quiet", "--tags", "origin"], cwd: repoRoot)
        if latestTag == nil {
          let tagsOut = runGit(["tag", "-l", "v[0-9]*.[0-9]*.[0-9]*"], cwd: repoRoot)
          if tagsOut.exitCode == 0 {
            let candidates = tagsOut.output.split(whereSeparator: \.isNewline).map(String.init)
            latestTag = Self.selectLatestStableTag(from: candidates)
          }
        }
        if let tag = latestTag {
          targetRef = tag
          let resolved = runGit(["rev-parse", "refs/tags/\(tag)^{commit}"], cwd: repoRoot)
          let hash = resolved.output.trimmingCharacters(in: .whitespacesAndNewlines)
          if resolved.exitCode == 0 && hash.count == 40 && hash.allSatisfy(\.isHexDigit) {
            latestCommit = hash
          }
          let normalizedTag = tag.hasPrefix("v") ? String(tag.dropFirst()) : tag
          let semVerCmp = Self.compareSemVer(normalizedTag, AmatsubameInfo.version)
          if let targetCommit = latestCommit {
            hasUpdate = needsInstall(remote: targetCommit)
            if hasUpdate {
              if semVerCmp > 0 {
                notes.append(
                  "新しい安定版リリース \(tag) (\(targetCommit.prefix(8))) をインストールできます。")
              } else if currentCommit == nil {
                notes.append(
                  "導入済みコミットが未記録です。安定版リリース \(tag) (\(targetCommit.prefix(8))) を適用できます。")
              } else {
                notes.append(
                  "安定版リリース \(tag) (\(targetCommit.prefix(8))) へ切り替えできます。")
              }
            }
          } else {
            hasUpdate = semVerCmp > 0
            notes.append("安定版リリース \(tag) のタグを取得できません。Git の接続と設定を確認してください。")
          }
        } else {
          notes.append(
            "公開済みの安定版リリースが見つかりません（開発版を使う場合は Nightly チャネルを選択してください）。")
        }
      } else if let tag = latestTag {
        targetRef = tag
        let normalizedTag = tag.hasPrefix("v") ? String(tag.dropFirst()) : tag
        if Self.compareSemVer(normalizedTag, AmatsubameInfo.version) > 0 {
          hasUpdate = true
          notes.append("新しい安定版リリース \(tag) が利用可能です。")
        }
      }

    case .nightly:
      if let repoRoot {
        let fetchRes = runGit(["fetch", "--quiet", "origin", "main"], cwd: repoRoot)
        if fetchRes.exitCode == 0 {
          let remote = runGit(["rev-parse", "origin/main"], cwd: repoRoot)
          let hash = remote.output.trimmingCharacters(in: .whitespacesAndNewlines)
          if remote.exitCode == 0 && hash.count == 40 && hash.allSatisfy(\.isHexDigit) {
            latestCommit = hash
          }
        }
        hasUpdate = needsInstall(remote: latestCommit)
        if let latestCommit {
          if hasUpdate {
            let reason = currentCommit == nil ? "導入済みコミットが未記録です。" : "Nightly 更新があります。"
            notes.append("\(reason) origin/main (\(latestCommit.prefix(8))) をインストールできます。")
          }
        } else {
          notes.append("origin/main を確認できません。Git の接続と設定を確認してください。")
        }
      } else if let tag = latestTag {
        let normalizedTag = tag.hasPrefix("v") ? String(tag.dropFirst()) : tag
        if Self.compareSemVer(normalizedTag, AmatsubameInfo.version) > 0 {
          hasUpdate = true
          notes.append("新しいリリース \(tag) が利用可能です。")
        }
      }
    }

    let message: String
    if !notes.isEmpty {
      message = notes.joined(separator: " ")
    } else if channel == .stable, let latestTag {
      if let latestCommit {
        message = "Stable は最新リリースです（\(latestTag) / commit \(latestCommit.prefix(8))）。"
      } else {
        message = "Stable は最新リリースです（v\(AmatsubameInfo.version) / 最新: \(latestTag)）。"
      }
    } else if channel == .nightly, let currentCommit {
      message = "Nightly は最新状態です（v\(AmatsubameInfo.version) / commit \(currentCommit.prefix(8))）。"
    } else if let latestTag {
      message = "最新バージョンです（v\(AmatsubameInfo.version) / 最新リリース: \(latestTag)）。"
    } else if let currentCommit {
      message = "最新状態です（v\(AmatsubameInfo.version) / commit \(currentCommit.prefix(8))）。"
    } else {
      message = "現在バージョンは v\(AmatsubameInfo.version) です（GitHub Releases をご確認ください）。"
    }

    return UpdateCheckResult(
      channel: channel,
      currentVersion: AmatsubameInfo.version,
      currentCommit: currentCommit,
      latestReleaseTag: latestTag,
      latestCommit: latestCommit,
      targetRef: targetRef,
      updateAvailable: hasUpdate,
      statusMessage: message,
      releaseURL: releaseURL
    )
  }

  public func runUpdate(
    repoRoot: String,
    channel: UpdateChannel = .stable,
    targetRef: String? = nil
  ) -> (exitCode: Int32, log: String) {
    let safeRef = targetRef.flatMap { Self.isValidReleaseTag($0) ? $0 : nil }
    // ソースリポジトリ未導入（スタンドアロンプリビルド導入）かつ stable チャネル時は
    // GitHub Releases のプリビルドアーカイブ＋SHA-256 検証で直接置換する。
    if channel == .stable && repoRoot.isEmpty
      && PrebuiltReleasePlatform.current.supportsPrebuiltAsset
    {
      let installDir =
        Bundle.main.executableURL?.deletingLastPathComponent()
        ?? URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
      do {
        let res = try PrebuiltReleaseUpdater.performUpdate(
          tag: safeRef,
          installDirectory: installDir
        )
        let log =
          "Updated \(res.assetName) (\(res.tag)) -> \(res.installDirectory)\n"
          + "Verified SHA-256: \(res.verifiedSHA256)\n"
          + "Updated items: \(res.updatedItems.joined(separator: ", "))\n"
        return (0, log)
      } catch {
        return (1, "Prebuilt update failed: \(error)\n")
      }
    }
    #if os(Windows)
      let script = URL(fileURLWithPath: repoRoot)
        .appendingPathComponent("Scripts")
        .appendingPathComponent("windows-self-update.ps1").path
      var args = [
        "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", script,
        "-ServerId", String(ProcessInfo.processInfo.processIdentifier),
        "-ServerDirectory", FileManager.default.currentDirectoryPath,
        "-Channel", channel.rawValue,
      ]
      if channel == .stable, let safeRef {
        args.append(contentsOf: ["-TargetRef", safeRef])
      }
      let res = runCommand(
        executable: "C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe",
        arguments: args,
        cwd: repoRoot
      )
    #else
      let script = URL(fileURLWithPath: repoRoot)
        .appendingPathComponent("Scripts")
        .appendingPathComponent("install.sh").path
      var args = ["bash", script, "--update", "--channel", channel.rawValue]
      if channel == .stable, let safeRef {
        args.append(contentsOf: ["--ref", safeRef])
      }
      let res = runCommand(
        executable: "/usr/bin/env",
        arguments: args,
        cwd: repoRoot
      )
    #endif
    return (res.exitCode, res.output)
  }

  // プレリリース（ハイフン付き）を除外した安定版 SemVer タグ（vX.Y.Z）の判定と最新選択。
  public static func isValidReleaseTag(_ tag: String) -> Bool {
    guard tag.hasPrefix("v") else { return false }
    let body = String(tag.dropFirst())
    guard !body.contains("-") else { return false }
    let parts = body.split(separator: ".", omittingEmptySubsequences: false)
    guard parts.count == 3 else { return false }
    return parts.allSatisfy { !$0.isEmpty && $0.allSatisfy(\.isNumber) }
  }

  public static func selectLatestStableTag(from tags: [String]) -> String? {
    let valid = tags.map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }.filter {
      isValidReleaseTag($0)
    }
    return valid.max { lhs, rhs in
      compareSemVer(String(lhs.dropFirst()), String(rhs.dropFirst())) < 0
    }
  }

  public static func compareSemVer(_ lhs: String, _ rhs: String) -> Int {
    func parse(_ s: String) -> [Int] {
      let core = s.split(separator: "-", maxSplits: 1).first.map(String.init) ?? s
      return core.split(separator: ".").map { Int($0) ?? 0 }
    }
    let a = parse(lhs)
    let b = parse(rhs)
    let count = max(a.count, b.count)
    for i in 0..<count {
      let va = i < a.count ? a[i] : 0
      let vb = i < b.count ? b[i] : 0
      if va != vb { return va < vb ? -1 : 1 }
    }
    return 0
  }

  private struct GitHubReleasePayload: Decodable {
    let tagName: String
    let htmlURL: String?
    enum CodingKeys: String, CodingKey {
      case tagName = "tag_name"
      case htmlURL = "html_url"
    }
  }

  private func fetchLatestGitHubRelease() -> GitHubReleasePayload? {
    guard
      let url = URL(string: "https://api.github.com/repos/mitsuharu/amatsubame/releases/latest")
    else {
      return nil
    }
    var req = URLRequest(url: url)
    req.timeoutInterval = 8
    req.setValue("amatsubame/\(AmatsubameInfo.version)", forHTTPHeaderField: "User-Agent")
    req.setValue("application/vnd.github+json", forHTTPHeaderField: "Accept")

    final class Box: @unchecked Sendable {
      var data: Data?
      var statusCode: Int = 0
    }
    let box = Box()
    let sem = DispatchSemaphore(value: 0)
    let task = URLSession.shared.dataTask(with: req) { data, response, _ in
      box.data = data
      box.statusCode = (response as? HTTPURLResponse)?.statusCode ?? 0
      sem.signal()
    }
    task.resume()
    sem.wait()

    guard box.statusCode == 200, let data = box.data else { return nil }
    return try? JSONDecoder().decode(GitHubReleasePayload.self, from: data)
  }

  private func runGit(_ args: [String], cwd: String) -> (exitCode: Int32, output: String) {
    #if os(Windows)
      return runCommand(
        executable: "C:\\Windows\\System32\\cmd.exe",
        arguments: ["/c", "git"] + args,
        cwd: cwd
      )
    #else
      return runCommand(
        executable: "/usr/bin/env",
        arguments: ["git"] + args,
        cwd: cwd
      )
    #endif
  }

  private func runCommand(
    executable: String,
    arguments: [String],
    cwd: String
  ) -> (exitCode: Int32, output: String) {
    let process = Process()
    process.executableURL = URL(fileURLWithPath: executable)
    process.arguments = arguments
    process.currentDirectoryURL = URL(fileURLWithPath: cwd)
    let pipe = Pipe()
    process.standardOutput = pipe
    process.standardError = pipe
    do {
      try process.run()
      let data = pipe.fileHandleForReading.readDataToEndOfFile()
      process.waitUntilExit()
      let text = String(data: data, encoding: .utf8) ?? ""
      return (process.terminationStatus, text)
    } catch {
      return (-1, "\(error)")
    }
  }
}
public final class AppUpdateManager: @unchecked Sendable {
  public static let shared = AppUpdateManager()

  private let transport: any AppUpdateTransport
  private let distributionChannelProvider: @Sendable () -> AmatsubameDistributionChannel
  private let lock = NSLock()
  private var jobState = UpdateJobState()

  public init(
    transport: any AppUpdateTransport = DefaultAppUpdateTransport(),
    distributionChannelProvider: @escaping @Sendable () -> AmatsubameDistributionChannel = {
      AmatsubameDistribution.currentChannel
    }
  ) {
    self.transport = transport
    self.distributionChannelProvider = distributionChannelProvider
  }

  public func aboutInfo(
    configPath: String,
    updateChannel: UpdateChannel = .stable
  ) -> AppAboutInfo {
    let distChannel = distributionChannelProvider()
    if distChannel.isStoreManaged {
      return AppAboutInfo(
        configPath: configPath,
        installRepoRoot: nil,
        currentCommit: nil,
        canSelfUpdate: false,
        updateChannel: .stable,
        distributionChannel: distChannel,
        storeUpdateGuidance: distChannel.updateGuidance
      )
    }
    let repoRoot = transport.resolveInstallRepoRoot()
    let commit = repoRoot.flatMap { transport.readCurrentCommit(repoRoot: $0) }
    let supportsPrebuiltStable =
      updateChannel == .stable && PrebuiltReleasePlatform.current.supportsPrebuiltAsset
    return AppAboutInfo(
      configPath: configPath,
      installRepoRoot: repoRoot,
      currentCommit: commit,
      canSelfUpdate: repoRoot != nil || supportsPrebuiltStable,
      updateChannel: updateChannel,
      distributionChannel: distChannel,
      storeUpdateGuidance: nil
    )
  }

  public func checkForUpdate(channel: UpdateChannel = .stable) -> UpdateCheckResult {
    let distChannel = distributionChannelProvider()
    if distChannel.isStoreManaged {
      return UpdateCheckResult(
        channel: .stable,
        currentVersion: AmatsubameInfo.version,
        currentCommit: nil,
        latestReleaseTag: nil,
        latestCommit: nil,
        targetRef: nil,
        updateAvailable: false,
        statusMessage: distChannel.updateGuidance
          ?? "ストア配信版のため、アプリ内更新チェックは無効化されています。",
        releaseURL: AmatsubameInfo.releasesURL
      )
    }
    let repoRoot = transport.resolveInstallRepoRoot()
    return transport.checkForUpdate(repoRoot: repoRoot, channel: channel)
  }

  public func currentJobState() -> UpdateJobState {
    lock.lock()
    defer { lock.unlock() }
    return jobState
  }

  public enum StartUpdateOutcome: Sendable {
    case started(UpdateJobState)
    case alreadyRunning(UpdateJobState)
    case unavailable(String)
  }

  public func startUpdate(
    channel: UpdateChannel = .stable,
    targetRef: String? = nil,
    asyncExecution: Bool = true
  ) -> StartUpdateOutcome {
    let distChannel = distributionChannelProvider()
    if distChannel.isStoreManaged {
      return .unavailable(
        distChannel.updateGuidance ?? "ストア配信版ではアプリ内自己更新は利用できません。"
      )
    }
    let resolvedRepoRoot = transport.resolveInstallRepoRoot()
    let canUsePrebuilt =
      channel == .stable && PrebuiltReleasePlatform.current.supportsPrebuiltAsset
    if resolvedRepoRoot == nil && !canUsePrebuilt {
      return .unavailable(
        "インストール元リポジトリ情報（~/.amatsubame/install.json）が見つかりません。先に ./Scripts/install.sh を実行してください。"
      )
    }
    let repoRoot = resolvedRepoRoot ?? ""

    lock.lock()
    if jobState.status == "running" {
      let current = jobState
      lock.unlock()
      return .alreadyRunning(current)
    }
    let startedAt = Int(Date().timeIntervalSince1970)
    let channelDesc =
      channel == .stable
      ? "安定版リリース\(targetRef.map { " (\($0))" } ?? "")"
      : "Nightly (origin/main)"
    let runningState = UpdateJobState(
      status: "running",
      startedAtEpochSec: startedAt,
      finishedAtEpochSec: nil,
      exitCode: nil,
      message: "\(channelDesc) の取得とリリース再ビルドを実行中です...",
      log: ""
    )
    jobState = runningState
    lock.unlock()

    let work: @Sendable () -> Void = { [weak self] in
      guard let self else { return }
      let result = self.transport.runUpdate(
        repoRoot: repoRoot,
        channel: channel,
        targetRef: targetRef
      )
      let finishedAt = Int(Date().timeIntervalSince1970)
      let finalState = UpdateJobState(
        status: result.exitCode == 0 ? "succeeded" : "failed",
        startedAtEpochSec: startedAt,
        finishedAtEpochSec: finishedAt,
        exitCode: result.exitCode,
        message: result.exitCode == 0
          ? "アップデート（\(channelDesc)）が完了しました。新しいバージョンを反映するため amatsubame を再起動してください。"
          : "アップデートに失敗しました（終了コード: \(result.exitCode)）。ログを確認してください。",
        log: result.log
      )
      self.lock.lock()
      self.jobState = finalState
      self.lock.unlock()
    }

    if asyncExecution {
      Thread.detachNewThread(work)
    } else {
      work()
    }
    return .started(currentJobState())
  }
}
