import AmatsubameCore
import AmatsubameServer
import Foundation
import Testing

private final class RecordingUpdateTransport: AppUpdateTransport, @unchecked Sendable {
  private let lock = NSLock()
  private var _checkCount = 0
  private var _runCount = 0

  var checkCount: Int {
    lock.lock()
    defer { lock.unlock() }
    return _checkCount
  }

  var runCount: Int {
    lock.lock()
    defer { lock.unlock() }
    return _runCount
  }

  func resolveInstallRepoRoot() -> String? {
    "/tmp/fake-repo"
  }

  func readCurrentCommit(repoRoot: String) -> String? {
    "0123456789abcdef0123456789abcdef01234567"
  }

  func checkForUpdate(repoRoot: String?, channel: UpdateChannel) -> UpdateCheckResult {
    lock.lock()
    _checkCount += 1
    lock.unlock()
    return UpdateCheckResult(
      channel: channel,
      currentVersion: AmatsubameInfo.version,
      latestReleaseTag: "v9.9.9",
      targetRef: "v9.9.9",
      updateAvailable: true,
      statusMessage: "Update available"
    )
  }

  func runUpdate(repoRoot: String, channel: UpdateChannel, targetRef: String?) -> (
    exitCode: Int32, log: String
  ) {
    lock.lock()
    _runCount += 1
    lock.unlock()
    return (0, "ok")
  }
}

@Suite("Phase 37-1: Distribution Channel Detection & Store-Safe Runtime Tests")
struct Phase37DistributionAndStoreTests {
  @Test("AmatsubameDistributionChannel の文字列パースとメタデータが正しい")
  func distributionChannelParsingAndMetadata() {
    #expect(AmatsubameDistributionChannel(parsing: "standalone") == .standalone)
    #expect(AmatsubameDistributionChannel(parsing: "direct") == .standalone)
    #expect(AmatsubameDistributionChannel(parsing: "mac_app_store") == .macAppStore)
    #expect(AmatsubameDistributionChannel(parsing: "MAS") == .macAppStore)
    #expect(AmatsubameDistributionChannel(parsing: "microsoft_store") == .microsoftStore)
    #expect(AmatsubameDistributionChannel(parsing: "msix") == .microsoftStore)
    #expect(AmatsubameDistributionChannel(parsing: "unknown") == nil)

    #expect(!AmatsubameDistributionChannel.standalone.isStoreManaged)
    #expect(AmatsubameDistributionChannel.standalone.updateGuidance == nil)
    #expect(AmatsubameDistributionChannel.macAppStore.isStoreManaged)
    #expect(AmatsubameDistributionChannel.macAppStore.updateGuidance?.contains("App Store") == true)
    #expect(AmatsubameDistributionChannel.microsoftStore.isStoreManaged)
    #expect(
      AmatsubameDistributionChannel.microsoftStore.updateGuidance?.contains("Microsoft Store")
        == true
    )
  }

  @Test("AmatsubameDistribution.detectChannel が全プラットフォームのストアシグナルを正しく判定する")
  func distributionChannelDetectionSignals() {
    // 1. 環境変数オーバーライドが最優先
    #expect(
      AmatsubameDistribution.detectChannel(
        environment: [AmatsubameDistribution.channelEnvKey: "mac_app_store"],
        executablePath: "/usr/local/bin/amatsubame",
        appStoreReceiptExists: false,
        hasWindowsPackageIdentity: false,
        isMacAppStoreBuild: false,
        isMacOSHost: false,
        isWindowsHost: false
      ) == .macAppStore
    )
    #expect(
      AmatsubameDistribution.detectChannel(
        environment: [AmatsubameDistribution.channelEnvKey: "standalone"],
        executablePath: "C:\\Program Files\\WindowsApps\\Amatsubame\\amatsubame.exe",
        appStoreReceiptExists: true,
        hasWindowsPackageIdentity: true,
        isMacAppStoreBuild: true,
        isMacOSHost: true,
        isWindowsHost: true
      ) == .standalone
    )

    // 2. MAC_APP_STORE コンパイルフラグ
    #expect(
      AmatsubameDistribution.detectChannel(
        environment: [:],
        executablePath: "/Applications/Amatsubame.app/Contents/MacOS/amatsubame",
        appStoreReceiptExists: false,
        hasWindowsPackageIdentity: false,
        isMacAppStoreBuild: true,
        isMacOSHost: true,
        isWindowsHost: false
      ) == .macAppStore
    )

    // 3. macOS _MASReceipt / App Sandbox コンテナ検出
    #expect(
      AmatsubameDistribution.detectChannel(
        environment: [:],
        executablePath: "/Applications/Amatsubame.app/Contents/MacOS/amatsubame",
        appStoreReceiptExists: true,
        hasWindowsPackageIdentity: false,
        isMacAppStoreBuild: false,
        isMacOSHost: true,
        isWindowsHost: false
      ) == .macAppStore
    )
    #expect(
      AmatsubameDistribution.detectChannel(
        environment: ["APP_SANDBOX_CONTAINER_ID": "io.github.mitsuharu.amatsubame"],
        executablePath: "/Applications/Amatsubame.app/Contents/MacOS/amatsubame",
        appStoreReceiptExists: false,
        hasWindowsPackageIdentity: false,
        isMacAppStoreBuild: false,
        isMacOSHost: true,
        isWindowsHost: false
      ) == .macAppStore
    )

    // 4. Windows MSIX パッケージ ID または WindowsApps パス検出
    #expect(
      AmatsubameDistribution.detectChannel(
        environment: [:],
        executablePath: "C:\\custom\\amatsubame.exe",
        appStoreReceiptExists: false,
        hasWindowsPackageIdentity: true,
        isMacAppStoreBuild: false,
        isMacOSHost: false,
        isWindowsHost: true
      ) == .microsoftStore
    )
    #expect(
      AmatsubameDistribution.detectChannel(
        environment: [:],
        executablePath:
          "C:\\Program Files\\WindowsApps\\mitsuharu.amatsubame_1.0.0\\amatsubame.exe",
        appStoreReceiptExists: false,
        hasWindowsPackageIdentity: false,
        isMacAppStoreBuild: false,
        isMacOSHost: false,
        isWindowsHost: true
      ) == .microsoftStore
    )

    // 5. 通常ビルドは standalone
    #expect(
      AmatsubameDistribution.detectChannel(
        environment: [:],
        executablePath: "/usr/local/bin/amatsubame",
        appStoreReceiptExists: false,
        hasWindowsPackageIdentity: false,
        isMacAppStoreBuild: false,
        isMacOSHost: false,
        isWindowsHost: false
      ) == .standalone
    )
  }

  @Test("defaultDataDirectoryURL が Mac App Store サンドボックス時のみ Application Support を使う")
  func defaultDataDirectoryResolution() {
    let fakeHome = URL(fileURLWithPath: "/tmp/amatsubame-home", isDirectory: true)
    let fakeAppSupport = URL(
      fileURLWithPath: "/tmp/amatsubame-container/Library/Application Support",
      isDirectory: true
    )

    let standaloneDir = AmatsubameDistribution.defaultDataDirectoryURL(
      environment: [:],
      channel: .standalone,
      homeDirectory: fakeHome,
      applicationSupportDirectory: fakeAppSupport
    )
    #expect(standaloneDir.lastPathComponent == ".amatsubame")
    #expect(standaloneDir.deletingLastPathComponent().path == fakeHome.path)

    let msStoreDir = AmatsubameDistribution.defaultDataDirectoryURL(
      environment: [:],
      channel: .microsoftStore,
      homeDirectory: fakeHome,
      applicationSupportDirectory: fakeAppSupport
    )
    #expect(msStoreDir.lastPathComponent == ".amatsubame")

    let masDir = AmatsubameDistribution.defaultDataDirectoryURL(
      environment: [:],
      channel: .macAppStore,
      homeDirectory: fakeHome,
      applicationSupportDirectory: fakeAppSupport
    )
    #expect(masDir.lastPathComponent == "amatsubame")
    #expect(masDir.deletingLastPathComponent().path == fakeAppSupport.path)

    let customDir = AmatsubameDistribution.defaultDataDirectoryURL(
      environment: [AmatsubameDistribution.dataDirEnvKey: "/tmp/custom-amatsubame-data"],
      channel: .macAppStore,
      homeDirectory: fakeHome,
      applicationSupportDirectory: fakeAppSupport
    )
    #expect(customDir.lastPathComponent == "custom-amatsubame-data")
  }

  @Test("ストア配信版では AppUpdateManager がアプリ内更新確認・自己更新を完全に抑止する")
  func storeManagedUpdateManagerBlocksSelfUpdate() {
    for storeChannel in [
      AmatsubameDistributionChannel.macAppStore,
      AmatsubameDistributionChannel.microsoftStore,
    ] {
      let transport = RecordingUpdateTransport()
      let manager = AppUpdateManager(
        transport: transport,
        distributionChannelProvider: { storeChannel }
      )

      let about = manager.aboutInfo(configPath: "/tmp/config.json", updateChannel: .nightly)
      #expect(about.canSelfUpdate == false)
      #expect(about.distributionChannel == storeChannel)
      #expect(about.storeUpdateGuidance == storeChannel.updateGuidance)
      #expect(about.installRepoRoot == nil)
      #expect(about.updateChannel == .stable)

      let check = manager.checkForUpdate(channel: .stable)
      #expect(check.updateAvailable == false)
      #expect(check.statusMessage == storeChannel.updateGuidance)
      #expect(transport.checkCount == 0)

      let outcome = manager.startUpdate(channel: .stable, asyncExecution: false)
      switch outcome {
      case .unavailable(let reason):
        #expect(reason == storeChannel.updateGuidance)
      default:
        Issue.record("Expected .unavailable for store distribution \(storeChannel), got \(outcome)")
      }
      #expect(transport.runCount == 0)
    }
  }

  @Test("Standalone 配布では AppUpdateManager が通常どおり更新確認・自己更新できる")
  func standaloneUpdateManagerAllowsSelfUpdate() {
    let transport = RecordingUpdateTransport()
    let manager = AppUpdateManager(
      transport: transport,
      distributionChannelProvider: { .standalone }
    )

    let about = manager.aboutInfo(configPath: "/tmp/config.json", updateChannel: .stable)
    #expect(about.canSelfUpdate == true)
    #expect(about.distributionChannel == .standalone)
    #expect(about.storeUpdateGuidance == nil)

    let check = manager.checkForUpdate(channel: .stable)
    #expect(check.updateAvailable == true)
    #expect(transport.checkCount == 1)

    let outcome = manager.startUpdate(channel: .stable, targetRef: "v9.9.9", asyncExecution: false)
    switch outcome {
    case .started(let state):
      #expect(state.status == "succeeded")
    default:
      Issue.record("Expected .started for standalone distribution, got \(outcome)")
    }
    #expect(transport.runCount == 1)
  }

  @Test("PrebuiltReleasePlatform が macOS arm64 を含む 3 プラットフォームの既定アーキテクチャを返す")
  func prebuiltPlatformDefaultArchitectures() throws {
    #expect(PrebuiltReleasePlatform.linux.defaultArchitecture == "x86_64")
    #expect(PrebuiltReleasePlatform.windows.defaultArchitecture == "x86_64")
    #expect(PrebuiltReleasePlatform.macos.defaultArchitecture == "arm64")
    #expect(PrebuiltReleasePlatform.macos.supportsPrebuiltAsset)

    let macAsset = try #require(
      PrebuiltReleaseUpdater.assetFileName(tag: "v1.0.0", platform: .macos)
    )
    #expect(macAsset == "amatsubame-v1.0.0-macos-arm64.tar.gz")
  }
}
