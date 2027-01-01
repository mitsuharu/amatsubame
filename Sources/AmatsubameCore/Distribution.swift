import Foundation

#if os(Windows)
  import WinSDK
#endif

// 配布チャネル種別（GitHub 直接配布 / Mac App Store / Microsoft Store）。
// ストア配信版ではアプリ内自己更新を無効化し、macOS サンドボックス環境では
// アプリコンテナ内の Application Support 配下を既定データディレクトリとして使う。
public enum AmatsubameDistributionChannel: String, Sendable, Codable, Equatable, CaseIterable {
  case standalone = "standalone"
  case macAppStore = "mac_app_store"
  case microsoftStore = "microsoft_store"

  public init?(parsing raw: String) {
    switch raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
    case "standalone", "direct", "github":
      self = .standalone
    case "mac_app_store", "mas", "appstore", "macappstore":
      self = .macAppStore
    case "microsoft_store", "msstore", "msix", "microsoftstore":
      self = .microsoftStore
    default:
      return nil
    }
  }

  public var isStoreManaged: Bool {
    self != .standalone
  }

  public var displayName: String {
    switch self {
    case .standalone:
      return "Standalone"
    case .macAppStore:
      return "Mac App Store"
    case .microsoftStore:
      return "Microsoft Store"
    }
  }

  public var updateGuidance: String? {
    switch self {
    case .standalone:
      return nil
    case .macAppStore:
      return "このビルドは Mac App Store 版です。アップデートは App Store アプリから行ってください。"
    case .microsoftStore:
      return "このビルドは Microsoft Store 版です。アップデートは Microsoft Store アプリまたは winget upgrade から行ってください。"
    }
  }

  public var uninstallGuidance: String? {
    switch self {
    case .standalone:
      return nil
    case .macAppStore:
      return "Mac App Store 版は Finder の「アプリケーション」フォルダまたは Launchpad から削除してください。"
    case .microsoftStore:
      return "Microsoft Store 版は Windows の「設定 > アプリ > インストールされているアプリ」からアンインストールしてください。"
    }
  }
}

public enum AmatsubameDistribution {
  public static let channelEnvKey = "AMATSUBAME_DISTRIBUTION_CHANNEL"
  public static let dataDirEnvKey = "AMATSUBAME_DATA_DIR"

  public static var isMacAppStoreCompileFlagEnabled: Bool {
    #if MAC_APP_STORE
      return true
    #else
      return false
    #endif
  }

  public static var currentChannel: AmatsubameDistributionChannel {
    detectChannel()
  }

  public static func detectChannel(
    environment: [String: String] = ProcessInfo.processInfo.environment,
    executablePath: String? = Bundle.main.executableURL?.path,
    appStoreReceiptExists: Bool? = nil,
    hasWindowsPackageIdentity: Bool? = nil,
    isMacAppStoreBuild: Bool = Self.isMacAppStoreCompileFlagEnabled,
    isMacOSHost: Bool? = nil,
    isWindowsHost: Bool? = nil
  ) -> AmatsubameDistributionChannel {
    // テストや検証で配布チャネルを明示的に上書きできるように環境変数を最優先とする。
    if let raw = environment[channelEnvKey],
      let parsed = AmatsubameDistributionChannel(parsing: raw)
    {
      return parsed
    }
    if isMacAppStoreBuild {
      return .macAppStore
    }
    let resolvedIsMacOS = isMacOSHost ?? defaultIsMacOSHost
    if resolvedIsMacOS {
      if appStoreReceiptExists ?? defaultAppStoreReceiptExists() {
        return .macAppStore
      }
      if let sandboxId = environment["APP_SANDBOX_CONTAINER_ID"], !sandboxId.isEmpty {
        return .macAppStore
      }
    }
    let resolvedIsWindows = isWindowsHost ?? defaultIsWindowsHost
    if resolvedIsWindows {
      if hasWindowsPackageIdentity ?? defaultWindowsPackageIdentityPresent() {
        return .microsoftStore
      }
      if let exe = executablePath {
        let normalized = exe.replacingOccurrences(of: "\\", with: "/").lowercased()
        if normalized.contains("/windowsapps/") {
          return .microsoftStore
        }
      }
    }
    return .standalone
  }

  // 設定・セッション・キャッシュの既定ベースディレクトリを返す。
  // macOS App Sandbox / Mac App Store 版ではホーム直下 `~/.amatsubame` への書き込みが
  // 制限されるため、サンドボックスコンテナ内の `Application Support/amatsubame` を使用する。
  public static func defaultDataDirectoryURL(
    environment: [String: String] = ProcessInfo.processInfo.environment,
    channel: AmatsubameDistributionChannel? = nil,
    homeDirectory: URL = FileManager.default.homeDirectoryForCurrentUser,
    applicationSupportDirectory: URL? = FileManager.default.urls(
      for: .applicationSupportDirectory, in: .userDomainMask
    ).first
  ) -> URL {
    if let custom = environment[dataDirEnvKey], !custom.isEmpty {
      return URL(fileURLWithPath: custom, isDirectory: true)
    }
    let resolvedChannel = channel ?? detectChannel(environment: environment)
    let isSandboxed = !(environment["APP_SANDBOX_CONTAINER_ID"] ?? "").isEmpty
    if resolvedChannel == .macAppStore || isSandboxed {
      if let appSupport = applicationSupportDirectory {
        return appSupport.appendingPathComponent("amatsubame", isDirectory: true)
      }
      return
        homeDirectory
        .appendingPathComponent("Library", isDirectory: true)
        .appendingPathComponent("Application Support", isDirectory: true)
        .appendingPathComponent("amatsubame", isDirectory: true)
    }
    return homeDirectory.appendingPathComponent(".amatsubame", isDirectory: true)
  }

  private static var defaultIsMacOSHost: Bool {
    #if os(macOS)
      return true
    #else
      return false
    #endif
  }

  private static var defaultIsWindowsHost: Bool {
    #if os(Windows)
      return true
    #else
      return false
    #endif
  }

  private static func defaultAppStoreReceiptExists() -> Bool {
    #if os(macOS)
      // macOS 15+ で非推奨となった Bundle.main.appStoreReceiptURL を避け、
      // バンドル内の _MASReceipt/receipt を直接確認してビルド警告を出さないようにする。
      let receiptURL = Bundle.main.bundleURL
        .appendingPathComponent("Contents", isDirectory: true)
        .appendingPathComponent("_MASReceipt", isDirectory: true)
        .appendingPathComponent("receipt", isDirectory: false)
      return FileManager.default.fileExists(atPath: receiptURL.path)
    #else
      return false
    #endif
  }

  private static func defaultWindowsPackageIdentityPresent() -> Bool {
    #if os(Windows)
      // kernel32.dll の GetCurrentPackageFullName を動的解決し、追加リンク設定なしで
      // MSIX / Microsoft Store パッケージ ID の有無を判定する。
      guard let kernel32 = GetModuleHandleA("kernel32.dll"),
        let sym = GetProcAddress(kernel32, "GetCurrentPackageFullName")
      else {
        return false
      }
      typealias GetCurrentPackageFullNameFn =
        @convention(c) (
          UnsafeMutablePointer<UInt32>?,
          UnsafeMutablePointer<UInt16>?
        ) -> Int32
      let fn = unsafeBitCast(sym, to: GetCurrentPackageFullNameFn.self)
      var length: UInt32 = 0
      let rc = fn(&length, nil)
      // ERROR_INSUFFICIENT_BUFFER (122) はパッケージ ID が存在することを示す。
      return rc == 122 || rc == 0
    #else
      return false
    #endif
  }
}
