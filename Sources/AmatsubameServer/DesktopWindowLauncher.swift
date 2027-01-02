import Foundation

#if canImport(Glibc)
  import Glibc
#elseif os(macOS) && canImport(AppKit) && canImport(WebKit)
  import AppKit
  import WebKit
#endif

// Studio UI の起動モード（ネイティブ独立ウィンドウ / 既定ブラウザ / ヘッドレス）。
public enum StudioLaunchMode: String, Sendable, Equatable {
  case window
  case browser
  case headless

  public static func resolve(
    defaultMode: StudioLaunchMode,
    openWindowFlag: Bool,
    openBrowserFlag: Bool,
    noOpenFlag: Bool
  ) -> StudioLaunchMode {
    if noOpenFlag {
      return .headless
    }
    if openBrowserFlag {
      return .browser
    }
    if openWindowFlag {
      return .window
    }
    return defaultMode
  }
}

public struct DesktopWindowConfig: Sendable, Equatable {
  public let url: String
  public let title: String
  public let width: Int
  public let height: Int
  public let profileDir: URL
  public let keepServerAliveAfterWindowClose: Bool

  public init(
    url: String,
    title: String = "amatsubame Studio",
    width: Int = 1360,
    height: Int = 880,
    profileDir: URL = DesktopWindowConfig.defaultProfileDir(),
    keepServerAliveAfterWindowClose: Bool = false
  ) {
    self.url = url
    self.title = title
    self.width = max(640, width)
    self.height = max(480, height)
    self.profileDir = profileDir
    self.keepServerAliveAfterWindowClose = keepServerAliveAfterWindowClose
  }

  public static func defaultProfileDir() -> URL {
    #if os(Windows)
      if let localAppData = ProcessInfo.processInfo.environment["LOCALAPPDATA"],
        !localAppData.isEmpty
      {
        return URL(fileURLWithPath: localAppData, isDirectory: true)
          .appendingPathComponent("amatsubame", isDirectory: true)
          .appendingPathComponent("studio-window", isDirectory: true)
      }
    #endif
    return AppSettings.defaultConfigURL()
      .deletingLastPathComponent()
      .appendingPathComponent("studio-window", isDirectory: true)
  }
}

public enum DesktopWindowPlatform: String, Sendable, Equatable {
  case windows
  case linux
  case macos
}

public enum DesktopWindowBackend: Sendable, Equatable, CustomStringConvertible {
  case macOSWKWebView
  case linuxWebKitGTK(webkitLib: String, gtkLib: String)
  case chromiumAppWindow(executablePath: String, displayName: String)
  case defaultBrowser

  public var description: String {
    switch self {
    case .macOSWKWebView:
      return "macOS WKWebView"
    case .linuxWebKitGTK(let webkitLib, _):
      return "Linux WebKitGTK (\(webkitLib))"
    case .chromiumAppWindow(_, let displayName):
      return "\(displayName) Standalone Window"
    case .defaultBrowser:
      return "Default Browser"
    }
  }
}

public enum DesktopWindowRunOutcome: Sendable, Equatable {
  // 独立ウィンドウがユーザー操作で閉じられた（サーバーも終了してよい）。
  case windowClosed
  // 既定ブラウザまたは既存ウィンドウへ委譲したため、サーバーを継続稼働させる。
  case keepServerRunning(reason: String)
}

public enum DesktopWindowLauncher {
  public static let webAppManifestData: Data = {
    let json = """
      {
        "name": "amatsubame Studio",
        "short_name": "amatsubame",
        "description": "Local Qwen4 LLM Inference Studio & OpenAI-compatible Server",
        "start_url": "/",
        "display": "standalone",
        "background_color": "#0b0f17",
        "theme_color": "#0b0f17",
        "icons": [
          {
            "src": "/icon.png",
            "sizes": "512x512",
            "type": "image/png"
          }
        ]
      }
      """
    return Data(json.utf8)
  }()

  // Chromium 系（Microsoft Edge / Chrome / Chromium / Brave）の独立アプリウィンドウ起動引数を生成する。
  public static func buildChromiumAppArguments(config: DesktopWindowConfig) -> [String] {
    [
      "--app=\(config.url)",
      "--window-size=\(config.width),\(config.height)",
      "--new-window",
      "--no-first-run",
      "--no-default-browser-check",
      "--user-data-dir=\(config.profileDir.path)",
    ]
  }

  public static func currentPlatform() -> DesktopWindowPlatform {
    #if os(Windows)
      return .windows
    #elseif os(macOS)
      return .macos
    #else
      return .linux
    #endif
  }

  // 環境に応じた最適なデスクトップウィンドウバックエンドを判定する（テスト時はファイル・環境・ライブラリ存在を注入可能）。
  public static func detectBackend(
    platform: DesktopWindowPlatform = currentPlatform(),
    environment: [String: String] = ProcessInfo.processInfo.environment,
    fileExists: (String) -> Bool = { FileManager.default.fileExists(atPath: $0) },
    canLoadSharedLibrary: (String) -> Bool = { Self.probeDynamicLibrary($0) }
  ) -> DesktopWindowBackend {
    switch platform {
    case .macos:
      return .macOSWKWebView

    case .windows:
      let programFilesX86 = environment["ProgramFiles(x86)"] ?? #"C:\Program Files (x86)"#
      let programFiles = environment["ProgramFiles"] ?? #"C:\Program Files"#
      let localAppData = environment["LOCALAPPDATA"] ?? ""
      var candidates: [(path: String, name: String)] = [
        (#"\#(programFilesX86)\Microsoft\Edge\Application\msedge.exe"#, "Microsoft Edge"),
        (#"\#(programFiles)\Microsoft\Edge\Application\msedge.exe"#, "Microsoft Edge"),
        (#"\#(programFiles)\Google\Chrome\Application\chrome.exe"#, "Google Chrome"),
        (#"\#(programFilesX86)\Google\Chrome\Application\chrome.exe"#, "Google Chrome"),
        (
          #"\#(programFiles)\BraveSoftware\Brave-Browser\Application\brave.exe"#,
          "Brave"
        ),
      ]
      if !localAppData.isEmpty {
        candidates.append(
          (#"\#(localAppData)\Google\Chrome\Application\chrome.exe"#, "Google Chrome")
        )
        candidates.append(
          (#"\#(localAppData)\BraveSoftware\Brave-Browser\Application\brave.exe"#, "Brave")
        )
      }
      for candidate in candidates where fileExists(candidate.path) {
        return .chromiumAppWindow(executablePath: candidate.path, displayName: candidate.name)
      }
      return .defaultBrowser

    case .linux:
      let hasDisplay =
        !(environment["DISPLAY"] ?? "").isEmpty
        || !(environment["WAYLAND_DISPLAY"] ?? "").isEmpty
      guard hasDisplay else {
        return .defaultBrowser
      }

      // Linux では WebKitGTK が入っていればビルド時ヘッダ依存なしで dlopen 経由のネイティブウィンドウを起動する。
      let gtkLib = "libgtk-3.so.0"
      if canLoadSharedLibrary(gtkLib) {
        for webkitLib in ["libwebkit2gtk-4.1.so.0", "libwebkit2gtk-4.0.so.37"] {
          if canLoadSharedLibrary(webkitLib) {
            return .linuxWebKitGTK(webkitLib: webkitLib, gtkLib: gtkLib)
          }
        }
      }

      let pathEntries = (environment["PATH"] ?? "/usr/bin:/usr/local/bin:/snap/bin")
        .split(separator: ":")
        .map(String.init)
      let linuxBrowsers: [(bin: String, name: String)] = [
        ("chromium", "Chromium"),
        ("chromium-browser", "Chromium"),
        ("google-chrome", "Google Chrome"),
        ("microsoft-edge", "Microsoft Edge"),
        ("brave-browser", "Brave"),
      ]
      for browser in linuxBrowsers {
        for dir in pathEntries where !dir.isEmpty {
          let full = dir.hasSuffix("/") ? "\(dir)\(browser.bin)" : "\(dir)/\(browser.bin)"
          if fileExists(full) {
            return .chromiumAppWindow(executablePath: full, displayName: browser.name)
          }
        }
      }
      return .defaultBrowser
    }
  }

  public static func openInDefaultBrowser(_ urlString: String) {
    let process = Process()
    #if os(macOS)
      process.executableURL = URL(fileURLWithPath: "/usr/bin/open")
      process.arguments = [urlString]
    #elseif os(Windows)
      process.executableURL = URL(fileURLWithPath: "C:\\Windows\\System32\\cmd.exe")
      process.arguments = ["/c", "start", "", urlString]
    #else
      process.executableURL = URL(fileURLWithPath: "/usr/bin/env")
      process.arguments = ["xdg-open", urlString]
    #endif
    process.standardOutput = Pipe()
    process.standardError = Pipe()
    try? process.run()
  }

  public static func launch(config: DesktopWindowConfig) -> DesktopWindowRunOutcome {
    let backend = detectBackend()
    print("  desktop window: \(backend.description)")

    switch backend {
    case .macOSWKWebView:
      #if os(macOS) && canImport(AppKit) && canImport(WebKit)
        runMacOSWindow(config: config)
        return config.keepServerAliveAfterWindowClose
          ? .keepServerRunning(reason: "keep-alive enabled")
          : .windowClosed
      #else
        openInDefaultBrowser(config.url)
        return .keepServerRunning(reason: "AppKit/WebKit unavailable")
      #endif

    case .linuxWebKitGTK(let webkitLib, let gtkLib):
      #if os(Linux)
        if runLinuxWebKitGTKWindow(config: config, webkitLib: webkitLib, gtkLib: gtkLib) {
          return config.keepServerAliveAfterWindowClose
            ? .keepServerRunning(reason: "keep-alive enabled")
            : .windowClosed
        }
      #endif
      openInDefaultBrowser(config.url)
      return .keepServerRunning(reason: "WebKitGTK initialization fell back to browser")

    case .chromiumAppWindow(let executablePath, _):
      try? FileManager.default.createDirectory(
        at: config.profileDir,
        withIntermediateDirectories: true
      )
      let process = Process()
      process.executableURL = URL(fileURLWithPath: executablePath)
      process.arguments = buildChromiumAppArguments(config: config)
      process.standardOutput = Pipe()
      process.standardError = Pipe()
      let startedAt = Date()
      do {
        try process.run()
      } catch {
        openInDefaultBrowser(config.url)
        return .keepServerRunning(reason: "failed to launch standalone window: \(error)")
      }
      if config.keepServerAliveAfterWindowClose {
        return .keepServerRunning(reason: "keep-alive enabled")
      }
      process.waitUntilExit()
      let elapsed = Date().timeIntervalSince(startedAt)
      // 既存ブラウザインスタンスへ委譲されて即座に終了した場合は、サーバーを落とさず待受を維持する。
      if elapsed < 2.0 {
        return .keepServerRunning(
          reason: "standalone window delegated to an existing browser session"
        )
      }
      return .windowClosed

    case .defaultBrowser:
      openInDefaultBrowser(config.url)
      return .keepServerRunning(reason: "no standalone window backend detected")
    }
  }

  #if os(Linux)
    final class PersistentDynamicLibraryCache: @unchecked Sendable {
      typealias OpenFunction = @Sendable (String, Int32) -> UnsafeMutableRawPointer?

      private let lock = NSLock()
      private let openLibrary: OpenFunction
      private var entries: [String: (handle: UnsafeMutableRawPointer, resolvedNow: Bool)] = [:]

      init(
        openLibrary: @escaping OpenFunction = { name, flags in
          dlopen(name, flags)
        }
      ) {
        self.openLibrary = openLibrary
      }

      /// 共有ライブラリを `RTLD_NODELETE` 付きでプロセス寿命まで保持して開く。
      /// WebKitGTK / JavaScriptCore / GTK3 / GLib (GObject) はプロセス終了まで生き続ける
      /// バックグラウンドスレッドやグローバル型登録を持つため `dlclose()` 非対応であり、
      /// 終了時にアンマップすると残存スレッドが未マップ VMA を実行して SIGSEGV する。
      /// そのためハンドルをキャッシュに保持し、意図的に `dlclose()` しない。
      func retain(_ name: String, resolveNow: Bool) -> UnsafeMutableRawPointer? {
        guard !name.isEmpty else { return nil }
        lock.lock()
        defer { lock.unlock() }

        if let cached = entries[name], !resolveNow || cached.resolvedNow {
          return cached.handle
        }
        let bindFlag: Int32 = resolveNow ? RTLD_NOW : RTLD_LAZY
        guard let handle = openLibrary(name, bindFlag | RTLD_LOCAL | RTLD_NODELETE) else {
          return nil
        }
        entries[name] = (handle: handle, resolvedNow: resolveNow)
        return handle
      }
    }

    private static let persistentDynamicLibraries = PersistentDynamicLibraryCache()

    /// Linux 向け共有ライブラリをアンロード禁止（`RTLD_NODELETE`）でプロセス寿命まで保持して開く。
    /// 返却されたハンドルに対して `dlclose()` を呼んではならない。
    static func retainDynamicLibrary(_ name: String, resolveNow: Bool = true)
      -> UnsafeMutableRawPointer?
    {
      persistentDynamicLibraries.retain(name, resolveNow: resolveNow)
    }
  #endif

  public static func probeDynamicLibrary(_ name: String) -> Bool {
    #if os(Linux)
      return retainDynamicLibrary(name, resolveNow: false) != nil
    #else
      _ = name
      return false
    #endif
  }

  // MARK: - Linux Native WebKitGTK (dlopen — ビルド時ヘッダ依存ゼロ)

  #if os(Linux)
    private static func runLinuxWebKitGTKWindow(
      config: DesktopWindowConfig,
      webkitLib: String,
      gtkLib: String
    ) -> Bool {
      guard let gtkHandle = retainDynamicLibrary(gtkLib, resolveNow: true) else { return false }
      guard let webkitHandle = retainDynamicLibrary(webkitLib, resolveNow: true) else {
        return false
      }

      typealias GtkInitCheck =
        @convention(c) (
          UnsafeMutablePointer<Int32>?, UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>?
        ) -> Int32
      typealias GtkWindowNew = @convention(c) (Int32) -> UnsafeMutableRawPointer?
      typealias GtkWindowSetTitle =
        @convention(c) (
          UnsafeMutableRawPointer?, UnsafePointer<CChar>?
        ) -> Void
      typealias GtkWindowSetDefaultSize =
        @convention(c) (
          UnsafeMutableRawPointer?, Int32, Int32
        ) -> Void
      typealias GtkContainerAdd =
        @convention(c) (
          UnsafeMutableRawPointer?, UnsafeMutableRawPointer?
        ) -> Void
      typealias GtkWidgetShowAll = @convention(c) (UnsafeMutableRawPointer?) -> Void
      typealias GtkMain = @convention(c) () -> Void
      typealias GSignalConnectData =
        @convention(c) (
          UnsafeMutableRawPointer?,
          UnsafePointer<CChar>?,
          UnsafeMutableRawPointer?,
          UnsafeMutableRawPointer?,
          UnsafeMutableRawPointer?,
          UInt32
        ) -> UInt
      typealias WebKitWebViewNew = @convention(c) () -> UnsafeMutableRawPointer?
      typealias WebKitWebViewLoadUri =
        @convention(c) (
          UnsafeMutableRawPointer?, UnsafePointer<CChar>?
        ) -> Void

      guard
        let symInit = dlsym(gtkHandle, "gtk_init_check"),
        let symWinNew = dlsym(gtkHandle, "gtk_window_new"),
        let symSetTitle = dlsym(gtkHandle, "gtk_window_set_title"),
        let symSetSize = dlsym(gtkHandle, "gtk_window_set_default_size"),
        let symAdd = dlsym(gtkHandle, "gtk_container_add"),
        let symShowAll = dlsym(gtkHandle, "gtk_widget_show_all"),
        let symMain = dlsym(gtkHandle, "gtk_main"),
        let symMainQuit = dlsym(gtkHandle, "gtk_main_quit"),
        let symSignalConnect = dlsym(gtkHandle, "g_signal_connect_data"),
        let symWebViewNew = dlsym(webkitHandle, "webkit_web_view_new"),
        let symLoadUri = dlsym(webkitHandle, "webkit_web_view_load_uri")
      else {
        return false
      }

      let gtkInitCheck = unsafeBitCast(symInit, to: GtkInitCheck.self)
      let gtkWindowNew = unsafeBitCast(symWinNew, to: GtkWindowNew.self)
      let gtkWindowSetTitle = unsafeBitCast(symSetTitle, to: GtkWindowSetTitle.self)
      let gtkWindowSetDefaultSize = unsafeBitCast(symSetSize, to: GtkWindowSetDefaultSize.self)
      let gtkContainerAdd = unsafeBitCast(symAdd, to: GtkContainerAdd.self)
      let gtkWidgetShowAll = unsafeBitCast(symShowAll, to: GtkWidgetShowAll.self)
      let gtkMain = unsafeBitCast(symMain, to: GtkMain.self)
      let gSignalConnectData = unsafeBitCast(symSignalConnect, to: GSignalConnectData.self)
      let webkitWebViewNew = unsafeBitCast(symWebViewNew, to: WebKitWebViewNew.self)
      let webkitWebViewLoadUri = unsafeBitCast(symLoadUri, to: WebKitWebViewLoadUri.self)

      guard gtkInitCheck(nil, nil) != 0 else { return false }
      guard let window = gtkWindowNew(0) else { return false }
      guard let webView = webkitWebViewNew() else { return false }

      config.title.withCString { gtkWindowSetTitle(window, $0) }
      gtkWindowSetDefaultSize(window, Int32(config.width), Int32(config.height))
      gtkContainerAdd(window, webView)
      "destroy".withCString { sig in
        _ = gSignalConnectData(window, sig, symMainQuit, nil, nil, 0)
      }
      config.url.withCString { webkitWebViewLoadUri(webView, $0) }
      gtkWidgetShowAll(window)
      gtkMain()
      return true
    }
  #endif

  // MARK: - macOS Native AppKit + WKWebView

  #if os(macOS) && canImport(AppKit) && canImport(WebKit)
    @MainActor
    private final class MacStudioWindowDelegate: NSObject, NSWindowDelegate, NSApplicationDelegate {
      func windowWillClose(_ notification: Notification) {
        NSApplication.shared.stop(nil)
      }

      func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        true
      }
    }

    private static func runMacOSWindow(config: DesktopWindowConfig) {
      MainActor.assumeIsolated {
        let app = NSApplication.shared
        app.setActivationPolicy(.regular)

        if let icon = NSImage(data: AppIconData.pngData) {
          app.applicationIconImage = icon
        }

        let mainMenu = NSMenu()
        let appMenuItem = NSMenuItem()
        mainMenu.addItem(appMenuItem)
        let appMenu = NSMenu()
        appMenu.addItem(
          withTitle: "Quit \(config.title)",
          action: #selector(NSApplication.terminate(_:)),
          keyEquivalent: "q"
        )
        appMenuItem.submenu = appMenu

        // WKWebView 内で Cmd+C / Cmd+V / Cmd+A 等の標準編集ショートカットを使えるように Edit メニューを登録する。
        let editMenuItem = NSMenuItem()
        mainMenu.addItem(editMenuItem)
        let editMenu = NSMenu(title: "Edit")
        editMenu.addItem(withTitle: "Cut", action: #selector(NSText.cut(_:)), keyEquivalent: "x")
        editMenu.addItem(
          withTitle: "Copy",
          action: #selector(NSText.copy(_:)),
          keyEquivalent: "c"
        )
        editMenu.addItem(
          withTitle: "Paste",
          action: #selector(NSText.paste(_:)),
          keyEquivalent: "v"
        )
        editMenu.addItem(
          withTitle: "Select All",
          action: #selector(NSText.selectAll(_:)),
          keyEquivalent: "a"
        )
        editMenuItem.submenu = editMenu
        app.mainMenu = mainMenu

        let delegate = MacStudioWindowDelegate()
        app.delegate = delegate

        let frame = NSRect(x: 0, y: 0, width: config.width, height: config.height)
        let window = NSWindow(
          contentRect: frame,
          styleMask: [.titled, .closable, .miniaturizable, .resizable],
          backing: .buffered,
          defer: false
        )
        window.title = config.title
        window.center()
        window.delegate = delegate

        let webView = WKWebView(frame: frame)
        webView.autoresizingMask = [.width, .height]
        if let targetURL = URL(string: config.url) {
          webView.load(URLRequest(url: targetURL))
        }
        window.contentView = webView
        window.makeKeyAndOrderFront(nil)
        app.activate(ignoringOtherApps: true)
        app.run()
      }
    }
  #endif
}
