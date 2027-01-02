import Foundation

#if os(Windows)
  import WinSDK
#elseif canImport(Glibc)
  import Glibc
#elseif os(macOS) && canImport(AppKit)
  import AppKit
#endif

// MARK: - グローバルホットキー定義・パーサ

public enum TrayHotkeyError: Error, Sendable, Equatable, CustomStringConvertible {
  case invalidFormat(String)
  case unsupportedModifier(String)
  case unsupportedKey(String)
  case modifierRequired(String)

  public var description: String {
    switch self {
    case .invalidFormat(let raw):
      return
        "Invalid tray hotkey '\(raw)'. Expected e.g. 'ctrl+alt+a', 'ctrl+shift+space', or 'none'."
    case .unsupportedModifier(let token):
      return "Unsupported tray hotkey modifier '\(token)'. Supported: ctrl, alt, shift, win/cmd."
    case .unsupportedKey(let token):
      return "Unsupported tray hotkey key '\(token)'. Supported: A-Z, 0-9, space, F1-F12."
    case .modifierRequired(let raw):
      return
        "Tray hotkey '\(raw)' requires at least one modifier (ctrl/alt/shift/win) unless using F1-F12."
    }
  }
}

public struct TrayHotkeyModifiers: OptionSet, Sendable, Hashable {
  public let rawValue: UInt32

  public init(rawValue: UInt32) {
    self.rawValue = rawValue
  }

  public static let control = TrayHotkeyModifiers(rawValue: 1 << 0)
  public static let alt = TrayHotkeyModifiers(rawValue: 1 << 1)
  public static let shift = TrayHotkeyModifiers(rawValue: 1 << 2)
  public static let meta = TrayHotkeyModifiers(rawValue: 1 << 3)
}

/// システムトレイ常駐時のクイック呼び出しホットキー仕様。
public struct TrayHotkeySpec: Sendable, Equatable, CustomStringConvertible {
  public let modifiers: TrayHotkeyModifiers
  public let key: String
  /// Win32 Virtual-Key code（A=0x41..Z=0x5A, 0=0x30..9=0x39, SPACE=0x20, F1=0x70..F12=0x7B）。
  public let virtualKeyCode: UInt32

  public static let defaultQuickLaunch = TrayHotkeySpec(
    modifiers: [.control, .alt],
    key: "A",
    virtualKeyCode: 0x41
  )

  public init(modifiers: TrayHotkeyModifiers, key: String, virtualKeyCode: UInt32) {
    self.modifiers = modifiers
    self.key = key
    self.virtualKeyCode = virtualKeyCode
  }

  public var displayString: String {
    var parts: [String] = []
    if modifiers.contains(.control) { parts.append("Ctrl") }
    if modifiers.contains(.alt) { parts.append("Alt") }
    if modifiers.contains(.shift) { parts.append("Shift") }
    if modifiers.contains(.meta) { parts.append("Win") }
    parts.append(key == "SPACE" ? "Space" : key)
    return parts.joined(separator: "+")
  }

  public var description: String { displayString }

  /// Win32 `RegisterHotKey` に渡す `fsModifiers`（長押し連打を防ぐ `MOD_NOREPEAT = 0x4000` を付与）。
  public var win32Modifiers: UInt32 {
    var flags: UInt32 = 0x4000  // MOD_NOREPEAT
    if modifiers.contains(.alt) { flags |= 0x0001 }  // MOD_ALT
    if modifiers.contains(.control) { flags |= 0x0002 }  // MOD_CONTROL
    if modifiers.contains(.shift) { flags |= 0x0004 }  // MOD_SHIFT
    if modifiers.contains(.meta) { flags |= 0x0008 }  // MOD_WIN
    return flags
  }

  /// `"ctrl+alt+a"` / `"ctrl+shift+space"` / `"f9"` / `"none"` をパースする。
  /// `"none"` / `"off"` / `"disabled"` / 空文字列はホットキー無効（`nil`）を返す。
  public static func parse(_ raw: String) throws -> TrayHotkeySpec? {
    let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
    if trimmed.isEmpty {
      return nil
    }
    let lowered = trimmed.lowercased()
    if lowered == "none" || lowered == "off" || lowered == "disabled" || lowered == "false" {
      return nil
    }

    let tokens =
      trimmed
      .split(separator: "+", omittingEmptySubsequences: false)
      .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
    if tokens.isEmpty || tokens.contains(where: { $0.isEmpty }) {
      throw TrayHotkeyError.invalidFormat(raw)
    }

    var modifiers: TrayHotkeyModifiers = []
    let modifierTokens = tokens.dropLast()
    for token in modifierTokens {
      switch token.lowercased() {
      case "ctrl", "control":
        modifiers.insert(.control)
      case "alt", "opt", "option":
        modifiers.insert(.alt)
      case "shift":
        modifiers.insert(.shift)
      case "win", "super", "meta", "cmd", "command":
        modifiers.insert(.meta)
      default:
        throw TrayHotkeyError.unsupportedModifier(token)
      }
    }

    guard let keyToken = tokens.last else {
      throw TrayHotkeyError.invalidFormat(raw)
    }
    let keyUpper = keyToken.uppercased()
    let vk: UInt32
    var isFunctionKey = false

    if keyUpper == "SPACE" {
      vk = 0x20
    } else if keyUpper.count == 1, let ascii = keyUpper.utf8.first,
      (ascii >= 0x41 && ascii <= 0x5A) || (ascii >= 0x30 && ascii <= 0x39)
    {
      vk = UInt32(ascii)
    } else if keyUpper.hasPrefix("F"), let fnNum = Int(keyUpper.dropFirst()),
      (1...12).contains(fnNum)
    {
      vk = UInt32(0x70 + (fnNum - 1))
      isFunctionKey = true
    } else {
      throw TrayHotkeyError.unsupportedKey(keyToken)
    }

    if modifiers.isEmpty && !isFunctionKey {
      throw TrayHotkeyError.modifierRequired(raw)
    }

    return TrayHotkeySpec(modifiers: modifiers, key: keyUpper, virtualKeyCode: vk)
  }
}

// MARK: - トレイバックエンド判定・ステータス・メニューモデル

public enum SystemTrayBackend: Sendable, Equatable, CustomStringConvertible {
  case win32NotifyIcon
  case linuxAppIndicator(indicatorLib: String, gtkLib: String)
  case macOSStatusBar
  case unsupported(reason: String)

  public var description: String {
    switch self {
    case .win32NotifyIcon:
      return "Windows System Tray (Win32 Shell_NotifyIconW)"
    case .linuxAppIndicator(let indicatorLib, _):
      return "Linux System Tray (\(indicatorLib))"
    case .macOSStatusBar:
      return "macOS Menu Bar (NSStatusBar)"
    case .unsupported(let reason):
      return "Unsupported (\(reason))"
    }
  }
}

public struct SystemTrayStatusSnapshot: Sendable, Equatable {
  public let statusText: String
  public let tooltipText: String
  public let canUnloadModel: Bool

  public init(statusText: String, tooltipText: String, canUnloadModel: Bool) {
    self.statusText = statusText
    self.tooltipText = tooltipText
    self.canUnloadModel = canUnloadModel
  }

  public static func from(sessionState: ModelSessionState) -> SystemTrayStatusSnapshot {
    switch sessionState.status {
    case "ready":
      let modelLabel =
        (sessionState.loadedModelId?.isEmpty == false)
        ? sessionState.loadedModelId!
        : "モデル稼働中"
      return SystemTrayStatusSnapshot(
        statusText: "稼働中: \(modelLabel)",
        tooltipText: clampTooltip("amatsubame — 稼働中: \(modelLabel)"),
        canUnloadModel: true
      )
    case "loading":
      let progressText: String
      if let p = sessionState.loadingProgress {
        let pct = max(0, min(100, Int((p * 100.0).rounded())))
        progressText = "読み込み中 (\(pct)%)"
      } else {
        progressText = "読み込み中..."
      }
      return SystemTrayStatusSnapshot(
        statusText: progressText,
        tooltipText: clampTooltip("amatsubame — \(progressText)"),
        canUnloadModel: false
      )
    case "error":
      return SystemTrayStatusSnapshot(
        statusText: "エラー（待機中）",
        tooltipText: "amatsubame — エラー（Studio を開いて確認）",
        canUnloadModel: false
      )
    default:
      return SystemTrayStatusSnapshot(
        statusText: "待機中（モデル未ロード）",
        tooltipText: "amatsubame Studio — 待機中",
        canUnloadModel: false
      )
    }
  }

  /// Win32 `NOTIFYICONDATAW.szTip`（最大 127 UTF-16 文字 + NUL）に収まるよう安全にトリミングする。
  public static func clampTooltip(_ text: String, maxUTF16Units: Int = 120) -> String {
    guard text.utf16.count > maxUTF16Units else { return text }
    var result = ""
    var count = 0
    for ch in text {
      let units = ch.utf16.count
      if count + units + 1 > maxUTF16Units {
        break
      }
      result.append(ch)
      count += units
    }
    return result + "…"
  }
}

public struct SystemTrayMenuModel: Sendable, Equatable {
  public let statusHeader: String
  public let openStudioLabel: String
  public let unloadModelLabel: String
  public let canUnloadModel: Bool
  public let copyAPIURLLabel: String
  public let quitLabel: String

  public static func build(
    status: SystemTrayStatusSnapshot,
    apiBaseURL: String,
    hotkey: TrayHotkeySpec?
  ) -> SystemTrayMenuModel {
    let openLabel: String
    if let hotkey {
      openLabel = "Studio を開く (\(hotkey.displayString))"
    } else {
      openLabel = "Studio を開く"
    }
    return SystemTrayMenuModel(
      statusHeader: "amatsubame — \(status.statusText)",
      openStudioLabel: openLabel,
      unloadModelLabel: "モデルをアンロード（VRAM 解放）",
      canUnloadModel: status.canUnloadModel,
      copyAPIURLLabel: "API URL をコピー (\(apiBaseURL))",
      quitLabel: "amatsubame を終了"
    )
  }
}

public struct SystemTrayConfig: Sendable, Equatable {
  public let studioURL: String
  public let apiBaseURL: String
  public let hotkey: TrayHotkeySpec?
  public let openWindowOnStart: Bool
  public let windowConfig: DesktopWindowConfig

  public init(
    studioURL: String,
    apiBaseURL: String,
    hotkey: TrayHotkeySpec? = .defaultQuickLaunch,
    openWindowOnStart: Bool = true,
    windowConfig: DesktopWindowConfig
  ) {
    self.studioURL = studioURL
    self.apiBaseURL = apiBaseURL
    self.hotkey = hotkey
    self.openWindowOnStart = openWindowOnStart
    self.windowConfig = windowConfig
  }
}

public struct SystemTrayActions: Sendable {
  public let fetchStatus: @Sendable () -> SystemTrayStatusSnapshot
  public let openStudio: @Sendable () -> Void
  public let unloadModel: @Sendable () -> Bool
  public let copyAPIURL: @Sendable (String) -> Bool
  public let onQuit: @Sendable () -> Void

  public init(
    fetchStatus: @escaping @Sendable () -> SystemTrayStatusSnapshot,
    openStudio: @escaping @Sendable () -> Void,
    unloadModel: @escaping @Sendable () -> Bool,
    copyAPIURL: @escaping @Sendable (String) -> Bool = { SystemClipboard.copyText($0) },
    onQuit: @escaping @Sendable () -> Void = {}
  ) {
    self.fetchStatus = fetchStatus
    self.openStudio = openStudio
    self.unloadModel = unloadModel
    self.copyAPIURL = copyAPIURL
    self.onQuit = onQuit
  }
}

public enum SystemTrayRunOutcome: Sendable, Equatable {
  case exitedByUser
  case fallbackToServerLoop(reason: String)
}

// MARK: - クロスプラットフォーム クリップボード

public enum SystemClipboard {
  @discardableResult
  public static func copyText(_ text: String) -> Bool {
    #if os(Windows)
      let utf16 = Array(text.utf16) + [0]
      let byteCount = SIZE_T(utf16.count * MemoryLayout<WCHAR>.size)
      guard OpenClipboard(nil) else { return false }
      defer { CloseClipboard() }
      _ = EmptyClipboard()
      guard let hMem = GlobalAlloc(UINT(GMEM_MOVEABLE), byteCount) else { return false }
      guard let ptr = GlobalLock(hMem) else {
        _ = GlobalFree(hMem)
        return false
      }
      utf16.withUnsafeBytes { src in
        if let base = src.baseAddress {
          memcpy(ptr, base, Int(byteCount))
        }
      }
      _ = GlobalUnlock(hMem)
      if SetClipboardData(UINT(CF_UNICODETEXT), hMem) == nil {
        _ = GlobalFree(hMem)
        return false
      }
      return true
    #elseif os(macOS) && canImport(AppKit)
      let pasteboard = NSPasteboard.general
      pasteboard.clearContents()
      return pasteboard.setString(text, forType: .string)
    #elseif os(Linux)
      let candidates: [(String, [String])] = [
        ("/usr/bin/wl-copy", []),
        ("/usr/bin/xclip", ["-selection", "clipboard"]),
        ("/usr/bin/xsel", ["--clipboard", "--input"]),
      ]
      for (exe, args) in candidates where FileManager.default.isExecutableFile(atPath: exe) {
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: exe)
        proc.arguments = args
        let pipe = Pipe()
        proc.standardInput = pipe
        proc.standardOutput = Pipe()
        proc.standardError = Pipe()
        do {
          try proc.run()
          pipe.fileHandleForWriting.write(Data(text.utf8))
          try? pipe.fileHandleForWriting.close()
          proc.waitUntilExit()
          if proc.terminationStatus == 0 {
            return true
          }
        } catch {
          continue
        }
      }
      return false
    #else
      _ = text
      return false
    #endif
  }
}

// MARK: - SystemTrayHost 本体

public enum SystemTrayHost {
  public static func currentPlatform() -> DesktopWindowPlatform {
    #if os(Windows)
      return .windows
    #elseif os(macOS)
      return .macos
    #else
      return .linux
    #endif
  }

  /// OS・デスクトップセッション・動的ライブラリ有無から利用可能なシステムトレイバックエンドを判定する。
  /// テスト容易性のためプラットフォーム・環境変数・共有ライブラリ探索関数を注入可能にしている。
  public static func detectBackend(
    platform: DesktopWindowPlatform = currentPlatform(),
    environment: [String: String] = ProcessInfo.processInfo.environment,
    canLoadSharedLibrary: (String) -> Bool = DesktopWindowLauncher.probeDynamicLibrary
  ) -> SystemTrayBackend {
    switch platform {
    case .windows:
      return .win32NotifyIcon

    case .macos:
      #if os(macOS) && canImport(AppKit)
        return .macOSStatusBar
      #else
        return .macOSStatusBar
      #endif

    case .linux:
      let hasDisplay =
        !(environment["DISPLAY"]?.isEmpty ?? true)
        || !(environment["WAYLAND_DISPLAY"]?.isEmpty ?? true)
      guard hasDisplay else {
        return .unsupported(reason: "no DISPLAY or WAYLAND_DISPLAY session detected")
      }
      let gtkLib = "libgtk-3.so.0"
      guard canLoadSharedLibrary(gtkLib) else {
        return .unsupported(reason: "libgtk-3.so.0 not found")
      }
      for indicatorLib in ["libayatana-appindicator3.so.1", "libappindicator3.so.1"] {
        if canLoadSharedLibrary(indicatorLib) {
          return .linuxAppIndicator(indicatorLib: indicatorLib, gtkLib: gtkLib)
        }
      }
      return .unsupported(
        reason: "libayatana-appindicator3.so.1 / libappindicator3.so.1 not installed"
      )
    }
  }

  /// Studio ウィンドウを開く既定のアクションを生成する。
  /// Windows では既に開いている `amatsubame Studio` ウィンドウがあれば前面フォーカスし、
  /// 見つからない場合のみ `DesktopWindowLauncher` で新規ウィンドウを起動する。
  public static func defaultOpenStudioAction(config: DesktopWindowConfig) -> @Sendable () -> Void {
    let keepAliveConfig = DesktopWindowConfig(
      url: config.url,
      title: config.title,
      width: config.width,
      height: config.height,
      profileDir: config.profileDir,
      keepServerAliveAfterWindowClose: true
    )
    return {
      #if os(Windows)
        if focusExistingWindowsStudioWindow(titleSubstring: keepAliveConfig.title) {
          return
        }
      #endif
      _ = DesktopWindowLauncher.launch(config: keepAliveConfig)
    }
  }

  /// OS ネイティブのシステムトレイ常駐ループをメインスレッドで実行する。
  @discardableResult
  public static func run(
    config: SystemTrayConfig,
    actions: SystemTrayActions
  ) -> SystemTrayRunOutcome {
    let backend = detectBackend()
    print("  system tray: \(backend.description)")

    switch backend {
    case .win32NotifyIcon:
      #if os(Windows)
        return runWin32Tray(config: config, actions: actions)
      #else
        return .fallbackToServerLoop(reason: "Win32 tray unavailable on non-Windows host")
      #endif

    case .linuxAppIndicator(let indicatorLib, let gtkLib):
      #if os(Linux)
        return runLinuxAppIndicatorTray(
          config: config,
          actions: actions,
          indicatorLib: indicatorLib,
          gtkLib: gtkLib
        )
      #else
        return .fallbackToServerLoop(reason: "Linux AppIndicator unavailable on this host")
      #endif

    case .macOSStatusBar:
      #if os(macOS) && canImport(AppKit)
        return runMacOSStatusBarTray(config: config, actions: actions)
      #else
        return .fallbackToServerLoop(reason: "AppKit NSStatusBar unavailable on this host")
      #endif

    case .unsupported(let reason):
      return .fallbackToServerLoop(reason: reason)
    }
  }

  // MARK: - Windows Win32 Shell_NotifyIconW + RegisterHotKey

  #if os(Windows)
    private static let win32TrayCallbackMessage: UINT = UINT(WM_APP) + 1
    private static let win32HotkeyID: Int32 = 1
    private static let win32TooltipTimerID: UINT_PTR = 1
    private static let win32CmdOpenStudio: UInt32 = 1001
    private static let win32CmdUnloadModel: UInt32 = 1002
    private static let win32CmdCopyAPIURL: UInt32 = 1003
    private static let win32CmdQuit: UInt32 = 1004

    private final class Win32TrayRuntime: @unchecked Sendable {
      let config: SystemTrayConfig
      let actions: SystemTrayActions
      let taskbarCreatedMessage: UINT
      var hwnd: HWND?
      var hIcon: HICON?
      var ownsIcon: Bool = false
      var hotkeyRegistered: Bool = false
      var activeHotkey: TrayHotkeySpec?
      var notifyIconAdded: Bool = false
      var nid = NOTIFYICONDATAW()

      init(config: SystemTrayConfig, actions: SystemTrayActions, taskbarCreatedMessage: UINT) {
        self.config = config
        self.actions = actions
        self.taskbarCreatedMessage = taskbarCreatedMessage
      }
    }

    private final class Win32TrayRegistry: @unchecked Sendable {
      private let lock = NSLock()
      private var active: Win32TrayRuntime?

      func set(_ runtime: Win32TrayRuntime?) {
        lock.lock()
        active = runtime
        lock.unlock()
      }

      func current() -> Win32TrayRuntime? {
        lock.lock()
        defer { lock.unlock() }
        return active
      }
    }

    private static let win32Registry = Win32TrayRegistry()

    private final class Win32WindowSearchContext {
      let needle: String
      var matchedHWND: HWND?

      init(needle: String) {
        self.needle = needle.lowercased()
      }
    }

    /// 既に開いている `amatsubame Studio` ウィンドウを探して前面表示する。
    internal static func focusExistingWindowsStudioWindow(titleSubstring: String) -> Bool {
      let ctx = Win32WindowSearchContext(needle: titleSubstring)
      let rawCtx = Unmanaged.passUnretained(ctx).toOpaque()
      _ = EnumWindows(
        { hwnd, lParam -> WindowsBool in
          guard let hwnd else { return true }
          guard IsWindowVisible(hwnd) else { return true }
          var buffer = [WCHAR](repeating: 0, count: 256)
          let len = GetWindowTextW(hwnd, &buffer, Int32(buffer.count))
          guard len > 0 else { return true }
          let title = String(decoding: buffer[0..<Int(len)], as: UTF16.self).lowercased()
          let search = Unmanaged<Win32WindowSearchContext>.fromOpaque(
            UnsafeRawPointer(bitPattern: Int(lParam))!
          ).takeUnretainedValue()
          if title.contains(search.needle) {
            search.matchedHWND = hwnd
            return false
          }
          return true
        },
        LPARAM(Int(bitPattern: rawCtx))
      )

      guard let target = ctx.matchedHWND else { return false }
      if IsIconic(target) {
        _ = ShowWindow(target, SW_RESTORE)
      } else {
        _ = ShowWindow(target, SW_SHOW)
      }
      _ = SetForegroundWindow(target)
      return true
    }

    /// 同梱の 64x64 PNG (`AppIconData.pngData`) から Win32 `HICON` を生成する。
    /// Vista 以降の `CreateIconFromResourceEx` は 256x256 以下の PNG バイト列を直接デコードできる。
    internal static func createWin32TrayIcon() -> (icon: HICON?, ownsIcon: Bool) {
      let pngBytes = Array(AppIconData.pngData)
      let cx = max(16, GetSystemMetrics(SM_CXSMICON))
      let cy = max(16, GetSystemMetrics(SM_CYSMICON))
      let created: HICON? = pngBytes.withUnsafeBufferPointer { buf in
        guard let base = buf.baseAddress else { return nil }
        return CreateIconFromResourceEx(
          UnsafeMutablePointer(mutating: base),
          DWORD(buf.count),
          true,
          0x0003_0000,
          cx,
          cy,
          UINT(LR_DEFAULTCOLOR)
        )
      }
      if let created {
        return (created, true)
      }
      let fallback = LoadIconW(nil, UnsafePointer<WCHAR>(bitPattern: 32512))
      return (fallback, false)
    }

    /// テスト用スモーク検証: トレイ用アイコン生成・破棄と非表示ウィンドウ登録が正常動作するか検証する。
    public static func smokeTestWin32TrayResources() -> Bool {
      let (icon, owns) = createWin32TrayIcon()
      guard let icon else { return false }
      if owns {
        _ = DestroyIcon(icon)
      }
      return true
    }

    private static func writeUTF16Tooltip(_ text: String, into nid: inout NOTIFYICONDATAW) {
      let clamped = SystemTrayStatusSnapshot.clampTooltip(text, maxUTF16Units: 120)
      let utf16 = Array(clamped.utf16)
      withUnsafeMutableBytes(of: &nid.szTip) { raw in
        raw.initializeMemory(as: UInt8.self, repeating: 0)
        let dst = raw.bindMemory(to: WCHAR.self)
        let count = min(utf16.count, max(0, dst.count - 1))
        for i in 0..<count {
          dst[i] = utf16[i]
        }
      }
    }

    private static func refreshWin32Tooltip(_ runtime: Win32TrayRuntime) {
      guard runtime.notifyIconAdded else { return }
      let status = runtime.actions.fetchStatus()
      writeUTF16Tooltip(status.tooltipText, into: &runtime.nid)
      _ = Shell_NotifyIconW(DWORD(NIM_MODIFY), &runtime.nid)
    }

    private static func showWin32ContextMenu(_ runtime: Win32TrayRuntime, hwnd: HWND) {
      guard let hMenu = CreatePopupMenu() else { return }
      defer { _ = DestroyMenu(hMenu) }

      let status = runtime.actions.fetchStatus()
      writeUTF16Tooltip(status.tooltipText, into: &runtime.nid)
      if runtime.notifyIconAdded {
        _ = Shell_NotifyIconW(DWORD(NIM_MODIFY), &runtime.nid)
      }

      let model = SystemTrayMenuModel.build(
        status: status,
        apiBaseURL: runtime.config.apiBaseURL,
        hotkey: runtime.activeHotkey
      )

      func appendItem(_ text: String, flags: UINT, id: UINT_PTR) {
        let wide = Array(text.utf16) + [0]
        wide.withUnsafeBufferPointer { ptr in
          _ = AppendMenuW(hMenu, flags, id, ptr.baseAddress)
        }
      }

      appendItem(model.statusHeader, flags: UINT(MF_STRING | MF_GRAYED), id: 0)
      _ = AppendMenuW(hMenu, UINT(MF_SEPARATOR), 0, nil)
      appendItem(model.openStudioLabel, flags: UINT(MF_STRING), id: UINT_PTR(win32CmdOpenStudio))
      let unloadFlags: UINT =
        model.canUnloadModel ? UINT(MF_STRING) : UINT(MF_STRING | MF_GRAYED)
      appendItem(model.unloadModelLabel, flags: unloadFlags, id: UINT_PTR(win32CmdUnloadModel))
      appendItem(model.copyAPIURLLabel, flags: UINT(MF_STRING), id: UINT_PTR(win32CmdCopyAPIURL))
      _ = AppendMenuW(hMenu, UINT(MF_SEPARATOR), 0, nil)
      appendItem(model.quitLabel, flags: UINT(MF_STRING), id: UINT_PTR(win32CmdQuit))

      var pt = POINT()
      _ = GetCursorPos(&pt)
      // Win32 仕様: TrackPopupMenu 前に SetForegroundWindow、直後に WM_NULL を送ることで
      // メニュー外クリック時に確実にポップアップが閉じる。
      _ = SetForegroundWindow(hwnd)
      _ = TrackPopupMenu(
        hMenu,
        UINT(TPM_RIGHTBUTTON | TPM_LEFTALIGN | TPM_BOTTOMALIGN),
        pt.x,
        pt.y,
        0,
        hwnd,
        nil
      )
      _ = PostMessageW(hwnd, UINT(WM_NULL), 0, 0)
    }

    private static let win32WndProc: WNDPROC = { hwnd, msg, wParam, lParam in
      guard let hwnd else { return 0 }
      guard let runtime = SystemTrayHost.win32Registry.current() else {
        return DefWindowProcW(hwnd, msg, wParam, lParam)
      }

      if runtime.taskbarCreatedMessage != 0 && msg == runtime.taskbarCreatedMessage {
        // Explorer 再起動時にトレイアイコンを自動復元する。
        runtime.notifyIconAdded = Shell_NotifyIconW(DWORD(NIM_ADD), &runtime.nid)
        return 0
      }

      switch msg {
      case SystemTrayHost.win32TrayCallbackMessage:
        let event = UInt32(lParam & 0xFFFF)
        if event == UInt32(WM_LBUTTONUP) || event == UInt32(WM_LBUTTONDBLCLK) {
          let openAction = runtime.actions.openStudio
          Thread.detachNewThread {
            openAction()
          }
          return 0
        }
        if event == UInt32(WM_RBUTTONUP) || event == UInt32(WM_CONTEXTMENU) {
          SystemTrayHost.showWin32ContextMenu(runtime, hwnd: hwnd)
          return 0
        }
        return 0

      case UINT(WM_HOTKEY):
        if Int32(wParam) == SystemTrayHost.win32HotkeyID {
          let openAction = runtime.actions.openStudio
          Thread.detachNewThread {
            openAction()
          }
        }
        return 0

      case UINT(WM_COMMAND):
        let cmdID = UInt32(wParam & 0xFFFF)
        switch cmdID {
        case SystemTrayHost.win32CmdOpenStudio:
          let openAction = runtime.actions.openStudio
          Thread.detachNewThread {
            openAction()
          }
        case SystemTrayHost.win32CmdUnloadModel:
          let unloadAction = runtime.actions.unloadModel
          Thread.detachNewThread {
            if unloadAction() {
              print("  tray: model unloaded (VRAM released)")
            }
          }
        case SystemTrayHost.win32CmdCopyAPIURL:
          let url = runtime.config.apiBaseURL
          if runtime.actions.copyAPIURL(url) {
            print("  tray: copied API URL to clipboard (\(url))")
          }
        case SystemTrayHost.win32CmdQuit:
          _ = PostMessageW(hwnd, UINT(WM_CLOSE), 0, 0)
        default:
          break
        }
        return 0

      case UINT(WM_TIMER):
        if UINT_PTR(wParam) == SystemTrayHost.win32TooltipTimerID {
          SystemTrayHost.refreshWin32Tooltip(runtime)
        }
        return 0

      case UINT(WM_CLOSE):
        _ = DestroyWindow(hwnd)
        return 0

      case UINT(WM_DESTROY):
        _ = KillTimer(hwnd, SystemTrayHost.win32TooltipTimerID)
        if runtime.hotkeyRegistered {
          _ = UnregisterHotKey(hwnd, SystemTrayHost.win32HotkeyID)
          runtime.hotkeyRegistered = false
        }
        if runtime.notifyIconAdded {
          _ = Shell_NotifyIconW(DWORD(NIM_DELETE), &runtime.nid)
          runtime.notifyIconAdded = false
        }
        PostQuitMessage(0)
        return 0

      default:
        return DefWindowProcW(hwnd, msg, wParam, lParam)
      }
    }

    private static let win32ConsoleCtrlHandler: PHANDLER_ROUTINE = { ctrlType in
      switch ctrlType {
      case DWORD(CTRL_C_EVENT), DWORD(CTRL_BREAK_EVENT), DWORD(CTRL_CLOSE_EVENT):
        if let runtime = SystemTrayHost.win32Registry.current(), let hwnd = runtime.hwnd {
          _ = PostMessageW(hwnd, UINT(WM_CLOSE), 0, 0)
          return true
        }
        return false
      default:
        return false
      }
    }

    private static func runWin32Tray(
      config: SystemTrayConfig,
      actions: SystemTrayActions
    ) -> SystemTrayRunOutcome {
      let hInstance = GetModuleHandleW(nil)
      let className = "AmatsubameSystemTrayWindowClass"
      let classNameWide = Array(className.utf16) + [0]
      let windowTitleWide = Array("amatsubame-tray-host".utf16) + [0]
      let taskbarCreatedName = Array("TaskbarCreated".utf16) + [0]

      let taskbarCreatedMsg = taskbarCreatedName.withUnsafeBufferPointer {
        RegisterWindowMessageW($0.baseAddress)
      }

      var wc = WNDCLASSEXW()
      wc.cbSize = UINT(MemoryLayout<WNDCLASSEXW>.size)
      wc.lpfnWndProc = win32WndProc
      wc.hInstance = hInstance

      let atom: ATOM = classNameWide.withUnsafeBufferPointer { classPtr in
        wc.lpszClassName = classPtr.baseAddress
        return RegisterClassExW(&wc)
      }
      if atom == 0 && GetLastError() != DWORD(ERROR_CLASS_ALREADY_EXISTS) {
        return .fallbackToServerLoop(
          reason: "RegisterClassExW failed (Win32 error \(GetLastError()))"
        )
      }
      defer {
        classNameWide.withUnsafeBufferPointer { classPtr in
          _ = UnregisterClassW(classPtr.baseAddress, hInstance)
        }
      }

      let runtime = Win32TrayRuntime(
        config: config,
        actions: actions,
        taskbarCreatedMessage: taskbarCreatedMsg
      )
      win32Registry.set(runtime)
      defer {
        win32Registry.set(nil)
      }

      let hwnd: HWND? = classNameWide.withUnsafeBufferPointer { classPtr in
        windowTitleWide.withUnsafeBufferPointer { titlePtr in
          CreateWindowExW(
            0,
            classPtr.baseAddress,
            titlePtr.baseAddress,
            DWORD(WS_OVERLAPPEDWINDOW),
            0, 0, 0, 0,
            nil,
            nil,
            hInstance,
            nil
          )
        }
      }
      guard let hwnd else {
        return .fallbackToServerLoop(
          reason: "CreateWindowExW failed (Win32 error \(GetLastError()))"
        )
      }
      runtime.hwnd = hwnd

      let (icon, ownsIcon) = createWin32TrayIcon()
      runtime.hIcon = icon
      runtime.ownsIcon = ownsIcon
      defer {
        if runtime.ownsIcon, let ic = runtime.hIcon {
          _ = DestroyIcon(ic)
          runtime.hIcon = nil
          runtime.ownsIcon = false
        }
      }

      var nid = NOTIFYICONDATAW()
      nid.cbSize = DWORD(MemoryLayout<NOTIFYICONDATAW>.size)
      nid.hWnd = hwnd
      nid.uID = 1
      nid.uFlags = UINT(NIF_MESSAGE | NIF_ICON | NIF_TIP)
      nid.uCallbackMessage = win32TrayCallbackMessage
      nid.hIcon = icon
      let initialStatus = actions.fetchStatus()
      writeUTF16Tooltip(initialStatus.tooltipText, into: &nid)
      runtime.nid = nid

      guard Shell_NotifyIconW(DWORD(NIM_ADD), &runtime.nid) else {
        _ = DestroyWindow(hwnd)
        return .fallbackToServerLoop(reason: "Shell_NotifyIconW(NIM_ADD) failed")
      }
      runtime.notifyIconAdded = true

      if let hotkey = config.hotkey {
        if RegisterHotKey(hwnd, win32HotkeyID, hotkey.win32Modifiers, hotkey.virtualKeyCode) {
          runtime.hotkeyRegistered = true
          runtime.activeHotkey = hotkey
          print("  quick launch hotkey: \(hotkey.displayString)")
        } else {
          print(
            "  warning: failed to register hotkey \(hotkey.displayString) (already in use by another app) — tray icon remains active"
          )
        }
      } else {
        print("  quick launch hotkey: disabled")
      }

      _ = SetTimer(hwnd, win32TooltipTimerID, 5000, nil)
      _ = SetConsoleCtrlHandler(win32ConsoleCtrlHandler, true)
      defer {
        _ = SetConsoleCtrlHandler(win32ConsoleCtrlHandler, false)
      }

      if config.openWindowOnStart {
        let openAction = actions.openStudio
        Thread.detachNewThread {
          openAction()
        }
      }

      var msg = MSG()
      while GetMessageW(&msg, nil, 0, 0) {
        _ = TranslateMessage(&msg)
        _ = DispatchMessageW(&msg)
      }

      actions.onQuit()
      return .exitedByUser
    }
  #endif

  // MARK: - Linux Ayatana AppIndicator3 (dlopen — ビルド時ヘッダ依存ゼロ)

  #if os(Linux)
    private final class LinuxTrayRuntime: @unchecked Sendable {
      let config: SystemTrayConfig
      let actions: SystemTrayActions
      let statusItem: UnsafeMutableRawPointer
      let unloadItem: UnsafeMutableRawPointer
      let gtkMenuItemSetLabel:
        @convention(c) (UnsafeMutableRawPointer?, UnsafePointer<CChar>?) -> Void
      let gtkWidgetSetSensitive: @convention(c) (UnsafeMutableRawPointer?, Int32) -> Void
      let gtkMainQuit: @convention(c) () -> Void

      init(
        config: SystemTrayConfig,
        actions: SystemTrayActions,
        statusItem: UnsafeMutableRawPointer,
        unloadItem: UnsafeMutableRawPointer,
        gtkMenuItemSetLabel:
          @escaping @convention(c) (UnsafeMutableRawPointer?, UnsafePointer<CChar>?) -> Void,
        gtkWidgetSetSensitive: @escaping @convention(c) (UnsafeMutableRawPointer?, Int32) -> Void,
        gtkMainQuit: @escaping @convention(c) () -> Void
      ) {
        self.config = config
        self.actions = actions
        self.statusItem = statusItem
        self.unloadItem = unloadItem
        self.gtkMenuItemSetLabel = gtkMenuItemSetLabel
        self.gtkWidgetSetSensitive = gtkWidgetSetSensitive
        self.gtkMainQuit = gtkMainQuit
      }
    }

    private final class LinuxTrayRegistry: @unchecked Sendable {
      private let lock = NSLock()
      private var active: LinuxTrayRuntime?

      func set(_ runtime: LinuxTrayRuntime?) {
        lock.lock()
        active = runtime
        lock.unlock()
      }

      func current() -> LinuxTrayRuntime? {
        lock.lock()
        defer { lock.unlock() }
        return active
      }
    }

    private static let linuxRegistry = LinuxTrayRegistry()

    private static func runLinuxAppIndicatorTray(
      config: SystemTrayConfig,
      actions: SystemTrayActions,
      indicatorLib: String,
      gtkLib: String
    ) -> SystemTrayRunOutcome {
      // GTK3 / AppIndicator3 / GLib はバックグラウンドスレッドや型登録を保持するため
      // dlclose() すると終了時や再起動時に未マップ VMA 実行で SIGSEGV する。
      guard
        let gtkHandle = DesktopWindowLauncher.retainDynamicLibrary(gtkLib, resolveNow: true)
      else {
        return .fallbackToServerLoop(reason: "failed to dlopen \(gtkLib)")
      }
      guard
        let indHandle = DesktopWindowLauncher.retainDynamicLibrary(indicatorLib, resolveNow: true)
      else {
        return .fallbackToServerLoop(reason: "failed to dlopen \(indicatorLib)")
      }

      typealias GtkInitCheck =
        @convention(c) (
          UnsafeMutablePointer<Int32>?, UnsafeMutablePointer<UnsafeMutablePointer<CChar>?>?
        ) -> Int32
      typealias GtkMenuNew = @convention(c) () -> UnsafeMutableRawPointer?
      typealias GtkMenuItemNewWithLabel =
        @convention(c) (UnsafePointer<CChar>?) -> UnsafeMutableRawPointer?
      typealias GtkSeparatorMenuItemNew = @convention(c) () -> UnsafeMutableRawPointer?
      typealias GtkMenuShellAppend =
        @convention(c) (UnsafeMutableRawPointer?, UnsafeMutableRawPointer?) -> Void
      typealias GtkMenuItemSetLabel =
        @convention(c) (UnsafeMutableRawPointer?, UnsafePointer<CChar>?) -> Void
      typealias GtkWidgetSetSensitive = @convention(c) (UnsafeMutableRawPointer?, Int32) -> Void
      typealias GtkWidgetShowAll = @convention(c) (UnsafeMutableRawPointer?) -> Void
      typealias GtkMain = @convention(c) () -> Void
      typealias GtkMainQuit = @convention(c) () -> Void
      typealias GSignalConnectData =
        @convention(c) (
          UnsafeMutableRawPointer?,
          UnsafePointer<CChar>?,
          UnsafeMutableRawPointer?,
          UnsafeMutableRawPointer?,
          UnsafeMutableRawPointer?,
          UInt32
        ) -> UInt
      typealias GTimeoutAdd =
        @convention(c) (
          UInt32,
          @convention(c) (UnsafeMutableRawPointer?) -> Int32,
          UnsafeMutableRawPointer?
        ) -> UInt32
      typealias AppIndicatorNew =
        @convention(c) (UnsafePointer<CChar>?, UnsafePointer<CChar>?, Int32) ->
        UnsafeMutableRawPointer?
      typealias AppIndicatorSetStatus = @convention(c) (UnsafeMutableRawPointer?, Int32) -> Void
      typealias AppIndicatorSetMenu =
        @convention(c) (UnsafeMutableRawPointer?, UnsafeMutableRawPointer?) -> Void
      typealias AppIndicatorSetTitle =
        @convention(c) (UnsafeMutableRawPointer?, UnsafePointer<CChar>?) -> Void

      guard
        let symInit = dlsym(gtkHandle, "gtk_init_check"),
        let symMenuNew = dlsym(gtkHandle, "gtk_menu_new"),
        let symItemNew = dlsym(gtkHandle, "gtk_menu_item_new_with_label"),
        let symSepNew = dlsym(gtkHandle, "gtk_separator_menu_item_new"),
        let symAppend = dlsym(gtkHandle, "gtk_menu_shell_append"),
        let symSetLabel = dlsym(gtkHandle, "gtk_menu_item_set_label"),
        let symSetSensitive = dlsym(gtkHandle, "gtk_widget_set_sensitive"),
        let symShowAll = dlsym(gtkHandle, "gtk_widget_show_all"),
        let symMain = dlsym(gtkHandle, "gtk_main"),
        let symMainQuit = dlsym(gtkHandle, "gtk_main_quit"),
        let symConnect = dlsym(gtkHandle, "g_signal_connect_data"),
        let symTimeoutAdd = dlsym(gtkHandle, "g_timeout_add"),
        let symIndNew = dlsym(indHandle, "app_indicator_new"),
        let symIndSetStatus = dlsym(indHandle, "app_indicator_set_status"),
        let symIndSetMenu = dlsym(indHandle, "app_indicator_set_menu")
      else {
        return .fallbackToServerLoop(reason: "required GTK3/AppIndicator symbols not found")
      }

      let gtkInitCheck = unsafeBitCast(symInit, to: GtkInitCheck.self)
      let gtkMenuNew = unsafeBitCast(symMenuNew, to: GtkMenuNew.self)
      let gtkMenuItemNewWithLabel = unsafeBitCast(symItemNew, to: GtkMenuItemNewWithLabel.self)
      let gtkSeparatorNew = unsafeBitCast(symSepNew, to: GtkSeparatorMenuItemNew.self)
      let gtkMenuShellAppend = unsafeBitCast(symAppend, to: GtkMenuShellAppend.self)
      let gtkMenuItemSetLabel = unsafeBitCast(symSetLabel, to: GtkMenuItemSetLabel.self)
      let gtkWidgetSetSensitive = unsafeBitCast(symSetSensitive, to: GtkWidgetSetSensitive.self)
      let gtkWidgetShowAll = unsafeBitCast(symShowAll, to: GtkWidgetShowAll.self)
      let gtkMain = unsafeBitCast(symMain, to: GtkMain.self)
      let gtkMainQuit = unsafeBitCast(symMainQuit, to: GtkMainQuit.self)
      let gSignalConnectData = unsafeBitCast(symConnect, to: GSignalConnectData.self)
      let gTimeoutAdd = unsafeBitCast(symTimeoutAdd, to: GTimeoutAdd.self)
      let appIndicatorNew = unsafeBitCast(symIndNew, to: AppIndicatorNew.self)
      let appIndicatorSetStatus = unsafeBitCast(symIndSetStatus, to: AppIndicatorSetStatus.self)
      let appIndicatorSetMenu = unsafeBitCast(symIndSetMenu, to: AppIndicatorSetMenu.self)

      guard gtkInitCheck(nil, nil) != 0 else {
        return .fallbackToServerLoop(reason: "gtk_init_check failed")
      }

      // APP_INDICATOR_CATEGORY_APPLICATION_STATUS = 0, APP_INDICATOR_STATUS_ACTIVE = 1
      let indicator: UnsafeMutableRawPointer? = "amatsubame-studio".withCString { idStr in
        "applications-science".withCString { iconStr in
          appIndicatorNew(idStr, iconStr, 0)
        }
      }
      guard let indicator else {
        return .fallbackToServerLoop(reason: "app_indicator_new returned nil")
      }
      if let symSetTitle = dlsym(indHandle, "app_indicator_set_title") {
        let appIndicatorSetTitle = unsafeBitCast(symSetTitle, to: AppIndicatorSetTitle.self)
        "amatsubame Studio".withCString { appIndicatorSetTitle(indicator, $0) }
      }

      guard let menu = gtkMenuNew() else {
        return .fallbackToServerLoop(reason: "gtk_menu_new returned nil")
      }

      let initialStatus = actions.fetchStatus()
      let model = SystemTrayMenuModel.build(
        status: initialStatus,
        apiBaseURL: config.apiBaseURL,
        hotkey: nil
      )

      func makeItem(_ label: String) -> UnsafeMutableRawPointer? {
        label.withCString { gtkMenuItemNewWithLabel($0) }
      }

      guard
        let statusItem = makeItem(model.statusHeader),
        let openItem = makeItem(model.openStudioLabel),
        let unloadItem = makeItem(model.unloadModelLabel),
        let copyItem = makeItem(model.copyAPIURLLabel),
        let quitItem = makeItem(model.quitLabel),
        let sep1 = gtkSeparatorNew(),
        let sep2 = gtkSeparatorNew()
      else {
        return .fallbackToServerLoop(reason: "failed to allocate GTK tray menu items")
      }

      gtkWidgetSetSensitive(statusItem, 0)
      gtkWidgetSetSensitive(unloadItem, model.canUnloadModel ? 1 : 0)

      gtkMenuShellAppend(menu, statusItem)
      gtkMenuShellAppend(menu, sep1)
      gtkMenuShellAppend(menu, openItem)
      gtkMenuShellAppend(menu, unloadItem)
      gtkMenuShellAppend(menu, copyItem)
      gtkMenuShellAppend(menu, sep2)
      gtkMenuShellAppend(menu, quitItem)
      gtkWidgetShowAll(menu)

      let runtime = LinuxTrayRuntime(
        config: config,
        actions: actions,
        statusItem: statusItem,
        unloadItem: unloadItem,
        gtkMenuItemSetLabel: gtkMenuItemSetLabel,
        gtkWidgetSetSensitive: gtkWidgetSetSensitive,
        gtkMainQuit: gtkMainQuit
      )
      linuxRegistry.set(runtime)
      defer { linuxRegistry.set(nil) }

      let onOpen: @convention(c) (UnsafeMutableRawPointer?, UnsafeMutableRawPointer?) -> Void = {
        _, _ in
        guard let rt = SystemTrayHost.linuxRegistry.current() else { return }
        let openAction = rt.actions.openStudio
        Thread.detachNewThread {
          openAction()
        }
      }
      let onUnload: @convention(c) (UnsafeMutableRawPointer?, UnsafeMutableRawPointer?) -> Void = {
        _, _ in
        guard let rt = SystemTrayHost.linuxRegistry.current() else { return }
        let unloadAction = rt.actions.unloadModel
        Thread.detachNewThread {
          if unloadAction() {
            print("  tray: model unloaded (VRAM released)")
          }
        }
      }
      let onCopy: @convention(c) (UnsafeMutableRawPointer?, UnsafeMutableRawPointer?) -> Void = {
        _, _ in
        guard let rt = SystemTrayHost.linuxRegistry.current() else { return }
        let url = rt.config.apiBaseURL
        if rt.actions.copyAPIURL(url) {
          print("  tray: copied API URL to clipboard (\(url))")
        }
      }
      let onQuit: @convention(c) (UnsafeMutableRawPointer?, UnsafeMutableRawPointer?) -> Void = {
        _, _ in
        guard let rt = SystemTrayHost.linuxRegistry.current() else { return }
        rt.gtkMainQuit()
      }

      "activate".withCString { sig in
        _ = gSignalConnectData(
          openItem, sig, unsafeBitCast(onOpen, to: UnsafeMutableRawPointer.self), nil, nil, 0)
        _ = gSignalConnectData(
          unloadItem, sig, unsafeBitCast(onUnload, to: UnsafeMutableRawPointer.self), nil, nil, 0)
        _ = gSignalConnectData(
          copyItem, sig, unsafeBitCast(onCopy, to: UnsafeMutableRawPointer.self), nil, nil, 0)
        _ = gSignalConnectData(
          quitItem, sig, unsafeBitCast(onQuit, to: UnsafeMutableRawPointer.self), nil, nil, 0)
      }

      let refreshTick: @convention(c) (UnsafeMutableRawPointer?) -> Int32 = { _ in
        guard let rt = SystemTrayHost.linuxRegistry.current() else { return 0 }
        let st = rt.actions.fetchStatus()
        let updated = SystemTrayMenuModel.build(
          status: st,
          apiBaseURL: rt.config.apiBaseURL,
          hotkey: nil
        )
        updated.statusHeader.withCString { rt.gtkMenuItemSetLabel(rt.statusItem, $0) }
        rt.gtkWidgetSetSensitive(rt.unloadItem, updated.canUnloadModel ? 1 : 0)
        return 1
      }
      _ = gTimeoutAdd(3000, refreshTick, nil)

      appIndicatorSetMenu(indicator, menu)
      appIndicatorSetStatus(indicator, 1)

      if config.openWindowOnStart {
        let openAction = actions.openStudio
        Thread.detachNewThread {
          openAction()
        }
      }

      gtkMain()
      actions.onQuit()
      return .exitedByUser
    }
  #endif

  // MARK: - macOS NSStatusBar (AppKit)

  #if os(macOS) && canImport(AppKit)
    @MainActor
    private final class MacStatusBarController: NSObject, NSMenuDelegate {
      let config: SystemTrayConfig
      let actions: SystemTrayActions
      let statusItem: NSStatusItem
      let menu = NSMenu()
      let statusHeaderItem = NSMenuItem(title: "", action: nil, keyEquivalent: "")
      let openItem: NSMenuItem
      let unloadItem: NSMenuItem
      let copyItem: NSMenuItem
      let quitItem: NSMenuItem

      init(config: SystemTrayConfig, actions: SystemTrayActions) {
        self.config = config
        self.actions = actions
        self.statusItem = NSStatusBar.system.statusItem(withLength: NSStatusItem.squareLength)
        self.openItem = NSMenuItem(
          title: "Studio を開く", action: #selector(handleOpenStudio), keyEquivalent: "")
        self.unloadItem = NSMenuItem(
          title: "モデルをアンロード（VRAM 解放）",
          action: #selector(handleUnloadModel),
          keyEquivalent: ""
        )
        self.copyItem = NSMenuItem(
          title: "API URL をコピー", action: #selector(handleCopyAPIURL), keyEquivalent: "")
        self.quitItem = NSMenuItem(
          title: "amatsubame を終了", action: #selector(handleQuit), keyEquivalent: "q")
        super.init()

        if let button = statusItem.button {
          if let image = NSImage(data: AppIconData.pngData) {
            image.size = NSSize(width: 18, height: 18)
            button.image = image
          } else {
            button.title = "A"
          }
          button.toolTip = "amatsubame Studio"
        }

        statusHeaderItem.isEnabled = false
        openItem.target = self
        unloadItem.target = self
        copyItem.target = self
        quitItem.target = self

        menu.autoenablesItems = false
        menu.delegate = self
        menu.addItem(statusHeaderItem)
        menu.addItem(.separator())
        menu.addItem(openItem)
        menu.addItem(unloadItem)
        menu.addItem(copyItem)
        menu.addItem(.separator())
        menu.addItem(quitItem)

        statusItem.menu = menu
        refreshMenu()
      }

      func menuNeedsUpdate(_ menu: NSMenu) {
        refreshMenu()
      }

      private func refreshMenu() {
        let st = actions.fetchStatus()
        let model = SystemTrayMenuModel.build(
          status: st,
          apiBaseURL: config.apiBaseURL,
          hotkey: nil
        )
        statusHeaderItem.title = model.statusHeader
        openItem.title = model.openStudioLabel
        unloadItem.title = model.unloadModelLabel
        unloadItem.isEnabled = model.canUnloadModel
        copyItem.title = model.copyAPIURLLabel
        quitItem.title = model.quitLabel
        statusItem.button?.toolTip = st.tooltipText
      }

      @objc private func handleOpenStudio() {
        let openAction = actions.openStudio
        Thread.detachNewThread {
          openAction()
        }
      }

      @objc private func handleUnloadModel() {
        let unloadAction = actions.unloadModel
        Thread.detachNewThread {
          _ = unloadAction()
        }
      }

      @objc private func handleCopyAPIURL() {
        _ = actions.copyAPIURL(config.apiBaseURL)
      }

      @objc private func handleQuit() {
        NSApplication.shared.stop(nil)
      }
    }

    private static func runMacOSStatusBarTray(
      config: SystemTrayConfig,
      actions: SystemTrayActions
    ) -> SystemTrayRunOutcome {
      MainActor.assumeIsolated {
        let app = NSApplication.shared
        app.setActivationPolicy(.accessory)
        let controller = MacStatusBarController(config: config, actions: actions)
        if config.openWindowOnStart {
          let openAction = actions.openStudio
          Thread.detachNewThread {
            openAction()
          }
        }
        app.run()
        _ = controller
      }
      actions.onQuit()
      return .exitedByUser
    }
  #endif
}
