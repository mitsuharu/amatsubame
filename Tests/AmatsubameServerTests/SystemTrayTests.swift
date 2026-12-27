import AmatsubameServer
import Foundation
import Testing

@Suite("System Tray Residency & Quick Launch Tests")
struct SystemTrayTests {
  @Test("TrayHotkeySpec.parse parses standard modifier + key combinations")
  func parseValidHotkeys() throws {
    let defaultSpec = try #require(try TrayHotkeySpec.parse("ctrl+alt+a"))
    #expect(defaultSpec == .defaultQuickLaunch)
    #expect(defaultSpec.displayString == "Ctrl+Alt+A")
    #expect(defaultSpec.virtualKeyCode == 0x41)
    // MOD_NOREPEAT (0x4000) | MOD_CONTROL (0x0002) | MOD_ALT (0x0001)
    #expect(defaultSpec.win32Modifiers == 0x4003)

    let spaceSpec = try #require(try TrayHotkeySpec.parse("  CTRL + Shift + space "))
    #expect(spaceSpec.modifiers == [.control, .shift])
    #expect(spaceSpec.key == "SPACE")
    #expect(spaceSpec.virtualKeyCode == 0x20)
    #expect(spaceSpec.displayString == "Ctrl+Shift+Space")

    let winDigitSpec = try #require(try TrayHotkeySpec.parse("win+alt+9"))
    #expect(winDigitSpec.modifiers == [.meta, .alt])
    #expect(winDigitSpec.key == "9")
    #expect(winDigitSpec.virtualKeyCode == 0x39)
    #expect(winDigitSpec.displayString == "Alt+Win+9")

    let cmdOptSpec = try #require(try TrayHotkeySpec.parse("cmd+option+k"))
    #expect(cmdOptSpec.modifiers == [.meta, .alt])
    #expect(cmdOptSpec.key == "K")
    #expect(cmdOptSpec.virtualKeyCode == 0x4B)

    let fnSpec = try #require(try TrayHotkeySpec.parse("f9"))
    #expect(fnSpec.modifiers.isEmpty)
    #expect(fnSpec.key == "F9")
    #expect(fnSpec.virtualKeyCode == 0x78)
    #expect(fnSpec.displayString == "F9")
  }

  @Test("TrayHotkeySpec.parse disables hotkey for none/off/empty")
  func parseDisabledHotkeys() throws {
    #expect(try TrayHotkeySpec.parse("none") == nil)
    #expect(try TrayHotkeySpec.parse("OFF") == nil)
    #expect(try TrayHotkeySpec.parse("disabled") == nil)
    #expect(try TrayHotkeySpec.parse("   ") == nil)
  }

  @Test("TrayHotkeySpec.parse rejects invalid syntax, unsupported modifiers, and bare letters")
  func parseInvalidHotkeys() {
    #expect(throws: TrayHotkeyError.modifierRequired("a")) {
      _ = try TrayHotkeySpec.parse("a")
    }
    #expect(throws: TrayHotkeyError.unsupportedModifier("hyper")) {
      _ = try TrayHotkeySpec.parse("hyper+a")
    }
    #expect(throws: TrayHotkeyError.unsupportedKey("enter")) {
      _ = try TrayHotkeySpec.parse("ctrl+enter")
    }
    #expect(throws: TrayHotkeyError.invalidFormat("ctrl++a")) {
      _ = try TrayHotkeySpec.parse("ctrl++a")
    }
  }

  @Test("SystemTrayHost.detectBackend selects expected backend across platforms and environments")
  func detectBackendAcrossPlatforms() {
    #expect(SystemTrayHost.detectBackend(platform: .windows) == .win32NotifyIcon)
    #expect(SystemTrayHost.detectBackend(platform: .macos) == .macOSStatusBar)

    let headlessLinux = SystemTrayHost.detectBackend(
      platform: .linux,
      environment: [:],
      canLoadSharedLibrary: { _ in true }
    )
    if case .unsupported(let reason) = headlessLinux {
      #expect(reason.contains("DISPLAY"))
    } else {
      Issue.record("Expected unsupported backend on headless Linux, got \(headlessLinux)")
    }

    let ayatanaLinux = SystemTrayHost.detectBackend(
      platform: .linux,
      environment: ["DISPLAY": ":0"],
      canLoadSharedLibrary: { name in
        name == "libgtk-3.so.0" || name == "libayatana-appindicator3.so.1"
      }
    )
    #expect(
      ayatanaLinux
        == .linuxAppIndicator(
          indicatorLib: "libayatana-appindicator3.so.1",
          gtkLib: "libgtk-3.so.0"
        )
    )

    let legacyLinux = SystemTrayHost.detectBackend(
      platform: .linux,
      environment: ["WAYLAND_DISPLAY": "wayland-0"],
      canLoadSharedLibrary: { name in
        name == "libgtk-3.so.0" || name == "libappindicator3.so.1"
      }
    )
    #expect(
      legacyLinux
        == .linuxAppIndicator(
          indicatorLib: "libappindicator3.so.1",
          gtkLib: "libgtk-3.so.0"
        )
    )

    let missingIndicator = SystemTrayHost.detectBackend(
      platform: .linux,
      environment: ["DISPLAY": ":1"],
      canLoadSharedLibrary: { name in name == "libgtk-3.so.0" }
    )
    if case .unsupported(let reason) = missingIndicator {
      #expect(reason.contains("appindicator3"))
    } else {
      Issue.record("Expected unsupported when AppIndicator is missing, got \(missingIndicator)")
    }
  }

  @Test("SystemTrayStatusSnapshot and SystemTrayMenuModel reflect session states accurately")
  func statusAndMenuModelTransitions() {
    let defaultSettings = EngineLoadSettings()

    let idleState = ModelSessionState(
      status: "idle",
      loadedModelId: nil,
      loadedModelPath: nil,
      backend: "standby",
      loadingMessage: nil,
      lastError: nil,
      activeSettings: defaultSettings,
      serverHost: "127.0.0.1",
      serverPort: 8080,
      lanAddresses: []
    )
    let idleSnapshot = SystemTrayStatusSnapshot.from(sessionState: idleState)
    #expect(idleSnapshot.canUnloadModel == false)
    #expect(idleSnapshot.statusText.contains("待機中"))
    let idleMenu = SystemTrayMenuModel.build(
      status: idleSnapshot,
      apiBaseURL: "http://127.0.0.1:8080/v1",
      hotkey: nil
    )
    #expect(idleMenu.openStudioLabel == "Studio を開く")
    #expect(idleMenu.canUnloadModel == false)
    #expect(idleMenu.copyAPIURLLabel == "API URL をコピー (http://127.0.0.1:8080/v1)")

    let loadingState = ModelSessionState(
      status: "loading",
      loadedModelId: nil,
      loadedModelPath: nil,
      backend: "vulkan",
      loadingMessage: "Loading tensors...",
      loadingProgress: 0.42,
      lastError: nil,
      activeSettings: defaultSettings,
      serverHost: "127.0.0.1",
      serverPort: 8080,
      lanAddresses: []
    )
    let loadingSnapshot = SystemTrayStatusSnapshot.from(sessionState: loadingState)
    #expect(loadingSnapshot.canUnloadModel == false)
    #expect(loadingSnapshot.statusText == "読み込み中 (42%)")

    let longModelName = "Qwen4-35B-A3B-" + String(repeating: "LongSuffix", count: 16)
    let readyState = ModelSessionState(
      status: "ready",
      loadedModelId: longModelName,
      loadedModelPath: "/models/qwen4.gguf",
      backend: "vulkan",
      loadingMessage: nil,
      lastError: nil,
      activeSettings: defaultSettings,
      serverHost: "127.0.0.1",
      serverPort: 8080,
      lanAddresses: []
    )
    let readySnapshot = SystemTrayStatusSnapshot.from(sessionState: readyState)
    #expect(readySnapshot.canUnloadModel == true)
    #expect(readySnapshot.statusText == "稼働中: \(longModelName)")
    #expect(readySnapshot.tooltipText.utf16.count <= 120)
    #expect(readySnapshot.tooltipText.hasSuffix("…"))

    let readyMenu = SystemTrayMenuModel.build(
      status: readySnapshot,
      apiBaseURL: "http://127.0.0.1:8080/v1",
      hotkey: .defaultQuickLaunch
    )
    #expect(readyMenu.openStudioLabel == "Studio を開く (Ctrl+Alt+A)")
    #expect(readyMenu.canUnloadModel == true)
  }

  #if os(Windows)
    @Test("Windows tray icon resource decodes bundled PNG into a valid HICON")
    func win32TrayIconSmokeTest() {
      #expect(SystemTrayHost.smokeTestWin32TrayResources() == true)
    }
  #endif
}
