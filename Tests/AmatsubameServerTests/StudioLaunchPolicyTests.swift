import AmatsubameServer
import Foundation
import Testing

@Suite("Studio Auto-Launch Policy Tests")
struct StudioLaunchPolicyTests {
  @Test("Windows の独立コンソール起動（ダブルクリック）では引数なしでも Studio を自動起動する")
  func launchesStudioOnStandaloneWindowsConsole() {
    #expect(
      StudioAutoLaunchPolicy.shouldLaunchStudioOnEmptyArguments(
        isMacOSAppBundle: false,
        isStandaloneWindowsConsole: true,
        environment: [:]
      )
    )
  }

  @Test("既存ターミナルからの引数なし起動では CLI ヘルプ表示を維持する")
  func printsUsageWhenInvokedFromExistingTerminal() {
    #expect(
      !StudioAutoLaunchPolicy.shouldLaunchStudioOnEmptyArguments(
        isMacOSAppBundle: false,
        isStandaloneWindowsConsole: false,
        environment: [:]
      )
    )
  }

  @Test("macOS .app バンドル起動では引数なしで Studio を自動起動する")
  func launchesStudioFromMacOSAppBundle() {
    #expect(
      StudioAutoLaunchPolicy.shouldLaunchStudioOnEmptyArguments(
        isMacOSAppBundle: true,
        isStandaloneWindowsConsole: false,
        environment: [:]
      )
    )
  }

  @Test("AMATSUBAME_LAUNCH_APP 環境変数で自動起動の有効・無効を明示上書きできる")
  func environmentOverridesAutoLaunch() {
    #expect(
      StudioAutoLaunchPolicy.shouldLaunchStudioOnEmptyArguments(
        isMacOSAppBundle: false,
        isStandaloneWindowsConsole: false,
        environment: [StudioAutoLaunchPolicy.launchEnvKey: "1"]
      )
    )
    #expect(
      !StudioAutoLaunchPolicy.shouldLaunchStudioOnEmptyArguments(
        isMacOSAppBundle: true,
        isStandaloneWindowsConsole: true,
        environment: [StudioAutoLaunchPolicy.launchEnvKey: "0"]
      )
    )
    #expect(
      !StudioAutoLaunchPolicy.shouldLaunchStudioOnEmptyArguments(
        isMacOSAppBundle: false,
        isStandaloneWindowsConsole: true,
        environment: [StudioAutoLaunchPolicy.launchEnvKey: "false"]
      )
    )
  }

  @Test("Windows Inno Setup アンインストーラー（unins000.exe / unins*.exe）を探索できる")
  func findsWindowsInnoUninstaller() throws {
    let fm = FileManager.default
    let work = fm.temporaryDirectory.appendingPathComponent(
      "amatsubame-unins-test-\(UUID().uuidString)",
      isDirectory: true
    )
    defer { try? fm.removeItem(at: work) }

    let emptyDir = work.appendingPathComponent("empty", isDirectory: true)
    let primaryDir = work.appendingPathComponent("primary", isDirectory: true)
    let secondaryDir = work.appendingPathComponent("secondary", isDirectory: true)
    try fm.createDirectory(at: emptyDir, withIntermediateDirectories: true)
    try fm.createDirectory(at: primaryDir, withIntermediateDirectories: true)
    try fm.createDirectory(at: secondaryDir, withIntermediateDirectories: true)

    #expect(
      StudioAutoLaunchPolicy.findWindowsInnoUninstaller(searchDirectories: [emptyDir]) == nil
    )

    let unins001 = secondaryDir.appendingPathComponent("unins001.exe")
    try Data("MZ".utf8).write(to: unins001)
    #expect(
      StudioAutoLaunchPolicy.findWindowsInnoUninstaller(
        searchDirectories: [emptyDir, secondaryDir]
      )?.standardizedFileURL == unins001.standardizedFileURL
    )

    let unins000 = primaryDir.appendingPathComponent("unins000.exe")
    try Data("MZ".utf8).write(to: unins000)
    #expect(
      StudioAutoLaunchPolicy.findWindowsInnoUninstaller(
        searchDirectories: [primaryDir, secondaryDir]
      )?.standardizedFileURL == unins000.standardizedFileURL
    )

    #expect(StudioAutoLaunchPolicy.windowsInnoUninstallerArguments(assumeYes: false).isEmpty)
    #expect(
      StudioAutoLaunchPolicy.windowsInnoUninstallerArguments(assumeYes: true) == [
        "/VERYSILENT",
        "/SUPPRESSMSGBOXES",
        "/NORESTART",
      ]
    )
  }
}
