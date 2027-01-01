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
}
