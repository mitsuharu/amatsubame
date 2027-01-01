import Foundation

#if os(Windows)
  import WinSDK
#endif

// 引数なし起動時（macOS `.app` / Windows ダブルクリック起動 / スタートメニュー）に
// Studio UI を自動起動すべきか判定し、Windows 独立コンソールの表示制御を担う。
public enum StudioAutoLaunchPolicy {
  public static let launchEnvKey = "AMATSUBAME_LAUNCH_APP"

  // 引数なしで起動されたときに Studio UI を自動起動するかを判定する。
  // - `AMATSUBAME_LAUNCH_APP=0` の場合は常に CLI ヘルプ表示を優先する。
  // - `AMATSUBAME_LAUNCH_APP=1`、macOS `.app` バンドル、または Windows の独立コンソール
  //   （エクスプローラー等からのダブルクリック起動）の場合は Studio UI を開く。
  // - 既存のターミナル（PowerShell / cmd 等）から引数なしで実行した場合は従来どおり
  //   CLI の使い方を表示して終了する。
  public static func shouldLaunchStudioOnEmptyArguments(
    isMacOSAppBundle: Bool,
    isStandaloneWindowsConsole: Bool,
    environment: [String: String] = ProcessInfo.processInfo.environment
  ) -> Bool {
    if let raw = environment[launchEnvKey]?.trimmingCharacters(in: .whitespacesAndNewlines) {
      if raw == "0" || raw.lowercased() == "false" {
        return false
      }
      if raw == "1" || raw.lowercased() == "true" {
        return true
      }
    }
    return isMacOSAppBundle || isStandaloneWindowsConsole
  }

  // Windows でこのプロセス単独のために新規作成されたコンソール（ダブルクリックや
  // スタートメニューショートカットからの起動）かどうかを判定する。
  // 既存の PowerShell / cmd 等から実行された場合は親シェルが同じコンソールに同居する
  // ためプロセス数が 2 以上になり、false を返す。
  public static func isStandaloneWindowsConsole() -> Bool {
    #if os(Windows)
      var pids: [DWORD] = [0, 0]
      let count = pids.withUnsafeMutableBufferPointer { buf -> DWORD in
        guard let base = buf.baseAddress else { return 0 }
        return GetConsoleProcessList(base, DWORD(buf.count))
      }
      return count <= 1
    #else
      return false
    #endif
  }

  // ダブルクリック起動時の余分な黒いコンソールウィンドウを非表示にする（Windows 専用）。
  public static func hideWindowsConsoleWindowIfPresent() {
    #if os(Windows)
      if let hwnd = GetConsoleWindow() {
        _ = ShowWindow(hwnd, SW_HIDE)
      }
    #endif
  }

  // フォールバック待受やエラー発生時に非表示にしたコンソールウィンドウを再表示する（Windows 専用）。
  public static func showWindowsConsoleWindowIfPresent() {
    #if os(Windows)
      if let hwnd = GetConsoleWindow() {
        _ = ShowWindow(hwnd, SW_SHOW)
      }
    #endif
  }

  // ダブルクリック起動中に致命的エラーが発生した場合、ウィンドウが即閉じて原因不明に
  // ならないよう Windows のメッセージボックスでエラー内容を表示する。
  public static func presentWindowsLaunchError(
    _ message: String,
    title: String = "amatsubame Studio"
  ) {
    #if os(Windows)
      let textW = Array(message.utf16) + [0]
      let titleW = Array(title.utf16) + [0]
      textW.withUnsafeBufferPointer { textPtr in
        titleW.withUnsafeBufferPointer { titlePtr in
          _ = MessageBoxW(
            nil,
            textPtr.baseAddress,
            titlePtr.baseAddress,
            UINT(MB_OK) | UINT(MB_ICONERROR)
          )
        }
      }
    #else
      _ = message
      _ = title
    #endif
  }
}
