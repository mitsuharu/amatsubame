import AmatsubameCore
import Foundation

// amatsubame serve / amatsubame app が GET / で配信する外部依存ゼロの Studio Web アプリ UI。
// CDN やフロントエンドビルド不要でオフライン動作し、チャット・ローカルモデル管理・
// Hugging Face ダウンロード・推論パラメータ設定・DeepSeek ハーネス (dsh) 設定生成を統合提供する。
// 保守性向上のため、CSS・HTML マークアップ・各タブ JS を責務別ファイルへ分割して組み立てる。
public enum WebUI {
  // バージョン表記は AmatsubameInfo.version を唯一の定義元とし、HTML/JS 内のリテラル直書きによる
  // リリース時の更新漏れを防ぐため、raw string 内のプレースホルダを静的初期化時に 1 度だけ展開する。
  private static let rawIndexHTML: String =
    headAndStyles
    + bodyMarkup
    + scriptCore
    + scriptChat
    + scriptMonitorAndInit

  public static let indexHTML: String = rawIndexHTML.replacingOccurrences(
    of: "__AMATSUBAME_VERSION__",
    with: AmatsubameInfo.version
  )

  public static let indexHTMLData = Data(indexHTML.utf8)
}
