# 54. ネイティブデスクトップウィンドウ化（軽量 WebView ラッパー）

## 設計目標

`amatsubame app` で Studio UI を開く際、通常のブラウザタブに紛れるのではなく、**独立したデスクトップアプリウィンドウ**として起動・終了できるようにします。一方で、以下の制約も同時に満たす必要があります。

1. **SwiftPM のビルド依存を増やさない**: Electron や巨大な C++ SDK を組み込まず、Linux CI（最小 apt 環境）や Windows CI（NuGet WebView2 SDK なし）でも追加設定ゼロでビルドできること。
2. **既存の Studio Web 機能（Canvas PNG 出力・File System Access API 保存ダイアログ・クリップボード・ドラッグ＆ドロップ）を 100% 維持すること**。
3. **ヘッドレス環境や最小デスクトップ環境でも壊れずフォールバックすること**。

## OS 別の実装戦略（`DesktopWindowLauncher`）

| OS | 優先ウィンドウバックエンド | 特徴・依存 | フォールバック |
| --- | --- | --- | --- |
| **macOS** | `AppKit` + `WKWebView`（OS 標準） | 外部依存ゼロ。アプリアイコン・標準 Edit メニュー（Cmd+C/V/A）設定済み | — |
| **Linux** | `dlopen` 経由の `GTK 3` + `WebKitGTK`（`4.1` / `4.0`） | ビルド時ヘッダ依存ゼロ。実行時にライブラリがあればネイティブウィンドウ起動 | Chromium / Chrome / Edge `--app=` 独立ウィンドウ → `xdg-open` |
| **Windows** | Microsoft Edge / Chrome / Brave `--app=` 独立ウィンドウ＋`/manifest.json` | 100% の Windows 10/11 環境に標準搭載。タブ/URL バーなし、OS 保存ダイアログ・HiDPI 完全対応 | 既定ブラウザ（`cmd /c start`） |

## ウィンドウ終了とサーバーライフサイクル

- `amatsubame app` は `OpenAIHTTPServer.startInBackground()` で HTTP サーバーを起動し、メインスレッドでデスクトップウィンドウを実行します。
- ユーザーがウィンドウを閉じるとサーバーも自動的に終了します（サーバーをバックグラウンドで残したい場合は `--keep-alive` または `amatsubame serve` を使用）。
- `--app=` モードで既存ブラウザセッションへ委譲されて 2 秒未満で子プロセスが終了した場合は、誤ってサーバーを停止しないよう自動的に待受を維持する安全ガードを入れています。
