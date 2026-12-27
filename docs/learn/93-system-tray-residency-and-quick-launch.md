# 93. 外部依存ゼロのシステムトレイ常駐 & クイック呼び出し（`SystemTrayHost`）

## 1. 設計の狙い

ローカル LLM サーバー（`amatsubame serve` / `amatsubame app`）を日常利用する場合、次の 2 つの体験が重要になります。

1. **ウィンドウを閉じても API サーバーとロード済みモデルを維持したい**:
   - 通常の `amatsubame app` では独立ウィンドウを閉じるとサーバーも終了します。
   - `--tray` を指定してシステムトレイに常駐させれば、画面を邪魔せずバックグラウンドで OpenAI 互換 API（`/v1/chat/completions`・`/v1/responses`）を待ち受け続けられます。
2. **必要な瞬間だけ 1 操作で呼び出し、不要時は VRAM を即解放したい**:
   - グローバルホットキー（既定 `Ctrl+Alt+A`）またはトレイアイコンの左クリックで既存の `amatsubame Studio` ウィンドウを前面復帰（未起動なら新規起動）します。
   - 右クリックメニューから、現在の稼働状態確認・**モデルアンロード（VRAM 解放）**・**API URL のクリップボードコピー**・**安全な終了**を直接操作できます。

## 2. 外部パッケージ依存ゼロのクロスプラットフォーム構成

`amatsubame` の方針に従い、SwiftPM の外部ライブラリを追加せず、OS 標準 API のみで実装しています（[Sources/AmatsubameServer/SystemTrayHost.swift](../../Sources/AmatsubameServer/SystemTrayHost.swift)）。

| OS | 使用 API | 特徴 |
| --- | --- | --- |
| **Windows（主対象）** | `WinSDK` (`Shell_NotifyIconW`, `CreatePopupMenu`, `TrackPopupMenu`, `RegisterHotKey`, `CreateIconFromResourceEx`, `EnumWindows`, `OpenClipboard`) | 同梱 64×64 PNG (`AppIconData.pngData`) を直接 `HICON` 化。`TaskbarCreated` メッセージを監視して Explorer 再起動時に自動復元。`SetConsoleCtrlHandler` で `Ctrl+C` 終了時もゴーストアイコンを残さず `NIM_DELETE` 実行 |
| **Linux（Ubuntu）** | `dlopen` による動的ロード（`libgtk-3.so.0` ＋ `libayatana-appindicator3.so.1` / `libappindicator3.so.1`） | ビルド時 C ヘッダ依存ゼロ。GUI セッションや AppIndicator が存在しないヘッドレス環境では自動的に通常のフォアグラウンド待受へフォールバック |
| **macOS（任意対応）** | `AppKit` (`NSStatusBar.system`, `NSMenu`, `NSPasteboard`) | `NSMenuDelegate.menuNeedsUpdate` でメニューを開くたびに稼働状態とアンロード可否を最新化 |

## 3. Windows 実装の重要ポイント

1. **既存ウィンドウの前面復帰（`EnumWindows`）**:
   - ホットキー押下や左クリックのたびに Edge/Chrome ウィンドウを重複起動しないよう、可視トップレベルウィンドウのタイトルから `"amatsubame Studio"` を検索し、最小化中なら `ShowWindow(SW_RESTORE)`、通常状態なら `SetForegroundWindow` で前面へ呼び出します。見つからない場合のみ `DesktopWindowLauncher.launch` を非同期起動します。
2. **ポップアップメニューの確実な閉じ処理**:
   - Win32 の既知仕様として、`TrackPopupMenu` の直前に `SetForegroundWindow(hwnd)`、直後に `PostMessageW(hwnd, WM_NULL, 0, 0)` を呼ぶことで、メニュー外クリック時に確実にポップアップが閉じます。
3. **ホットキー競合時の非致命フォールバック**:
   - `RegisterHotKey` は他アプリとキーが衝突すると失敗しますが、サーバー起動自体は失敗させず警告のみ出力してトレイアイコン常駐を継続します（`--tray-hotkey ctrl+shift+space` 等で変更、または `--tray-hotkey none` で無効化可能）。
4. **メインメッセージループの非ブロッキング維持**:
   - ウィンドウ起動やモデルアンロードは `Thread.detachNewThread` で別スレッド実行し、Win32 メッセージポンプ（`GetMessageW`）をブロックしません。

## 4. 使い方

```sh
# Studio ウィンドウを開きつつトレイ常駐（ウィンドウを閉じてもサーバー継続）
amatsubame app --tray

# ウィンドウを開かず静かにトレイ常駐（Ctrl+Alt+A またはトレイクリックで呼び出し）
amatsubame serve --tray --no-open

# ホットキーを変更／無効化
amatsubame app --tray --tray-hotkey ctrl+shift+a
amatsubame app --tray --tray-hotkey none
```
