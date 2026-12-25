import AmatsubameCore
import Foundation

// amatsubame serve / amatsubame app が GET / で配信する外部依存ゼロの Studio Web アプリ UI。
// CDN やフロントエンドビルド不要でオフライン動作し、チャット・ローカルモデル管理・
// Hugging Face ダウンロード・推論パラメータ設定・DeepSeek ハーネス (dsh) 設定生成を統合提供する。
public enum WebUI {
  // バージョン表記は AmatsubameInfo.version を唯一の定義元とし、HTML/JS 内のリテラル直書きによる
  // リリース時の更新漏れを防ぐため、raw string 内のプレースホルダを静的初期化時に 1 度だけ展開する。
  private static let rawIndexHTML: String = #"""
    <!DOCTYPE html>
    <html lang="ja">
    <head>
      <meta charset="utf-8" />
      <meta name="viewport" content="width=device-width, initial-scale=1" />
      <title>amatsubame Studio — Local Qwen4 Inference</title>
      <meta name="theme-color" content="#0b0f17" />
      <link rel="manifest" href="/manifest.json" />
      <link rel="icon" type="image/png" href="/icon.png" />
      <style>
        :root {
          --bg: #0b0f17;
          --metrics-bg: #0e141f;
          --surface: #121824;
          --surface-2: #192233;
          --surface-3: #222e44;
          --border: #2a364d;
          --btn-hover-border: #3b4c6b;
          --text: #e8eef7;
          --muted: #8fa1bc;
          --code-text: #dbe7f5;
          --tool-bg: #0d1522;
          --grid-line: #1f2a3d;
          --grid-text: #6f829e;
          --accent: #38bdf8;
          --accent-strong: #0ea5e9;
          --accent-contrast: #051320;
          --accent-soft: rgba(56, 189, 248, 0.14);
          --ok: #34d399;
          --ok-soft: rgba(52, 211, 153, 0.14);
          --warn: #fbbf24;
          --warn-soft: rgba(251, 191, 36, 0.14);
          --danger: #f87171;
          --danger-soft: rgba(248, 113, 113, 0.15);
          --radius: 12px;
          --radius-sm: 8px;
          --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
          --sans: system-ui, -apple-system, "Segoe UI", Roboto, "Noto Sans JP", sans-serif;
        }
        :root[data-theme="light"] {
          --bg: #f3f7fb;
          --metrics-bg: #e9f0f7;
          --surface: #ffffff;
          --surface-2: #edf2f8;
          --surface-3: #e1e9f3;
          --border: #cfdbe8;
          --btn-hover-border: #94a9c4;
          --text: #0f172a;
          --muted: #4b5e77;
          --code-text: #0f172a;
          --tool-bg: #eff6ff;
          --grid-line: #dbe4f0;
          --grid-text: #64748b;
          --accent: #0284c7;
          --accent-strong: #0369a1;
          --accent-contrast: #ffffff;
          --accent-soft: rgba(2, 132, 199, 0.12);
          --ok: #059669;
          --ok-soft: rgba(5, 150, 105, 0.12);
          --warn: #b45309;
          --warn-soft: rgba(217, 119, 6, 0.14);
          --danger: #dc2626;
          --danger-soft: rgba(220, 38, 38, 0.11);
        }
        * { box-sizing: border-box; }
        body {
          margin: 0;
          background: var(--bg);
          color: var(--text);
          font-family: var(--sans);
          display: flex;
          flex-direction: column;
          height: 100vh;
          overflow: hidden;
        }

        /* Header & Tabs */
        header {
          display: flex;
          align-items: center;
          justify-content: space-between;
          padding: 10px 18px;
          background: var(--surface);
          border-bottom: 1px solid var(--border);
          gap: 14px;
          flex-wrap: wrap;
        }
        .header-left {
          display: flex;
          align-items: center;
          gap: 16px;
          flex-wrap: wrap;
        }
        .brand {
          display: flex;
          align-items: center;
          gap: 9px;
          font-weight: 700;
          font-size: 16px;
          letter-spacing: 0.02em;
        }
        .brand-icon {
          width: 26px;
          height: 26px;
          border-radius: 6px;
          display: block;
          flex-shrink: 0;
        }
        .brand-tag {
          font-size: 11px;
          font-weight: 600;
          color: var(--accent);
          background: var(--accent-soft);
          border: 1px solid rgba(56, 189, 248, 0.35);
          padding: 2px 7px;
          border-radius: 999px;
        }
        .dot {
          width: 10px;
          height: 10px;
          border-radius: 50%;
          background: var(--muted);
          display: inline-block;
        }
        .dot.ready { background: var(--ok); box-shadow: 0 0 8px var(--ok); }
        .dot.loading { background: var(--warn); box-shadow: 0 0 8px var(--warn); animation: pulse 1.2s infinite; }
        .dot.idle { background: var(--accent); }
        .dot.error { background: var(--danger); }
        @keyframes pulse {
          0%, 100% { opacity: 1; }
          50% { opacity: 0.35; }
        }

        nav.tabs {
          display: flex;
          gap: 6px;
          background: var(--bg);
          padding: 4px;
          border-radius: 10px;
          border: 1px solid var(--border);
        }
        button.tab-btn {
          border: none;
          background: transparent;
          color: var(--muted);
          padding: 6px 14px;
          border-radius: 7px;
          font-size: 13px;
          font-weight: 600;
          cursor: pointer;
          transition: all 0.15s ease;
        }
        button.tab-btn:hover:not(:disabled) { color: var(--text); background: var(--surface-2); }
        button.tab-btn.active,
        button.tab-btn.active:hover:not(:disabled) {
          background: var(--accent);
          color: var(--accent-contrast);
        }

        .status-strip {
          display: flex;
          align-items: center;
          gap: 8px;
          flex-wrap: wrap;
          font-family: var(--mono);
          font-size: 12px;
        }
        .pill {
          padding: 4px 9px;
          border-radius: 7px;
          background: var(--surface-2);
          border: 1px solid var(--border);
          color: var(--muted);
          display: inline-flex;
          align-items: center;
          gap: 6px;
        }
        .pill strong { color: var(--text); font-weight: 600; }
        .pill.ok { border-color: rgba(52, 211, 153, 0.4); background: var(--ok-soft); color: var(--ok); }
        .pill.warn { border-color: rgba(251, 191, 36, 0.4); background: var(--warn-soft); color: var(--warn); }
        .pill.danger { border-color: rgba(248, 113, 113, 0.4); background: var(--danger-soft); color: var(--danger); }

        /* Banner for loading/errors */
        #globalBanner {
          display: none;
          padding: 8px 18px;
          font-size: 13px;
          border-bottom: 1px solid var(--border);
          align-items: center;
          justify-content: space-between;
          gap: 12px;
        }
        #globalBanner.show { display: flex; }
        #globalBanner.info { background: var(--accent-soft); color: var(--text); }
        #globalBanner.warn { background: var(--warn-soft); color: var(--warn); }
        #globalBanner.error { background: var(--danger-soft); color: var(--danger); }
        .banner-body {
          display: flex;
          flex-direction: column;
          gap: 5px;
          flex: 1;
          min-width: 0;
        }
        .banner-progress-row {
          display: none;
          align-items: center;
          gap: 10px;
          max-width: 480px;
        }
        .banner-progress-row.show { display: flex; }
        .banner-progress-track {
          flex: 1;
          height: 6px;
          background: rgba(128, 128, 128, 0.25);
          border-radius: 999px;
          overflow: hidden;
        }
        .banner-progress-fill {
          height: 100%;
          width: 0%;
          background: var(--accent);
          border-radius: 999px;
          transition: width 0.25s ease;
        }
        .banner-progress-pct {
          font-family: var(--mono);
          font-size: 11px;
          white-space: nowrap;
        }

        /* Tab Panels */
        .tab-panel {
          display: none;
          flex: 1;
          min-height: 0;
          flex-direction: column;
        }
        .tab-panel.active { display: flex; }

        /* Metrics bar */
        .metrics-bar {
          display: grid;
          grid-template-columns: repeat(auto-fit, minmax(185px, 1fr));
          gap: 10px;
          padding: 10px 18px;
          background: var(--metrics-bg);
          border-bottom: 1px solid var(--border);
        }
        .metric-card {
          background: var(--surface);
          border: 1px solid var(--border);
          border-radius: var(--radius-sm);
          padding: 8px 12px;
        }
        .metric-label {
          font-size: 11px;
          color: var(--muted);
          text-transform: uppercase;
          letter-spacing: 0.04em;
        }
        .metric-value {
          font-family: var(--mono);
          font-size: 16px;
          font-weight: 700;
          margin-top: 3px;
          color: var(--accent);
        }
        .metric-sub {
          font-family: var(--mono);
          font-size: 11px;
          color: var(--muted);
          margin-top: 2px;
        }

        /* Chat Tab */
        .workspace {
          display: grid;
          grid-template-columns: 280px 1fr;
          flex: 1;
          min-height: 0;
          position: relative;
        }
        .workspace.sidebar-collapsed {
          grid-template-columns: 1fr;
        }
        .workspace.sidebar-collapsed aside.sidebar {
          display: none;
        }
        @media (max-width: 860px) {
          .workspace { grid-template-columns: 1fr; }
          aside.sidebar { display: none; }
          .workspace.sidebar-open aside.sidebar {
            display: flex;
            position: absolute;
            top: 0;
            bottom: 0;
            left: 0;
            width: min(300px, 86vw);
            z-index: 40;
            box-shadow: 8px 0 28px rgba(0, 0, 0, 0.45);
          }
        }
        aside.sidebar {
          background: var(--surface);
          border-right: 1px solid var(--border);
          padding: 14px;
          overflow-y: auto;
          display: flex;
          flex-direction: column;
          gap: 11px;
        }
        .section-title {
          font-size: 12px;
          font-weight: 700;
          text-transform: uppercase;
          letter-spacing: 0.05em;
          color: var(--muted);
          margin: 4px 0 2px;
        }
        .field-row {
          display: grid;
          grid-template-columns: 1fr 1fr;
          gap: 8px;
        }
        .field label {
          display: block;
          font-size: 12px;
          color: var(--muted);
          margin-bottom: 4px;
        }
        .field input, .field select, .field textarea {
          width: 100%;
          background: var(--bg);
          color: var(--text);
          border: 1px solid var(--border);
          border-radius: 7px;
          padding: 7px 9px;
          font-family: var(--mono);
          font-size: 12px;
        }
        .field textarea {
          font-family: var(--sans);
          min-height: 68px;
          resize: vertical;
        }
        .field input:focus, .field select:focus, .field textarea:focus {
          outline: none;
          border-color: var(--accent);
        }

        .chat-pane {
          display: flex;
          flex-direction: column;
          min-height: 0;
          position: relative;
        }
        .chat-pane.drag-over {
          outline: 2px dashed var(--accent);
          outline-offset: -4px;
          background: var(--accent-soft);
        }
        .msg-images {
          display: flex;
          flex-wrap: wrap;
          gap: 8px;
          margin-bottom: 8px;
        }
        .msg-images img {
          max-width: 240px;
          max-height: 180px;
          border-radius: 8px;
          border: 1px solid var(--border);
          object-fit: contain;
          background: var(--bg);
          cursor: zoom-in;
          transition: transform 0.12s ease, border-color 0.12s ease;
        }
        .msg-images img:hover {
          border-color: var(--accent);
          transform: scale(1.01);
        }
        .msg-phase-status {
          display: inline-flex;
          align-items: center;
          gap: 7px;
          font-size: 12px;
          font-family: var(--mono);
          color: var(--accent);
          background: var(--accent-soft);
          border: 1px solid rgba(56, 189, 248, 0.32);
          border-radius: 7px;
          padding: 4px 10px;
          margin-bottom: 8px;
        }
        .phase-spinner {
          width: 11px;
          height: 11px;
          border: 2px solid rgba(56, 189, 248, 0.3);
          border-top-color: var(--accent);
          border-radius: 50%;
          animation: spin 0.8s linear infinite;
          flex-shrink: 0;
        }
        @keyframes spin {
          to { transform: rotate(360deg); }
        }
        .image-lightbox {
          position: fixed;
          inset: 0;
          background: rgba(6, 10, 18, 0.86);
          display: none;
          align-items: center;
          justify-content: center;
          padding: 24px;
          z-index: 150;
          cursor: zoom-out;
        }
        .image-lightbox.show { display: flex; }
        .image-lightbox img {
          max-width: 92vw;
          max-height: 90vh;
          border-radius: 10px;
          border: 1px solid var(--border);
          box-shadow: 0 18px 48px rgba(0, 0, 0, 0.65);
          background: var(--surface);
        }
        .image-lightbox-close {
          position: fixed;
          top: 18px;
          right: 22px;
          padding: 6px 12px;
          font-size: 14px;
          font-weight: 700;
        }
        .image-attachments-bar {
          display: flex;
          flex-wrap: wrap;
          gap: 8px;
          padding: 8px 18px 0;
          background: var(--surface);
          border-top: 1px solid var(--border);
        }
        .image-thumb-card {
          position: relative;
          display: inline-flex;
          align-items: center;
          gap: 8px;
          padding: 5px 8px 5px 5px;
          border-radius: 9px;
          background: var(--surface-2);
          border: 1px solid var(--border);
          max-width: 220px;
        }
        .image-thumb-card img {
          width: 44px;
          height: 44px;
          border-radius: 6px;
          object-fit: cover;
          display: block;
          flex-shrink: 0;
        }
        .image-thumb-meta {
          min-width: 0;
          font-size: 11px;
          line-height: 1.35;
        }
        .image-thumb-name {
          font-weight: 600;
          color: var(--text);
          white-space: nowrap;
          overflow: hidden;
          text-overflow: ellipsis;
          max-width: 120px;
        }
        .image-thumb-dim {
          font-family: var(--mono);
          color: var(--muted);
        }
        .image-thumb-remove {
          padding: 2px 6px;
          font-size: 11px;
          line-height: 1.2;
          flex-shrink: 0;
        }
        .session-panel {
          display: flex;
          flex-direction: column;
          gap: 8px;
          padding-bottom: 10px;
          border-bottom: 1px solid var(--border);
        }
        .session-header {
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 8px;
        }
        .session-list {
          display: flex;
          flex-direction: column;
          gap: 5px;
          max-height: 210px;
          overflow-y: auto;
        }
        .session-empty {
          font-size: 12px;
          color: var(--muted);
          padding: 6px 4px;
        }
        .session-item {
          display: flex;
          align-items: center;
          gap: 6px;
          padding: 7px 9px;
          border-radius: 8px;
          border: 1px solid var(--border);
          background: var(--bg);
          cursor: pointer;
          transition: border-color 0.15s ease, background 0.15s ease;
        }
        .session-item:hover {
          background: var(--surface-2);
          border-color: var(--btn-hover-border);
        }
        .session-item.active {
          background: var(--accent-soft);
          border-color: var(--accent);
        }
        .session-item-body {
          flex: 1;
          min-width: 0;
        }
        .session-item-title {
          font-size: 12.5px;
          font-weight: 600;
          color: var(--text);
          white-space: nowrap;
          overflow: hidden;
          text-overflow: ellipsis;
        }
        .session-item-meta {
          font-size: 11px;
          font-family: var(--mono);
          color: var(--muted);
          margin-top: 2px;
        }
        .session-search {
          width: 100%;
          background: var(--bg);
          color: var(--text);
          border: 1px solid var(--border);
          border-radius: 7px;
          padding: 6px 9px;
          font-size: 12px;
        }
        .session-search:focus {
          outline: none;
          border-color: var(--accent);
        }
        .session-item.pinned {
          border-color: rgba(56, 189, 248, 0.45);
        }
        .session-pin-btn {
          padding: 2px 5px;
          font-size: 11px;
          line-height: 1.3;
          opacity: 0.55;
          flex-shrink: 0;
        }
        .session-pin-btn.active {
          opacity: 1;
          border-color: var(--accent);
          color: var(--accent);
        }
        .session-pin-btn:hover { opacity: 1; }
        .session-del-btn {
          padding: 2px 6px;
          font-size: 11px;
          line-height: 1.3;
          opacity: 0.65;
          flex-shrink: 0;
        }
        .session-del-btn:hover { opacity: 1; }
        details.param-panel summary {
          cursor: pointer;
          font-size: 12px;
          font-weight: 700;
          text-transform: uppercase;
          letter-spacing: 0.05em;
          color: var(--muted);
          list-style: none;
          display: flex;
          align-items: center;
          justify-content: space-between;
          padding: 2px 0 6px;
        }
        details.param-panel summary::after {
          content: "▾";
          font-size: 12px;
        }
        details.param-panel:not([open]) summary::after {
          content: "▸";
        }
        .param-body {
          display: flex;
          flex-direction: column;
          gap: 10px;
          padding-top: 4px;
        }
        .preset-row {
          display: flex;
          align-items: center;
          gap: 6px;
        }
        .preset-row select {
          flex: 1;
          min-width: 0;
        }
        .param-btn-grid {
          display: grid;
          grid-template-columns: 1fr 1fr;
          gap: 6px;
        }
        .param-btn-grid button {
          padding: 6px 8px;
          font-size: 12px;
        }
        .param-panel .field[data-param-tip] label {
          display: inline-block;
          cursor: help;
          border-bottom: 1px dotted var(--muted);
          padding-bottom: 1px;
          transition: color 0.12s ease, border-color 0.12s ease;
        }
        .param-panel .field[data-param-tip]:hover label,
        .param-panel .field[data-param-tip]:focus-within label {
          color: var(--text);
          border-bottom-color: var(--accent);
        }
        .param-tooltip {
          position: fixed;
          top: 0;
          left: 0;
          z-index: 220;
          width: 292px;
          max-width: calc(100vw - 24px);
          background: var(--surface);
          color: var(--text);
          border: 1px solid var(--border);
          border-radius: 10px;
          padding: 10px 12px;
          box-shadow: 0 12px 30px rgba(0, 0, 0, 0.36);
          pointer-events: none;
          opacity: 0;
          visibility: hidden;
          transform: translateX(-4px);
          transition: opacity 0.12s ease, transform 0.12s ease, visibility 0.12s ease;
        }
        :root[data-theme="light"] .param-tooltip {
          box-shadow: 0 10px 26px rgba(15, 23, 42, 0.16);
        }
        .param-tooltip.show {
          opacity: 1;
          visibility: visible;
          transform: translateX(0);
        }
        .param-tooltip-head {
          display: flex;
          align-items: baseline;
          justify-content: space-between;
          gap: 8px;
          margin-bottom: 6px;
        }
        .param-tooltip-head strong {
          font-size: 12.5px;
          font-weight: 700;
          color: var(--text);
        }
        .param-tooltip-meta {
          font-family: var(--mono);
          font-size: 10.5px;
          color: var(--accent);
          background: var(--accent-soft);
          border: 1px solid rgba(56, 189, 248, 0.28);
          padding: 1px 6px;
          border-radius: 999px;
          white-space: nowrap;
        }
        .param-tooltip-desc {
          font-size: 12px;
          line-height: 1.55;
          color: var(--text);
        }
        .param-tooltip-hint {
          font-size: 11px;
          line-height: 1.45;
          color: var(--muted);
          margin-top: 6px;
          padding-top: 6px;
          border-top: 1px solid var(--border);
        }
        .chat-toolbar {
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 10px;
          flex-wrap: wrap;
          padding: 9px 18px;
          background: var(--surface);
          border-bottom: 1px solid var(--border);
        }
        .chat-toolbar button {
          white-space: nowrap;
          flex-shrink: 0;
        }
        .chat-toolbar-left {
          display: flex;
          align-items: center;
          gap: 8px;
          min-width: 0;
          flex: 1;
        }
        .chat-session-title {
          font-size: 13.5px;
          font-weight: 700;
          color: var(--text);
          white-space: nowrap;
          overflow: hidden;
          text-overflow: ellipsis;
        }
        .chat-toolbar-actions {
          display: flex;
          align-items: center;
          gap: 6px;
          flex-wrap: wrap;
        }
        .shortcut-select {
          background: var(--bg);
          color: var(--text);
          border: 1px solid var(--border);
          border-radius: 7px;
          padding: 4px 8px;
          font-size: 12px;
          cursor: pointer;
        }
        .shortcut-select:focus {
          outline: none;
          border-color: var(--accent);
        }
        .msg-actions {
          display: flex;
          gap: 6px;
          margin-top: 8px;
          padding-top: 6px;
          border-top: 1px solid var(--border);
        }
        .msg-actions button {
          padding: 3px 8px;
          font-size: 11px;
        }
        #messages {
          flex: 1;
          overflow-y: auto;
          padding: 18px 22px;
          display: flex;
          flex-direction: column;
          gap: 14px;
        }
        .standby-card {
          max-width: 640px;
          margin: 24px auto;
          background: var(--surface);
          border: 1px solid var(--border);
          border-radius: var(--radius);
          padding: 22px 24px;
          line-height: 1.65;
        }
        .standby-card h2 {
          margin: 0 0 8px;
          font-size: 18px;
        }
        .standby-card p {
          margin: 0 0 14px;
          color: var(--muted);
          font-size: 14px;
        }
        .standby-actions {
          display: flex;
          gap: 10px;
          flex-wrap: wrap;
        }

        .msg {
          max-width: 880px;
          padding: 12px 16px;
          border-radius: var(--radius);
          border: 1px solid var(--border);
          line-height: 1.65;
          white-space: pre-wrap;
          word-break: break-word;
          font-size: 14px;
        }
        .msg.user {
          align-self: flex-end;
          background: var(--accent-soft);
          border-color: rgba(56, 189, 248, 0.35);
        }
        .msg.assistant {
          align-self: flex-start;
          background: var(--surface);
          width: 100%;
          white-space: normal;
        }
        .md-body {
          line-height: 1.68;
          font-size: 14px;
          word-break: break-word;
        }
        .md-body > *:first-child { margin-top: 0; }
        .md-body > *:last-child { margin-bottom: 0; }
        .md-body p { margin: 0 0 10px; }
        .md-body h1, .md-body h2, .md-body h3, .md-body h4 {
          margin: 14px 0 8px;
          line-height: 1.35;
          font-weight: 700;
        }
        .md-body h1 { font-size: 18px; }
        .md-body h2 { font-size: 16px; }
        .md-body h3 { font-size: 15px; }
        .md-body h4 { font-size: 14px; color: var(--muted); }
        .md-body ul, .md-body ol {
          margin: 0 0 10px;
          padding-left: 22px;
        }
        .md-body li { margin: 3px 0; }
        .md-body blockquote {
          margin: 8px 0 10px;
          padding: 6px 12px;
          border-left: 3px solid var(--accent);
          background: var(--bg);
          color: var(--muted);
          border-radius: 0 6px 6px 0;
        }
        .md-body hr {
          border: none;
          border-top: 1px solid var(--border);
          margin: 12px 0;
        }
        .md-body code.md-inline {
          font-family: var(--mono);
          font-size: 12.5px;
          background: var(--bg);
          border: 1px solid var(--border);
          padding: 1px 5px;
          border-radius: 5px;
          color: var(--code-text);
        }
        .md-body a {
          color: var(--accent);
          text-decoration: underline;
        }
        .md-code-block {
          margin: 10px 0;
          border: 1px solid var(--border);
          border-radius: 8px;
          overflow: hidden;
          background: var(--bg);
        }
        .md-code-header {
          display: flex;
          align-items: center;
          justify-content: space-between;
          padding: 5px 10px;
          background: var(--surface-2);
          border-bottom: 1px solid var(--border);
          font-family: var(--mono);
          font-size: 11px;
          color: var(--muted);
        }
        .md-code-header button {
          padding: 2px 8px;
          font-size: 11px;
        }
        .md-code-block pre {
          margin: 0;
          padding: 10px 12px;
          overflow-x: auto;
          font-family: var(--mono);
          font-size: 12.5px;
          line-height: 1.55;
          color: var(--code-text);
          white-space: pre;
        }
        .md-table-wrap {
          overflow-x: auto;
          margin: 10px 0;
        }
        .md-body table {
          border-collapse: collapse;
          width: 100%;
          font-size: 13px;
        }
        .md-body th, .md-body td {
          border: 1px solid var(--border);
          padding: 6px 10px;
          text-align: left;
        }
        .md-body th {
          background: var(--surface-2);
          font-weight: 700;
        }
        .msg-edit-box {
          display: flex;
          flex-direction: column;
          gap: 8px;
          min-width: 280px;
        }
        .msg-edit-box textarea {
          width: 100%;
          min-height: 76px;
          background: var(--bg);
          color: var(--text);
          border: 1px solid var(--accent);
          border-radius: 7px;
          padding: 8px 10px;
          font-family: var(--sans);
          font-size: 13.5px;
          resize: vertical;
        }
        .msg-edit-actions {
          display: flex;
          gap: 6px;
          justify-content: flex-end;
        }
        .context-meter-bar {
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 10px;
          flex-wrap: wrap;
          padding: 6px 18px;
          background: var(--metrics-bg);
          border-top: 1px solid var(--border);
          font-family: var(--mono);
          font-size: 11.5px;
          color: var(--muted);
        }
        .context-meter-left {
          display: flex;
          align-items: center;
          gap: 8px;
          flex-wrap: wrap;
        }
        .context-meter-track {
          width: 120px;
          height: 6px;
          background: var(--surface-3);
          border-radius: 999px;
          overflow: hidden;
        }
        .context-meter-fill {
          height: 100%;
          width: 0%;
          background: var(--accent);
          border-radius: 999px;
          transition: width 0.2s ease, background 0.2s ease;
        }
        .context-meter-fill.warn { background: var(--warn); }
        .context-meter-fill.danger { background: var(--danger); }
        .context-meter-right {
          display: flex;
          align-items: center;
          gap: 8px;
          flex-wrap: wrap;
        }
        .image-res-select {
          background: var(--bg);
          color: var(--text);
          border: 1px solid var(--border);
          border-radius: 6px;
          padding: 2px 6px;
          font-family: var(--mono);
          font-size: 11px;
          cursor: pointer;
        }
        .dev-log-row { cursor: pointer; }
        .dev-log-row:hover { background: var(--surface-2); }
        .dev-log-row.selected { background: var(--accent-soft); }
        .dev-log-detail {
          margin-top: 12px;
          padding: 12px 14px;
          background: var(--bg);
          border: 1px solid var(--border);
          border-radius: 8px;
          font-family: var(--mono);
          font-size: 12px;
          display: none;
        }
        .dev-log-detail.show { display: block; }
        .dev-log-detail pre {
          margin: 6px 0 10px;
          padding: 8px 10px;
          background: var(--surface);
          border: 1px solid var(--border);
          border-radius: 6px;
          white-space: pre-wrap;
          word-break: break-word;
          color: var(--code-text);
          max-height: 180px;
          overflow-y: auto;
        }
        .text-attachments-bar {
          display: flex;
          flex-wrap: wrap;
          gap: 8px;
          padding: 8px 18px 0;
          background: var(--surface);
          border-top: 1px solid var(--border);
        }
        .text-file-chip {
          display: inline-flex;
          align-items: center;
          gap: 6px;
          padding: 4px 8px;
          border-radius: 8px;
          background: var(--surface-2);
          border: 1px solid var(--border);
          font-family: var(--mono);
          font-size: 11.5px;
          color: var(--text);
        }
        .text-file-chip small { color: var(--muted); }
        .msg-role {
          font-size: 11px;
          font-family: var(--mono);
          color: var(--muted);
          margin-bottom: 6px;
          display: flex;
          justify-content: space-between;
        }
        details.reasoning {
          margin-bottom: 10px;
          background: var(--bg);
          border: 1px solid var(--border);
          border-radius: 7px;
          padding: 6px 10px;
        }
        details.reasoning summary {
          cursor: pointer;
          font-size: 12px;
          color: var(--warn);
          font-family: var(--mono);
          user-select: none;
        }
        .reasoning-body {
          margin-top: 6px;
          font-size: 12px;
          color: var(--muted);
          font-family: var(--mono);
          white-space: pre-wrap;
        }
        .tool-call-box {
          margin-top: 8px;
          padding: 8px 10px;
          border-radius: 7px;
          background: var(--tool-bg);
          border: 1px solid rgba(56, 189, 248, 0.35);
          font-family: var(--mono);
          font-size: 12px;
        }
        .tool-call-title {
          color: var(--accent);
          font-weight: 700;
          margin-bottom: 4px;
        }

        .composer {
          display: flex;
          gap: 10px;
          padding: 12px 18px;
          background: var(--surface);
          border-top: 1px solid var(--border);
        }
        #prompt {
          flex: 1;
          min-height: 46px;
          max-height: 160px;
          background: var(--bg);
          color: var(--text);
          border: 1px solid var(--border);
          border-radius: 9px;
          padding: 10px 12px;
          font-family: var(--sans);
          font-size: 14px;
          resize: vertical;
        }

        /* Scrollable Page Panels (Models & Settings) */
        .page-scroll {
          flex: 1;
          overflow-y: auto;
          padding: 20px 24px 36px;
        }
        .page-grid {
          max-width: 1180px;
          margin: 0 auto;
          display: flex;
          flex-direction: column;
          gap: 20px;
        }
        .two-col {
          display: grid;
          grid-template-columns: repeat(auto-fit, minmax(360px, 1fr));
          gap: 18px;
        }
        .card {
          background: var(--surface);
          border: 1px solid var(--border);
          border-radius: var(--radius);
          padding: 18px 20px;
        }
        .card-header {
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 12px;
          margin-bottom: 12px;
          flex-wrap: wrap;
        }
        .card h3 {
          margin: 0;
          font-size: 15px;
          font-weight: 700;
        }
        .card-desc {
          font-size: 13px;
          color: var(--muted);
          margin: 0 0 14px;
          line-height: 1.55;
        }

        .model-list {
          display: flex;
          flex-direction: column;
          gap: 10px;
        }
        .model-item {
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 14px;
          padding: 12px 14px;
          background: var(--surface-2);
          border: 1px solid var(--border);
          border-radius: var(--radius-sm);
          flex-wrap: wrap;
        }
        .model-item.loaded {
          border-color: rgba(52, 211, 153, 0.55);
          background: rgba(52, 211, 153, 0.06);
        }
        .model-meta {
          display: flex;
          flex-direction: column;
          gap: 4px;
          min-width: 240px;
          flex: 1;
        }
        .model-title {
          font-weight: 700;
          font-size: 14px;
          display: flex;
          align-items: center;
          gap: 8px;
          flex-wrap: wrap;
        }
        .tag {
          font-family: var(--mono);
          font-size: 11px;
          padding: 2px 7px;
          border-radius: 5px;
          background: var(--surface-3);
          color: var(--accent);
          border: 1px solid var(--border);
          white-space: nowrap;
          flex-shrink: 0;
        }
        .tag.ok { color: var(--ok); background: var(--ok-soft); border-color: rgba(52, 211, 153, 0.35); }
        .tag.warn { color: var(--warn); background: var(--warn-soft); border-color: rgba(251, 191, 36, 0.4); }
        .harness-tabs {
          display: flex;
          gap: 6px;
          flex-wrap: wrap;
          margin-bottom: 12px;
        }
        button.harness-tab {
          padding: 6px 12px;
          font-size: 12px;
          border-radius: 7px;
          background: var(--bg);
          color: var(--muted);
          border: 1px solid var(--border);
        }
        button.harness-tab.active,
        button.harness-tab.active:hover:not(:disabled) {
          background: var(--accent);
          color: var(--accent-contrast);
          border-color: transparent;
        }

        /* Real-time Monitor Tab */
        .monitor-toolbar {
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 12px;
          flex-wrap: wrap;
        }
        #monDevices {
          display: grid;
          grid-template-columns: repeat(auto-fit, minmax(min(100%, 330px), 1fr));
          gap: 12px;
        }
        .gpu-heading { font-size: 13px; font-weight: 600; }
        .gpu-heading strong { color: var(--accent); margin-right: 10px; }
        .gpu-readings {
          display: flex;
          justify-content: space-between;
          color: var(--muted);
          font-size: 12px;
          margin: 6px 0;
        }
        .gpu-readings b { display: block; color: var(--text); font: bold 18px var(--mono); }
        #monGpuSelect { width: auto; padding: 4px 8px; font-size: 12px; }
        .kpi-grid {
          display: grid;
          grid-template-columns: repeat(3, minmax(0, 1fr));
          gap: 12px;
        }
        @media (max-width: 920px) {
          .kpi-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
        }
        @media (max-width: 560px) {
          .kpi-grid { grid-template-columns: 1fr; }
        }
        .kpi-card {
          background: var(--surface);
          border: 1px solid var(--border);
          border-radius: var(--radius);
          padding: 14px 16px;
          display: flex;
          flex-direction: column;
          gap: 6px;
        }
        .kpi-head {
          display: flex;
          align-items: center;
          justify-content: space-between;
          font-size: 11px;
          color: var(--muted);
          text-transform: uppercase;
          letter-spacing: 0.04em;
        }
        .kpi-main {
          font-family: var(--mono);
          font-size: 22px;
          font-weight: 700;
          color: var(--accent);
        }
        .kpi-main.ok { color: var(--ok); }
        .kpi-main.warn { color: var(--warn); }
        .kpi-sub {
          font-family: var(--mono);
          font-size: 11px;
          color: var(--muted);
          line-height: 1.45;
        }
        .chart-grid {
          display: grid;
          grid-template-columns: repeat(auto-fit, minmax(460px, 1fr));
          gap: 16px;
        }
        @media (max-width: 600px) {
          .chart-grid { grid-template-columns: 1fr; }
        }
        .chart-card {
          background: var(--surface);
          border: 1px solid var(--border);
          border-radius: var(--radius);
          padding: 14px 16px;
        }
        .chart-header {
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 10px;
          margin-bottom: 10px;
          flex-wrap: wrap;
        }
        .chart-title {
          font-size: 13px;
          font-weight: 700;
        }
        .chart-legend {
          display: flex;
          gap: 12px;
          font-family: var(--mono);
          font-size: 11px;
          color: var(--muted);
        }
        .legend-dot {
          width: 8px;
          height: 8px;
          border-radius: 50%;
          display: inline-block;
          margin-right: 5px;
        }
        .chart-svg {
          width: 100%;
          height: 165px;
          display: block;
          background: var(--bg);
          border: 1px solid var(--border);
          border-radius: 8px;
        }
        table.req-table {
          width: 100%;
          border-collapse: collapse;
          font-family: var(--mono);
          font-size: 12px;
        }
        table.req-table th, table.req-table td {
          text-align: left;
          padding: 8px 10px;
          border-bottom: 1px solid var(--border);
        }
        table.req-table th {
          color: var(--muted);
          font-weight: 600;
          font-size: 11px;
          text-transform: uppercase;
        }
        .model-path {
          font-family: var(--mono);
          font-size: 11px;
          color: var(--muted);
          word-break: break-all;
        }
        .item-actions {
          display: flex;
          gap: 8px;
          align-items: center;
          flex-wrap: wrap;
        }

        .inline-bar {
          display: flex;
          gap: 8px;
          flex-wrap: wrap;
          align-items: center;
        }
        .inline-bar input {
          flex: 1;
          min-width: 200px;
          background: var(--bg);
          color: var(--text);
          border: 1px solid var(--border);
          border-radius: 7px;
          padding: 8px 10px;
          font-family: var(--mono);
          font-size: 12px;
        }
        .folder-panel {
          background: var(--bg);
          border: 1px solid var(--border);
          border-radius: 10px;
          padding: 10px 12px;
          margin-bottom: 12px;
        }
        .folder-chips {
          display: flex;
          flex-wrap: wrap;
          gap: 6px;
          align-items: center;
        }
        .folder-chip {
          display: inline-flex;
          align-items: center;
          gap: 6px;
          max-width: 100%;
          padding: 4px 8px 4px 10px;
          border-radius: 999px;
          background: var(--surface-2);
          border: 1px solid var(--border);
          font-family: var(--mono);
          font-size: 11px;
          color: var(--text);
        }
        .folder-chip-path {
          overflow: hidden;
          text-overflow: ellipsis;
          white-space: nowrap;
          max-width: 440px;
        }
        .folder-chip-del {
          border: none;
          background: transparent;
          color: var(--muted);
          padding: 0 3px;
          font-size: 13px;
          line-height: 1;
          border-radius: 4px;
        }
        .folder-chip-del:hover:not(:disabled) {
          background: var(--danger-soft);
          color: var(--danger);
        }

        .progress-track {
          width: 100%;
          height: 8px;
          background: var(--bg);
          border-radius: 999px;
          overflow: hidden;
          border: 1px solid var(--border);
          margin: 6px 0;
        }
        .progress-fill {
          height: 100%;
          background: linear-gradient(90deg, var(--accent-strong), var(--ok));
          transition: width 0.25s ease;
        }

        pre.code-box {
          margin: 0;
          background: var(--bg);
          border: 1px solid var(--border);
          border-radius: 8px;
          padding: 12px 14px;
          font-family: var(--mono);
          font-size: 12px;
          color: var(--code-text);
          overflow-x: auto;
          line-height: 1.55;
        }

        /* Buttons */
        button {
          border: 1px solid var(--border);
          border-radius: 8px;
          padding: 8px 14px;
          font-weight: 600;
          font-size: 13px;
          cursor: pointer;
          background: var(--surface-2);
          color: var(--text);
          transition: background 0.15s ease, border-color 0.15s ease;
        }
        button:hover:not(:disabled) {
          background: var(--surface-3);
          border-color: var(--btn-hover-border);
        }
        button.primary {
          background: var(--accent);
          color: var(--accent-contrast);
          border-color: transparent;
        }
        button.primary:hover:not(:disabled) {
          background: var(--accent-strong);
          color: var(--accent-contrast);
        }
        button.ok {
          background: var(--ok-soft);
          color: var(--ok);
          border-color: rgba(52, 211, 153, 0.45);
        }
        button.danger {
          background: var(--danger-soft);
          color: var(--danger);
          border-color: rgba(248, 113, 113, 0.45);
        }
        button.sm {
          padding: 5px 10px;
          font-size: 12px;
        }
        button:disabled { opacity: 0.45; cursor: not-allowed; }

        .checkbox-line {
          display: flex;
          align-items: center;
          gap: 8px;
          font-size: 13px;
          margin-top: 6px;
        }
        .checkbox-line input { width: auto; }
        #gpuChoices { display: grid; gap: 7px; }
        #gpuChoices label {
          display: flex;
          align-items: center;
          gap: 10px;
          padding: 10px 12px;
          border: 1px solid var(--border);
          border-radius: 8px;
          cursor: pointer;
          color: var(--text);
        }
        #gpuChoices label:has(:checked) { border-color: var(--accent); }
        #gpuChoices input {
          appearance: none;
          width: 34px;
          height: 20px;
          flex: none;
          padding: 2px;
          border: none;
          border-radius: 12px;
          background: var(--muted);
          cursor: pointer;
        }
        #gpuChoices input::before {
          content: "";
          display: block;
          width: 16px;
          height: 16px;
          border-radius: 50%;
          background: white;
        }
        #gpuChoices input:checked { background: var(--accent); }
        #gpuChoices input:checked::before { transform: translateX(14px); }
        #gpuChoices small { margin-left: auto; color: var(--muted); }
        .about-hero {
          display: flex;
          align-items: center;
          gap: 18px;
          flex-wrap: wrap;
        }
        .about-icon {
          width: 64px;
          height: 64px;
          border-radius: 16px;
          display: block;
          flex-shrink: 0;
          box-shadow: 0 6px 18px rgba(0, 0, 0, 0.18);
        }
        .link-row {
          display: flex;
          gap: 10px;
          flex-wrap: wrap;
          margin-top: 12px;
        }
        a.link-btn {
          display: inline-flex;
          align-items: center;
          gap: 6px;
          padding: 8px 14px;
          border-radius: 8px;
          border: 1px solid var(--border);
          background: var(--surface-2);
          color: var(--text);
          text-decoration: none;
          font-size: 13px;
          font-weight: 600;
          transition: background 0.15s ease, border-color 0.15s ease;
        }
        a.link-btn:hover {
          background: var(--surface-3);
          border-color: var(--btn-hover-border);
        }
        .theme-choice-row {
          display: flex;
          gap: 8px;
          flex-wrap: wrap;
        }
        button.theme-choice.active,
        button.theme-choice.active:hover:not(:disabled),
        button.shortcut-choice.active,
        button.shortcut-choice.active:hover:not(:disabled) {
          background: var(--accent);
          color: var(--accent-contrast);
          border-color: transparent;
        }
        .toast {
          position: fixed;
          right: 18px;
          bottom: 18px;
          background: var(--surface-2);
          border: 1px solid var(--accent);
          color: var(--text);
          padding: 10px 15px;
          border-radius: 9px;
          font-size: 13px;
          box-shadow: 0 8px 24px rgba(0, 0, 0, 0.45);
          opacity: 0;
          pointer-events: none;
          transition: opacity 0.2s ease;
          z-index: 99;
        }
        .toast.show { opacity: 1; }
      </style>
    </head>
    <body>
      <header>
        <div class="header-left">
          <div class="brand">
            <img src="/icon.png" alt="amatsubame" class="brand-icon" />
            <span id="statusDot" class="dot"></span>
            <span>amatsubame</span>
            <span class="brand-tag">Studio</span>
          </div>
          <nav class="tabs" role="tablist">
            <button class="tab-btn active" data-tab="chat" role="tab">チャット</button>
            <button class="tab-btn" data-tab="monitor" role="tab">モニター</button>
            <button class="tab-btn" data-tab="models" role="tab">モデル管理・DL</button>
            <button class="tab-btn" data-tab="settings" role="tab">エンジン・API</button>
            <button class="tab-btn" data-tab="about" role="tab">設定</button>
          </nav>
        </div>
        <div class="status-strip">
          <span class="pill" id="pillStatus">状態: <strong id="badgeStatus">確認中</strong></span>
          <span class="pill">model: <strong id="badgeModel">未読み込み</strong></span>
          <span class="pill">backend: <strong id="badgeBackend">-</strong></span>
          <span class="pill ok" id="visionBadge" style="display:none;">Vision: <strong>有効</strong></span>
          <button id="themeToggleBtn" class="sm" type="button" title="ライト / ダークテーマ切替">☀ ライト</button>
          <button id="quickUnloadBtn" class="sm danger" type="button" style="display:none;">アンロード</button>
        </div>
      </header>

      <div id="globalBanner">
        <div class="banner-body">
          <span id="globalBannerText"></span>
          <div id="globalBannerProgressRow" class="banner-progress-row">
            <div class="banner-progress-track">
              <div id="globalBannerProgressFill" class="banner-progress-fill"></div>
            </div>
            <span id="globalBannerProgressPct" class="banner-progress-pct">0%</span>
          </div>
        </div>
        <button id="globalBannerClose" class="sm" type="button">閉じる</button>
      </div>
      <div id="imageLightbox" class="image-lightbox" role="dialog" aria-modal="true" aria-label="画像プレビュー">
        <button id="imageLightboxClose" class="image-lightbox-close" type="button">× 閉じる</button>
        <img id="imageLightboxImg" src="" alt="拡大画像" />
      </div>

      <!-- TAB 1: CHAT -->
      <section id="tab-chat" class="tab-panel active">
        <div class="metrics-bar">
          <div class="metric-card">
            <div class="metric-label">Decode Speed</div>
            <div class="metric-value" id="metricTPS">-- tok/s</div>
            <div class="metric-sub" id="metricTTFT">TTFT: -- ms</div>
          </div>
          <div class="metric-card">
            <div class="metric-label">MoE Expert LRU Cache</div>
            <div class="metric-value" id="metricHitRate">Standby</div>
            <div class="metric-sub" id="metricOffloadDetail">モデル読み込み後に表示</div>
          </div>
          <div class="metric-card">
            <div class="metric-label">Paged KV &amp; Sparse Attn</div>
            <div class="metric-value" id="metricKV">--</div>
            <div class="metric-sub" id="metricSparse">read ratio: 100%</div>
          </div>
          <div class="metric-card">
            <div class="metric-label">Memory / Requests</div>
            <div class="metric-value" id="metricMem">--</div>
            <div class="metric-sub" id="metricTotals">0 req · 0 tok</div>
          </div>
        </div>

        <div class="workspace">
          <aside class="sidebar">
            <div class="session-panel">
              <div class="session-header">
                <div class="section-title" style="margin:0;">会話セッション</div>
                <button id="newSessionBtn" class="sm primary" type="button">+ 新規</button>
              </div>
              <input id="sessionSearchInput" class="session-search" type="search" placeholder="会話を検索..." />
              <div id="sessionList" class="session-list">
                <div class="session-empty">保存済みの会話はありません</div>
              </div>
            </div>
            <details class="param-panel" open>
              <summary>推論パラメータ</summary>
              <div class="param-body">
                <div class="field" data-param-tip="preset">
                  <label for="samplingPresetSelect">プリセット切替</label>
                  <div class="preset-row">
                    <select id="samplingPresetSelect"></select>
                    <button id="deletePresetBtn" class="sm danger" type="button" title="選択中の保存プリセットを削除" style="display:none;">削除</button>
                  </div>
                </div>
                <div class="field" data-param-tip="system_prompt_template">
                  <label for="systemPromptTemplateSelect">System Prompt テンプレート</label>
                  <select id="systemPromptTemplateSelect">
                    <option value="">カスタム / 未選択</option>
                    <option value="general">汎用アシスタント（親切・簡潔）</option>
                    <option value="code_review">コードレビュー・設計相談</option>
                    <option value="translate_ja">日本語翻訳・自然な文章校正</option>
                    <option value="summarize">長文要約・箇条書き整理</option>
                    <option value="strict_json">厳密 JSON 出力</option>
                  </select>
                </div>
                <div class="field" data-param-tip="system_prompt">
                  <label for="systemPrompt">System Prompt</label>
                  <textarea id="systemPrompt" placeholder="例: あなたは親切な日本語アシスタントです。"></textarea>
                </div>
                <div class="field" data-param-tip="reasoning_effort">
                  <label for="reasoningEffort">Reasoning Effort (Qwen4)</label>
                  <select id="reasoningEffort">
                    <option value="high" selected>high（標準思考）</option>
                    <option value="xhigh">xhigh（深い思考）</option>
                    <option value="low">low（軽量思考）</option>
                    <option value="off">off（思考なし・高速）</option>
                  </select>
                </div>
                <div class="field-row">
                  <div class="field" data-param-tip="max_tokens">
                    <label for="maxTokens">Max Tokens</label>
                    <input id="maxTokens" type="number" value="4096" min="1" max="32768" />
                  </div>
                  <div class="field" data-param-tip="temperature">
                    <label for="temperature">Temperature</label>
                    <input id="temperature" type="number" value="1.0" min="0" max="2" step="0.05" />
                  </div>
                </div>
                <div class="field-row">
                  <div class="field" data-param-tip="top_p">
                    <label for="topP">Top-P</label>
                    <input id="topP" type="number" value="0.95" min="0" max="1" step="0.01" />
                  </div>
                  <div class="field" data-param-tip="top_k">
                    <label for="topK">Top-K</label>
                    <input id="topK" type="number" value="20" min="0" max="1000" />
                  </div>
                </div>
                <div class="field-row">
                  <div class="field" data-param-tip="min_p">
                    <label for="minP">Min-P</label>
                    <input id="minP" type="number" value="0.0" min="0" max="1" step="0.01" />
                  </div>
                  <div class="field" data-param-tip="presence_penalty">
                    <label for="presencePenalty">Presence Penalty</label>
                    <input id="presencePenalty" type="number" value="0.0" min="-2" max="2" step="0.05" />
                  </div>
                </div>
                <div class="field-row">
                  <div class="field" data-param-tip="frequency_penalty">
                    <label for="frequencyPenalty">Frequency Penalty</label>
                    <input id="frequencyPenalty" type="number" value="0.0" min="-2" max="2" step="0.05" />
                  </div>
                  <div class="field" data-param-tip="repetition_penalty">
                    <label for="repetitionPenalty">Repetition Penalty</label>
                    <input id="repetitionPenalty" type="number" value="1.0" min="0.5" max="2" step="0.05" />
                  </div>
                </div>
                <div class="param-btn-grid">
                  <button id="savePresetBtn" type="button">プリセット保存</button>
                  <button id="resetSamplingBtn" type="button">初期値に戻す</button>
                </div>
                <button id="saveSamplingBtn" type="button">既定値として保存</button>
                <button id="clearBtn" type="button">現在の会話をクリア</button>
              </div>
            </details>
          </aside>

          <main class="chat-pane">
            <div class="chat-toolbar">
              <div class="chat-toolbar-left">
                <button id="sidebarToggleBtn" class="sm" type="button" title="サイドバー（会話一覧・パラメータ）を開閉">☰ パネル</button>
                <span id="chatSessionTitle" class="chat-session-title">新しいチャット</span>
                <span id="chatSavedBadge" class="tag" style="display:none;">保存済み</span>
              </div>
              <div class="chat-toolbar-actions">
                <select id="sendShortcutSelect" class="shortcut-select" title="チャット送信ショートカット">
                  <option value="ctrl_enter">送信: Ctrl+Enter</option>
                  <option value="shift_enter">送信: Shift+Enter</option>
                  <option value="enter">送信: Enter</option>
                </select>
                <button id="renameSessionBtn" class="sm" type="button" disabled>タイトル編集</button>
                <button id="regenerateBtn" class="sm" type="button" disabled>再生成</button>
                <button id="exportMdBtn" class="sm" type="button" disabled>Markdown 出力</button>
              </div>
            </div>
            <div id="messages"></div>
            <div id="contextMeterBar" class="context-meter-bar">
              <div class="context-meter-left">
                <span id="contextMeterText">コンテキスト: ~0 / 32,768 tok (0.0%)</span>
                <div class="context-meter-track">
                  <div id="contextMeterFill" class="context-meter-fill"></div>
                </div>
                <span id="contextSparseTag" class="tag">Dense (&lt;2,048)</span>
                <span id="draftTokenEstimate" class="tag">入力概算: ~0 tok</span>
              </div>
              <div class="context-meter-right">
                <label for="imageResolutionSelect" style="font-size:11px;">画像解像度:</label>
                <select id="imageResolutionSelect" class="image-res-select" title="画像添付時のリサイズ最大辺（高精細ほど細かい文字を読み取りやすくなります）">
                  <option value="light">軽量 (512px)</option>
                  <option value="standard" selected>標準 (1024px)</option>
                  <option value="high">高精細 (1536px)</option>
                </select>
                <span id="contextCacheText">Prompt Cache: 待機中</span>
              </div>
            </div>
            <div id="imageAttachmentsBar" class="image-attachments-bar" style="display:none;"></div>
            <div id="textAttachmentsBar" class="text-attachments-bar" style="display:none;"></div>
            <form id="chatForm" class="composer">
              <input id="imageFileInput" type="file" accept="image/*" multiple style="display:none;" />
              <input id="textFileInput" type="file" accept=".txt,.md,.markdown,.swift,.py,.js,.ts,.tsx,.jsx,.json,.yaml,.yml,.toml,.csv,.log,.c,.cc,.cpp,.h,.hpp,.rs,.go,.java,.kt,.rb,.php,.html,.css,.sql,.xml,.sh,.bash,.ps1,.zsh" multiple style="display:none;" />
              <button id="attachImageBtn" type="button" title="画像を添付（ドラッグ&ドロップ・クリップボード貼り付けにも対応）">画像添付</button>
              <button id="attachTextFileBtn" type="button" title="テキスト・コードファイルを添付（ドラッグ&ドロップにも対応）">ファイル</button>
              <textarea id="prompt" placeholder="メッセージを入力（Ctrl+Enter / Cmd+Enter で送信・画像/ファイルドロップ対応）"></textarea>
              <button id="sendBtn" class="primary" type="submit">送信</button>
              <button id="stopBtn" class="danger" type="button" disabled>停止</button>
            </form>
          </main>
        </div>
      </section>

      <!-- TAB 2: REAL-TIME PERFORMANCE MONITOR -->
      <section id="tab-monitor" class="tab-panel">
        <div class="page-scroll">
          <div class="page-grid">
            <div class="monitor-toolbar">
              <div style="display:flex; align-items:center; gap:10px; flex-wrap:wrap;">
                <span class="pill" id="monPhasePill">フェーズ: <strong id="monPhaseText">IDLE</strong></span>
                <span class="pill" id="monActiveTokPill">進行中: <strong id="monActiveTokText">0 tok</strong></span>
                <span class="pill">累計: <strong id="monTotalsPill">0 req · 0 in / 0 out</strong></span>
              </div>
              <div class="item-actions">
                <label style="font-size:12px; color:var(--muted);">更新間隔:</label>
                <select id="monIntervalSelect" style="background:var(--surface); color:var(--text); border:1px solid var(--border); border-radius:7px; padding:5px 8px; font-size:12px;">
                  <option value="1000" selected>1 秒（リアルタイム）</option>
                  <option value="2000">2 秒</option>
                  <option value="5000">5 秒</option>
                  <option value="0">一時停止</option>
                </select>
                <button id="monExportPngBtn" class="sm primary" type="button" title="モニターのパフォーマンスカードを 16:9 PNG 画像として保存">PNG 保存</button>
                <button id="monCopyReportBtn" class="sm" type="button" title="GitHub Issue へそのまま貼れる診断レポート（Markdown）をコピー">Issue 用コピー</button>
                <button id="monExportMdBtn" class="sm" type="button" title="診断レポートを Markdown ファイルで保存">MD 保存</button>
                <button id="monExportJsonBtn" class="sm" type="button" title="時系列ログ込みの詳細診断レポートを JSON 保存">JSON 保存</button>
                <button id="monClearBtn" class="sm" type="button">グラフ履歴クリア</button>
              </div>
            </div>

            <div id="monDevices" aria-label="GPU 別の現在値"></div>
            <div class="kpi-grid">
              <div class="kpi-card">
                <div class="kpi-head"><span>生成速度 (Decode)</span><span id="monDecodeState">LIVE</span></div>
                <div class="kpi-main" id="monDecodeTPS">0.00 tok/s</div>
                <div class="kpi-sub" id="monDecodeSub">Peak: 0.00 tok/s · 0 tok</div>
              </div>
              <div class="kpi-card">
                <div class="kpi-head"><span>プロンプト処理 (Prefill)</span><span>TTFT</span></div>
                <div class="kpi-main ok" id="monPrefillTPS">0.00 tok/s</div>
                <div class="kpi-sub" id="monPrefillSub">TTFT: 0.0 ms · 0 prompt tok</div>
              </div>
              <div class="kpi-card">
                <div class="kpi-head"><span>CPU フォールバック</span><span>MoE Expert</span></div>
                <div class="kpi-main" id="monFallbackRate">--</div>
                <div class="kpi-sub" id="monFallbackTotal">--</div>
              </div>
              <div class="kpi-card">
                <div class="kpi-head"><span>CPU / システム RAM</span><span id="monCpuCores">-- cores</span></div>
                <div class="kpi-main" id="monCpuUtil">-- %</div>
                <div class="progress-track"><div class="progress-fill" id="monRamBar" style="width:0%"></div></div>
                <div class="kpi-sub" id="monRamSub">RAM: -- · RSS: --</div>
              </div>
              <div class="kpi-card">
                <div class="kpi-head"><span>MoE Expert キャッシュ</span><span id="monSlabsCount">Resident</span></div>
                <div class="kpi-main ok" id="monCacheHit">-- %</div>
                <div class="progress-track"><div class="progress-fill" id="monCacheBar" style="width:0%"></div></div>
                <div class="kpi-sub" id="monCacheSub">hit 0 / miss 0 / CPU fallback 0</div>
              </div>
              <div class="kpi-card">
                <div class="kpi-head"><span>PCIe DMA / KV キャッシュ</span><span id="monKvPrec">F32</span></div>
                <div class="kpi-main warn" id="monDmaRate">0.0 MB/s</div>
                <div class="kpi-sub" id="monDmaSub">累計 DMA: 0.0 MiB · KV: 0.0 MiB</div>
              </div>
            </div>

            <!-- 2x2 Real-Time SVG Charts -->
            <div class="chart-grid">
              <div class="chart-card">
                <div class="chart-header">
                  <span class="chart-title">推論スループット推移（tok/s）</span>
                  <div class="chart-legend">
                    <span><span class="legend-dot" style="background:#38bdf8;"></span>Decode: <strong id="legDecode">0.0</strong></span>
                    <span><span class="legend-dot" style="background:#34d399;"></span>Prefill: <strong id="legPrefill">0.0</strong></span>
                  </div>
                </div>
                <svg id="chartThroughput" class="chart-svg" viewBox="0 0 480 165" preserveAspectRatio="none"></svg>
              </div>

              <div class="chart-card">
                <div class="chart-header">
                  <label class="chart-title">GPU 推移　<select id="monGpuSelect" aria-label="グラフに表示する GPU"></select></label>
                  <div class="chart-legend">
                    <span><span class="legend-dot" style="background:#38bdf8;"></span>GPU %: <strong id="legGpuUtil">--</strong></span>
                    <span><span class="legend-dot" style="background:#fbbf24;"></span>VRAM: <strong id="legGpuVram">--</strong></span>
                    <span><span class="legend-dot" style="background:#a78bfa;"></span>電力比: <strong id="legGpuPower">--</strong></span>
                  </div>
                </div>
                <svg id="chartGPU" class="chart-svg" viewBox="0 0 480 165" preserveAspectRatio="none"></svg>
              </div>

              <div class="chart-card">
                <div class="chart-header">
                  <span class="chart-title">CPU 使用率 &amp; MoE キャッシュヒット率（%）</span>
                  <div class="chart-legend">
                    <span><span class="legend-dot" style="background:#a78bfa;"></span>CPU %: <strong id="legCpuUtil">--</strong></span>
                    <span><span class="legend-dot" style="background:#34d399;"></span>Hit %: <strong id="legCacheHit">--</strong></span>
                  </div>
                </div>
                <svg id="chartHybrid" class="chart-svg" viewBox="0 0 480 165" preserveAspectRatio="none"></svg>
              </div>

              <div class="chart-card">
                <div class="chart-header">
                  <span class="chart-title">PCIe DMA 転送帯域（MB/s） &amp; プロセス RSS（GiB）</span>
                  <div class="chart-legend">
                    <span><span class="legend-dot" style="background:#fbbf24;"></span>DMA MB/s: <strong id="legDma">0.0</strong></span>
                    <span><span class="legend-dot" style="background:#f472b6;"></span>RSS GiB: <strong id="legRss">--</strong></span>
                  </div>
                </div>
                <svg id="chartDMA" class="chart-svg" viewBox="0 0 480 165" preserveAspectRatio="none"></svg>
              </div>
            </div>

            <!-- Recent Inference Requests Table -->
            <div class="card">
              <div class="card-header">
                <h3>直近リクエストのパフォーマンス履歴</h3>
                <span class="model-path">チャット・OpenCode・dsh・curl など全クライアントからの推論を記録</span>
              </div>
              <div style="overflow-x:auto;">
                <table class="req-table">
                  <thead>
                    <tr>
                      <th>時刻</th>
                      <th>モデル</th>
                      <th>Prompt</th>
                      <th>Cached</th>
                      <th>Output</th>
                      <th>TTFT</th>
                      <th>Prefill</th>
                      <th>Decode</th>
                      <th>終了理由</th>
                    </tr>
                  </thead>
                  <tbody id="monRequestsBody">
                    <tr><td colspan="9" style="color:var(--muted);">まだ推論リクエストがありません。チャットや外部ハーネスから推論を実行するとここに記録されます。</td></tr>
                  </tbody>
                </table>
              </div>
            </div>
            <!-- Developer Logs: OpenAI API Request Inspector -->
            <div class="card" id="devLogsCard">
              <div class="card-header">
                <h3>API リクエスト・インスペクタ（Developer Logs）</h3>
                <div class="item-actions">
                  <select id="devLogsFilterSelect" style="background:var(--surface); color:var(--text); border:1px solid var(--border); border-radius:7px; padding:4px 8px; font-size:12px;">
                    <option value="all" selected>すべて</option>
                    <option value="chat">/v1/chat/completions</option>
                    <option value="responses">/v1/responses</option>
                    <option value="tools">tool_calls あり</option>
                    <option value="errors">エラーのみ</option>
                  </select>
                  <button id="devLogsRefreshBtn" class="sm" type="button">更新</button>
                  <button id="devLogsClearBtn" class="sm danger" type="button">ログクリア</button>
                </div>
              </div>
              <p class="card-desc">
                Codex CLI・<code>dsh</code>・OpenCode・Cline・Studio から受信した直近 50 件の API リクエストを記録します。行をクリックすると入力/出力プレビューとツール呼び出し詳細を確認できます。
              </p>
              <div style="overflow-x:auto;">
                <table class="req-table">
                  <thead>
                    <tr>
                      <th>時刻</th>
                      <th>API</th>
                      <th>Status</th>
                      <th>モデル</th>
                      <th>In / Cache / Out</th>
                      <th>画像 / Tools</th>
                      <th>所要時間</th>
                      <th>終了理由</th>
                    </tr>
                  </thead>
                  <tbody id="devLogsBody">
                    <tr><td colspan="8" style="color:var(--muted);">まだ API リクエストログがありません。</td></tr>
                  </tbody>
                </table>
              </div>
              <div id="devLogDetailBox" class="dev-log-detail">
                <div class="card-header" style="margin-bottom:8px;">
                  <strong id="devLogDetailTitle">リクエスト詳細</strong>
                  <button id="devLogCopyJsonBtn" class="sm" type="button">JSON コピー</button>
                </div>
                <div id="devLogDetailMeta" style="color:var(--muted); margin-bottom:6px;"></div>
                <div>Request Preview:</div>
                <pre id="devLogDetailReq"></pre>
                <div>Response Preview:</div>
                <pre id="devLogDetailResp"></pre>
                <div id="devLogDetailErrWrap" style="display:none; color:var(--danger);">
                  <div>Error:</div>
                  <pre id="devLogDetailErr"></pre>
                </div>
              </div>
            </div>
          </div>
        </div>
      </section>

      <!-- TAB 3: MODELS & DOWNLOADER -->
      <section id="tab-models" class="tab-panel">
        <div class="page-scroll">
          <div class="page-grid">
            <!-- Local Models -->
            <div class="card">
              <div class="card-header">
                <h3>ローカルモデル一覧</h3>
                <div class="item-actions">
                  <button id="rescanModelsBtn" class="sm" type="button">再スキャン</button>
                </div>
              </div>
              <p class="card-desc">
                探索対象ディレクトリ内の GGUF / Safetensors モデルを自動検出します。ボタン 1 つで動的読み込み・切り替え・VRAM 解放ができます。
              </p>
              <div class="folder-panel">
                <div class="card-header" style="margin-bottom: 6px;">
                  <span class="section-title">スキャン対象フォルダ</span>
                  <button id="openFolderSettingsBtn" class="sm" type="button">詳細設定を開く</button>
                </div>
                <div id="modelsDirsChips" class="folder-chips">
                  <span class="model-path">読み込み中...</span>
                </div>
                <div class="inline-bar" style="margin-top: 8px;">
                  <input id="quickAddModelDirInput" type="text" placeholder="探索フォルダを追加（例: D:\llm-models や /mnt/data/llm-models）" />
                  <button id="quickAddModelDirBtn" class="sm primary" type="button">フォルダを追加</button>
                </div>
              </div>
              <div id="localModelsList" class="model-list">
                <div class="model-path">読み込み中...</div>
              </div>
              <div style="margin-top: 14px;">
                <div class="section-title">パスを直接指定して読み込む</div>
                <div class="inline-bar" style="margin-top: 6px;">
                  <input id="manualModelPath" type="text" placeholder="/mnt/data/llm-models/Qwen4-35B-A3B-UD-Q4_K_M" />
                  <input id="manualMmprojPath" type="text" placeholder="任意の mmproj-*.gguf パス（省略時は近傍を自動検出）" />
                  <button id="manualLoadBtn" class="primary" type="button">このパスを読み込む</button>
                </div>
              </div>
            </div>

            <!-- Active Downloads Queue -->
            <div class="card" id="downloadsCard">
              <div class="card-header">
                <h3>ダウンロード状況</h3>
                <div class="item-actions">
                  <span class="pill">保存先: <strong id="downloadDirLabel">-</strong></span>
                  <button id="editDownloadDirBtn" class="sm" type="button">保存先を変更</button>
                </div>
              </div>
              <div id="quickDownloadDirBar" class="inline-bar" style="display:none; margin-bottom: 10px;">
                <input id="quickDownloadDirInput" type="text" placeholder="新規ダウンロード保存先フォルダのパス" />
                <button id="quickSaveDownloadDirBtn" class="sm primary" type="button">保存先を適用</button>
                <button id="quickCancelDownloadDirBtn" class="sm" type="button">キャンセル</button>
              </div>
              <div id="downloadsList" class="model-list">
                <div class="model-path">進行中または最近のダウンロードはありません。</div>
              </div>
            </div>

            <!-- Presets & HF Search -->
            <div class="two-col">
              <div class="card">
                <div class="card-header">
                  <h3>おすすめモデル（Qwen4 プリセット）</h3>
                </div>
                <p class="card-desc">
                  amatsubame で検証済みの推奨モデルです。「ファイルを表示」を押すと分割 GGUF をまとめてダウンロードできます。
                </p>
                <div id="presetsList" class="model-list"></div>
              </div>

              <div class="card">
                <div class="card-header">
                  <h3>Hugging Face モデル検索（GGUF）</h3>
                </div>
                <p class="card-desc">
                  Hugging Face Hub から GGUF リポジトリを検索し、量子化バリアント単位で直接ダウンロードできます。
                </p>
                <div class="inline-bar" style="margin-bottom: 10px;">
                  <input id="hfSearchInput" type="text" value="Qwen4-35B-A3B" placeholder="キーワード（例: Qwen4, unsloth）" />
                  <button id="hfSearchBtn" class="primary" type="button">検索</button>
                </div>
                <div class="field" style="margin-bottom: 10px;">
                  <label for="hfTokenInput">Hugging Face Token（任意・限定リポジトリ用・保存されません）</label>
                  <input id="hfTokenInput" type="password" placeholder="hf_... (通常は空欄で OK)" />
                </div>
                <div id="hfSearchResults" class="model-list">
                  <div class="model-path">検索ボタンを押すか、左のおすすめプリセットを選択してください。</div>
                </div>
              </div>
            </div>

            <!-- HF File Picker -->
            <div class="card" id="hfFilesCard" style="display:none;">
              <div class="card-header">
                <h3 id="hfFilesTitle">リポジトリ内 GGUF ファイル</h3>
                <button id="hfFilesCloseBtn" class="sm" type="button">閉じる</button>
              </div>
              <div id="hfFilesList" class="model-list"></div>
            </div>
          </div>
        </div>
      </section>

      <!-- TAB 3: ENGINE, LAN API & DEEPSEEK HARNESS -->
      <section id="tab-settings" class="tab-panel">
        <div class="page-scroll">
          <div class="page-grid">
            <div class="two-col">
              <!-- Engine Settings -->
              <div class="card">
                <div class="card-header">
                  <h3>推論エンジン・オフロード設定</h3>
                </div>
                <p class="card-desc">
                  設定は <code>~/.amatsubame/config.json</code> に保存され、次回モデル読み込み時から適用されます。
                </p>
                <div style="display:flex; flex-direction:column; gap:11px;">
                  <div class="field-row">
                    <div class="field">
                      <label for="engBackend">計算バックエンド</label>
                      <select id="engBackend">
                        <option value="auto">auto（Vulkan 優先・自動判定）</option>
                        <option value="vulkan">vulkan（GPU 強制）</option>
                        <option value="cpu">cpu（CPU 参照実装）</option>
                      </select>
                    </div>
                    <div class="field">
                      <label for="engMissStrategy">MoE キャッシュミス戦略</label>
                      <select id="engMissStrategy">
                        <option value="hybrid-warmup">hybrid-warmup（推奨・最速）</option>
                        <option value="dma-fallback">dma-fallback（DMA 優先）</option>
                        <option value="hybrid">hybrid（CPU フォールバック）</option>
                        <option value="dma">dma（全 VRAM 転送）</option>
                      </select>
                    </div>
                  </div>
                  <div id="gpuSettings" hidden>
                    <div class="field">
                      <strong>推論に使用できる GPU</strong>
                      <div id="gpuChoices"></div>
                      <span class="kpi-sub">既定は全台オン。1 台で収まる場合はそのまま使用し、足りないときは MoE 層を分けます。変更は次のモデル読み込みから有効です。</span>
                    </div>
                  </div>
                  <div class="field-row">
                    <div class="field">
                      <label for="engOffloadSlabs">VRAM Offload Slabs（空欄=自動計算）</label>
                      <input id="engOffloadSlabs" type="number" min="1" placeholder="自動（VRAM から最適計算）" />
                    </div>
                    <div class="field">
                      <label for="engKvPrecision">KV キャッシュ精度</label>
                      <select id="engKvPrecision">
                        <option value="f32">f32（高精度・標準）</option>
                        <option value="f16">f16（メモリ半減）</option>
                        <option value="q8">q8（長文向け 1/4 圧縮）</option>
                      </select>
                    </div>
                  </div>
                  <div class="field-row">
                    <div class="field">
                      <label for="engKvPageSize">KV ページサイズ</label>
                      <input id="engKvPageSize" type="number" min="1" max="256" value="16" />
                    </div>
                    <div class="field">
                      <label for="engDraftTokens">MTP ドラフトトークン数</label>
                      <input id="engDraftTokens" type="number" min="1" max="8" value="3" />
                    </div>
                  </div>
                  <label class="checkbox-line">
                    <input id="engSpeculative" type="checkbox" />
                    <span>MTP 投機的デコード設定を有効化</span>
                  </label>
                  <div class="field">
                    <label for="modelsDirsInput">モデル探索ディレクトリ（1 行に 1 パス）</label>
                    <textarea id="modelsDirsInput" rows="3"></textarea>
                  </div>
                  <div class="field">
                    <label for="downloadDirInput">新規ダウンロード保存先ディレクトリ</label>
                    <input id="downloadDirInput" type="text" />
                  </div>
                  <div class="item-actions" style="margin-top:4px;">
                    <button id="saveEngineSettingsBtn" class="primary" type="button">設定を保存</button>
                    <button id="reloadWithSettingsBtn" class="ok" type="button">この設定で現在モデルを再読み込み</button>
                  </div>
                </div>
              </div>

              <!-- OpenAI API & LAN Sharing -->
              <div class="card">
                <div class="card-header">
                  <h3>OpenAI 互換 API・LAN 共有</h3>
                </div>
                <p class="card-desc">
                  既存 CLI・OpenAI SDK・他 PC からの接続先情報です。他 PC から利用する場合は <code>amatsubame serve --host 0.0.0.0</code> で起動してください。
                </p>
                <div style="display:flex; flex-direction:column; gap:12px;">
                  <div class="field">
                    <label>OpenAI Base URL（現在接続中）</label>
                    <div class="inline-bar">
                      <input id="apiBaseUrlField" type="text" readonly />
                      <button id="copyBaseUrlBtn" class="sm" type="button">コピー</button>
                    </div>
                  </div>
                  <div id="lanAddressesBox" class="model-path"></div>
                  <div>
                    <div class="card-header" style="margin-bottom:6px;">
                      <span class="section-title">curl 疎通テストコマンド</span>
                      <button id="copyCurlBtn" class="sm" type="button">コピー</button>
                    </div>
                    <pre id="curlSnippet" class="code-box">読み込み中...</pre>
                  </div>
                </div>
              </div>
            </div>

            <!-- Agent Harness Config Switcher (dsh / OpenCode / Continue / Aider / Cline) -->
            <div class="card">
              <div class="card-header">
                <h3>エージェントハーネス接続設定（dsh / Codex CLI / OpenCode / Continue / Aider / Cline）</h3>
                <div class="item-actions">
                  <button id="copyHarnessCmdBtn" class="sm" type="button" style="display:none;">コマンドをコピー</button>
                  <button id="copyHarnessSnippetBtn" class="sm primary" type="button">設定をコピー</button>
                </div>
              </div>
              <p class="card-desc">
                <code>amatsubame</code> は OpenAI 互換 API（<code>tools</code> / <code>tool_calls</code> / <code>role: "tool"</code> / <code>reasoning_content</code>）に対応しており、各ハーネスの設定ファイルを編集するだけでそのまま接続できます。
              </p>
              <div id="harnessTabs" class="harness-tabs"></div>
              <div class="model-path" id="harnessMetaLine" style="margin-bottom: 8px;">読み込み中...</div>
              <pre id="harnessSnippetBox" class="code-box">読み込み中...</pre>
              <div id="harnessCmdWrap" style="margin-top: 10px; display:none;">
                <div class="section-title" style="margin-bottom:4px;">環境変数 / 起動コマンド</div>
                <pre id="harnessCmdBox" class="code-box"></pre>
              </div>
              <div style="margin-top: 14px; padding-top: 12px; border-top: 1px solid var(--border); display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px;">
                <div class="model-path">
                  <strong>GitHub 最新版へのアップデート:</strong> インストール済み環境ではターミナルで <code>amatsubame update</code>（または <code>./Scripts/install.sh --update</code>）を実行するだけで最新コミットを取得・再ビルド・更新できます。
                </div>
                <button id="copyUpdateCmdBtn" class="sm" type="button">更新コマンドをコピー</button>
              </div>
            </div>
          </div>
        </div>
      </section>

      <!-- TAB 5: APP SETTINGS & ABOUT -->
      <section id="tab-about" class="tab-panel">
        <div class="page-scroll">
          <div class="page-grid">
            <!-- About amatsubame Card -->
            <div class="card">
              <div class="about-hero">
                <img src="/icon.png" alt="amatsubame icon" class="about-icon" />
                <div style="flex:1; min-width:240px;">
                  <div style="display:flex; align-items:center; gap:10px; flex-wrap:wrap;">
                    <h3 style="font-size:20px; margin:0;">amatsubame Studio</h3>
                    <span class="tag ok" id="aboutVersionTag">v__AMATSUBAME_VERSION__</span>
                    <span class="tag" id="aboutTargetTag">Target: Qwen4-35B-A3B</span>
                    <span class="tag" id="aboutLicenseTag">MIT License</span>
                  </div>
                  <p class="card-desc" id="aboutSummary" style="margin:8px 0 0;">
                    Swift 6.x で一から設計・実装したローカル LLM 推論エンジン 兼 Studio アプリ。
                  </p>
                </div>
              </div>
              <div class="link-row">
                <a id="aboutRepoLink" class="link-btn" href="https://github.com/mitsuharu/amatsubame" target="_blank" rel="noopener noreferrer">GitHub リポジトリを開く</a>
                <a id="aboutReleasesLink" class="link-btn" href="https://github.com/mitsuharu/amatsubame/releases" target="_blank" rel="noopener noreferrer">Releases（リリース一覧）</a>
                <a id="aboutIssuesLink" class="link-btn" href="https://github.com/mitsuharu/amatsubame/issues" target="_blank" rel="noopener noreferrer">Issues（不具合・要望）</a>
              </div>
            </div>

            <div class="two-col">
              <!-- Software Update Card -->
              <div class="card">
                <div class="card-header">
                  <h3>ソフトウェア更新（GitHub 同期）</h3>
                  <span class="pill" id="updateStatusPill">状態: <strong id="updateStatusText">未確認</strong></span>
                </div>
                <p class="card-desc">
                  アップデートチャネル（<strong>Stable</strong> = GitHub Releases 安定版 / <strong>Nightly</strong> = <code>origin/main</code> 最新開発版）を選び、ワンクリックでソース取得・リリース再ビルド・再配置を実行できます。
                </p>
                <div style="display:flex; flex-direction:column; gap:8px; margin-bottom:12px;">
                  <div class="field" style="max-width:340px;">
                    <label for="updateChannelSelect">アップデートチャネル</label>
                    <select id="updateChannelSelect">
                      <option value="stable">Stable（安定版リリース）</option>
                      <option value="nightly">Nightly（main 最新開発版）</option>
                    </select>
                  </div>
                  <div class="model-path">現在バージョン: <strong id="aboutCurrentVersion">v__AMATSUBAME_VERSION__</strong> <span id="aboutCommitLabel"></span></div>
                  <div class="model-path">インストール元リポジトリ: <code id="aboutRepoRoot">-</code></div>
                  <div class="model-path" id="updateMessageLine">「更新を確認」を押すと選択中のチャネルの最新バージョンをチェックします。</div>
                </div>
                <div class="item-actions">
                  <button id="checkUpdateBtn" class="primary" type="button">更新を確認</button>
                  <button id="runUpdateBtn" class="ok" type="button" disabled>今すぐアップデート</button>
                </div>
                <div id="updateLogWrap" style="margin-top:12px; display:none;">
                  <div class="section-title" style="margin-bottom:4px;">アップデート実行ログ</div>
                  <pre id="updateLogBox" class="code-box" style="max-height:220px; overflow-y:auto;"></pre>
                </div>
              </div>

              <!-- Appearance & App Preferences Card -->
              <div class="card">
                <div class="card-header">
                  <h3>外観・アプリ設定</h3>
                </div>
                <p class="card-desc">
                  テーマ設定はブラウザに保存され、次回起動時も自動で引き継がれます。推論エンジンやモデルフォルダの詳細設定は「エンジン・API」タブから変更できます。
                </p>
                <div style="display:flex; flex-direction:column; gap:12px;">
                  <div>
                    <div class="section-title" style="margin-bottom:6px;">カラーテーマ</div>
                    <div class="theme-choice-row">
                      <button class="theme-choice" data-theme-choice="light" type="button">☀ ライト</button>
                      <button class="theme-choice" data-theme-choice="dark" type="button">☾ ダーク</button>
                      <button class="theme-choice" data-theme-choice="system" type="button">システム設定に従う</button>
                    </div>
                  </div>
                  <div>
                    <div class="section-title" style="margin-bottom:6px;">チャット送信ショートカット</div>
                    <div class="theme-choice-row">
                      <button class="shortcut-choice" data-shortcut-choice="ctrl_enter" type="button">Ctrl+Enter</button>
                      <button class="shortcut-choice" data-shortcut-choice="shift_enter" type="button">Shift+Enter</button>
                      <button class="shortcut-choice" data-shortcut-choice="enter" type="button">Enter（Shift+Enter で改行）</button>
                    </div>
                  </div>
                  <div class="field">
                    <label>ローカル設定ファイル（config.json）</label>
                    <input id="aboutConfigPathField" type="text" readonly />
                  </div>
                  <div class="item-actions">
                    <button id="jumpEngineSettingsBtn" type="button">エンジン・API 設定を開く</button>
                    <button id="jumpModelsFromAboutBtn" type="button">モデル管理・DL を開く</button>
                  </div>
                </div>
              </div>
            </div>
          </div>
        </div>
      </section>

      <div id="toast" class="toast"></div>
      <div id="paramTooltip" class="param-tooltip" role="tooltip" aria-hidden="true">
        <div class="param-tooltip-head">
          <strong id="paramTooltipTitle"></strong>
          <span id="paramTooltipMeta" class="param-tooltip-meta"></span>
        </div>
        <div id="paramTooltipDesc" class="param-tooltip-desc"></div>
        <div id="paramTooltipHint" class="param-tooltip-hint"></div>
      </div>

      <script>
        const historyMessages = [];
        let currentSession = null;
        let currentSettings = null;
        let localModelsCache = [];
        let activeAbort = null;
        let lastHarnessBundle = null;
        let selectedHarnessId = "dsh";
        let settingsLoadedOnce = false;

        const el = (id) => document.getElementById(id);
        const fmtSize = (bytes) => {
          if (!bytes || bytes <= 0) return "0 B";
          const gib = bytes / (1024 * 1024 * 1024);
          if (gib >= 1) return gib.toFixed(2) + " GiB";
          const mib = bytes / (1024 * 1024);
          if (mib >= 1) return mib.toFixed(1) + " MiB";
          return (bytes / 1024).toFixed(1) + " KiB";
        };
        const fmtMiB = (bytes) => ((bytes || 0) / (1024 * 1024)).toFixed(1) + " MiB";

        let toastTimer = null;
        function showToast(msg) {
          const t = el("toast");
          t.textContent = msg;
          t.classList.add("show");
          clearTimeout(toastTimer);
          toastTimer = setTimeout(() => t.classList.remove("show"), 2600);
        }

        function showBanner(kind, text, progress) {
          const b = el("globalBanner");
          b.className = "show " + kind;
          el("globalBannerText").textContent = text;
          const pRow = el("globalBannerProgressRow");
          const pFill = el("globalBannerProgressFill");
          const pPct = el("globalBannerProgressPct");
          if (pRow && pFill && pPct) {
            if (typeof progress === "number" && Number.isFinite(progress)) {
              const pct = Math.max(0, Math.min(100, Math.round(progress * 100)));
              pRow.classList.add("show");
              pFill.style.width = pct + "%";
              pPct.textContent = pct + "%";
            } else {
              pRow.classList.remove("show");
            }
          }
        }
        function hideBanner() {
          el("globalBanner").className = "";
          const pRow = el("globalBannerProgressRow");
          if (pRow) pRow.classList.remove("show");
        }
        el("globalBannerClose").addEventListener("click", hideBanner);

        function openImageLightbox(src, alt) {
          const lb = el("imageLightbox");
          const img = el("imageLightboxImg");
          if (!lb || !img || !src) return;
          img.src = src;
          img.alt = alt || "拡大画像";
          lb.classList.add("show");
        }
        function closeImageLightbox() {
          const lb = el("imageLightbox");
          if (lb) lb.classList.remove("show");
        }
        if (el("imageLightbox")) {
          el("imageLightbox").addEventListener("click", closeImageLightbox);
        }
        if (el("imageLightboxClose")) {
          el("imageLightboxClose").addEventListener("click", (e) => {
            e.stopPropagation();
            closeImageLightbox();
          });
        }
        document.addEventListener("keydown", (e) => {
          if (e.key === "Escape") closeImageLightbox();
        });
        if (el("sidebarToggleBtn")) {
          el("sidebarToggleBtn").addEventListener("click", () => {
            const ws = document.querySelector("#tab-chat .workspace");
            if (!ws) return;
            if (window.matchMedia("(max-width: 860px)").matches) {
              ws.classList.toggle("sidebar-open");
            } else {
              ws.classList.toggle("sidebar-collapsed");
            }
          });
        }

        function switchTab(tabName) {
          document.querySelectorAll(".tab-btn").forEach((btn) => {
            btn.classList.toggle("active", btn.dataset.tab === tabName);
          });
          document.querySelectorAll(".tab-panel").forEach((panel) => {
            panel.classList.toggle("active", panel.id === "tab-" + tabName);
          });
          if (tabName === "monitor") {
            refreshMonitor();
          } else if (tabName === "models") {
            refreshSettings();
            refreshLocalModels();
            refreshDownloads();
          } else if (tabName === "settings") {
            refreshSettings();
            refreshDshConfig();
          } else if (tabName === "about") {
            refreshAboutInfo();
            refreshUpdateStatus();
          }
        }
        document.querySelectorAll(".tab-btn").forEach((btn) => {
          btn.addEventListener("click", () => switchTab(btn.dataset.tab));
        });

        async function copyText(text, label) {
          try {
            if (navigator.clipboard && navigator.clipboard.writeText) {
              await navigator.clipboard.writeText(text);
              showToast(label + " をコピーしました");
              return true;
            }
          } catch (_) {}
          try {
            const ta = document.createElement("textarea");
            ta.value = text;
            ta.setAttribute("readonly", "");
            ta.style.position = "fixed";
            ta.style.opacity = "0";
            document.body.appendChild(ta);
            ta.select();
            const ok = document.execCommand("copy");
            ta.remove();
            if (ok) {
              showToast(label + " をコピーしました");
              return true;
            }
          } catch (_) {}
          showToast("コピーに失敗しました（ブラウザ権限を確認してください）");
          return false;
        }

        async function saveExportBlob(blob, filename, pickerTypes) {
          if (typeof window.showSaveFilePicker === "function") {
            try {
              const handle = await window.showSaveFilePicker({
                suggestedName: filename,
                types: pickerTypes,
              });
              const writable = await handle.createWritable();
              await writable.write(blob);
              await writable.close();
              showToast(`保存しました: ${handle.name || filename}`);
              return "picked";
            } catch (err) {
              if (err && err.name === "AbortError") {
                return "cancelled";
              }
              // 権限・iframe 制約等で File System Access API が使えない環境は通常ダウンロードへフォールバック
            }
          }
          const url = URL.createObjectURL(blob);
          const a = document.createElement("a");
          a.href = url;
          a.download = filename;
          document.body.appendChild(a);
          a.click();
          a.remove();
          setTimeout(() => URL.revokeObjectURL(url), 5000);
          showToast(`ブラウザのダウンロードフォルダへ保存しました: ${filename}`);
          return "downloaded";
        }

        // MARK: - Status & Metrics Polling

        async function refreshStatusAndMetrics() {
          try {
            const [stRes, mRes] = await Promise.all([
              fetch("/api/status", { cache: "no-store" }),
              fetch("/api/metrics", { cache: "no-store" }),
            ]);
            if (stRes.ok) {
              const st = await stRes.json();
              const prevStatus = currentSession ? currentSession.status : null;
              currentSession = st;
              renderSessionHeader(st);
              if (prevStatus === "loading" && st.status === "ready") {
                showToast("モデル読み込み完了: " + st.loaded_model_id);
                refreshLocalModels();
                refreshDshConfig();
                refreshSettings().then(() => applyRememberedModelProfile(st.loaded_model_path));
              } else if (prevStatus === "loading" && st.status === "error") {
                showBanner("error", "モデル読み込みに失敗しました: " + (st.last_error || ""));
              }
            }
            if (mRes.ok) {
              renderMetrics(await mRes.json());
            }
          } catch (_) {
            el("statusDot").className = "dot error";
            el("badgeStatus").textContent = "切断";
          }
        }

        function renderSessionHeader(st) {
          const dot = el("statusDot");
          const pill = el("pillStatus");
          const unloadBtn = el("quickUnloadBtn");
          const visionBadge = el("visionBadge");

          dot.className = "dot " + (st.status || "idle");
          pill.className = "pill";

          if (st.status === "ready") {
            pill.classList.add("ok");
            el("badgeStatus").textContent = "稼働中";
            el("badgeModel").textContent = st.loaded_model_id || "-";
            el("badgeBackend").textContent = st.backend || "-";
            unloadBtn.style.display = "inline-block";
            if (visionBadge) visionBadge.style.display = st.supports_vision ? "inline-flex" : "none";
            hideBanner();
          } else if (st.status === "loading") {
            pill.classList.add("warn");
            const pctStr = typeof st.loading_progress === "number"
              ? ` (${Math.round(Math.max(0, Math.min(1, st.loading_progress)) * 100)}%)`
              : "";
            el("badgeStatus").textContent = "読み込み中" + pctStr;
            el("badgeModel").textContent = st.loading_message || "Loading...";
            el("badgeBackend").textContent = st.active_settings ? st.active_settings.backend : "-";
            unloadBtn.style.display = "none";
            if (visionBadge) visionBadge.style.display = "none";
            showBanner(
              "warn",
              st.loading_message || "モデルを読み込んでいます...",
              typeof st.loading_progress === "number" ? st.loading_progress : null
            );
          } else if (st.status === "error") {
            pill.classList.add("danger");
            el("badgeStatus").textContent = "エラー";
            el("badgeModel").textContent = "未読み込み";
            el("badgeBackend").textContent = "-";
            unloadBtn.style.display = "none";
            if (visionBadge) visionBadge.style.display = "none";
            if (st.last_error) showBanner("error", "エラー: " + st.last_error);
          } else {
            el("badgeStatus").textContent = "待機中";
            el("badgeModel").textContent = "未読み込み";
            el("badgeBackend").textContent = "standby";
            unloadBtn.style.display = "none";
            if (visionBadge) visionBadge.style.display = "none";
          }

          renderStandbyIfEmpty();
          renderLanInfo(st);
        }

        function renderMetrics(m) {
          const shownTPS = m.is_generating
            ? (m.live_decode_tokens_per_sec || 0)
            : (m.last_decode_tokens_per_sec || 0);
          el("metricTPS").textContent = shownTPS.toFixed(2) + " tok/s";
          el("metricTTFT").textContent = "TTFT: " + (m.last_ttft_ms || 0).toFixed(1) + " ms";

          if (!m.model) {
            el("metricHitRate").textContent = "Standby";
            el("metricOffloadDetail").textContent = "モデル未読み込み";
          } else if (m.offload) {
            const pct = ((m.offload.hit_rate || 0) * 100).toFixed(1);
            el("metricHitRate").textContent = pct + "%";
            el("metricOffloadDetail").textContent =
              `hit ${m.offload.cache_hits} / miss ${m.offload.cache_misses} · DMA ${fmtMiB(m.offload.bytes_transferred_to_vram)}`;
          } else {
            el("metricHitRate").textContent = "Resident";
            el("metricOffloadDetail").textContent = "all experts resident";
          }

          el("metricKV").textContent =
            `${(m.kv_precision || "f32").toUpperCase()} · ${fmtMiB(m.last_kv_cache_bytes || 0)}`;
          if (m.prompt_cache && (m.prompt_cache.hits > 0 || m.prompt_cache.cached_tokens > 0)) {
            const reusePct = ((m.prompt_cache.token_reuse_rate || 0) * 100).toFixed(0);
            el("metricSparse").textContent =
              `Prompt Cache: ${m.prompt_cache.hits} hit · ${reusePct}% reuse (${m.prompt_cache.cached_tokens} tok)`;
            lastPromptCacheSummary = `${m.prompt_cache.hits} hit · ${reusePct}% reuse`;
            updateContextMeter();
          } else if (m.sparse) {
            const ratio = ((m.sparse.kv_read_ratio || 1) * 100).toFixed(1);
            el("metricSparse").textContent =
              `sparse ${m.sparse.sparse_queries} / dense ${m.sparse.dense_queries} (${ratio}%)`;
          }

          const rssText = m.host_rss_bytes ? `RSS ${fmtMiB(m.host_rss_bytes)}` : "RSS --";
          const vramText = m.vram_bytes ? `VRAM ${fmtMiB(m.vram_bytes)}` : "CPU";
          el("metricMem").textContent = rssText;
          el("metricTotals").textContent =
            `${vramText} · ${m.total_requests} req · ${m.total_completion_tokens} tok`;
        }

        function renderStandbyIfEmpty() {
          const box = el("messages");
          if (historyMessages.length > 0) return;
          if (currentSession && currentSession.status === "ready") {
            const existing = box.querySelector(".standby-card");
            if (existing) existing.remove();
            return;
          }
          if (box.querySelector(".standby-card")) return;

          const card = document.createElement("div");
          card.className = "standby-card";
          const firstLocal = localModelsCache.find((m) => m.is_supported !== false);
          const quickBtnHTML = firstLocal
            ? `<button id="quickLoadFirstBtn" class="primary" type="button">検出済みモデルを読み込む（${escapeHTML(firstLocal.name)}）</button>`
            : "";
          card.innerHTML = `
            <h2>amatsubame Studio へようこそ</h2>
            <p>現在モデルは読み込まれていません。「モデル管理・DL」タブからローカルモデルを読み込むか、Hugging Face から GGUF モデルをダウンロードしてください。OpenAI 互換 API と各種ハーネス（<code>dsh</code> / OpenCode / Continue / Aider / Cline）もこのサーバーからそのまま利用できます。</p>
            <div class="standby-actions">
              ${quickBtnHTML}
              <button id="goModelsTabBtn" class="${firstLocal ? "" : "primary"}" type="button">モデル管理・ダウンロードを開く</button>
              <button id="goSettingsTabBtn" type="button">エンジン・ハーネス設定を見る</button>
            </div>
          `;
          box.innerHTML = "";
          box.appendChild(card);

          const goModels = el("goModelsTabBtn");
          if (goModels) goModels.addEventListener("click", () => switchTab("models"));
          const goSettings = el("goSettingsTabBtn");
          if (goSettings) goSettings.addEventListener("click", () => switchTab("settings"));
          const quickFirst = el("quickLoadFirstBtn");
          if (quickFirst && firstLocal) {
            quickFirst.addEventListener("click", () => loadModelByPath(firstLocal.path));
          }
        }

        function escapeHTML(str) {
          return String(str || "")
            .replace(/&/g, "&amp;")
            .replace(/</g, "&lt;")
            .replace(/>/g, "&gt;")
            .replace(/"/g, "&quot;");
        }

        // MARK: - Local Models & Load/Unload

        async function refreshLocalModels() {
          try {
            const res = await fetch("/api/models/local", { cache: "no-store" });
            if (!res.ok) return;
            localModelsCache = await res.json();
            renderLocalModels(localModelsCache);
            if (!currentSession || currentSession.status !== "ready") {
              const existing = el("messages").querySelector(".standby-card");
              if (existing) existing.remove();
              renderStandbyIfEmpty();
            }
          } catch (_) {}
        }

        function renderLocalModels(models) {
          const list = el("localModelsList");
          if (!models || models.length === 0) {
            list.innerHTML = `<div class="model-path">探索ディレクトリにモデルが見つかりませんでした。下の Hugging Face 検索からダウンロードするか、探索ディレクトリを設定してください。</div>`;
            return;
          }
          list.innerHTML = "";
          for (const m of models) {
            const supported = m.is_supported !== false;
            const item = document.createElement("div");
            item.className = "model-item" + (m.is_loaded ? " loaded" : "");
            const quantTag = m.quant_hint ? `<span class="tag">${escapeHTML(m.quant_hint)}</span>` : "";
            const archTag = m.architecture
              ? (supported
                  ? `<span class="tag ok">対応: ${escapeHTML(m.architecture)}</span>`
                  : `<span class="tag warn">未対応: ${escapeHTML(m.architecture)}（Qwen4 のみ対応）</span>`)
              : "";
            const visionTag = m.has_vision
              ? `<span class="tag ok" title="${escapeHTML(m.mmproj_path || "mmproj 検出済み")}">Vision 対応</span>`
              : "";
            const hasSavedProfile = Boolean(
              currentSettings && currentSettings.model_profiles && currentSettings.model_profiles[m.path]
            );
            const profileTag = hasSavedProfile
              ? `<span class="tag" title="このモデルで前回使用した GPU / KV / mmproj / プリセット設定を自動復元します">設定記憶済み</span>`
              : "";
            const loadedTag = m.is_loaded ? `<span class="tag ok">読み込み済み</span>` : "";
            item.innerHTML = `
              <div class="model-meta">
                <div class="model-title">
                  <span>${escapeHTML(m.name)}</span>
                  ${quantTag}
                  ${archTag}
                  ${visionTag}
                  ${profileTag}
                  <span class="tag">${escapeHTML(m.format.toUpperCase())} · ${m.file_count} file · ${fmtSize(m.total_bytes)}</span>
                  ${loadedTag}
                </div>
                <div class="model-path">${escapeHTML(m.path)}</div>
              </div>
              <div class="item-actions"></div>
            `;
            const actions = item.querySelector(".item-actions");
            if (m.is_loaded) {
              const btnChat = document.createElement("button");
              btnChat.className = "sm primary";
              btnChat.textContent = "チャットする";
              btnChat.onclick = () => switchTab("chat");
              const btnUnload = document.createElement("button");
              btnUnload.className = "sm danger";
              btnUnload.textContent = "アンロード";
              btnUnload.onclick = () => unloadCurrentModel();
              actions.appendChild(btnChat);
              actions.appendChild(btnUnload);
            } else if (!supported) {
              const btnUnsupported = document.createElement("button");
              btnUnsupported.className = "sm";
              btnUnsupported.textContent = "未対応モデル";
              btnUnsupported.disabled = true;
              btnUnsupported.title = `アーキテクチャ '${m.architecture}' は現在の amatsubame では未対応です（Qwen4 系モデルに対応）`;
              actions.appendChild(btnUnsupported);
            } else {
              const btnLoad = document.createElement("button");
              btnLoad.className = "sm primary";
              btnLoad.textContent = "読み込む";
              btnLoad.disabled = currentSession && currentSession.status === "loading";
              btnLoad.onclick = () => loadModelByPath(m.path);
              actions.appendChild(btnLoad);
            }
            list.appendChild(item);
          }
        }

        async function loadModelByPath(path, engineOverride, mmprojPath) {
          if (!path || !path.trim()) return;
          try {
            showBanner("warn", "モデル読み込みを開始しています: " + path, 0.02);
            const body = { path: path.trim() };
            if (engineOverride) body.engine = engineOverride;
            if (mmprojPath && mmprojPath.trim()) body.mmproj_path = mmprojPath.trim();
            const res = await fetch("/api/models/load", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify(body),
            });
            const data = await res.json();
            if (!res.ok) {
              const msg = (data.error && data.error.message) || ("HTTP " + res.status);
              showBanner("error", "読み込みエラー: " + msg);
              return;
            }
            currentSession = data;
            renderSessionHeader(data);
            showToast("モデル読み込みを開始しました");
          } catch (err) {
            showBanner("error", "通信エラー: " + err.message);
          }
        }

        async function unloadCurrentModel() {
          try {
            const res = await fetch("/api/models/unload", { method: "POST" });
            if (res.ok) {
              currentSession = await res.json();
              renderSessionHeader(currentSession);
              refreshLocalModels();
              refreshDshConfig();
              showToast("モデルをアンロードしメモリを解放しました");
            }
          } catch (_) {}
        }

        el("quickUnloadBtn").addEventListener("click", unloadCurrentModel);
        el("rescanModelsBtn").addEventListener("click", () => {
          refreshLocalModels();
          showToast("ローカルモデルを再スキャンしました");
        });
        el("manualLoadBtn").addEventListener("click", () => {
          const mmInput = el("manualMmprojPath");
          loadModelByPath(el("manualModelPath").value, null, mmInput ? mmInput.value : null);
        });

        function normalizeFolderPathInput(raw) {
          let s = String(raw || "").trim();
          if (
            (s.startsWith('"') && s.endsWith('"')) ||
            (s.startsWith("'") && s.endsWith("'"))
          ) {
            s = s.slice(1, -1).trim();
          }
          return s;
        }

        function renderModelsDirsChips(dirs) {
          const box = el("modelsDirsChips");
          if (!box) return;
          const list = Array.isArray(dirs) ? dirs.filter((d) => String(d || "").trim().length > 0) : [];
          if (!list.length) {
            box.innerHTML = `<span class="model-path">探索フォルダが未設定です。下の入力欄から追加してください。</span>`;
            return;
          }
          box.innerHTML = "";
          for (const dir of list) {
            const chip = document.createElement("span");
            chip.className = "folder-chip";
            const label = document.createElement("span");
            label.className = "folder-chip-path";
            label.textContent = dir;
            label.title = dir;
            const delBtn = document.createElement("button");
            delBtn.type = "button";
            delBtn.className = "folder-chip-del";
            delBtn.textContent = "×";
            delBtn.setAttribute("aria-label", `${dir} をスキャン対象から外す`);
            if (list.length <= 1) {
              delBtn.disabled = true;
              delBtn.title = "探索フォルダは 1 件以上必要です";
            } else {
              delBtn.title = "スキャン対象から外す";
              delBtn.addEventListener("click", async () => {
                const nextDirs = list.filter((d) => d !== dir);
                el("modelsDirsInput").value = nextDirs.join("\n");
                const saved = await saveSettings(false);
                if (saved) {
                  showToast("スキャン対象から外しました: " + dir);
                }
              });
            }
            chip.append(label, delBtn);
            box.appendChild(chip);
          }
        }

        async function addQuickModelDir() {
          const input = el("quickAddModelDirInput");
          const dir = normalizeFolderPathInput(input.value);
          if (!dir) {
            showToast("追加するフォルダのパスを入力してください");
            return;
          }
          const existing = el("modelsDirsInput").value
            .split("\n")
            .map((line) => line.trim())
            .filter((line) => line.length > 0);
          if (existing.includes(dir)) {
            showToast("このフォルダはすでに登録されています");
            input.value = "";
            return;
          }
          const nextDirs = [...existing, dir];
          el("modelsDirsInput").value = nextDirs.join("\n");
          const saved = await saveSettings(false);
          if (saved) {
            input.value = "";
            showToast("スキャン対象フォルダを追加しました: " + dir);
          }
        }

        el("quickAddModelDirBtn").addEventListener("click", addQuickModelDir);
        el("quickAddModelDirInput").addEventListener("keydown", (e) => {
          if (e.key === "Enter") {
            e.preventDefault();
            addQuickModelDir();
          }
        });
        el("openFolderSettingsBtn").addEventListener("click", () => {
          switchTab("settings");
          setTimeout(() => {
            const target = el("modelsDirsInput");
            if (target) {
              target.scrollIntoView({ behavior: "smooth", block: "center" });
              target.focus();
            }
          }, 50);
        });

        el("editDownloadDirBtn").addEventListener("click", () => {
          const bar = el("quickDownloadDirBar");
          const isOpen = bar.style.display !== "none";
          if (isOpen) {
            bar.style.display = "none";
            return;
          }
          el("quickDownloadDirInput").value =
            (currentSettings && currentSettings.download_dir) || el("downloadDirInput").value || "";
          bar.style.display = "flex";
          el("quickDownloadDirInput").focus();
        });
        el("quickCancelDownloadDirBtn").addEventListener("click", () => {
          el("quickDownloadDirBar").style.display = "none";
        });
        async function saveQuickDownloadDir() {
          const dir = normalizeFolderPathInput(el("quickDownloadDirInput").value);
          if (!dir) {
            showToast("保存先フォルダのパスを入力してください");
            return;
          }
          el("downloadDirInput").value = dir;
          const saved = await saveSettings(false);
          if (saved) {
            el("quickDownloadDirBar").style.display = "none";
            showToast("ダウンロード保存先を更新しました: " + (saved.download_dir || dir));
          }
        }
        el("quickSaveDownloadDirBtn").addEventListener("click", saveQuickDownloadDir);
        el("quickDownloadDirInput").addEventListener("keydown", (e) => {
          if (e.key === "Enter") {
            e.preventDefault();
            saveQuickDownloadDir();
          }
        });

        // MARK: - Presets, HF Search & Downloads

        async function loadPresets() {
          try {
            const res = await fetch("/api/models/presets");
            if (!res.ok) return;
            const presets = await res.json();
            const box = el("presetsList");
            box.innerHTML = "";
            for (const p of presets) {
              const item = document.createElement("div");
              item.className = "model-item";
              item.innerHTML = `
                <div class="model-meta">
                  <div class="model-title">
                    <span>${escapeHTML(p.title)}</span>
                    <span class="tag">${escapeHTML(p.estimated_size_label)}</span>
                  </div>
                  <div class="model-path">${escapeHTML(p.description)} (${escapeHTML(p.hardware_note)})</div>
                </div>
                <div class="item-actions">
                  <button class="sm primary" type="button">ファイルを表示</button>
                </div>
              `;
              item.querySelector("button").addEventListener("click", () => {
                inspectHFRepo(p.repo_id, p.quant_tag);
              });
              box.appendChild(item);
            }
          } catch (_) {}
        }

        async function searchHFModels() {
          const q = el("hfSearchInput").value.trim() || "Qwen4";
          const resultsBox = el("hfSearchResults");
          resultsBox.innerHTML = `<div class="model-path">Hugging Face を検索中...</div>`;
          try {
            const res = await fetch("/api/models/hf/search?q=" + encodeURIComponent(q));
            const data = await res.json();
            if (!res.ok) {
              resultsBox.innerHTML = `<div class="model-path">検索失敗: ${escapeHTML((data.error && data.error.message) || res.status)}</div>`;
              return;
            }
            if (!data.length) {
              resultsBox.innerHTML = `<div class="model-path">該当する GGUF リポジトリが見つかりませんでした。</div>`;
              return;
            }
            resultsBox.innerHTML = "";
            for (const repo of data) {
              const item = document.createElement("div");
              item.className = "model-item";
              item.innerHTML = `
                <div class="model-meta">
                  <div class="model-title">${escapeHTML(repo.id)}</div>
                  <div class="model-path">DL: ${(repo.downloads || 0).toLocaleString()} · Likes: ${repo.likes || 0}</div>
                </div>
                <div class="item-actions">
                  <button class="sm" type="button">ファイル一覧</button>
                </div>
              `;
              item.querySelector("button").addEventListener("click", () => inspectHFRepo(repo.id));
              resultsBox.appendChild(item);
            }
          } catch (err) {
            resultsBox.innerHTML = `<div class="model-path">通信エラー: ${escapeHTML(err.message)}</div>`;
          }
        }

        el("hfSearchBtn").addEventListener("click", searchHFModels);
        el("hfSearchInput").addEventListener("keydown", (e) => {
          if (e.key === "Enter") {
            e.preventDefault();
            searchHFModels();
          }
        });
        el("hfFilesCloseBtn").addEventListener("click", () => {
          el("hfFilesCard").style.display = "none";
        });

        async function inspectHFRepo(repoId, highlightTag) {
          const card = el("hfFilesCard");
          const list = el("hfFilesList");
          el("hfFilesTitle").textContent = "GGUF ファイル一覧: " + repoId;
          card.style.display = "block";
          list.innerHTML = `<div class="model-path">ファイル一覧を取得中...</div>`;
          card.scrollIntoView({ behavior: "smooth", block: "nearest" });

          try {
            const res = await fetch("/api/models/hf/files?repo=" + encodeURIComponent(repoId));
            const data = await res.json();
            if (!res.ok) {
              list.innerHTML = `<div class="model-path">取得失敗: ${escapeHTML((data.error && data.error.message) || res.status)}</div>`;
              return;
            }
            const groups = data.groups || [];
            if (!groups.length) {
              list.innerHTML = `<div class="model-path">このリポジトリ内に GGUF ファイルが見つかりませんでした。</div>`;
              return;
            }
            list.innerHTML = "";
            // 推奨タグが一致するものを先頭へ表示
            const sorted = [...groups].sort((a, b) => {
              if (!highlightTag) return a.group_name.localeCompare(b.group_name);
              const am = a.group_name.toLowerCase().includes(highlightTag.toLowerCase()) ? 0 : 1;
              const bm = b.group_name.toLowerCase().includes(highlightTag.toLowerCase()) ? 0 : 1;
              return am - bm || a.group_name.localeCompare(b.group_name);
            });

            for (const g of sorted) {
              const isHighlighted = highlightTag && g.group_name.toLowerCase().includes(highlightTag.toLowerCase());
              const item = document.createElement("div");
              item.className = "model-item" + (isHighlighted ? " loaded" : "");
              item.innerHTML = `
                <div class="model-meta">
                  <div class="model-title">
                    <span>${escapeHTML(g.group_name)}</span>
                    <span class="tag">${g.files.length} file · ${fmtSize(g.total_bytes)}</span>
                    ${isHighlighted ? `<span class="tag ok">推奨</span>` : ""}
                  </div>
                  <div class="model-path">${escapeHTML(g.files.join(", "))}</div>
                </div>
                <div class="item-actions">
                  <button class="sm primary" type="button">ダウンロード開始</button>
                </div>
              `;
              item.querySelector("button").addEventListener("click", () => {
                startModelDownload(repoId, g.files, g.group_name);
              });
              list.appendChild(item);
            }
          } catch (err) {
            list.innerHTML = `<div class="model-path">通信エラー: ${escapeHTML(err.message)}</div>`;
          }
        }

        async function startModelDownload(repoId, files, groupName) {
          const token = el("hfTokenInput").value.trim() || null;
          const repoLeaf = repoId.split("/").pop() || "model";
          const folderName = groupName.toLowerCase().includes("qwen")
            ? groupName
            : `${repoLeaf}-${groupName}`;
          try {
            const res = await fetch("/api/models/download", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({
                repo_id: repoId,
                files: files,
                folder_name: folderName,
                token: token,
              }),
            });
            const data = await res.json();
            if (!res.ok) {
              showBanner("error", "ダウンロード開始エラー: " + ((data.error && data.error.message) || res.status));
              return;
            }
            showToast("ダウンロードを開始しました: " + folderName);
            refreshDownloads();
            el("downloadsCard").scrollIntoView({ behavior: "smooth", block: "nearest" });
          } catch (err) {
            showBanner("error", "通信エラー: " + err.message);
          }
        }

        async function refreshDownloads() {
          try {
            const res = await fetch("/api/models/downloads", { cache: "no-store" });
            if (!res.ok) return;
            const tasks = await res.json();
            const list = el("downloadsList");
            if (!tasks.length) {
              list.innerHTML = `<div class="model-path">進行中または最近のダウンロードはありません。</div>`;
              return;
            }
            list.innerHTML = "";
            for (const t of tasks) {
              const pct = t.total_bytes > 0
                ? Math.min(100, (t.bytes_downloaded / t.total_bytes) * 100)
                : (t.status === "completed" ? 100 : 0);
              const speedMBs = ((t.speed_bytes_per_sec || 0) / (1024 * 1024)).toFixed(1);
              const item = document.createElement("div");
              item.className = "model-item";
              item.innerHTML = `
                <div class="model-meta">
                  <div class="model-title">
                    <span>${escapeHTML(t.repo_id)}</span>
                    <span class="tag ${t.status === "completed" ? "ok" : ""}">${escapeHTML(t.status)}</span>
                    <span class="tag">${t.completed_files}/${t.total_files} files</span>
                  </div>
                  <div class="progress-track"><div class="progress-fill" style="width:${pct.toFixed(1)}%"></div></div>
                  <div class="model-path">
                    ${fmtSize(t.bytes_downloaded)} / ${t.total_bytes ? fmtSize(t.total_bytes) : "?"} (${pct.toFixed(1)}%)
                    ${t.status === "downloading" ? ` · ${speedMBs} MB/s · ${escapeHTML(t.current_file || "")}` : ""}
                    ${t.error_message ? ` · ${escapeHTML(t.error_message)}` : ""}
                    <br/>保存先: ${escapeHTML(t.destination_dir)}
                  </div>
                </div>
                <div class="item-actions"></div>
              `;
              const actions = item.querySelector(".item-actions");
              if (t.status === "downloading" || t.status === "queued") {
                const cancelBtn = document.createElement("button");
                cancelBtn.className = "sm danger";
                cancelBtn.textContent = "キャンセル";
                cancelBtn.onclick = async () => {
                  await fetch("/api/models/download/cancel", {
                    method: "POST",
                    headers: { "Content-Type": "application/json" },
                    body: JSON.stringify({ id: t.id }),
                  });
                  refreshDownloads();
                };
                actions.appendChild(cancelBtn);
              } else if (t.status === "completed") {
                const loadBtn = document.createElement("button");
                loadBtn.className = "sm primary";
                loadBtn.textContent = "このモデルを読み込む";
                loadBtn.onclick = () => loadModelByPath(t.destination_dir);
                actions.appendChild(loadBtn);
              }
              list.appendChild(item);
            }
          } catch (_) {}
        }

        // MARK: - Settings & DeepSeek Harness

        function renderGPUChoices() {
          const devices = (lastMonitorData?.hardware?.gpus || []).filter(g => g.uuid);
          const saved = currentSettings?.engine?.gpu_uuids;
          const host = el("gpuChoices");
          host.replaceChildren();
          el("gpuSettings").hidden = !devices.length || el("engBackend").value === "cpu";
          for (const gpu of devices) {
            const row = document.createElement("label");
            const toggle = document.createElement("input");
            toggle.type = "checkbox";
            toggle.setAttribute("role", "switch");
            toggle.value = gpu.uuid;
            toggle.checked = !saved || saved.includes(gpu.uuid);
            const size = document.createElement("small");
            size.textContent = gpu.vram_total_bytes ? fmtSize(gpu.vram_total_bytes) : "--";
            row.append(toggle, `GPU ${gpu.index}　${gpu.name}`, size);
            host.append(row);
          }
        }
        el("engBackend").addEventListener("change", () => {
          el("gpuSettings").hidden = !el("gpuChoices").children.length || el("engBackend").value === "cpu";
        });

        async function refreshSettings() {
          try {
            const res = await fetch("/api/settings", { cache: "no-store" });
            if (!res.ok) return;
            const s = await res.json();
            currentSettings = s;

            el("downloadDirLabel").textContent = s.download_dir || "-";
            el("downloadDirInput").value = s.download_dir || "";
            if (el("quickDownloadDirInput")) {
              el("quickDownloadDirInput").value = s.download_dir || "";
            }
            el("modelsDirsInput").value = (s.models_dirs || []).join("\n");
            renderModelsDirsChips(s.models_dirs || []);
            if (el("updateChannelSelect")) {
              el("updateChannelSelect").value = s.update_channel || "stable";
            }
            if (s.send_shortcut) {
              applySendShortcut(s.send_shortcut, false);
            }
            if (s.image_resize_mode && el("imageResolutionSelect")) {
              el("imageResolutionSelect").value = s.image_resize_mode;
            }

            if (s.engine) {
              el("engBackend").value = s.engine.backend || "auto";
              renderGPUChoices();
              el("engMissStrategy").value = s.engine.miss_strategy || "hybrid-warmup";
              el("engOffloadSlabs").value = s.engine.offload_slabs != null ? String(s.engine.offload_slabs) : "";
              el("engKvPrecision").value = s.engine.kv_precision || "f32";
              el("engKvPageSize").value = String(s.engine.kv_page_size || 16);
              el("engSpeculative").checked = Boolean(s.engine.speculative);
              el("engDraftTokens").value = String(s.engine.draft_tokens || 3);
            }

            if (s.sampling && !settingsLoadedOnce) {
              settingsLoadedOnce = true;
              applySamplingValues(s.sampling, true);
            }
            userSamplingPresets = Array.isArray(s.sampling_presets) ? s.sampling_presets : [];
            renderSamplingPresets();
          } catch (_) {}
        }

        const RECOMMENDED_SAMPLING = {
          reasoning_effort: "high",
          max_tokens: 4096,
          temperature: 1.0,
          top_p: 0.95,
          top_k: 20,
          min_p: 0.0,
          presence_penalty: 0.0,
          frequency_penalty: 0.0,
          repetition_penalty: 1.0,
          system_prompt: "",
        };

        const BUILTIN_SAMPLING_PRESETS = [
          {
            id: "builtin:recommended",
            name: "おすすめ（Qwen4 思考あり・標準）",
            sampling: { ...RECOMMENDED_SAMPLING },
            keepSystemPrompt: true,
          },
          {
            id: "builtin:fast",
            name: "高速・即答（思考なし・公式推奨）",
            sampling: {
              reasoning_effort: "off",
              max_tokens: 2048,
              temperature: 0.7,
              top_p: 0.80,
              top_k: 20,
              min_p: 0.0,
              presence_penalty: 1.5,
              frequency_penalty: 0.0,
              repetition_penalty: 1.0,
              system_prompt: "",
            },
            keepSystemPrompt: true,
          },
          {
            id: "builtin:coding",
            name: "コーディング・堅実（思考あり）",
            sampling: {
              reasoning_effort: "high",
              max_tokens: 4096,
              temperature: 0.6,
              top_p: 0.95,
              top_k: 20,
              min_p: 0.0,
              presence_penalty: 0.0,
              frequency_penalty: 0.0,
              repetition_penalty: 1.0,
              system_prompt: "",
            },
            keepSystemPrompt: true,
          },
          {
            id: "builtin:deep",
            name: "深い思考（xhigh・長文回答）",
            sampling: {
              reasoning_effort: "xhigh",
              max_tokens: 8192,
              temperature: 1.0,
              top_p: 0.95,
              top_k: 20,
              min_p: 0.0,
              presence_penalty: 0.0,
              frequency_penalty: 0.0,
              repetition_penalty: 1.0,
              system_prompt: "",
            },
            keepSystemPrompt: true,
          },
        ];

        let userSamplingPresets = [];
        let selectedPresetId = "builtin:recommended";

        function readSamplingFromForm() {
          const tempVal = parseFloat(el("temperature").value);
          const topPVal = parseFloat(el("topP").value);
          const topKVal = parseInt(el("topK").value, 10);
          const minPVal = parseFloat(el("minP").value);
          const presVal = parseFloat(el("presencePenalty").value);
          const freqVal = parseFloat(el("frequencyPenalty").value);
          const repVal = parseFloat(el("repetitionPenalty").value);
          const maxTokVal = parseInt(el("maxTokens").value, 10);
          return {
            temperature: Number.isFinite(tempVal) ? tempVal : RECOMMENDED_SAMPLING.temperature,
            top_p: Number.isFinite(topPVal) ? topPVal : RECOMMENDED_SAMPLING.top_p,
            top_k: Number.isFinite(topKVal) ? topKVal : RECOMMENDED_SAMPLING.top_k,
            min_p: Number.isFinite(minPVal) ? minPVal : RECOMMENDED_SAMPLING.min_p,
            presence_penalty: Number.isFinite(presVal) ? presVal : RECOMMENDED_SAMPLING.presence_penalty,
            frequency_penalty: Number.isFinite(freqVal) ? freqVal : RECOMMENDED_SAMPLING.frequency_penalty,
            repetition_penalty: Number.isFinite(repVal) && repVal > 0 ? repVal : RECOMMENDED_SAMPLING.repetition_penalty,
            max_tokens: Number.isFinite(maxTokVal) && maxTokVal > 0 ? maxTokVal : RECOMMENDED_SAMPLING.max_tokens,
            reasoning_effort: el("reasoningEffort").value || RECOMMENDED_SAMPLING.reasoning_effort,
            system_prompt: el("systemPrompt").value || "",
          };
        }

        function applySamplingValues(sampling, includeSystemPrompt) {
          if (!sampling) return;
          if (includeSystemPrompt) {
            el("systemPrompt").value = sampling.system_prompt || "";
          }
          el("reasoningEffort").value = sampling.reasoning_effort || RECOMMENDED_SAMPLING.reasoning_effort;
          el("maxTokens").value = String(sampling.max_tokens || RECOMMENDED_SAMPLING.max_tokens);
          el("temperature").value = String(sampling.temperature ?? RECOMMENDED_SAMPLING.temperature);
          el("topP").value = String(sampling.top_p ?? RECOMMENDED_SAMPLING.top_p);
          el("topK").value = String(sampling.top_k ?? RECOMMENDED_SAMPLING.top_k);
          el("minP").value = String(sampling.min_p ?? RECOMMENDED_SAMPLING.min_p);
          el("presencePenalty").value = String(sampling.presence_penalty ?? RECOMMENDED_SAMPLING.presence_penalty);
          el("frequencyPenalty").value = String(sampling.frequency_penalty ?? RECOMMENDED_SAMPLING.frequency_penalty);
          el("repetitionPenalty").value = String(sampling.repetition_penalty ?? RECOMMENDED_SAMPLING.repetition_penalty);
        }

        function samplingMatches(a, b, checkSystemPrompt) {
          if (!a || !b) return false;
          const sameCore =
            String(a.reasoning_effort || "high") === String(b.reasoning_effort || "high") &&
            Number(a.max_tokens) === Number(b.max_tokens) &&
            Math.abs(Number(a.temperature) - Number(b.temperature)) < 1e-4 &&
            Math.abs(Number(a.top_p) - Number(b.top_p)) < 1e-4 &&
            Number(a.top_k) === Number(b.top_k) &&
            Math.abs(Number(a.min_p) - Number(b.min_p)) < 1e-4 &&
            Math.abs(Number(a.presence_penalty ?? 0) - Number(b.presence_penalty ?? 0)) < 1e-4 &&
            Math.abs(Number(a.frequency_penalty ?? 0) - Number(b.frequency_penalty ?? 0)) < 1e-4 &&
            Math.abs(Number(a.repetition_penalty ?? 1) - Number(b.repetition_penalty ?? 1)) < 1e-4;
          if (!sameCore) return false;
          return !checkSystemPrompt || String(a.system_prompt || "") === String(b.system_prompt || "");
        }

        function detectMatchingPresetId() {
          const cur = readSamplingFromForm();
          for (const p of userSamplingPresets) {
            if (samplingMatches(cur, p.sampling, true)) return "user:" + p.id;
          }
          for (const p of BUILTIN_SAMPLING_PRESETS) {
            if (samplingMatches(cur, p.sampling, false)) return p.id;
          }
          return "custom";
        }

        function renderSamplingPresets(explicitSelected) {
          const sel = el("samplingPresetSelect");
          if (!sel) return;
          const activeId = explicitSelected || detectMatchingPresetId();
          selectedPresetId = activeId;
          sel.innerHTML = "";

          if (activeId === "custom") {
            const customOpt = document.createElement("option");
            customOpt.value = "custom";
            customOpt.textContent = "カスタム（手動編集）";
            sel.appendChild(customOpt);
          }

          const builtinGroup = document.createElement("optgroup");
          builtinGroup.label = "公式おすすめプリセット";
          for (const p of BUILTIN_SAMPLING_PRESETS) {
            const opt = document.createElement("option");
            opt.value = p.id;
            opt.textContent = p.name;
            builtinGroup.appendChild(opt);
          }
          sel.appendChild(builtinGroup);

          if (userSamplingPresets.length > 0) {
            const userGroup = document.createElement("optgroup");
            userGroup.label = "保存済みプリセット";
            for (const p of userSamplingPresets) {
              const opt = document.createElement("option");
              opt.value = "user:" + p.id;
              opt.textContent = p.name;
              userGroup.appendChild(opt);
            }
            sel.appendChild(userGroup);
          }

          sel.value = activeId;
          const delBtn = el("deletePresetBtn");
          if (delBtn) {
            delBtn.style.display = activeId.startsWith("user:") ? "inline-block" : "none";
          }
        }

        el("samplingPresetSelect").addEventListener("change", (e) => {
          const val = e.target.value;
          if (val.startsWith("user:")) {
            const id = val.slice(5);
            const found = userSamplingPresets.find((p) => p.id === id);
            if (found) {
              applySamplingValues(found.sampling, true);
              renderSamplingPresets(val);
              rememberActiveModelPreset(val);
              showToast(`プリセット「${found.name}」を適用しました`);
            }
          } else {
            const found = BUILTIN_SAMPLING_PRESETS.find((p) => p.id === val);
            if (found) {
              applySamplingValues(found.sampling, !found.keepSystemPrompt);
              renderSamplingPresets(val);
              rememberActiveModelPreset(val);
              showToast(`プリセット「${found.name}」を適用しました`);
            }
          }
        });

        function rememberActiveModelPreset(presetId) {
          if (!currentSession || !currentSession.loaded_model_path || !currentSettings) return;
          const key = currentSession.loaded_model_path;
          currentSettings.model_profiles = currentSettings.model_profiles || {};
          const existing = currentSettings.model_profiles[key] || {
            engine: collectSettingsFromForm().engine,
            mmproj_path: null,
          };
          currentSettings.model_profiles[key] = {
            ...existing,
            sampling_preset_id: presetId,
            updated_at: Math.floor(Date.now() / 1000),
          };
          saveSettings(false);
        }

        function applyRememberedModelProfile(modelPath) {
          if (!modelPath || !currentSettings || !currentSettings.model_profiles) return;
          const prof = currentSettings.model_profiles[modelPath];
          if (!prof || !prof.sampling_preset_id) return;
          const pid = prof.sampling_preset_id;
          if (pid.startsWith("builtin:")) {
            const b = BUILTIN_SAMPLING_PRESETS.find((p) => p.id === pid);
            if (b) {
              applySamplingValues(b.sampling, !b.keepSystemPrompt);
              renderSamplingPresets(pid);
            }
          } else if (pid.startsWith("user:")) {
            const u = userSamplingPresets.find((p) => "user:" + p.id === pid);
            if (u) {
              applySamplingValues(u.sampling, true);
              renderSamplingPresets(pid);
            }
          }
        }

        ["systemPrompt", "reasoningEffort", "maxTokens", "temperature", "topP", "topK", "minP", "presencePenalty", "frequencyPenalty", "repetitionPenalty"].forEach((id) => {
          const node = el(id);
          if (node) {
            node.addEventListener("change", () => renderSamplingPresets());
          }
        });

        el("resetSamplingBtn").addEventListener("click", () => {
          applySamplingValues(RECOMMENDED_SAMPLING, true);
          renderSamplingPresets("builtin:recommended");
          showToast("推論パラメータをおすすめ初期値（Qwen4 公式推奨）に戻しました");
        });

        el("savePresetBtn").addEventListener("click", async () => {
          let suggested = "";
          if (selectedPresetId.startsWith("user:")) {
            const current = userSamplingPresets.find((p) => "user:" + p.id === selectedPresetId);
            if (current) suggested = current.name;
          }
          const rawName = prompt("保存するプリセット名を入力してください（同名の場合は上書き）", suggested);
          if (rawName == null) return;
          const name = rawName.trim();
          if (!name) return;
          const sampling = readSamplingFromForm();
          const existingIdx = userSamplingPresets.findIndex((p) => p.name === name);
          let savedId;
          if (existingIdx >= 0) {
            savedId = userSamplingPresets[existingIdx].id;
            userSamplingPresets[existingIdx] = { id: savedId, name, sampling };
          } else {
            savedId = "preset-" + Date.now().toString(36);
            userSamplingPresets.push({ id: savedId, name, sampling });
          }
          const saved = await saveSettings(false);
          if (saved) {
            userSamplingPresets = Array.isArray(saved.sampling_presets) ? saved.sampling_presets : userSamplingPresets;
            renderSamplingPresets("user:" + savedId);
            showToast(`プリセット「${name}」を保存しました`);
          }
        });

        el("deletePresetBtn").addEventListener("click", async () => {
          if (!selectedPresetId.startsWith("user:")) return;
          const id = selectedPresetId.slice(5);
          const target = userSamplingPresets.find((p) => p.id === id);
          if (!target) return;
          if (!confirm(`保存済みプリセット「${target.name}」を削除しますか？`)) return;
          userSamplingPresets = userSamplingPresets.filter((p) => p.id !== id);
          const saved = await saveSettings(false);
          if (saved) {
            userSamplingPresets = Array.isArray(saved.sampling_presets) ? saved.sampling_presets : [];
            renderSamplingPresets();
            showToast(`プリセット「${target.name}」を削除しました`);
          }
        });

        renderSamplingPresets("builtin:recommended");

        function collectSettingsFromForm() {
          const dirs = el("modelsDirsInput").value
            .split("\n")
            .map((line) => line.trim())
            .filter((line) => line.length > 0);
          const slabsRaw = el("engOffloadSlabs").value.trim();
          const slabs = slabsRaw ? parseInt(slabsRaw, 10) : null;
          const toggles = Array.from(el("gpuChoices").querySelectorAll("input"));
          const enabled = toggles.filter(t => t.checked).map(t => t.value);
          const selection = !toggles.length || el("engBackend").value === "cpu"
            ? currentSettings?.engine?.gpu_uuids : enabled.length === toggles.length ? null : enabled;
          return {
            models_dirs: dirs.length ? dirs : (currentSettings ? currentSettings.models_dirs : []),
            download_dir: el("downloadDirInput").value.trim() || (dirs[0] || ""),
            engine: {
              backend: el("engBackend").value,
              gpu_uuids: selection,
              offload_slabs: Number.isFinite(slabs) && slabs > 0 ? slabs : null,
              miss_strategy: el("engMissStrategy").value,
              kv_precision: el("engKvPrecision").value,
              kv_page_size: parseInt(el("engKvPageSize").value, 10) || 16,
              speculative: el("engSpeculative").checked,
              draft_tokens: parseInt(el("engDraftTokens").value, 10) || 3,
            },
            sampling: readSamplingFromForm(),
            sampling_presets: userSamplingPresets,
            model_profiles: (currentSettings && currentSettings.model_profiles) || {},
            last_loaded_model_path: currentSession ? currentSession.loaded_model_path : null,
            update_channel: (el("updateChannelSelect") && el("updateChannelSelect").value) || (currentSettings && currentSettings.update_channel) || "stable",
            send_shortcut: sendShortcutMode,
            image_resize_mode: (el("imageResolutionSelect") && el("imageResolutionSelect").value) || "standard",
          };
        }

        async function saveSettings(showFeedback) {
          const payload = collectSettingsFromForm();
          if (payload.engine.backend !== "cpu" && payload.engine.gpu_uuids?.length === 0) {
            showBanner("error", "GPU を 1 台以上選択するか、計算バックエンドを CPU に変更してください。");
            return null;
          }
          const res = await fetch("/api/settings", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
          });
          if (res.ok) {
            currentSettings = await res.json();
            el("downloadDirLabel").textContent = currentSettings.download_dir || "-";
            el("downloadDirInput").value = currentSettings.download_dir || "";
            if (el("quickDownloadDirInput")) {
              el("quickDownloadDirInput").value = currentSettings.download_dir || "";
            }
            el("modelsDirsInput").value = (currentSettings.models_dirs || []).join("\n");
            renderModelsDirsChips(currentSettings.models_dirs || []);
            if (showFeedback) showToast("設定を ~/.amatsubame/config.json に保存しました");
            refreshLocalModels();
            return currentSettings;
          } else {
            showBanner("error", "設定の保存に失敗しました");
            return null;
          }
        }

        el("saveEngineSettingsBtn").addEventListener("click", () => saveSettings(true));
        el("saveSamplingBtn").addEventListener("click", () => saveSettings(true));
        el("reloadWithSettingsBtn").addEventListener("click", async () => {
          const saved = await saveSettings(false);
          if (!saved) return;
          const targetPath = (currentSession && currentSession.loaded_model_path) || saved.last_loaded_model_path;
          if (!targetPath) {
            showToast("現在読み込まれているモデルがありません。モデル管理タブから選択してください。");
            return;
          }
          await loadModelByPath(targetPath, saved.engine);
        });

        function renderLanInfo(st) {
          const origin = window.location.origin;
          el("apiBaseUrlField").value = origin + "/v1";
          const lanBox = el("lanAddressesBox");
          const port = st.server_port || window.location.port || 8080;
          if (st.server_host === "0.0.0.0" && st.lan_addresses && st.lan_addresses.length) {
            lanBox.textContent = "LAN 公開中（他 PC から接続可能）: " +
              st.lan_addresses.map((ip) => `http://${ip}:${port}/v1`).join(" , ");
          } else if (st.lan_addresses && st.lan_addresses.length) {
            lanBox.textContent =
              `現在は ${st.server_host}:${port} のみ待ち受け中です。他 PC から共有する場合は --host 0.0.0.0 で起動してください（この PC の LAN IP 候補: ${st.lan_addresses.join(", ")}）`;
          } else {
            lanBox.textContent = `待ち受けアドレス: ${st.server_host}:${port}`;
          }
        }

        function renderSelectedHarness() {
          if (!lastHarnessBundle || !lastHarnessBundle.harnesses) return;
          const tabs = el("harnessTabs");
          tabs.innerHTML = "";
          const list = lastHarnessBundle.harnesses;
          let active = list.find((h) => h.id === selectedHarnessId) || list[0];
          if (!active) return;
          selectedHarnessId = active.id;

          for (const h of list) {
            const btn = document.createElement("button");
            btn.type = "button";
            btn.className = "harness-tab" + (h.id === active.id ? " active" : "");
            btn.textContent = h.name;
            btn.onclick = () => {
              selectedHarnessId = h.id;
              renderSelectedHarness();
            };
            tabs.appendChild(btn);
          }

          el("harnessMetaLine").innerHTML =
            `<strong>設定先:</strong> <code>${escapeHTML(active.config_path)}</code> — ${escapeHTML(active.description)}`;
          el("harnessSnippetBox").textContent = active.snippet;
          if (active.command) {
            el("harnessCmdWrap").style.display = "block";
            el("harnessCmdBox").textContent = active.command;
            el("copyHarnessCmdBtn").style.display = "inline-block";
          } else {
            el("harnessCmdWrap").style.display = "none";
            el("copyHarnessCmdBtn").style.display = "none";
          }
        }

        async function refreshDshConfig() {
          try {
            const res = await fetch("/api/harness/configs", { cache: "no-store" });
            if (!res.ok) return;
            const bundle = await res.json();
            lastHarnessBundle = bundle;
            el("curlSnippet").textContent = bundle.curl_example;
            renderSelectedHarness();
          } catch (_) {}
        }

        el("copyBaseUrlBtn").addEventListener("click", () => copyText(el("apiBaseUrlField").value, "Base URL"));
        el("copyCurlBtn").addEventListener("click", () => {
          if (lastHarnessBundle) copyText(lastHarnessBundle.curl_example, "curl コマンド");
        });
        el("copyHarnessSnippetBtn").addEventListener("click", () => {
          if (!lastHarnessBundle) return;
          const active = lastHarnessBundle.harnesses.find((h) => h.id === selectedHarnessId);
          if (active) copyText(active.snippet, active.name + " 設定");
        });
        el("copyHarnessCmdBtn").addEventListener("click", () => {
          if (!lastHarnessBundle) return;
          const active = lastHarnessBundle.harnesses.find((h) => h.id === selectedHarnessId);
          if (active && active.command) copyText(active.command, active.name + " コマンド");
        });
        el("copyUpdateCmdBtn").addEventListener("click", () => copyText("amatsubame update", "更新コマンド"));

        // MARK: - Chat Sessions & SSE Streaming

        let activeChatSessionId = null;
        let activeChatSessionTitle = "新しいチャット";
        let activeChatSessionPinned = false;
        let chatSessionsCache = [];
        let pendingImages = [];
        let pendingTextFiles = [];
        let lastPromptCacheSummary = "待機中";

        const SYSTEM_PROMPT_TEMPLATES = {
          general: "あなたは親切で正確な日本語アシスタントです。結論を先に述べ、要点を簡潔に分かりやすく回答してください。",
          code_review: "あなたは経験豊富なシニアソフトウェアエンジニアです。バグ・エッジケース・並行処理の安全性・保守性・パフォーマンスの観点から具体的な改善案と修正コード例を提示してください。",
          translate_ja: "あなたは技術文書と自然な日本語表現に長けた翻訳者です。原文の意図と専門用語の正確さを保ちつつ、読みやすい日本語へ翻訳・校正してください。",
          summarize: "与えられた文章や資料を、結論・重要ポイント（箇条書き）・次のアクションの順に簡潔に要約してください。",
          strict_json: "必ず有効な JSON オブジェクトのみを出力してください。Markdown のコードフェンスや前置き・補足説明は一切含めないでください。",
        };

        if (el("systemPromptTemplateSelect")) {
          el("systemPromptTemplateSelect").addEventListener("change", (e) => {
            const key = e.target.value;
            if (key && SYSTEM_PROMPT_TEMPLATES[key]) {
              el("systemPrompt").value = SYSTEM_PROMPT_TEMPLATES[key];
              updateContextMeter();
              showToast("System Prompt テンプレートを適用しました");
            }
          });
        }

        function estimateTokensRough(text) {
          if (!text) return 0;
          let cjk = 0;
          let other = 0;
          for (let i = 0; i < text.length; i++) {
            const code = text.charCodeAt(i);
            if (code >= 0x2e80) cjk += 1;
            else other += 1;
          }
          return Math.ceil(cjk * 0.95 + other / 3.8);
        }

        function updateContextMeter() {
          const textEl = el("contextMeterText");
          const fillEl = el("contextMeterFill");
          const sparseEl = el("contextSparseTag");
          const cacheEl = el("contextCacheText");
          if (!textEl || !fillEl) return;

          const budget = 32768;
          let total = estimateTokensRough(el("systemPrompt") ? el("systemPrompt").value : "");
          for (const m of historyMessages) {
            total += estimateTokensRough(m.content || "") + 6;
            if (Array.isArray(m.images)) total += m.images.length * 256;
          }
          let draftTokens = estimateTokensRough(el("prompt") ? el("prompt").value : "");
          const resMode = (el("imageResolutionSelect") && el("imageResolutionSelect").value) || "standard";
          const perImgTok = resMode === "light" ? 128 : resMode === "high" ? 576 : 256;
          draftTokens += pendingImages.length * perImgTok;
          for (const f of pendingTextFiles) {
            draftTokens += estimateTokensRough(f.content || "") + 16;
          }
          total += draftTokens;
          const draftEl = el("draftTokenEstimate");
          if (draftEl) {
            draftEl.textContent = `入力概算: ~${draftTokens.toLocaleString()} tok`;
          }
          const pct = Math.min(100, (total / budget) * 100);
          textEl.textContent = `コンテキスト: ~${total.toLocaleString()} / ${budget.toLocaleString()} tok (${pct.toFixed(1)}%)`;
          fillEl.style.width = `${pct.toFixed(1)}%`;
          fillEl.className = "context-meter-fill" + (pct >= 80 ? " danger" : pct >= 45 ? " warn" : "");
          if (sparseEl) {
            if (total >= 2048) {
              sparseEl.textContent = "Sparse Active (≥2,048)";
              sparseEl.className = "tag ok";
            } else {
              sparseEl.textContent = "Dense (<2,048)";
              sparseEl.className = "tag";
            }
          }
          if (cacheEl) {
            cacheEl.textContent = "Prompt Cache: " + lastPromptCacheSummary;
          }
        }

        function renderInlineMarkdown(rawLine) {
          let s = escapeHTML(rawLine);
          const codeSpans = [];
          s = s.replace(/`([^`]+)`/g, (_, code) => {
            const token = `\u0000CODE${codeSpans.length}\u0000`;
            codeSpans.push(`<code class="md-inline">${code}</code>`);
            return token;
          });
          s = s.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, (_, label, url) => {
            return `<a href="${url}" target="_blank" rel="noopener noreferrer">${label}</a>`;
          });
          s = s.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
          s = s.replace(/~~([^~]+)~~/g, "<del>$1</del>");
          s = s.replace(/(^|[^\*])\*([^*\n]+)\*(?!\*)/g, "$1<em>$2</em>");
          s = s.replace(/\u0000CODE(\d+)\u0000/g, (_, idx) => codeSpans[Number(idx)] || "");
          return s;
        }

        function renderMarkdownInto(container, markdownText) {
          container.innerHTML = "";
          const text = String(markdownText || "").replace(/\r\n/g, "\n");
          if (!text) return;
          const lines = text.split("\n");
          let i = 0;

          function isTableRow(line) {
            const t = line.trim();
            return t.startsWith("|") && t.endsWith("|") && t.includes("|");
          }
          function isTableSep(line) {
            const t = line.trim();
            return /^\|[\s:|\-]+\|$/.test(t) && t.includes("-");
          }
          function parseTableCells(line) {
            return line.trim().slice(1, -1).split("|").map((c) => c.trim());
          }

          while (i < lines.length) {
            const line = lines[i];
            const trimmed = line.trim();
            if (!trimmed) {
              i++;
              continue;
            }
            // Fenced code block
            const fenceMatch = trimmed.match(/^`{3,}(.*)$/);
            if (fenceMatch) {
              const lang = (fenceMatch[1] || "").trim() || "text";
              i++;
              const codeLines = [];
              while (i < lines.length && !/^`{3,}\s*$/.test(lines[i].trim())) {
                codeLines.push(lines[i]);
                i++;
              }
              if (i < lines.length) i++;
              const rawCode = codeLines.join("\n");
              const block = document.createElement("div");
              block.className = "md-code-block";
              const hdr = document.createElement("div");
              hdr.className = "md-code-header";
              const langSpan = document.createElement("span");
              langSpan.textContent = lang;
              const copyBtn = document.createElement("button");
              copyBtn.type = "button";
              copyBtn.className = "sm";
              copyBtn.textContent = "コピー";
              copyBtn.addEventListener("click", () => copyText(rawCode, "コード"));
              hdr.append(langSpan, copyBtn);
              const pre = document.createElement("pre");
              const codeEl = document.createElement("code");
              codeEl.textContent = rawCode;
              pre.appendChild(codeEl);
              block.append(hdr, pre);
              container.appendChild(block);
              continue;
            }
            // Heading
            const headMatch = trimmed.match(/^(#{1,4})\s+(.+)$/);
            if (headMatch) {
              const lvl = headMatch[1].length;
              const h = document.createElement("h" + lvl);
              h.innerHTML = renderInlineMarkdown(headMatch[2]);
              container.appendChild(h);
              i++;
              continue;
            }
            // Horizontal rule
            if (/^(\-{3,}|\*{3,}|_{3,})$/.test(trimmed)) {
              container.appendChild(document.createElement("hr"));
              i++;
              continue;
            }
            // Table
            if (i + 1 < lines.length && isTableRow(line) && isTableSep(lines[i + 1])) {
              const headers = parseTableCells(line);
              i += 2;
              const rows = [];
              while (i < lines.length && isTableRow(lines[i])) {
                rows.push(parseTableCells(lines[i]));
                i++;
              }
              const wrap = document.createElement("div");
              wrap.className = "md-table-wrap";
              const tbl = document.createElement("table");
              const thead = document.createElement("thead");
              const trH = document.createElement("tr");
              for (const cell of headers) {
                const th = document.createElement("th");
                th.innerHTML = renderInlineMarkdown(cell);
                trH.appendChild(th);
              }
              thead.appendChild(trH);
              const tbody = document.createElement("tbody");
              for (const row of rows) {
                const tr = document.createElement("tr");
                for (let c = 0; c < headers.length; c++) {
                  const td = document.createElement("td");
                  td.innerHTML = renderInlineMarkdown(row[c] || "");
                  tr.appendChild(td);
                }
                tbody.appendChild(tr);
              }
              tbl.append(thead, tbody);
              wrap.appendChild(tbl);
              container.appendChild(wrap);
              continue;
            }
            // Blockquote
            if (trimmed.startsWith(">")) {
              const qLines = [];
              while (i < lines.length && lines[i].trim().startsWith(">")) {
                qLines.push(lines[i].trim().replace(/^>\s?/, ""));
                i++;
              }
              const bq = document.createElement("blockquote");
              bq.innerHTML = qLines.map(renderInlineMarkdown).join("<br/>");
              container.appendChild(bq);
              continue;
            }
            // Unordered list
            if (/^[-*+]\s+/.test(trimmed)) {
              const ul = document.createElement("ul");
              while (i < lines.length && /^[-*+]\s+/.test(lines[i].trim())) {
                const li = document.createElement("li");
                li.innerHTML = renderInlineMarkdown(lines[i].trim().replace(/^[-*+]\s+/, ""));
                ul.appendChild(li);
                i++;
              }
              container.appendChild(ul);
              continue;
            }
            // Ordered list
            if (/^\d+\.\s+/.test(trimmed)) {
              const ol = document.createElement("ol");
              while (i < lines.length && /^\d+\.\s+/.test(lines[i].trim())) {
                const li = document.createElement("li");
                li.innerHTML = renderInlineMarkdown(lines[i].trim().replace(/^\d+\.\s+/, ""));
                ol.appendChild(li);
                i++;
              }
              container.appendChild(ol);
              continue;
            }
            // Paragraph
            const pLines = [];
            while (
              i < lines.length &&
              lines[i].trim() &&
              !/^`{3,}/.test(lines[i].trim()) &&
              !/^#{1,4}\s+/.test(lines[i].trim()) &&
              !/^[-*+]\s+/.test(lines[i].trim()) &&
              !/^\d+\.\s+/.test(lines[i].trim()) &&
              !lines[i].trim().startsWith(">") &&
              !(i + 1 < lines.length && isTableRow(lines[i]) && isTableSep(lines[i + 1]))
            ) {
              pLines.push(lines[i]);
              i++;
            }
            const p = document.createElement("p");
            p.innerHTML = pLines.map(renderInlineMarkdown).join("<br/>");
            container.appendChild(p);
          }
        }

        function renderPendingTextFilesBar() {
          const bar = el("textAttachmentsBar");
          if (!bar) return;
          if (!pendingTextFiles.length) {
            bar.style.display = "none";
            bar.textContent = "";
            updateContextMeter();
            return;
          }
          bar.style.display = "flex";
          bar.textContent = "";
          pendingTextFiles.forEach((item, idx) => {
            const chip = document.createElement("span");
            chip.className = "text-file-chip";
            const name = document.createElement("span");
            name.textContent = item.name;
            const sz = document.createElement("small");
            sz.textContent = fmtSize(item.size);
            const rm = document.createElement("button");
            rm.type = "button";
            rm.className = "image-thumb-remove danger";
            rm.title = "この添付ファイルを削除";
            rm.textContent = "×";
            rm.addEventListener("click", () => {
              pendingTextFiles.splice(idx, 1);
              renderPendingTextFilesBar();
            });
            chip.append(name, sz, rm);
            bar.appendChild(chip);
          });
          updateContextMeter();
        }

        const TEXT_FILE_EXTS = new Set([
          "txt", "md", "markdown", "swift", "py", "js", "ts", "tsx", "jsx", "json",
          "yaml", "yml", "toml", "csv", "log", "c", "cc", "cpp", "h", "hpp", "rs",
          "go", "java", "kt", "rb", "php", "html", "css", "sql", "xml", "sh", "bash", "ps1", "zsh",
        ]);

        async function addTextFiles(fileList) {
          const files = Array.from(fileList || []).filter((f) => {
            if (!f) return false;
            if (f.type && f.type.startsWith("image/")) return false;
            const ext = (f.name.split(".").pop() || "").toLowerCase();
            return TEXT_FILE_EXTS.has(ext) || (f.type && f.type.startsWith("text/"));
          });
          if (!files.length) return;
          for (const file of files) {
            if (pendingTextFiles.length >= 6) {
              showToast("テキストファイルは 1 メッセージあたり最大 6 件まで添付できます");
              break;
            }
            if (file.size > 256 * 1024) {
              showToast(`${file.name} は 256 KB を超えているためスキップしました`);
              continue;
            }
            try {
              const content = await file.text();
              const ext = (file.name.split(".").pop() || "").toLowerCase();
              pendingTextFiles.push({ name: file.name, ext, size: file.size, content });
            } catch (err) {
              showToast((file.name || "ファイル") + ": 読み込みに失敗しました");
            }
          }
          renderPendingTextFilesBar();
        }

        function renderPendingImagesBar() {
          const bar = el("imageAttachmentsBar");
          if (!bar) return;
          if (!pendingImages.length) {
            bar.style.display = "none";
            bar.textContent = "";
            return;
          }
          bar.style.display = "flex";
          bar.textContent = "";
          pendingImages.forEach((item, idx) => {
            const card = document.createElement("div");
            card.className = "image-thumb-card";
            const img = document.createElement("img");
            img.src = item.dataUrl;
            img.alt = item.name;
            const meta = document.createElement("div");
            meta.className = "image-thumb-meta";
            const nameEl = document.createElement("div");
            nameEl.className = "image-thumb-name";
            nameEl.textContent = item.name;
            const dimEl = document.createElement("div");
            dimEl.className = "image-thumb-dim";
            dimEl.textContent = `${item.width}×${item.height}`;
            meta.append(nameEl, dimEl);
            const removeBtn = document.createElement("button");
            removeBtn.type = "button";
            removeBtn.className = "image-thumb-remove danger";
            removeBtn.title = "この添付画像を削除";
            removeBtn.textContent = "×";
            removeBtn.addEventListener("click", () => {
              pendingImages.splice(idx, 1);
              renderPendingImagesBar();
            });
            card.append(img, meta, removeBtn);
            bar.appendChild(card);
          });
        }

        function normalizeImageFileToDataURL(file) {
          return new Promise((resolve, reject) => {
            const reader = new FileReader();
            reader.onerror = () => reject(new Error("画像の読み込みに失敗しました"));
            reader.onload = () => {
              const img = new Image();
              img.onerror = () => reject(new Error("非対応の画像形式です"));
              img.onload = () => {
                const mode = (el("imageResolutionSelect") && el("imageResolutionSelect").value) || "standard";
                const maxEdge = mode === "light" ? 512 : mode === "high" ? 1536 : 1024;
                let w = img.naturalWidth || img.width;
                let h = img.naturalHeight || img.height;
                if (w > maxEdge || h > maxEdge) {
                  const scale = maxEdge / Math.max(w, h);
                  w = Math.max(1, Math.round(w * scale));
                  h = Math.max(1, Math.round(h * scale));
                }
                const canvas = document.createElement("canvas");
                canvas.width = w;
                canvas.height = h;
                const ctx = canvas.getContext("2d");
                ctx.fillStyle = "#ffffff";
                ctx.fillRect(0, 0, w, h);
                ctx.drawImage(img, 0, 0, w, h);
                resolve({
                  name: file.name || "image.png",
                  dataUrl: canvas.toDataURL("image/png"),
                  width: w,
                  height: h,
                });
              };
              img.src = reader.result;
            };
            reader.readAsDataURL(file);
          });
        }

        async function addImageFiles(fileList) {
          const files = Array.from(fileList || []).filter((f) => f && f.type && f.type.startsWith("image/"));
          if (!files.length) return;
          for (const file of files) {
            if (pendingImages.length >= 4) {
              showToast("画像は 1 メッセージあたり最大 4 枚まで添付できます");
              break;
            }
            try {
              const normalized = await normalizeImageFileToDataURL(file);
              pendingImages.push(normalized);
            } catch (err) {
              showToast((file.name || "画像") + ": " + err.message);
            }
          }
          renderPendingImagesBar();
          updateContextMeter();
          if (currentSession && currentSession.status === "ready" && !currentSession.supports_vision) {
            showToast("現在のモデルには mmproj が読み込まれていません（送信前に mmproj-*.gguf 付きモデルを読み込んでください）");
          }
        }

        function formatSessionTime(epochSec) {
          if (!epochSec) return "";
          const d = new Date(epochSec * 1000);
          const m = String(d.getMonth() + 1).padStart(2, "0");
          const day = String(d.getDate()).padStart(2, "0");
          const hh = String(d.getHours()).padStart(2, "0");
          const mm = String(d.getMinutes()).padStart(2, "0");
          return `${m}/${day} ${hh}:${mm}`;
        }

        function updateChatToolbarState() {
          el("chatSessionTitle").textContent = activeChatSessionTitle || "新しいチャット";
          const savedBadge = el("chatSavedBadge");
          savedBadge.style.display = activeChatSessionId ? "inline-block" : "none";
          const hasMessages = historyMessages.length > 0;
          const canRegenerate =
            !activeAbort &&
            historyMessages.some((m) => m.role === "user");
          el("renameSessionBtn").disabled = !activeChatSessionId || !!activeAbort;
          el("regenerateBtn").disabled = !canRegenerate;
          el("exportMdBtn").disabled = !hasMessages || !!activeAbort;
        }

        function renderSessionList() {
          const list = el("sessionList");
          if (!list) return;
          const query = (el("sessionSearchInput") ? el("sessionSearchInput").value : "").trim().toLowerCase();
          const filtered = query
            ? chatSessionsCache.filter((s) =>
                (s.title || "").toLowerCase().includes(query) ||
                (s.preview || "").toLowerCase().includes(query) ||
                (s.model_id || "").toLowerCase().includes(query)
              )
            : chatSessionsCache;
          if (!filtered.length) {
            list.innerHTML = `<div class="session-empty">${query ? "一致する会話がありません" : "保存済みの会話はありません"}</div>`;
            return;
          }
          list.innerHTML = "";
          for (const s of filtered) {
            const item = document.createElement("div");
            item.className = "session-item" + (s.id === activeChatSessionId ? " active" : "") + (s.pinned ? " pinned" : "");
            const pinMark = s.pinned ? "📌 " : "";
            item.innerHTML = `
              <div class="session-item-body">
                <div class="session-item-title">${pinMark}${escapeHTML(s.title)}</div>
                <div class="session-item-meta">${s.message_count} msg · ${escapeHTML(formatSessionTime(s.updated_at))}</div>
              </div>
            `;
            const pinBtn = document.createElement("button");
            pinBtn.type = "button";
            pinBtn.className = "session-pin-btn" + (s.pinned ? " active" : "");
            pinBtn.title = s.pinned ? "ピン留め解除" : "上部にピン留め";
            pinBtn.textContent = "📌";
            pinBtn.addEventListener("click", (e) => {
              e.stopPropagation();
              togglePinChatSession(s.id, !s.pinned);
            });
            const delBtn = document.createElement("button");
            delBtn.type = "button";
            delBtn.className = "session-del-btn danger";
            delBtn.title = "このセッションを削除";
            delBtn.textContent = "×";
            delBtn.addEventListener("click", (e) => {
              e.stopPropagation();
              deleteChatSession(s.id, s.title);
            });
            item.addEventListener("click", () => {
              if (!activeAbort) loadChatSession(s.id);
            });
            item.append(pinBtn, delBtn);
            list.appendChild(item);
          }
        }

        async function togglePinChatSession(id, pinned) {
          if (activeAbort) return;
          try {
            const res = await fetch("/api/sessions/" + encodeURIComponent(id), {
              method: "PUT",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ pinned }),
            });
            if (!res.ok) return;
            if (id === activeChatSessionId) activeChatSessionPinned = pinned;
            await refreshChatSessions();
            showToast(pinned ? "会話を上部にピン留めしました" : "ピン留めを解除しました");
          } catch (_) {}
        }

        if (el("sessionSearchInput")) {
          el("sessionSearchInput").addEventListener("input", renderSessionList);
        }

        async function refreshChatSessions() {
          try {
            const res = await fetch("/api/sessions", { cache: "no-store" });
            if (!res.ok) return;
            chatSessionsCache = await res.json();
            renderSessionList();
          } catch (_) {}
        }

        async function persistCurrentChatSession() {
          if (!historyMessages.length) return;
          const payload = {
            id: activeChatSessionId || "",
            title: activeChatSessionId ? activeChatSessionTitle : "",
            model_id: (currentSession && currentSession.loaded_model_id) || null,
            system_prompt: el("systemPrompt").value || "",
            reasoning_effort: el("reasoningEffort").value || "high",
            pinned: activeChatSessionPinned,
            messages: historyMessages.map((m) => ({
              role: m.role,
              content: m.content || "",
              reasoning_content: m.reasoning_content || null,
              reasoning_duration_sec: typeof m.reasoning_duration_sec === "number" ? m.reasoning_duration_sec : null,
              images: (Array.isArray(m.images) && m.images.length > 0) ? m.images : null,
              created_at: m.created_at || Math.floor(Date.now() / 1000),
            })),
          };
          try {
            const endpoint = activeChatSessionId
              ? "/api/sessions/" + encodeURIComponent(activeChatSessionId)
              : "/api/sessions";
            const method = activeChatSessionId ? "PUT" : "POST";
            const res = await fetch(endpoint, {
              method,
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify(payload),
            });
            if (!res.ok) return;
            const saved = await res.json();
            activeChatSessionId = saved.id;
            activeChatSessionTitle = saved.title;
            updateChatToolbarState();
            await refreshChatSessions();
          } catch (_) {}
        }

        function renderAllHistoryMessages() {
          const box = el("messages");
          box.textContent = "";
          if (!historyMessages.length) {
            renderStandbyIfEmpty();
            updateChatToolbarState();
            updateContextMeter();
            return;
          }
          for (let i = 0; i < historyMessages.length; i++) {
            const m = historyMessages[i];
            const isLast = i === historyMessages.length - 1;
            const ui = appendMessageElement(
              m.role,
              m.content || "",
              m.reasoning_content || "",
              m.images || [],
              m.reasoning_duration_sec
            );
            if (m.role === "assistant") {
              attachAssistantActions(ui, m.content || "", isLast, i);
            } else if (m.role === "user") {
              attachUserActions(ui, i);
            }
          }
          updateChatToolbarState();
          updateContextMeter();
        }

        async function deleteMessageAt(index) {
          if (activeAbort || index < 0 || index >= historyMessages.length) return;
          historyMessages.splice(index, 1);
          renderAllHistoryMessages();
          if (historyMessages.length > 0) {
            await persistCurrentChatSession();
          }
          showToast("メッセージを削除しました");
        }

        function startEditUserMessage(ui, index) {
          if (activeAbort || index < 0 || index >= historyMessages.length) return;
          const orig = historyMessages[index];
          const editBox = document.createElement("div");
          editBox.className = "msg-edit-box";
          const ta = document.createElement("textarea");
          ta.value = orig.content || "";
          const row = document.createElement("div");
          row.className = "msg-edit-actions";
          const cancelBtn = document.createElement("button");
          cancelBtn.type = "button";
          cancelBtn.className = "sm";
          cancelBtn.textContent = "キャンセル";
          cancelBtn.addEventListener("click", () => renderAllHistoryMessages());
          const saveBtn = document.createElement("button");
          saveBtn.type = "button";
          saveBtn.className = "sm primary";
          saveBtn.textContent = "保存して再生成";
          saveBtn.addEventListener("click", async () => {
            const updatedText = ta.value.trim();
            if (!updatedText && !(orig.images && orig.images.length)) return;
            historyMessages[index] = {
              ...orig,
              content: updatedText,
            };
            historyMessages.splice(index + 1);
            renderAllHistoryMessages();
            await runAssistantCompletion();
          });
          row.append(cancelBtn, saveBtn);
          editBox.append(ta, row);
          ui.contentDiv.innerHTML = "";
          ui.contentDiv.appendChild(editBox);
          if (ui.actionsBox) ui.actionsBox.style.display = "none";
          ta.focus();
        }

        function attachUserActions(ui, index) {
          if (!ui || !ui.actionsBox) return;
          ui.actionsBox.innerHTML = "";
          const editBtn = document.createElement("button");
          editBtn.type = "button";
          editBtn.className = "sm";
          editBtn.textContent = "編集して再送信";
          editBtn.disabled = !!activeAbort;
          editBtn.addEventListener("click", () => startEditUserMessage(ui, index));
          const delBtn = document.createElement("button");
          delBtn.type = "button";
          delBtn.className = "sm danger";
          delBtn.textContent = "削除";
          delBtn.disabled = !!activeAbort;
          delBtn.addEventListener("click", () => deleteMessageAt(index));
          ui.actionsBox.append(editBtn, delBtn);
          ui.actionsBox.style.display = "flex";
        }

        async function loadChatSession(id) {
          try {
            const res = await fetch("/api/sessions/" + encodeURIComponent(id), { cache: "no-store" });
            if (!res.ok) return;
            const record = await res.json();
            activeChatSessionId = record.id;
            activeChatSessionTitle = record.title || "新しいチャット";
            activeChatSessionPinned = Boolean(record.pinned);
            if (typeof record.system_prompt === "string") {
              el("systemPrompt").value = record.system_prompt;
            }
            if (record.reasoning_effort) {
              el("reasoningEffort").value = record.reasoning_effort;
            }
            historyMessages.length = 0;
            for (const m of record.messages || []) {
              historyMessages.push({
                role: m.role,
                content: m.content || "",
                reasoning_content: m.reasoning_content || undefined,
                reasoning_duration_sec: typeof m.reasoning_duration_sec === "number" ? m.reasoning_duration_sec : undefined,
                images: (Array.isArray(m.images) && m.images.length > 0) ? m.images : undefined,
                created_at: m.created_at,
              });
            }
            renderAllHistoryMessages();
            renderSessionList();
          } catch (err) {
            showToast("セッション読み込みに失敗しました: " + err.message);
          }
        }

        function startNewChatSession() {
          if (activeAbort) return;
          activeChatSessionId = null;
          activeChatSessionTitle = "新しいチャット";
          activeChatSessionPinned = false;
          historyMessages.length = 0;
          pendingImages = [];
          pendingTextFiles = [];
          renderPendingImagesBar();
          renderPendingTextFilesBar();
          el("messages").textContent = "";
          renderStandbyIfEmpty();
          renderSessionList();
          updateChatToolbarState();
          updateContextMeter();
        }

        async function renameCurrentChatSession() {
          if (!activeChatSessionId || activeAbort) return;
          const next = prompt("セッションタイトルを入力してください", activeChatSessionTitle);
          if (next == null) return;
          const trimmed = next.trim();
          if (!trimmed) return;
          try {
            const res = await fetch("/api/sessions/" + encodeURIComponent(activeChatSessionId), {
              method: "PUT",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ title: trimmed }),
            });
            if (!res.ok) return;
            const updated = await res.json();
            activeChatSessionTitle = updated.title;
            updateChatToolbarState();
            await refreshChatSessions();
            showToast("セッション名を変更しました");
          } catch (_) {}
        }

        async function deleteChatSession(id, title) {
          if (activeAbort) return;
          if (!confirm(`会話セッション「${title}」を削除しますか？`)) return;
          try {
            const res = await fetch("/api/sessions/" + encodeURIComponent(id), { method: "DELETE" });
            if (!res.ok) return;
            if (id === activeChatSessionId) {
              startNewChatSession();
            }
            await refreshChatSessions();
            showToast("セッションを削除しました");
          } catch (_) {}
        }

        async function exportCurrentSessionMarkdown() {
          if (!historyMessages.length) return;
          if (activeChatSessionId) {
            try {
              const res = await fetch(
                "/api/sessions/" + encodeURIComponent(activeChatSessionId) + "/export",
                { cache: "no-store" }
              );
              if (!res.ok) throw new Error("HTTP " + res.status);
              const md = await res.text();
              const cd = res.headers.get("content-disposition") || "";
              const m = cd.match(/filename="([^"]+)"/);
              const filename = (m && m[1]) || `amatsubame-chat-${formatExportStamp()}.md`;
              const blob = new Blob([md], { type: "text/markdown; charset=utf-8" });
              await saveExportBlob(blob, filename, [
                { description: "Markdown ファイル", accept: { "text/markdown": [".md"] } },
              ]);
            } catch (err) {
              showToast("Markdown の出力に失敗しました（サーバー起動状態を確認してください）: " + err.message);
            }
            return;
          }
          const lines = ["# " + (activeChatSessionTitle || "amatsubame Chat"), ""];
          for (const m of historyMessages) {
            lines.push("## " + (m.role === "user" ? "User" : "Assistant"), "");
            if (m.reasoning_content) {
              lines.push("<details><summary>思考プロセス</summary>", "", m.reasoning_content, "", "</details>", "");
            }
            lines.push(m.content || "", "");
          }
          const blob = new Blob([lines.join("\n")], { type: "text/markdown; charset=utf-8" });
          await saveExportBlob(blob, `amatsubame-chat-${formatExportStamp()}.md`, [
            { description: "Markdown ファイル", accept: { "text/markdown": [".md"] } },
          ]);
        }

        function attachAssistantActions(ui, contentText, allowRegenerate, index) {
          if (!ui || !ui.actionsBox) return;
          ui.actionsBox.innerHTML = "";
          const copyBtn = document.createElement("button");
          copyBtn.type = "button";
          copyBtn.className = "sm";
          copyBtn.textContent = "コピー";
          copyBtn.addEventListener("click", () => copyText(contentText, "応答テキスト"));
          ui.actionsBox.appendChild(copyBtn);
          if (allowRegenerate) {
            const regenBtn = document.createElement("button");
            regenBtn.type = "button";
            regenBtn.className = "sm";
            regenBtn.textContent = "再生成";
            regenBtn.addEventListener("click", () => regenerateLastResponse());
            ui.actionsBox.appendChild(regenBtn);
          }
          if (typeof index === "number") {
            const delBtn = document.createElement("button");
            delBtn.type = "button";
            delBtn.className = "sm danger";
            delBtn.textContent = "削除";
            delBtn.addEventListener("click", () => deleteMessageAt(index));
            ui.actionsBox.appendChild(delBtn);
          }
          ui.actionsBox.style.display = "flex";
        }

        function formatReasoningSummaryLabel(durationSec) {
          if (typeof durationSec === "number" && Number.isFinite(durationSec) && durationSec > 0) {
            return `思考プロセス (${durationSec.toFixed(1)} 秒)`;
          }
          return "思考プロセス (reasoning_content)";
        }

        function appendMessageElement(role, initialText, initialReasoning, initialImages, reasoningDurationSec) {
          const box = el("messages");
          const standby = box.querySelector(".standby-card");
          if (standby) standby.remove();

          const wrap = document.createElement("div");
          wrap.className = "msg " + role;
          const roleLabel = document.createElement("div");
          roleLabel.className = "msg-role";
          roleLabel.textContent = role === "user" ? "User" : `Assistant (${(currentSession && currentSession.loaded_model_id) || "model"})`;
          wrap.appendChild(roleLabel);

          if (Array.isArray(initialImages) && initialImages.length > 0) {
            const imgGrid = document.createElement("div");
            imgGrid.className = "msg-images";
            for (const url of initialImages) {
              const img = document.createElement("img");
              img.src = url;
              img.alt = "添付画像";
              img.title = "クリックで拡大表示";
              img.addEventListener("click", () => openImageLightbox(url, "添付画像"));
              imgGrid.appendChild(img);
            }
            wrap.appendChild(imgGrid);
          }

          let phaseStatusBox = null;
          let phaseStatusText = null;
          let reasoningBody = null;
          let reasoningBox = null;
          let reasoningSummary = null;
          let toolCallsBox = null;
          let actionsBox = null;
          if (role === "assistant") {
            phaseStatusBox = document.createElement("div");
            phaseStatusBox.className = "msg-phase-status";
            phaseStatusBox.style.display = "none";
            const spinner = document.createElement("span");
            spinner.className = "phase-spinner";
            phaseStatusText = document.createElement("span");
            phaseStatusBox.append(spinner, phaseStatusText);
            wrap.appendChild(phaseStatusBox);

            reasoningBox = document.createElement("details");
            reasoningBox.className = "reasoning";
            reasoningBox.style.display = initialReasoning ? "block" : "none";
            reasoningSummary = document.createElement("summary");
            reasoningSummary.textContent = formatReasoningSummaryLabel(reasoningDurationSec);
            reasoningBody = document.createElement("div");
            reasoningBody.className = "reasoning-body";
            reasoningBody.textContent = initialReasoning || "";
            reasoningBox.appendChild(reasoningSummary);
            reasoningBox.appendChild(reasoningBody);
            wrap.appendChild(reasoningBox);

            toolCallsBox = document.createElement("div");
            wrap.appendChild(toolCallsBox);
          }

          const contentDiv = document.createElement("div");
          if (role === "assistant") {
            contentDiv.className = "md-body";
            if (initialText) renderMarkdownInto(contentDiv, initialText);
          } else {
            contentDiv.textContent = initialText || "";
          }
          wrap.appendChild(contentDiv);

          actionsBox = document.createElement("div");
          actionsBox.className = "msg-actions";
          actionsBox.style.display = "none";
          wrap.appendChild(actionsBox);

          box.appendChild(wrap);
          box.scrollTop = box.scrollHeight;
          return {
            wrap,
            contentDiv,
            phaseStatusBox,
            phaseStatusText,
            reasoningBox,
            reasoningSummary,
            reasoningBody,
            toolCallsBox,
            actionsBox,
          };
        }

        async function runAssistantCompletion() {
          if (activeAbort) return;
          if (currentSession && currentSession.status !== "ready") {
            showToast("先にモデルを読み込んでください");
            switchTab("models");
            return;
          }

          const ui = appendMessageElement("assistant", "", "");
          const hasVisionInput = historyMessages.some(
            (m) => Array.isArray(m.images) && m.images.length > 0
          );
          if (ui.phaseStatusBox && ui.phaseStatusText) {
            ui.phaseStatusBox.style.display = "inline-flex";
            ui.phaseStatusText.textContent = hasVisionInput
              ? "画像を解析中 (Vision)..."
              : "プロンプトを処理中 (Prefill)...";
          }
          const payloadMessages = [];
          const sys = el("systemPrompt").value.trim();
          if (sys) payloadMessages.push({ role: "system", content: sys });
          for (const m of historyMessages) {
            if (Array.isArray(m.images) && m.images.length > 0) {
              const parts = m.images.map((url) => ({ type: "image_url", image_url: { url } }));
              if (m.content) parts.push({ type: "text", text: m.content });
              payloadMessages.push({
                role: m.role,
                content: parts,
              });
            } else {
              payloadMessages.push({
                role: m.role,
                content: m.content,
                reasoning_content: m.reasoning_content || undefined,
              });
            }
          }

          activeAbort = new AbortController();
          el("sendBtn").disabled = true;
          el("stopBtn").disabled = false;
          updateChatToolbarState();

          let fullContent = "";
          let fullReasoning = "";
          let reasoningStartedAt = null;
          let reasoningDurationSec = null;

          try {
            const sampling = readSamplingFromForm();
            const res = await fetch("/v1/chat/completions", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              signal: activeAbort.signal,
              body: JSON.stringify({
                model: (currentSession && currentSession.loaded_model_id) || "qwen4",
                messages: payloadMessages,
                stream: true,
                max_tokens: sampling.max_tokens,
                temperature: sampling.temperature,
                top_p: sampling.top_p,
                top_k: sampling.top_k,
                min_p: sampling.min_p,
                presence_penalty: sampling.presence_penalty,
                frequency_penalty: sampling.frequency_penalty,
                repetition_penalty: sampling.repetition_penalty,
                reasoning_effort: sampling.reasoning_effort,
              }),
            });

            if (!res.ok) {
              let msg = "HTTP " + res.status;
              try {
                const errData = await res.json();
                if (errData.error && errData.error.message) msg = errData.error.message;
              } catch (_) {}
              ui.contentDiv.textContent = "Error: " + msg;
              return;
            }

            const reader = res.body.getReader();
            const decoder = new TextDecoder("utf-8");
            let buffer = "";

            while (true) {
              const { value, done } = await reader.read();
              if (done) break;
              buffer += decoder.decode(value, { stream: true });
              const frames = buffer.split("\n\n");
              buffer = frames.pop() || "";

              for (const frame of frames) {
                for (const line of frame.split("\n")) {
                  if (!line.startsWith("data: ")) continue;
                  const data = line.slice(6).trim();
                  if (data === "[DONE]") continue;
                  const parsed = JSON.parse(data);
                  const delta = parsed.choices && parsed.choices[0] && parsed.choices[0].delta;
                  if (!delta) continue;
                  if (delta.reasoning_content) {
                    if (reasoningStartedAt == null) reasoningStartedAt = performance.now();
                    reasoningDurationSec = (performance.now() - reasoningStartedAt) / 1000.0;
                    if (ui.phaseStatusText) {
                      ui.phaseStatusText.textContent = `思考中 (${reasoningDurationSec.toFixed(1)} 秒)...`;
                    }
                    if (ui.reasoningSummary) {
                      ui.reasoningSummary.textContent = formatReasoningSummaryLabel(reasoningDurationSec);
                    }
                    fullReasoning += delta.reasoning_content;
                    ui.reasoningBox.style.display = "block";
                    ui.reasoningBody.textContent = fullReasoning;
                  }
                  if (delta.tool_calls && ui.toolCallsBox) {
                    if (ui.phaseStatusBox) ui.phaseStatusBox.style.display = "none";
                    for (const tc of delta.tool_calls) {
                      const card = document.createElement("div");
                      card.className = "tool-call-box";
                      card.innerHTML = `<div class="tool-call-title">tool_call: ${escapeHTML(tc.function && tc.function.name)}</div><div>${escapeHTML(tc.function && tc.function.arguments)}</div>`;
                      ui.toolCallsBox.appendChild(card);
                    }
                  }
                  if (delta.content) {
                    if (ui.phaseStatusBox) ui.phaseStatusBox.style.display = "none";
                    fullContent += delta.content;
                    renderMarkdownInto(ui.contentDiv, fullContent);
                  }
                  el("messages").scrollTop = el("messages").scrollHeight;
                }
              }
            }
            historyMessages.push({
              role: "assistant",
              content: fullContent,
              reasoning_content: fullReasoning || undefined,
              reasoning_duration_sec: reasoningDurationSec != null ? Number(reasoningDurationSec.toFixed(2)) : undefined,
              created_at: Math.floor(Date.now() / 1000),
            });
            renderAllHistoryMessages();
            await persistCurrentChatSession();
          } catch (err) {
            if (err.name === "AbortError") {
              const stoppedText = fullContent ? fullContent + "\n[stopped]" : "[stopped]";
              renderMarkdownInto(ui.contentDiv, stoppedText);
              if (fullContent || fullReasoning) {
                historyMessages.push({
                  role: "assistant",
                  content: stoppedText,
                  reasoning_content: fullReasoning || undefined,
                  reasoning_duration_sec: reasoningDurationSec != null ? Number(reasoningDurationSec.toFixed(2)) : undefined,
                  created_at: Math.floor(Date.now() / 1000),
                });
                renderAllHistoryMessages();
                await persistCurrentChatSession();
              }
            } else {
              ui.contentDiv.textContent = "Error: " + err.message;
            }
          } finally {
            if (ui.phaseStatusBox) ui.phaseStatusBox.style.display = "none";
            activeAbort = null;
            el("sendBtn").disabled = false;
            el("stopBtn").disabled = true;
            updateChatToolbarState();
            refreshStatusAndMetrics();
          }
        }

        async function sendChat(text) {
          const trimmed = text.trim();
          if ((!trimmed && pendingImages.length === 0 && pendingTextFiles.length === 0) || activeAbort) return;

          if (currentSession && currentSession.status !== "ready") {
            showToast("先にモデルを読み込んでください");
            switchTab("models");
            return;
          }

          const attachedURLs = pendingImages.map((item) => item.dataUrl);
          const attachedTexts = pendingTextFiles.map((f) => {
            const lang = f.ext || "text";
            return `### 添付ファイル: ${f.name}\n\`\`\`${lang}\n${f.content}\n\`\`\``;
          });
          pendingImages = [];
          pendingTextFiles = [];
          renderPendingImagesBar();
          renderPendingTextFilesBar();

          const composedContent = attachedTexts.length > 0
            ? attachedTexts.join("\n\n") + (trimmed ? "\n\n" + trimmed : "")
            : trimmed;

          historyMessages.push({
            role: "user",
            content: composedContent,
            images: attachedURLs.length > 0 ? attachedURLs : undefined,
            created_at: Math.floor(Date.now() / 1000),
          });
          renderAllHistoryMessages();
          await runAssistantCompletion();
        }

        async function regenerateLastResponse() {
          if (activeAbort || !historyMessages.length) return;
          while (historyMessages.length > 0 && historyMessages[historyMessages.length - 1].role === "assistant") {
            historyMessages.pop();
          }
          if (!historyMessages.length || historyMessages[historyMessages.length - 1].role !== "user") {
            showToast("再生成対象のユーザーメッセージがありません");
            updateChatToolbarState();
            return;
          }
          renderAllHistoryMessages();
          await runAssistantCompletion();
        }

        el("newSessionBtn").addEventListener("click", startNewChatSession);
        el("renameSessionBtn").addEventListener("click", renameCurrentChatSession);
        el("regenerateBtn").addEventListener("click", regenerateLastResponse);
        el("exportMdBtn").addEventListener("click", exportCurrentSessionMarkdown);

        el("chatForm").addEventListener("submit", (e) => {
          e.preventDefault();
          const input = el("prompt");
          const val = input.value;
          input.value = "";
          sendChat(val);
        });

        el("attachImageBtn").addEventListener("click", () => {
          el("imageFileInput").click();
        });
        el("imageFileInput").addEventListener("change", (e) => {
          addImageFiles(e.target.files);
          e.target.value = "";
        });
        if (el("attachTextFileBtn") && el("textFileInput")) {
          el("attachTextFileBtn").addEventListener("click", () => {
            el("textFileInput").click();
          });
          el("textFileInput").addEventListener("change", (e) => {
            addTextFiles(e.target.files);
            e.target.value = "";
          });
        }
        el("prompt").addEventListener("input", updateContextMeter);
        el("systemPrompt").addEventListener("input", updateContextMeter);
        if (el("imageResolutionSelect")) {
          el("imageResolutionSelect").addEventListener("change", () => {
            updateContextMeter();
            if (currentSettings) saveSettings(false);
            const label = el("imageResolutionSelect").selectedOptions[0]?.textContent || "";
            showToast("画像リサイズ解像度を変更しました: " + label);
          });
        }
        el("prompt").addEventListener("paste", (e) => {
          const items = e.clipboardData && e.clipboardData.items;
          if (!items) return;
          const files = [];
          for (const item of items) {
            if (item.type && item.type.startsWith("image/")) {
              const f = item.getAsFile();
              if (f) files.push(f);
            }
          }
          if (files.length > 0) {
            e.preventDefault();
            addImageFiles(files);
          }
        });
        const chatPaneEl = document.querySelector(".chat-pane");
        if (chatPaneEl) {
          chatPaneEl.addEventListener("dragover", (e) => {
            e.preventDefault();
            chatPaneEl.classList.add("drag-over");
          });
          chatPaneEl.addEventListener("dragleave", (e) => {
            if (!chatPaneEl.contains(e.relatedTarget)) {
              chatPaneEl.classList.remove("drag-over");
            }
          });
          chatPaneEl.addEventListener("drop", (e) => {
            e.preventDefault();
            chatPaneEl.classList.remove("drag-over");
            if (e.dataTransfer && e.dataTransfer.files) {
              addImageFiles(e.dataTransfer.files);
              addTextFiles(e.dataTransfer.files);
            }
          });
        }

        let sendShortcutMode = "ctrl_enter";

        function normalizeSendShortcut(mode) {
          return (mode === "shift_enter" || mode === "enter" || mode === "ctrl_enter")
            ? mode
            : "ctrl_enter";
        }

        function applySendShortcut(mode, persist) {
          sendShortcutMode = normalizeSendShortcut(mode);
          const sel = el("sendShortcutSelect");
          if (sel) sel.value = sendShortcutMode;
          document.querySelectorAll(".shortcut-choice").forEach((b) => {
            b.classList.toggle("active", b.dataset.shortcutChoice === sendShortcutMode);
          });
          const promptEl = el("prompt");
          if (promptEl) {
            if (sendShortcutMode === "shift_enter") {
              promptEl.placeholder = "メッセージを入力（Shift+Enter で送信 / Enter で改行）";
            } else if (sendShortcutMode === "enter") {
              promptEl.placeholder = "メッセージを入力（Enter で送信 / Shift+Enter で改行）";
            } else {
              promptEl.placeholder = "メッセージを入力（Ctrl+Enter / Cmd+Enter で送信）";
            }
          }
          try { localStorage.setItem("amatsubame-send-shortcut", sendShortcutMode); } catch (_) {}
          if (persist && currentSettings) {
            saveSettings(false);
          }
        }

        (function initSendShortcut() {
          let saved = null;
          try { saved = localStorage.getItem("amatsubame-send-shortcut"); } catch (_) {}
          applySendShortcut(saved || "ctrl_enter", false);
        })();

        el("sendShortcutSelect").addEventListener("change", (e) => {
          applySendShortcut(e.target.value, true);
          const label =
            sendShortcutMode === "shift_enter" ? "Shift+Enter"
            : sendShortcutMode === "enter" ? "Enter"
            : "Ctrl+Enter";
          showToast(`送信ショートカットを ${label} に変更しました`);
        });

        document.querySelectorAll(".shortcut-choice").forEach((btn) => {
          btn.addEventListener("click", () => {
            applySendShortcut(btn.dataset.shortcutChoice, true);
            const label =
              sendShortcutMode === "shift_enter" ? "Shift+Enter"
              : sendShortcutMode === "enter" ? "Enter"
              : "Ctrl+Enter";
            showToast(`送信ショートカットを ${label} に変更しました`);
          });
        });

        el("prompt").addEventListener("keydown", (e) => {
          if (e.isComposing || e.keyCode === 229) return;
          if (e.key !== "Enter") return;
          const shouldSubmit =
            sendShortcutMode === "shift_enter"
              ? (e.shiftKey || e.ctrlKey || e.metaKey)
              : sendShortcutMode === "enter"
                ? (!e.shiftKey && !e.altKey)
                : (e.ctrlKey || e.metaKey);
          if (shouldSubmit) {
            e.preventDefault();
            el("chatForm").requestSubmit();
          }
        });

        el("stopBtn").addEventListener("click", () => {
          if (activeAbort) activeAbort.abort();
        });

        el("clearBtn").addEventListener("click", () => {
          startNewChatSession();
        });

        // MARK: - Real-Time Performance Monitor (SVG Charts + Hardware Telemetry)

        let monitorTimer = null;
        let monitorIntervalMs = 1000;

        function renderSVGChart(svgId, history, seriesConfigs, fixedMaxY) {
          const svg = el(svgId);
          if (!svg) return;
          const W = 480;
          const H = 165;
          const padL = 42;
          const padR = 10;
          const padT = 12;
          const padB = 20;
          const plotW = W - padL - padR;
          const plotH = H - padT - padB;

          let maxVal = fixedMaxY || 1;
          if (!fixedMaxY) {
            let observed = 0;
            for (const s of seriesConfigs) {
              for (const pt of history) {
                const v = s.get(pt);
                if (typeof v === "number" && Number.isFinite(v) && v > observed) {
                  observed = v;
                }
              }
            }
            maxVal = observed > 0 ? observed * 1.18 : 10;
          }

          const cssVars = getComputedStyle(document.documentElement);
          const gridLineColor = cssVars.getPropertyValue("--grid-line").trim() || "#1f2a3d";
          const gridTextColor = cssVars.getPropertyValue("--grid-text").trim() || "#6f829e";

          let parts = [];
          // 横グリッド線（4分割）
          for (let i = 0; i <= 4; i++) {
            const frac = i / 4;
            const y = padT + plotH * (1 - frac);
            const label = (maxVal * frac);
            const labelTxt = label >= 100 ? label.toFixed(0) : label.toFixed(1);
            parts.push(`<line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="${gridLineColor}" stroke-width="1"/>`);
            parts.push(`<text x="${padL - 5}" y="${(y + 3).toFixed(1)}" text-anchor="end" fill="${gridTextColor}" font-size="10" font-family="ui-monospace,monospace">${labelTxt}</text>`);
          }

          const n = history.length;
          if (n === 0) {
            parts.push(`<text x="${W / 2}" y="${H / 2}" text-anchor="middle" fill="${gridTextColor}" font-size="12">サンプリング中...</text>`);
            svg.innerHTML = parts.join("");
            return;
          }

          const xFor = (idx) => {
            if (n <= 1) return padL + plotW;
            return padL + (idx / (n - 1)) * plotW;
          };
          const yFor = (val) => {
            const clamped = Math.max(0, Math.min(maxVal, val));
            return padT + plotH * (1 - clamped / maxVal);
          };

          for (const s of seriesConfigs) {
            const coords = [];
            for (let i = 0; i < n; i++) {
              const raw = s.get(history[i]);
              if (typeof raw === "number" && Number.isFinite(raw)) {
                const scaled = s.scale ? raw * s.scale : raw;
                coords.push([xFor(i), yFor(scaled)]);
              }
            }
            if (coords.length === 0) continue;
            const linePts = coords.map((p) => `${p[0].toFixed(1)},${p[1].toFixed(1)}`).join(" ");
            if (s.fill && coords.length >= 2) {
              const firstX = coords[0][0].toFixed(1);
              const lastX = coords[coords.length - 1][0].toFixed(1);
              const baseY = (padT + plotH).toFixed(1);
              parts.push(`<polygon points="${firstX},${baseY} ${linePts} ${lastX},${baseY}" fill="${s.fill}"/>`);
            }
            parts.push(`<polyline fill="none" stroke="${s.color}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round" points="${linePts}"/>`);
            const last = coords[coords.length - 1];
            parts.push(`<circle cx="${last[0].toFixed(1)}" cy="${last[1].toFixed(1)}" r="3.2" fill="${s.color}"/>`);
          }

          // 下端タイムレンジ表示
          if (n >= 2) {
            const spanSec = Math.max(1, history[n - 1].t - history[0].t);
            parts.push(`<text x="${padL}" y="${H - 4}" fill="${gridTextColor}" font-size="10" font-family="ui-monospace,monospace">-${spanSec}s</text>`);
            parts.push(`<text x="${W - padR}" y="${H - 4}" text-anchor="end" fill="${gridTextColor}" font-size="10" font-family="ui-monospace,monospace">now</text>`);
          }

          svg.innerHTML = parts.join("");
        }

        const formatReading = (value, unit, digits = 0) =>
          Number.isFinite(value) ? value.toFixed(digits) + unit : "--";
        const vramPercent = g => g?.vram_total_bytes > 0 && g.vram_used_bytes != null
          ? 100 * g.vram_used_bytes / g.vram_total_bytes : null;
        const powerPercent = g => g?.power_limit_watts > 0 && g.power_watts != null
          ? 100 * g.power_watts / g.power_limit_watts : null;
        el("monGpuSelect").addEventListener("change", () => {
          if (lastMonitorData) renderMonitorDashboard(lastMonitorData);
        });

        function renderMonitorDashboard(data) {
          const m = data.metrics || {};
          const hw = data.hardware || {};
          const hist = data.history || [];

          // 1. Phase & totals bar
          const phasePill = el("monPhasePill");
          phasePill.className = "pill";
          if (m.current_phase === "decode") {
            phasePill.classList.add("ok");
            el("monPhaseText").textContent = "生成中 (DECODE)";
          } else if (m.current_phase === "prefill") {
            phasePill.classList.add("warn");
            el("monPhaseText").textContent = "プロンプト処理中 (PREFILL)";
          } else {
            el("monPhaseText").textContent = "待機中 (IDLE)";
          }
          el("monActiveTokText").textContent = m.is_generating
            ? `${m.active_prompt_tokens || 0} in → ${m.active_generated_tokens || 0} out`
            : "0 tok";
          el("monTotalsPill").textContent =
            `${m.total_requests || 0} req · ${m.total_prompt_tokens || 0} in / ${m.total_completion_tokens || 0} out`;

          // 2. KPI Cards
          const liveDecode = m.is_generating
            ? (m.live_decode_tokens_per_sec || 0)
            : (m.last_decode_tokens_per_sec || 0);
          el("monDecodeState").textContent = m.is_generating ? "LIVE" : "LAST";
          el("monDecodeTPS").textContent = liveDecode.toFixed(2) + " tok/s";
          el("monDecodeSub").textContent =
            `Peak: ${(m.peak_decode_tokens_per_sec || 0).toFixed(2)} tok/s · 累計 ${m.total_completion_tokens || 0} tok`;

          const prefillTPS = m.last_prefill_tokens_per_sec || 0;
          el("monPrefillTPS").textContent = prefillTPS.toFixed(1) + " tok/s";
          el("monPrefillSub").textContent =
            `TTFT: ${(m.last_ttft_ms || 0).toFixed(1)} ms · 累計 ${m.total_prompt_tokens || 0} prompt tok`;

          const devices = hw.gpus || (hw.gpu ? [{ index: 0, ...hw.gpu }] : []);
          const selector = el("monGpuSelect");
          const ids = devices.map(g => String(g.index));
          if (selector.dataset.ids !== ids.join(",")) {
            const previous = selector.value;
            selector.replaceChildren(...ids.map(id => new Option("GPU " + id, id)));
            selector.dataset.ids = ids.join(",");
            if (ids.includes(previous)) selector.value = previous;
            else if (devices.length) {
              selector.value = String(devices.reduce((a, b) =>
                (b.vram_used_bytes ?? 0) > (a.vram_used_bytes ?? 0) ? b : a).index);
            }
          }
          selector.disabled = devices.length < 2;
          const gpu = devices.find(g => String(g.index) === selector.value);
          el("monDevices").innerHTML = devices.map(g => {
            const pct = vramPercent(g);
            const used = g.vram_used_bytes == null ? "--" : fmtSize(g.vram_used_bytes);
            const total = g.vram_total_bytes == null ? "--" : fmtSize(g.vram_total_bytes);
            return `<section class="kpi-card">
              <div class="gpu-heading"><strong>GPU ${g.index}</strong> ${escapeHTML(g.name)}</div>
              <div class="gpu-readings">
                <div>使用率<b>${formatReading(g.utilization_percent, " %")}</b></div>
                <div>消費電力<b>${formatReading(g.power_watts, " W", 1)}</b></div>
                <div>温度<b>${formatReading(g.temperature_c, " °C")}</b></div>
              </div>
              <div class="kpi-head"><span>VRAM　${used} / ${total}</span><span>${formatReading(pct, "%")}</span></div>
              <div class="progress-track"><div class="progress-fill" style="width:${Math.min(100, pct ?? 0)}%"></div></div>
            </section>`;
          }).join("") || '<div class="kpi-sub">nvidia-smi から GPU 情報を取得できません。</div>';

          const count = m.offload?.cpu_fallbacks;
          const rate = count == null ? null : hist.at(-1)?.cpu_fallbacks_per_sec;
          el("monFallbackRate").textContent = formatReading(rate, " 回/秒", 1);
          el("monFallbackRate").classList.toggle("warn", rate > 0);
          el("monFallbackTotal").textContent = count == null ? "オフロード統計なし" : `累計 ${count.toLocaleString()} 回`;

          el("monCpuCores").textContent = `${hw.cpu_core_count || 0} threads`;
          el("monCpuUtil").textContent = hw.cpu_usage_percent != null
            ? hw.cpu_usage_percent.toFixed(1) + " %"
            : "-- %";
          const rUsed = hw.ram_used_bytes || 0;
          const rTot = hw.ram_total_bytes || 1;
          const rPct = hw.ram_used_bytes != null ? Math.min(100, (rUsed / rTot) * 100) : 0;
          el("monRamBar").style.width = rPct.toFixed(1) + "%";
          const rssBytes = hw.process_rss_bytes || m.host_rss_bytes || 0;
          el("monRamSub").textContent =
            `RAM ${hw.ram_used_bytes != null ? fmtSize(rUsed) : "--"} / ${fmtSize(rTot)} · Process RSS ${rssBytes ? fmtSize(rssBytes) : "--"}`;

          if (m.offload) {
            const hitPct = (m.offload.hit_rate || 0) * 100;
            el("monSlabsCount").textContent = `${m.offload.slab_capacity} slabs`;
            el("monCacheHit").textContent = hitPct.toFixed(1) + " %";
            el("monCacheBar").style.width = Math.min(100, hitPct).toFixed(1) + "%";
            el("monCacheSub").textContent =
              `hit ${m.offload.cache_hits} / miss ${m.offload.cache_misses}`;
          } else {
            el("monSlabsCount").textContent = m.model ? "Resident" : "Standby";
            el("monCacheHit").textContent = m.model ? "100 %" : "-- %";
            el("monCacheBar").style.width = m.model ? "100%" : "0%";
            el("monCacheSub").textContent = m.model ? "全エキスパート常駐" : "モデル未読み込み";
          }

          const dmaMBs = data.dma_mb_per_sec || 0;
          const totalDMA = (m.offload && m.offload.bytes_transferred_to_vram) || 0;
          el("monKvPrec").textContent = (m.kv_precision || "f32").toUpperCase();
          el("monDmaRate").textContent = dmaMBs.toFixed(1) + " MB/s";
          el("monDmaSub").textContent =
            `累計 DMA: ${fmtMiB(totalDMA)} · KV: ${fmtMiB(m.last_kv_cache_bytes || 0)}`;

          // 3. Legend & SVG Time-Series Charts
          el("legDecode").textContent = liveDecode.toFixed(2);
          el("legPrefill").textContent = prefillTPS.toFixed(1);
          el("legGpuUtil").textContent = formatReading(gpu?.utilization_percent, "%");
          el("legGpuVram").textContent = formatReading(vramPercent(gpu), "%");
          el("legGpuPower").textContent = formatReading(powerPercent(gpu), "%");
          el("legCpuUtil").textContent = hw.cpu_usage_percent != null ? hw.cpu_usage_percent.toFixed(1) + "%" : "--";
          el("legCacheHit").textContent = m.offload ? ((m.offload.hit_rate || 0) * 100).toFixed(1) + "%" : "--";
          el("legDma").textContent = dmaMBs.toFixed(1);
          el("legRss").textContent = rssBytes ? (rssBytes / (1024 * 1024 * 1024)).toFixed(2) : "--";

          renderSVGChart("chartThroughput", hist, [
            { color: "#34d399", fill: "rgba(52, 211, 153, 0.12)", get: (p) => p.prefill_tps },
            { color: "#38bdf8", fill: "rgba(56, 189, 248, 0.18)", get: (p) => p.decode_tps },
          ]);

          const samples = hist.map(p => ({ t: p.t, ...p.gpus?.find(g => g.index === gpu?.index) }));
          renderSVGChart("chartGPU", samples, [
            { color: "#38bdf8", fill: "rgba(56, 189, 248, 0.16)", get: g => g.utilization_percent },
            { color: "#fbbf24", fill: null, get: vramPercent },
            { color: "#a78bfa", fill: null, get: powerPercent },
          ], 100);

          renderSVGChart("chartHybrid", hist, [
            { color: "#a78bfa", fill: "rgba(167, 139, 250, 0.15)", get: (p) => p.cpu_util },
            { color: "#34d399", fill: "rgba(52, 211, 153, 0.12)", get: (p) => p.cache_hit_pct },
          ], 100);

          renderSVGChart("chartDMA", hist, [
            { color: "#fbbf24", fill: "rgba(251, 191, 36, 0.16)", get: (p) => p.dma_mb_s },
            { color: "#f472b6", fill: null, get: (p) => p.rss_gib },
          ]);

          // 4. Recent Requests Table
          const tbody = el("monRequestsBody");
          const reqs = m.recent_requests || [];
          if (!reqs.length) {
            tbody.innerHTML = `<tr><td colspan="9" style="color:var(--muted);">まだ推論リクエストがありません。チャットや外部ハーネスから推論を実行するとここに記録されます。</td></tr>`;
          } else {
            tbody.innerHTML = reqs.map((r) => {
              const dt = new Date((r.timestamp_epoch_sec || 0) * 1000);
              const timeStr = dt.toTimeString().slice(0, 8);
              const reasonClass = r.finish_reason === "stop" || r.finish_reason === "tool_calls" ? "ok" : "warn";
              const cachedVal = r.cached_prompt_tokens || 0;
              const cachedCell = cachedVal > 0
                ? `<span style="color:var(--ok); font-weight:600;">${cachedVal}</span>`
                : `<span style="color:var(--muted);">0</span>`;
              return `<tr>
                <td>${escapeHTML(timeStr)}</td>
                <td>${escapeHTML(r.model)}</td>
                <td>${r.prompt_tokens}</td>
                <td>${cachedCell}</td>
                <td>${r.completion_tokens}</td>
                <td>${(r.ttft_ms || 0).toFixed(1)} ms</td>
                <td>${(r.prefill_tokens_per_sec || 0).toFixed(1)} tok/s</td>
                <td style="color:var(--accent); font-weight:700;">${(r.decode_tokens_per_sec || 0).toFixed(2)} tok/s</td>
                <td><span class="tag ${reasonClass}">${escapeHTML(r.finish_reason)}</span></td>
              </tr>`;
            }).join("");
          }

          renderMetrics(m);
        }

        // MARK: - Theme Toggle (Light / Dark / System)

        let lastMonitorData = null;
        let themePreference = "dark";

        function resolveEffectiveTheme(pref) {
          if (pref === "light" || pref === "dark") return pref;
          if (window.matchMedia && window.matchMedia("(prefers-color-scheme: light)").matches) {
            return "light";
          }
          return "dark";
        }

        function applyTheme(pref) {
          themePreference = (pref === "light" || pref === "dark" || pref === "system") ? pref : "dark";
          const resolved = resolveEffectiveTheme(themePreference);
          document.documentElement.setAttribute("data-theme", resolved);
          const btn = el("themeToggleBtn");
          if (btn) {
            btn.textContent = resolved === "light" ? "☾ ダーク" : "☀ ライト";
          }
          document.querySelectorAll(".theme-choice").forEach((b) => {
            b.classList.toggle("active", b.dataset.themeChoice === themePreference);
          });
          try { localStorage.setItem("amatsubame-theme", themePreference); } catch (_) {}
          if (lastMonitorData) {
            renderMonitorDashboard(lastMonitorData);
          }
        }

        el("themeToggleBtn").addEventListener("click", () => {
          const curr = document.documentElement.getAttribute("data-theme") || "dark";
          applyTheme(curr === "light" ? "dark" : "light");
        });

        document.querySelectorAll(".theme-choice").forEach((btn) => {
          btn.addEventListener("click", () => applyTheme(btn.dataset.themeChoice));
        });

        (function initTheme() {
          let saved = null;
          try { saved = localStorage.getItem("amatsubame-theme"); } catch (_) {}
          if (saved === "light" || saved === "dark" || saved === "system") {
            applyTheme(saved);
          } else {
            applyTheme("system");
          }
        })();

        // MARK: - About & Software Update

        let updatePollTimer = null;
        let canSelfUpdate = false;
        let availableCommit = null;
        let availableTargetRef = null;
        let previousCommit = null;
        let disconnectedAt = null;

        function selectedUpdateChannel() {
          const sel = el("updateChannelSelect");
          return (sel && sel.value === "nightly") ? "nightly" : "stable";
        }

        async function refreshAboutInfo() {
          try {
            const res = await fetch("/api/about", { cache: "no-store" });
            if (!res.ok) return;
            const info = await res.json();
            el("aboutVersionTag").textContent = "v" + info.version;
            el("aboutTargetTag").textContent = "Target: " + info.target_model;
            el("aboutLicenseTag").textContent = info.license + " License";
            el("aboutSummary").textContent = info.summary;
            el("aboutRepoLink").href = info.repository_url;
            el("aboutReleasesLink").href = info.releases_url;
            el("aboutIssuesLink").href = info.issues_url;
            el("aboutCurrentVersion").textContent = "v" + info.version;
            el("aboutCommitLabel").textContent = info.current_commit ? `(commit ${info.current_commit.slice(0, 8)})` : "";
            el("aboutRepoRoot").textContent = info.install_repo_root || "未登録（./Scripts/install.sh で登録されます）";
            el("aboutConfigPathField").value = info.config_path || "";
            if (el("updateChannelSelect") && info.update_channel) {
              el("updateChannelSelect").value = info.update_channel;
            }
            canSelfUpdate = info.can_self_update;
            el("runUpdateBtn").disabled = !canSelfUpdate || !availableCommit || !!updatePollTimer;
            return info;
          } catch (_) {}
        }

        async function checkForUpdates() {
          const btn = el("checkUpdateBtn");
          const channel = selectedUpdateChannel();
          availableCommit = null;
          availableTargetRef = null;
          el("runUpdateBtn").disabled = true;
          btn.disabled = true;
          el("updateStatusText").textContent = "確認中...";
          el("updateMessageLine").textContent = channel === "nightly"
            ? "Nightly チャネル（origin/main）の最新コミットを確認しています..."
            : "Stable チャネル（GitHub Releases）の最新リリースを確認しています...";
          try {
            const res = await fetch("/api/update/check?channel=" + encodeURIComponent(channel), { cache: "no-store" });
            const data = await res.json();
            if (!res.ok) {
              el("updateStatusText").textContent = "確認失敗";
              el("updateMessageLine").textContent = "確認エラー: " + ((data.error && data.error.message) || res.status);
              return;
            }
            const pill = el("updateStatusPill");
            availableCommit = data.update_available ? data.latest_commit : null;
            availableTargetRef = data.update_available ? (data.target_ref || null) : null;
            previousCommit = data.current_commit;
            el("runUpdateBtn").disabled = !canSelfUpdate || !availableCommit;
            const checkedOk = Boolean(data.latest_commit || data.latest_release_tag);
            pill.className = "pill " + (!checkedOk || data.update_available ? "warn" : "ok");
            el("updateStatusText").textContent = !checkedOk ? "確認不可" : data.update_available ? "更新あり" : "最新";
            el("updateMessageLine").textContent = data.status_message;
          } catch (err) {
            el("updateStatusText").textContent = "エラー";
            el("updateMessageLine").textContent = "通信エラー: " + err.message;
          } finally {
            btn.disabled = false;
          }
        }

        async function refreshUpdateStatus() {
          try {
            const res = await fetch("/api/update/status", { cache: "no-store", signal: AbortSignal.timeout(5000) });
            if (!res.ok) throw new Error("HTTP " + res.status);
            const st = await res.json();
            disconnectedAt = null;
            if (st.status === "idle" && updatePollTimer) {
              const info = await refreshAboutInfo();
              if (!info || !updatePollTimer) return;
              const updated = info.current_commit && info.current_commit !== previousCommit;
              renderUpdateJobState({
                status: updated ? "succeeded" : "failed",
                message: updated ? "新版で再起動しました。ページを再読み込みしてください。" :
                  "更新を確認できません。旧版への復旧状況は ~/.amatsubame/update.log を確認してください。"
              });
              return;
            }
            renderUpdateJobState(st);
          } catch (_) {
            if (!updatePollTimer) return;
            disconnectedAt ??= Date.now();
            el("updateStatusText").textContent = "再接続中...";
            if (Date.now() - disconnectedAt > 120000) {
              renderUpdateJobState({ status: "failed", message: "再接続できません。サーバーと更新ログを確認してください。" });
            }
          }
        }

        function renderUpdateJobState(st) {
          if (!st || st.status === "idle") return;
          availableCommit = null;
          el("checkUpdateBtn").disabled = st.status === "running";
          if (el("updateChannelSelect")) el("updateChannelSelect").disabled = st.status === "running";
          el("runUpdateBtn").disabled = true;
          const pill = el("updateStatusPill");
          pill.className = "pill";
          if (st.status === "running") {
            pill.classList.add("warn");
            el("updateStatusText").textContent = "更新実行中...";
            if (!updatePollTimer) updatePollTimer = setInterval(refreshUpdateStatus, 1500);
          } else if (st.status === "succeeded") {
            pill.classList.add("ok");
            el("updateStatusText").textContent = "更新完了";
            if (updatePollTimer) { clearInterval(updatePollTimer); updatePollTimer = null; }
            refreshAboutInfo();
          } else if (st.status === "failed") {
            pill.classList.add("danger");
            el("updateStatusText").textContent = "更新失敗";
            if (updatePollTimer) { clearInterval(updatePollTimer); updatePollTimer = null; }
          }
          if (st.message) el("updateMessageLine").textContent = st.message;
          if (st.log) {
            el("updateLogWrap").style.display = "block";
            el("updateLogBox").textContent = st.log;
          }
        }

        async function triggerSelfUpdate() {
          if (!canSelfUpdate || !availableCommit || updatePollTimer) return;
          const channel = selectedUpdateChannel();
          const targetRef = availableTargetRef;
          const label = channel === "nightly" ? "Nightly (origin/main)" : `Stable (${targetRef || "最新リリース"})`;
          if (!confirm(`${label} へのアップデートを開始します。Windows ではビルド完了後にサーバーが自動再起動し実行中の推論が中断されます。Linux / macOS では完了後にサーバーを再起動すると新版が反映されます。続行しますか？`)) return;
          availableCommit = null;
          availableTargetRef = null;
          el("checkUpdateBtn").disabled = true;
          el("runUpdateBtn").disabled = true;
          el("updateChannelSelect").disabled = true;
          el("updateStatusText").textContent = "更新開始...";
          try {
            const res = await fetch("/api/update/run", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ channel, target_ref: targetRef }),
            });
            const data = await res.json();
            if (!res.ok) {
              const msg = (data.error && data.error.message) || data.message || ("HTTP " + res.status);
              el("updateStatusText").textContent = "開始不可";
              el("updateMessageLine").textContent = msg;
              el("checkUpdateBtn").disabled = false;
              el("updateChannelSelect").disabled = false;
              return;
            }
            renderUpdateJobState(data);
            showToast("アップデートを開始しました");
          } catch (err) {
            el("updateMessageLine").textContent = "通信エラー: " + err.message;
            el("checkUpdateBtn").disabled = false;
            el("updateChannelSelect").disabled = false;
          }
        }

        el("updateChannelSelect").addEventListener("change", async () => {
          const channel = selectedUpdateChannel();
          availableCommit = null;
          availableTargetRef = null;
          el("runUpdateBtn").disabled = true;
          if (currentSettings) {
            await saveSettings(false);
          }
          showToast(channel === "nightly"
            ? "アップデートチャネルを Nightly (origin/main) に切り替えました"
            : "アップデートチャネルを Stable (リリース版) に切り替えました");
          await checkForUpdates();
        });
        el("checkUpdateBtn").addEventListener("click", checkForUpdates);
        el("runUpdateBtn").addEventListener("click", triggerSelfUpdate);
        el("jumpEngineSettingsBtn").addEventListener("click", () => switchTab("settings"));
        el("jumpModelsFromAboutBtn").addEventListener("click", () => switchTab("models"));

        let devLogsCache = [];
        let selectedDevLogId = null;

        function renderDevLogsTable() {
          const tbody = el("devLogsBody");
          if (!tbody) return;
          const mode = el("devLogsFilterSelect") ? el("devLogsFilterSelect").value : "all";
          const filtered = devLogsCache.filter((entry) => {
            if (mode === "chat") return entry.endpoint === "/v1/chat/completions";
            if (mode === "responses") return entry.endpoint === "/v1/responses";
            if (mode === "tools") return (entry.tool_call_count || 0) > 0;
            if (mode === "errors") return entry.status_code >= 400 || Boolean(entry.error_message);
            return true;
          });
          if (!filtered.length) {
            tbody.innerHTML = `<tr><td colspan="8" style="color:var(--muted);">該当する API リクエストログはありません。</td></tr>`;
            return;
          }
          tbody.innerHTML = "";
          for (const entry of filtered) {
            const tr = document.createElement("tr");
            tr.className = "dev-log-row" + (entry.id === selectedDevLogId ? " selected" : "");
            const d = new Date((entry.timestamp || 0) * 1000);
            const tStr = d.toLocaleTimeString("ja-JP", { hour12: false });
            const epShort = entry.endpoint === "/v1/responses" ? "responses" : "chat";
            const streamBadge = entry.stream ? "SSE" : "JSON";
            const statusClass = entry.status_code >= 400 ? "color:var(--danger);font-weight:700;" : "color:var(--ok);font-weight:700;";
            const toolsText = `${entry.image_count || 0} img / ${entry.tool_call_count || 0} call`;
            tr.innerHTML = `
              <td>${escapeHTML(tStr)}</td>
              <td>${escapeHTML(epShort)} <span class="tag">${streamBadge}</span></td>
              <td style="${statusClass}">${entry.status_code}</td>
              <td>${escapeHTML(entry.model || "-")}</td>
              <td>${entry.prompt_tokens} / ${entry.cached_tokens} / ${entry.completion_tokens}</td>
              <td>${escapeHTML(toolsText)}</td>
              <td>${(entry.duration_ms || 0).toFixed(0)} ms</td>
              <td>${escapeHTML(entry.finish_reason || "-")}</td>
            `;
            tr.addEventListener("click", () => {
              selectedDevLogId = entry.id;
              renderDevLogsTable();
              showDevLogDetail(entry);
            });
            tbody.appendChild(tr);
          }
        }

        function showDevLogDetail(entry) {
          const box = el("devLogDetailBox");
          if (!box || !entry) return;
          box.classList.add("show");
          el("devLogDetailTitle").textContent = `${entry.endpoint} (${entry.status_code} · ${entry.id})`;
          const toolNames = Array.isArray(entry.tool_call_names) && entry.tool_call_names.length
            ? ` · tools: ${entry.tool_call_names.join(", ")}`
            : "";
          el("devLogDetailMeta").textContent =
            `model=${entry.model} · messages=${entry.message_count} · images=${entry.image_count} · prompt=${entry.prompt_tokens} (cached ${entry.cached_tokens}) · completion=${entry.completion_tokens} · ${(entry.duration_ms || 0).toFixed(1)} ms${toolNames}`;
          el("devLogDetailReq").textContent = entry.request_preview || "(empty)";
          el("devLogDetailResp").textContent = entry.response_preview || "(empty)";
          if (entry.error_message) {
            el("devLogDetailErrWrap").style.display = "block";
            el("devLogDetailErr").textContent = entry.error_message;
          } else {
            el("devLogDetailErrWrap").style.display = "none";
          }
        }

        async function refreshDevLogs() {
          try {
            const res = await fetch("/api/debug/requests", { cache: "no-store" });
            if (!res.ok) return;
            devLogsCache = await res.json();
            renderDevLogsTable();
          } catch (_) {}
        }

        if (el("devLogsFilterSelect")) {
          el("devLogsFilterSelect").addEventListener("change", renderDevLogsTable);
        }
        if (el("devLogsRefreshBtn")) {
          el("devLogsRefreshBtn").addEventListener("click", refreshDevLogs);
        }
        if (el("devLogsClearBtn")) {
          el("devLogsClearBtn").addEventListener("click", async () => {
            try {
              const res = await fetch("/api/debug/requests/clear", { method: "POST" });
              if (res.ok) {
                devLogsCache = [];
                selectedDevLogId = null;
                renderDevLogsTable();
                if (el("devLogDetailBox")) el("devLogDetailBox").classList.remove("show");
                showToast("API リクエストログをクリアしました");
              }
            } catch (_) {}
          });
        }
        if (el("devLogCopyJsonBtn")) {
          el("devLogCopyJsonBtn").addEventListener("click", () => {
            const target = devLogsCache.find((e) => e.id === selectedDevLogId);
            if (target) copyText(JSON.stringify(target, null, 2), "API ログ JSON");
          });
        }

        async function refreshMonitor() {
          try {
            const [res] = await Promise.all([
              fetch("/api/monitor", { cache: "no-store" }),
              refreshDevLogs(),
            ]);
            if (!res.ok) return;
            lastMonitorData = await res.json();
            renderMonitorDashboard(lastMonitorData);
          } catch (_) {}
        }

        function resetMonitorPolling() {
          if (monitorTimer) clearInterval(monitorTimer);
          monitorTimer = null;
          if (monitorIntervalMs > 0) {
            monitorTimer = setInterval(() => {
              if (el("tab-monitor").classList.contains("active") || activeAbort) {
                refreshMonitor();
              }
            }, monitorIntervalMs);
          }
        }

        el("monIntervalSelect").addEventListener("change", (e) => {
          monitorIntervalMs = parseInt(e.target.value, 10) || 0;
          resetMonitorPolling();
          if (monitorIntervalMs > 0) refreshMonitor();
        });

        el("monClearBtn").addEventListener("click", async () => {
          try {
            const res = await fetch("/api/monitor/clear", { method: "POST" });
            if (res.ok) {
              lastMonitorData = await res.json();
              renderMonitorDashboard(lastMonitorData);
              showToast("モニターのグラフ履歴をクリアしました");
            }
          } catch (_) {}
        });

        function formatExportStamp() {
          const d = new Date();
          const p = (n) => String(n).padStart(2, "0");
          return `${d.getFullYear()}${p(d.getMonth() + 1)}${p(d.getDate())}-${p(d.getHours())}${p(d.getMinutes())}${p(d.getSeconds())}`;
        }

        function drawRoundedRect(ctx, x, y, w, h, r) {
          ctx.beginPath();
          ctx.moveTo(x + r, y);
          ctx.arcTo(x + w, y, x + w, y + h, r);
          ctx.arcTo(x + w, y + h, x, y + h, r);
          ctx.arcTo(x, y + h, x, y, r);
          ctx.arcTo(x, y, x + w, y, r);
          ctx.closePath();
        }

        function drawCanvasChart(ctx, box, title, legendItems, history, seriesList, fixedMaxY, pal) {
          drawRoundedRect(ctx, box.x, box.y, box.w, box.h, 14);
          ctx.fillStyle = pal.surface;
          ctx.fill();
          ctx.strokeStyle = pal.border;
          ctx.lineWidth = 1.2;
          ctx.stroke();

          ctx.fillStyle = pal.text;
          ctx.font = "700 15px system-ui, -apple-system, sans-serif";
          ctx.fillText(title, box.x + 18, box.y + 28);

          let lx = box.x + box.w - 18;
          ctx.font = "600 12px ui-monospace, Consolas, monospace";
          for (let i = legendItems.length - 1; i >= 0; i--) {
            const item = legendItems[i];
            const tw = ctx.measureText(item.label).width;
            lx -= tw;
            ctx.fillStyle = pal.muted;
            ctx.fillText(item.label, lx, box.y + 27);
            lx -= 14;
            ctx.beginPath();
            ctx.arc(lx + 4, box.y + 23, 4.5, 0, Math.PI * 2);
            ctx.fillStyle = item.color;
            ctx.fill();
            lx -= 14;
          }

          const padL = 52;
          const padR = 16;
          const padT = 44;
          const padB = 26;
          const px = box.x + padL;
          const py = box.y + padT;
          const pw = box.w - padL - padR;
          const ph = box.h - padT - padB;

          let maxVal = fixedMaxY || 1;
          if (!fixedMaxY) {
            let obs = 0;
            for (const s of seriesList) {
              for (const pt of history) {
                const v = s.get(pt);
                if (typeof v === "number" && Number.isFinite(v) && v > obs) obs = v;
              }
            }
            maxVal = obs > 0 ? obs * 1.18 : 10;
          }

          ctx.font = "500 11px ui-monospace, Consolas, monospace";
          ctx.textAlign = "right";
          for (let i = 0; i <= 4; i++) {
            const frac = i / 4;
            const gy = py + ph * (1 - frac);
            ctx.strokeStyle = pal.grid;
            ctx.lineWidth = 1;
            ctx.beginPath();
            ctx.moveTo(px, gy);
            ctx.lineTo(px + pw, gy);
            ctx.stroke();

            const val = maxVal * frac;
            const lbl = val >= 100 ? val.toFixed(0) : val.toFixed(1);
            ctx.fillStyle = pal.muted;
            ctx.fillText(lbl, px - 8, gy + 4);
          }
          ctx.textAlign = "left";

          const n = history.length;
          if (n === 0) {
            ctx.fillStyle = pal.muted;
            ctx.font = "500 13px system-ui, sans-serif";
            ctx.textAlign = "center";
            ctx.fillText("データ収集中...", px + pw / 2, py + ph / 2);
            ctx.textAlign = "left";
            return;
          }

          const xFor = (idx) => (n <= 1 ? px + pw : px + (idx / (n - 1)) * pw);
          const yFor = (v) => py + ph * (1 - Math.max(0, Math.min(maxVal, v)) / maxVal);

          for (const s of seriesList) {
            const pts = [];
            for (let i = 0; i < n; i++) {
              const v = s.get(history[i]);
              if (typeof v === "number" && Number.isFinite(v)) {
                pts.push([xFor(i), yFor(v)]);
              }
            }
            if (!pts.length) continue;
            if (s.fill && pts.length >= 2) {
              ctx.beginPath();
              ctx.moveTo(pts[0][0], py + ph);
              for (const [x, y] of pts) ctx.lineTo(x, y);
              ctx.lineTo(pts[pts.length - 1][0], py + ph);
              ctx.closePath();
              ctx.fillStyle = s.fill;
              ctx.fill();
            }
            ctx.beginPath();
            pts.forEach(([x, y], idx) => (idx === 0 ? ctx.moveTo(x, y) : ctx.lineTo(x, y)));
            ctx.strokeStyle = s.color;
            ctx.lineWidth = 2.4;
            ctx.lineJoin = "round";
            ctx.lineCap = "round";
            ctx.stroke();

            const last = pts[pts.length - 1];
            ctx.beginPath();
            ctx.arc(last[0], last[1], 3.8, 0, Math.PI * 2);
            ctx.fillStyle = s.color;
            ctx.fill();
          }
        }

        async function exportMonitorPNG() {
          if (!lastMonitorData) {
            await refreshMonitor();
          }
          const data = lastMonitorData;
          if (!data || !data.metrics) {
            showToast("モニターデータを取得できませんでした");
            return;
          }

          const m = data.metrics;
          const hw = data.hardware || {};
          const hist = data.history || [];
          const isLight = (document.documentElement.getAttribute("data-theme") || "dark") === "light";
          const pal = isLight
            ? {
                bg: "#f3f6fb",
                bgGrad: "#e9f0fa",
                surface: "#ffffff",
                border: "#d5dfec",
                text: "#0f172a",
                muted: "#52657d",
                accent: "#0284c7",
                ok: "#059669",
                warn: "#d97706",
                purple: "#7c3aed",
                grid: "#e2e8f0",
                pillBg: "#edf2f9",
              }
            : {
                bg: "#0b111c",
                bgGrad: "#111a2b",
                surface: "#152033",
                border: "#25344d",
                text: "#f1f5f9",
                muted: "#94a3b8",
                accent: "#38bdf8",
                ok: "#34d399",
                warn: "#fbbf24",
                purple: "#a78bfa",
                grid: "#223047",
                pillBg: "#1b2940",
              };

          const W = 1200;
          const H = 675;
          const scale = 2;
          const canvas = document.createElement("canvas");
          canvas.width = W * scale;
          canvas.height = H * scale;
          const ctx = canvas.getContext("2d");
          ctx.scale(scale, scale);

          // Background gradient
          const grad = ctx.createLinearGradient(0, 0, W, H);
          grad.addColorStop(0, pal.bg);
          grad.addColorStop(1, pal.bgGrad);
          ctx.fillStyle = grad;
          ctx.fillRect(0, 0, W, H);

          // Top Brand Header
          const iconImg = await new Promise((resolve) => {
            const img = new Image();
            img.onload = () => resolve(img);
            img.onerror = () => resolve(null);
            img.src = "/icon.png";
          });
          if (iconImg) {
            ctx.save();
            drawRoundedRect(ctx, 32, 24, 44, 44, 10);
            ctx.clip();
            ctx.drawImage(iconImg, 32, 24, 44, 44);
            ctx.restore();
          }

          const verText = (el("aboutVersionTag") && el("aboutVersionTag").textContent) || "v__AMATSUBAME_VERSION__";
          ctx.fillStyle = pal.text;
          ctx.font = "800 24px system-ui, -apple-system, sans-serif";
          ctx.fillText("amatsubame Studio", 88, 46);
          ctx.fillStyle = pal.muted;
          ctx.font = "600 13px ui-monospace, Consolas, monospace";
          const modelLabel = m.model || "Standby (No model loaded)";
          const backendLabel = m.backend || "-";
          ctx.fillText(`${verText}  ·  ${modelLabel}  ·  ${backendLabel}`, 88, 66);

          const nowStr = new Date().toLocaleString("ja-JP", { hour12: false });
          ctx.textAlign = "right";
          ctx.fillStyle = pal.muted;
          ctx.font = "600 12.5px ui-monospace, Consolas, monospace";
          ctx.fillText(nowStr, W - 32, 46);
          ctx.fillStyle = pal.accent;
          ctx.fillText(`KV: ${(m.kv_precision || "f32").toUpperCase()} · ${m.kernel_tier || "vulkan"}`, W - 32, 66);
          ctx.textAlign = "left";

          // 4 Hero KPI Cards
          const liveDec = m.is_generating ? (m.live_decode_tokens_per_sec || 0) : (m.last_decode_tokens_per_sec || 0);
          const peakDec = m.peak_decode_tokens_per_sec || liveDec;
          const prefTPS = m.last_prefill_tokens_per_sec || 0;
          const ttftMs = m.last_ttft_ms || 0;
          const devices = hw.gpus || (hw.gpu ? [{ index: 0, ...hw.gpu }] : []);

          let gpuMain = "CPU Mode";
          let gpuSub = `${hw.cpu_core_count || 0} CPU threads`;
          if (devices.length > 0) {
            const first = devices[0];
            const shortName = (first.name || "GPU").replace(/^NVIDIA GeForce\s+/i, "");
            gpuMain = devices.length > 1 ? `${devices.length}× ${shortName}` : shortName;
            const totalUsed = devices.reduce((a, g) => a + (g.vram_used_bytes || 0), 0);
            const totalCap = devices.reduce((a, g) => a + (g.vram_total_bytes || 0), 0);
            const maxTemp = devices.reduce((a, g) => Math.max(a, g.temperature_c || 0), 0);
            const sumPower = devices.reduce((a, g) => a + (g.power_watts || 0), 0);
            gpuSub = `VRAM ${fmtSize(totalUsed)} / ${fmtSize(totalCap)}`
              + (sumPower > 0 ? ` · ${sumPower.toFixed(0)}W` : "")
              + (maxTemp > 0 ? ` · ${maxTemp.toFixed(0)}°C` : "");
          }

          let cacheMain = `${(m.kv_precision || "f32").toUpperCase()} · ${fmtMiB(m.last_kv_cache_bytes || 0)}`;
          let cacheSub = `Requests: ${m.total_requests || 0} · Out: ${m.total_completion_tokens || 0} tok`;
          if (m.prompt_cache && m.prompt_cache.hits > 0) {
            const reuse = ((m.prompt_cache.token_reuse_rate || 0) * 100).toFixed(0);
            cacheSub = `Prompt Cache: ${m.prompt_cache.hits} hit (${reuse}% reuse)`;
          } else if (m.offload) {
            const hit = ((m.offload.hit_rate || 0) * 100).toFixed(1);
            cacheSub = `MoE Cache ${hit}% · CPU fallback ${m.offload.cpu_fallbacks || 0}`;
          }

          const kpis = [
            {
              label: "DECODE SPEED",
              value: `${liveDec.toFixed(2)} tok/s`,
              sub: `Peak: ${peakDec.toFixed(2)} tok/s`,
              color: pal.accent,
            },
            {
              label: "PREFILL / TTFT",
              value: `${prefTPS.toFixed(1)} tok/s`,
              sub: `TTFT: ${ttftMs.toFixed(1)} ms`,
              color: pal.ok,
            },
            {
              label: "GPU HARDWARE",
              value: gpuMain,
              sub: gpuSub,
              color: pal.warn,
            },
            {
              label: "KV & CACHE",
              value: cacheMain,
              sub: cacheSub,
              color: pal.purple,
            },
          ];

          const cardGap = 16;
          const cardW = (W - 64 - cardGap * 3) / 4;
          const cardY = 88;
          const cardH = 114;
          kpis.forEach((k, i) => {
            const cx = 32 + i * (cardW + cardGap);
            drawRoundedRect(ctx, cx, cardY, cardW, cardH, 14);
            ctx.fillStyle = pal.surface;
            ctx.fill();
            ctx.strokeStyle = pal.border;
            ctx.lineWidth = 1.2;
            ctx.stroke();

            ctx.fillStyle = pal.muted;
            ctx.font = "700 11px ui-monospace, Consolas, monospace";
            ctx.fillText(k.label, cx + 16, cardY + 26);

            ctx.fillStyle = k.color;
            const valFontSize = k.value.length > 16 ? 20 : 25;
            ctx.font = `800 ${valFontSize}px ui-monospace, Consolas, monospace`;
            ctx.fillText(k.value, cx + 16, cardY + 64, cardW - 32);

            ctx.fillStyle = pal.muted;
            ctx.font = "500 12px ui-monospace, Consolas, monospace";
            ctx.fillText(k.sub, cx + 16, cardY + 94, cardW - 32);
          });

          // 2 Live Time-Series Charts
          const chartY = 222;
          const chartH = 388;
          const chartW = (W - 64 - 18) / 2;
          drawCanvasChart(
            ctx,
            { x: 32, y: chartY, w: chartW, h: chartH },
            "推論スループット推移 (tok/s)",
            [
              { color: pal.accent, label: `Decode ${liveDec.toFixed(1)}` },
              { color: pal.ok, label: `Prefill ${prefTPS.toFixed(0)}` },
            ],
            hist,
            [
              { color: pal.ok, fill: "rgba(52, 211, 153, 0.14)", get: (p) => p.prefill_tps },
              { color: pal.accent, fill: "rgba(56, 189, 248, 0.20)", get: (p) => p.decode_tps },
            ],
            null,
            pal
          );

          const selGpuIdx = el("monGpuSelect") ? el("monGpuSelect").value : "0";
          const targetGpu = devices.find((g) => String(g.index) === selGpuIdx) || devices[0];
          const gpuHist = hist.map((p) => ({
            t: p.t,
            ...(p.gpus ? p.gpus.find((g) => String(g.index) === String(targetGpu?.index ?? 0)) : {}),
          }));
          const gpuTitle = targetGpu ? `GPU ${targetGpu.index ?? 0} 推移 (%)` : "GPU / CPU 推移 (%)";
          drawCanvasChart(
            ctx,
            { x: 32 + chartW + 18, y: chartY, w: chartW, h: chartH },
            gpuTitle,
            targetGpu
              ? [
                  { color: pal.accent, label: `Util ${formatReading(targetGpu.utilization_percent, "%")}` },
                  { color: pal.warn, label: `VRAM ${formatReading(vramPercent(targetGpu), "%")}` },
                  { color: pal.purple, label: `Power ${formatReading(powerPercent(targetGpu), "%")}` },
                ]
              : [
                  { color: pal.purple, label: `CPU ${hw.cpu_usage_percent != null ? hw.cpu_usage_percent.toFixed(0) + "%" : "--"}` },
                ],
            targetGpu ? gpuHist : hist,
            targetGpu
              ? [
                  { color: pal.accent, fill: "rgba(56, 189, 248, 0.16)", get: (g) => g.utilization_percent },
                  { color: pal.warn, fill: null, get: vramPercent },
                  { color: pal.purple, fill: null, get: powerPercent },
                ]
              : [
                  { color: pal.purple, fill: "rgba(167, 139, 250, 0.18)", get: (p) => p.cpu_util },
                ],
            100,
            pal
          );

          // Footer
          ctx.fillStyle = pal.muted;
          ctx.font = "600 13px ui-monospace, Consolas, monospace";
          ctx.fillText("Swift 6 + Vulkan Local LLM Inference Engine  ·  github.com/mitsuharu/amatsubame", 32, H - 24);
          ctx.textAlign = "right";
          const rssBytes = hw.process_rss_bytes || m.host_rss_bytes || 0;
          ctx.fillText(
            `RAM ${hw.ram_used_bytes != null ? fmtSize(hw.ram_used_bytes) : "--"} / ${fmtSize(hw.ram_total_bytes || 0)} · RSS ${rssBytes ? fmtSize(rssBytes) : "--"}`,
            W - 32,
            H - 24
          );
          ctx.textAlign = "left";

          const blob = await new Promise((resolve) => canvas.toBlob(resolve, "image/png"));
          if (!blob) {
            showToast("PNG 画像の生成に失敗しました");
            return;
          }
          const filename = `amatsubame-monitor-${formatExportStamp()}.png`;
          await saveExportBlob(blob, filename, [
            { description: "PNG 画像", accept: { "image/png": [".png"] } },
          ]);
        }

        el("monExportPngBtn").addEventListener("click", exportMonitorPNG);

        el("monCopyReportBtn").addEventListener("click", async () => {
          try {
            const res = await fetch("/api/monitor/report?format=markdown&download=0", { cache: "no-store" });
            if (!res.ok) throw new Error("HTTP " + res.status);
            const md = await res.text();
            await copyText(md, "GitHub Issue 用診断レポート");
          } catch (err) {
            showToast("診断レポートの取得に失敗しました（サーバー起動状態を確認してください）: " + err.message);
          }
        });

        async function exportMonitorReport(format) {
          const isJson = format === "json";
          try {
            const res = await fetch(
              `/api/monitor/report?format=${isJson ? "json" : "markdown"}&download=0`,
              { cache: "no-store" }
            );
            if (!res.ok) throw new Error("HTTP " + res.status);
            const text = await res.text();
            const mime = isJson ? "application/json; charset=utf-8" : "text/markdown; charset=utf-8";
            const ext = isJson ? ".json" : ".md";
            const desc = isJson ? "JSON レポート" : "Markdown レポート";
            const filename = `amatsubame-diagnostic-${formatExportStamp()}${ext}`;
            const blob = new Blob([text], { type: mime });
            await saveExportBlob(blob, filename, [
              { description: desc, accept: { [isJson ? "application/json" : "text/markdown"]: [ext] } },
            ]);
          } catch (err) {
            showToast("診断レポートの取得に失敗しました（サーバー起動状態を確認してください）: " + err.message);
          }
        }

        el("monExportMdBtn").addEventListener("click", () => exportMonitorReport("markdown"));
        el("monExportJsonBtn").addEventListener("click", () => exportMonitorReport("json"));

        const PARAM_TOOLTIPS = {
          preset: {
            title: "プリセット切替",
            meta: "一括適用",
            desc: "用途に合わせた推論パラメータの組み合わせ（思考重視・高速即答・コード作成など）を一括で切り替えます。",
            hint: "自分で調整した設定は「プリセット保存」で登録し、ここからいつでも呼び出せます。",
          },
          system_prompt_template: {
            title: "System Prompt テンプレート",
            meta: "定型入力",
            desc: "コードレビュー・翻訳・要約・JSON 出力などの定番プロンプトをワンクリックで下の入力欄に反映します。",
            hint: "反映後に下の System Prompt 欄を自由に書き換えて調整できます。",
          },
          system_prompt: {
            title: "System Prompt",
            meta: "前提指示",
            desc: "モデルの役割・口調・回答ルールなどの前提条件を指定します。会話全体を通して常に適用されます。",
            hint: "例:「結論から簡潔に答えて」「出力は必ず日本語 Markdown で」など。",
          },
          reasoning_effort: {
            title: "Reasoning Effort (Qwen4)",
            meta: "off 〜 xhigh",
            desc: "Qwen4 の内部思考（Thinking）の深さを調整します。複雑な問題ほど上位モードが有効です。",
            hint: "off は思考を省いて高速即答、low → high → xhigh の順に丁寧な推論を行います。",
          },
          max_tokens: {
            title: "Max Tokens",
            meta: "1 〜 32,768",
            desc: "1 回の応答で生成できる最大トークン数です（思考トークンも含まれます）。",
            hint: "回答が途中で切れる場合は増やしてください。大きくしても終了記号で自然に止まります。",
          },
          temperature: {
            title: "Temperature",
            meta: "0.0 〜 2.0",
            desc: "出力のランダムさ（創造性）を制御します。確率分布の鋭さを変える最も基本的なパラメータです。",
            hint: "0 に近いほど決定的・再現性重視。Qwen4 推奨: 思考時 1.0 / 非思考時 0.7。",
          },
          top_p: {
            title: "Top-P (Nucleus Sampling)",
            meta: "0.0 〜 1.0",
            desc: "確率の高い順に累積和が Top-P に達する候補トークンだけから次の語を選びます。",
            hint: "下げると破綻が減り堅実になり、上げると表現の幅が広がります（推奨: 0.80〜0.95）。",
          },
          top_k: {
            title: "Top-K",
            meta: "0 〜 1000",
            desc: "確率の高い上位 K 個のトークンだけに候補を絞り、極端に低い確率の語を除外します。",
            hint: "0 で無効。Qwen4 公式推奨は 20 です。",
          },
          min_p: {
            title: "Min-P",
            meta: "0.0 〜 1.0",
            desc: "最も確率が高いトークンに対する相対しきい値未満の候補を切り捨てます。",
            hint: "0.0 で無効。0.05 前後にすると高い Temperature でも突飛な誤語を抑えやすくなります。",
          },
          presence_penalty: {
            title: "Presence Penalty",
            meta: "-2.0 〜 2.0",
            desc: "一度でも出現したトークンへ一律の減点を与え、同じ話題や言い回しの繰り返しを抑えます。",
            hint: "0.0 で無効。Qwen4 非思考モードの公式推奨値は 1.5 です。",
          },
          frequency_penalty: {
            title: "Frequency Penalty",
            meta: "-2.0 〜 2.0",
            desc: "トークンの出現回数に比例して減点を強め、同じ語句の連続・多用を抑制します。",
            hint: "0.0 で無効。長文で同じ単語を繰り返すときに 0.1〜0.5 程度で試してください。",
          },
          repetition_penalty: {
            title: "Repetition Penalty",
            meta: "0.5 〜 2.0",
            desc: "出現済みトークンのロジットを乗除補正して反復を抑えます（1.0 より大きいと抑制）。",
            hint: "1.0 で無効。通常は 1.05〜1.15 の範囲で緩やかに効かせます。",
          },
        };

        function initParamTooltips() {
          const tip = el("paramTooltip");
          const titleEl = el("paramTooltipTitle");
          const metaEl = el("paramTooltipMeta");
          const descEl = el("paramTooltipDesc");
          const hintEl = el("paramTooltipHint");
          if (!tip || !titleEl || !metaEl || !descEl || !hintEl) return;

          let activeField = null;

          function positionTooltip(field) {
            const fieldRect = field.getBoundingClientRect();
            const sidebar = field.closest("aside.sidebar");
            const sidebarRect = sidebar ? sidebar.getBoundingClientRect() : fieldRect;
            const tipRect = tip.getBoundingClientRect();
            const margin = 12;

            let left = sidebarRect.right + 10;
            let top = fieldRect.top - 4;

            if (left + tipRect.width > window.innerWidth - margin) {
              // 狭い画面ではサイドバー右ではなく対象フィールドの下（入らなければ上）へ出す
              left = Math.max(margin, Math.min(fieldRect.left, window.innerWidth - tipRect.width - margin));
              top = fieldRect.bottom + 8;
              if (top + tipRect.height > window.innerHeight - margin) {
                top = Math.max(margin, fieldRect.top - tipRect.height - 8);
              }
            } else {
              top = Math.max(margin, Math.min(top, window.innerHeight - tipRect.height - margin));
            }

            tip.style.left = Math.round(left) + "px";
            tip.style.top = Math.round(top) + "px";
          }

          function showTip(field) {
            const key = field.dataset.paramTip;
            const info = PARAM_TOOLTIPS[key];
            if (!info) return;
            activeField = field;
            titleEl.textContent = info.title;
            metaEl.textContent = info.meta || "";
            metaEl.style.display = info.meta ? "inline-block" : "none";
            descEl.textContent = info.desc;
            hintEl.textContent = info.hint || "";
            hintEl.style.display = info.hint ? "block" : "none";
            tip.setAttribute("aria-hidden", "false");
            tip.classList.add("show");
            positionTooltip(field);
          }

          function hideTip() {
            if (activeField) {
              activeField.querySelectorAll("input, select, textarea").forEach((ctrl) => {
                if (ctrl.getAttribute("aria-describedby") === "paramTooltip") {
                  ctrl.removeAttribute("aria-describedby");
                }
              });
            }
            activeField = null;
            tip.classList.remove("show");
            tip.setAttribute("aria-hidden", "true");
          }

          document.querySelectorAll(".param-panel .field[data-param-tip]").forEach((field) => {
            field.addEventListener("mouseenter", () => showTip(field));
            field.addEventListener("mouseleave", () => {
              if (activeField === field) hideTip();
            });
            field.addEventListener("focusin", (e) => {
              showTip(field);
              if (e.target && e.target.setAttribute) {
                e.target.setAttribute("aria-describedby", "paramTooltip");
              }
            });
            field.addEventListener("focusout", () => {
              if (activeField === field) hideTip();
            });
            field.querySelectorAll("select").forEach((sel) => {
              sel.addEventListener("mousedown", hideTip);
            });
          });

          const sidebar = document.querySelector("#tab-chat aside.sidebar");
          if (sidebar) {
            sidebar.addEventListener("scroll", hideTip, { passive: true });
          }
          window.addEventListener("resize", hideTip);
          document.addEventListener("keydown", (e) => {
            if (e.key === "Escape") hideTip();
          });
        }

        // Initial Bootstrap
        (async function init() {
          initParamTooltips();
          await Promise.all([
            refreshSettings(),
            refreshLocalModels(),
            refreshStatusAndMetrics(),
            refreshMonitor(),
            refreshAboutInfo(),
            loadPresets(),
            refreshDshConfig(),
            refreshChatSessions(),
          ]);
          updateChatToolbarState();
          resetMonitorPolling();
          if (location.hash === "#monitor") switchTab("monitor");
          if (location.hash === "#settings") switchTab("settings");
          renderGPUChoices();
          setInterval(() => {
            refreshStatusAndMetrics();
            if (el("tab-models").classList.contains("active")) {
              refreshDownloads();
            }
          }, 2500);
        })();
      </script>
    </body>
    </html>
    """#

  public static let indexHTML: String = rawIndexHTML.replacingOccurrences(
    of: "__AMATSUBAME_VERSION__",
    with: AmatsubameInfo.version
  )

  public static let indexHTMLData = Data(indexHTML.utf8)
}
