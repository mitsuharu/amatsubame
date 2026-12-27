// Studio WebUI の <head> とスタイルシート（ライト／ダークテーマ含む）。
extension WebUI {
  internal static let headAndStyles: String = #"""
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
        .rag-toggle-row {
          display: flex;
          align-items: center;
          gap: 8px;
          font-size: 12px;
          cursor: pointer;
          user-select: none;
        }
        .rag-status-line {
          font-size: 11px;
          color: var(--muted);
          background: var(--bg);
          border: 1px solid var(--border);
          border-radius: 6px;
          padding: 5px 8px;
        }
        .rag-input-row {
          display: flex;
          gap: 6px;
        }
        .rag-input-row input {
          flex: 1;
          min-width: 0;
        }
        .rag-folder-list {
          display: flex;
          flex-direction: column;
          gap: 5px;
          max-height: 120px;
          overflow-y: auto;
        }
        .rag-folder-item {
          display: flex;
          align-items: center;
          justify-content: space-between;
          gap: 6px;
          padding: 4px 7px;
          border-radius: 6px;
          background: var(--bg);
          border: 1px solid var(--border);
          font-size: 11px;
          font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
        }
        .rag-folder-path {
          overflow: hidden;
          text-overflow: ellipsis;
          white-space: nowrap;
          flex: 1;
        }
        .rag-test-results {
          display: flex;
          flex-direction: column;
          gap: 6px;
          max-height: 180px;
          overflow-y: auto;
        }
        .rag-citations-box {
          margin-top: 10px;
          border: 1px solid var(--border);
          border-radius: 8px;
          background: var(--bg);
          padding: 6px 10px;
          font-size: 12px;
        }
        .rag-citations-box summary {
          cursor: pointer;
          font-weight: 600;
          color: var(--accent);
        }
        .rag-citation-list {
          display: flex;
          flex-direction: column;
          gap: 6px;
          margin-top: 8px;
        }
        .rag-citation-card {
          border: 1px solid var(--border);
          border-radius: 6px;
          background: var(--surface);
          padding: 6px 8px;
        }
        .rag-citation-head {
          display: flex;
          justify-content: space-between;
          gap: 8px;
          font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
          font-size: 11px;
          color: var(--accent);
          margin-bottom: 4px;
        }
        .rag-citation-snippet {
          font-size: 11px;
          color: var(--muted);
          white-space: pre-wrap;
          max-height: 90px;
          overflow-y: auto;
          margin: 0;
        }
        #messages {
          flex: 1;
          overflow-y: auto;
          padding: 18px 22px 32px;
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
          right: 20px;
          bottom: 84px;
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
    """# + "\n"
}
