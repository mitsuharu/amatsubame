// Studio WebUI の <body> HTML マークアップ（全 5 タブ・モーダル・ツールチップ）。
extension WebUI {
  internal static let bodyMarkup: String = #"""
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
                    <input id="topP" type="number" value="0.95" min="0.01" max="1" step="0.01" />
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
            <details class="param-panel" id="ragPanel">
              <summary>ローカル RAG（フォルダ検索）</summary>
              <div class="param-body">
                <label class="rag-toggle-row">
                  <input id="ragEnabledToggle" type="checkbox" />
                  <span>チャット時にローカル資料を自動検索</span>
                </label>
                <div class="rag-status-line" id="ragStatusLine">未インデックス（0 files · 0 chunks）</div>
                <div class="field">
                  <label for="ragFolderInput">対象フォルダを追加</label>
                  <div class="rag-input-row">
                    <input id="ragFolderInput" type="text" placeholder="例: C:\docs または /home/user/notes" />
                    <button id="ragAddFolderBtn" class="sm primary" type="button">追加</button>
                  </div>
                </div>
                <div id="ragFolderList" class="rag-folder-list">
                  <div class="session-empty">登録フォルダはありません</div>
                </div>
                <div class="field-row">
                  <div class="field">
                    <label for="ragTopKInput">Top-K</label>
                    <input id="ragTopKInput" type="number" value="4" min="1" max="12" />
                  </div>
                  <div class="field">
                    <label for="ragMaxCharsInput">最大文字数</label>
                    <input id="ragMaxCharsInput" type="number" value="6000" min="500" max="32000" step="500" />
                  </div>
                </div>
                <div class="param-btn-grid">
                  <button id="ragSaveBtn" class="sm primary" type="button">設定保存・更新</button>
                  <button id="ragReindexBtn" class="sm" type="button">再インデックス</button>
                </div>
                <div class="field">
                  <label for="ragTestQueryInput">検索テスト（BM25）</label>
                  <div class="rag-input-row">
                    <input id="ragTestQueryInput" type="search" placeholder="キーワードで検索..." />
                    <button id="ragTestSearchBtn" class="sm" type="button">検索</button>
                  </div>
                </div>
                <div id="ragTestResults" class="rag-test-results"></div>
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
              <div id="engineUpdateHintRow" style="margin-top: 14px; padding-top: 12px; border-top: 1px solid var(--border); display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px;">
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
                    <span class="tag" id="aboutDistributionTag" style="display:none;"></span>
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
                  <h3>ソフトウェア更新</h3>
                  <span class="pill" id="updateStatusPill">状態: <strong id="updateStatusText">未確認</strong></span>
                </div>
                <p class="card-desc" id="updateCardDesc">
                  アップデートチャネル（<strong>Stable</strong> = GitHub Releases 安定版 / <strong>Nightly</strong> = <code>origin/main</code> 最新開発版）を選び、ワンクリックでソース取得・リリース再ビルド・再配置を実行できます。
                </p>
                <div style="display:flex; flex-direction:column; gap:8px; margin-bottom:12px;">
                  <div class="field" id="updateChannelField" style="max-width:340px;">
                    <label for="updateChannelSelect">アップデートチャネル</label>
                    <select id="updateChannelSelect">
                      <option value="stable">Stable（安定版リリース）</option>
                      <option value="nightly">Nightly（main 最新開発版）</option>
                    </select>
                  </div>
                  <div class="model-path">現在バージョン: <strong id="aboutCurrentVersion">v__AMATSUBAME_VERSION__</strong> <span id="aboutCommitLabel"></span></div>
                  <div class="model-path" id="aboutRepoRootRow">インストール元リポジトリ: <code id="aboutRepoRoot">-</code></div>
                  <div class="model-path" id="updateMessageLine">「更新を確認」を押すと選択中のチャネルの最新バージョンをチェックします。</div>
                </div>
                <div class="item-actions" id="updateActionRow">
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

    """# + "\n"
}
