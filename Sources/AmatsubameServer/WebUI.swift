import Foundation

// amatsubame serve が GET / で配信する外部依存ゼロの軽量チャット・メトリクス Web GUI。
// CDN やフロントエンドビルドに依存せず、オフラインのローカル環境で即座に動作する。
public enum WebUI {
  public static let indexHTML: String = #"""
    <!DOCTYPE html>
    <html lang="ja">
    <head>
      <meta charset="utf-8" />
      <meta name="viewport" content="width=device-width, initial-scale=1" />
      <title>amatsubame — Local Qwen4 Inference</title>
      <style>
        :root {
          --bg: #0d1117;
          --panel: #161b22;
          --panel-alt: #1f2630;
          --border: #30363d;
          --text: #e6edf3;
          --muted: #8b949e;
          --accent: #38bdf8;
          --accent-soft: rgba(56, 189, 248, 0.14);
          --ok: #3fb950;
          --warn: #d29922;
          --danger: #f85149;
          --radius: 10px;
          --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
          --sans: system-ui, -apple-system, "Segoe UI", Roboto, "Noto Sans JP", sans-serif;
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
        }
        header {
          display: flex;
          align-items: center;
          justify-content: space-between;
          padding: 12px 18px;
          background: var(--panel);
          border-bottom: 1px solid var(--border);
          gap: 12px;
          flex-wrap: wrap;
        }
        .brand {
          display: flex;
          align-items: center;
          gap: 10px;
          font-weight: 700;
          font-size: 16px;
          letter-spacing: 0.02em;
        }
        .dot {
          width: 9px;
          height: 9px;
          border-radius: 50%;
          background: var(--muted);
          display: inline-block;
        }
        .dot.online { background: var(--ok); box-shadow: 0 0 8px var(--ok); }
        .badges {
          display: flex;
          gap: 8px;
          flex-wrap: wrap;
          font-family: var(--mono);
          font-size: 12px;
        }
        .badge {
          padding: 4px 8px;
          border-radius: 6px;
          background: var(--panel-alt);
          border: 1px solid var(--border);
          color: var(--muted);
        }
        .badge strong { color: var(--text); font-weight: 600; }
        .metrics-bar {
          display: grid;
          grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
          gap: 10px;
          padding: 10px 18px;
          background: #11161d;
          border-bottom: 1px solid var(--border);
        }
        .metric-card {
          background: var(--panel);
          border: 1px solid var(--border);
          border-radius: var(--radius);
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
        .workspace {
          display: grid;
          grid-template-columns: 260px 1fr;
          flex: 1;
          min-height: 0;
        }
        @media (max-width: 820px) {
          .workspace { grid-template-columns: 1fr; }
          aside { display: none; }
        }
        aside {
          background: var(--panel);
          border-right: 1px solid var(--border);
          padding: 14px;
          overflow-y: auto;
          display: flex;
          flex-direction: column;
          gap: 12px;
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
          border-radius: 6px;
          padding: 7px 9px;
          font-family: var(--mono);
          font-size: 12px;
        }
        .field textarea {
          font-family: var(--sans);
          min-height: 70px;
          resize: vertical;
        }
        .chat-pane {
          display: flex;
          flex-direction: column;
          min-height: 0;
        }
        #messages {
          flex: 1;
          overflow-y: auto;
          padding: 18px;
          display: flex;
          flex-direction: column;
          gap: 14px;
        }
        .msg {
          max-width: 860px;
          padding: 12px 15px;
          border-radius: var(--radius);
          border: 1px solid var(--border);
          line-height: 1.6;
          white-space: pre-wrap;
          word-break: break-word;
        }
        .msg.user {
          align-self: flex-end;
          background: var(--accent-soft);
          border-color: rgba(56, 189, 248, 0.35);
        }
        .msg.assistant {
          align-self: flex-start;
          background: var(--panel);
          width: 100%;
        }
        .msg-role {
          font-size: 11px;
          font-family: var(--mono);
          color: var(--muted);
          margin-bottom: 6px;
        }
        details.reasoning {
          margin-bottom: 10px;
          background: var(--bg);
          border: 1px solid var(--border);
          border-radius: 6px;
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
        .composer {
          display: flex;
          gap: 10px;
          padding: 12px 18px;
          background: var(--panel);
          border-top: 1px solid var(--border);
        }
        #prompt {
          flex: 1;
          min-height: 46px;
          max-height: 160px;
          background: var(--bg);
          color: var(--text);
          border: 1px solid var(--border);
          border-radius: 8px;
          padding: 10px 12px;
          font-family: var(--sans);
          font-size: 14px;
          resize: vertical;
        }
        button {
          border: 1px solid var(--border);
          border-radius: 8px;
          padding: 9px 16px;
          font-weight: 600;
          cursor: pointer;
          background: var(--panel-alt);
          color: var(--text);
        }
        button.primary {
          background: var(--accent);
          color: #06131f;
          border-color: transparent;
        }
        button.danger {
          background: rgba(248, 81, 73, 0.16);
          color: var(--danger);
          border-color: rgba(248, 81, 73, 0.45);
        }
        button:disabled { opacity: 0.45; cursor: not-allowed; }
      </style>
    </head>
    <body>
      <header>
        <div class="brand">
          <span id="statusDot" class="dot"></span>
          <span>amatsubame</span>
        </div>
        <div class="badges">
          <span class="badge">model: <strong id="badgeModel">-</strong></span>
          <span class="badge">backend: <strong id="badgeBackend">-</strong></span>
          <span class="badge">tier: <strong id="badgeTier">-</strong></span>
        </div>
      </header>

      <section class="metrics-bar">
        <div class="metric-card">
          <div class="metric-label">Decode Speed</div>
          <div class="metric-value" id="metricTPS">-- tok/s</div>
          <div class="metric-sub" id="metricTTFT">TTFT: -- ms</div>
        </div>
        <div class="metric-card">
          <div class="metric-label">MoE Expert LRU Cache</div>
          <div class="metric-value" id="metricHitRate">Resident</div>
          <div class="metric-sub" id="metricOffloadDetail">no offload active</div>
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
      </section>

      <div class="workspace">
        <aside>
          <div class="field">
            <label for="systemPrompt">System Prompt</label>
            <textarea id="systemPrompt" placeholder="You are a helpful assistant."></textarea>
          </div>
          <div class="field">
            <label for="maxTokens">Max Tokens</label>
            <input id="maxTokens" type="number" value="256" min="1" max="8192" />
          </div>
          <div class="field">
            <label for="temperature">Temperature</label>
            <input id="temperature" type="number" value="0.6" min="0" max="2" step="0.1" />
          </div>
          <div class="field">
            <label for="reasoningEffort">Reasoning Effort (Qwen4)</label>
            <select id="reasoningEffort">
              <option value="medium" selected>medium</option>
              <option value="low">low</option>
              <option value="high">high</option>
              <option value="off">off</option>
            </select>
          </div>
          <button id="clearBtn" type="button">Clear Chat</button>
        </aside>

        <main class="chat-pane">
          <div id="messages"></div>
          <form id="chatForm" class="composer">
            <textarea id="prompt" placeholder="メッセージを入力（Ctrl+Enter / Cmd+Enter で送信）"></textarea>
            <button id="sendBtn" class="primary" type="submit">Send</button>
            <button id="stopBtn" class="danger" type="button" disabled>Stop</button>
          </form>
        </main>
      </div>

      <script>
        const historyMessages = [];
        let currentModel = "qwen4";
        let activeAbort = null;

        const el = (id) => document.getElementById(id);
        const fmtMiB = (bytes) => (bytes / (1024 * 1024)).toFixed(1) + " MiB";

        async function refreshMetrics() {
          try {
            const res = await fetch("/api/metrics", { cache: "no-store" });
            if (!res.ok) throw new Error("HTTP " + res.status);
            const m = await res.json();
            currentModel = m.model || currentModel;
            el("statusDot").classList.add("online");
            el("badgeModel").textContent = m.model || "-";
            el("badgeBackend").textContent = m.backend || "-";
            el("badgeTier").textContent = m.kernel_tier || "-";

            el("metricTPS").textContent = (m.last_decode_tokens_per_sec || 0).toFixed(2) + " tok/s";
            el("metricTTFT").textContent = "TTFT: " + (m.last_ttft_ms || 0).toFixed(1) + " ms";

            if (m.offload) {
              const pct = ((m.offload.hit_rate || 0) * 100).toFixed(1);
              el("metricHitRate").textContent = pct + "%";
              el("metricOffloadDetail").textContent =
                `hit ${m.offload.cache_hits} / miss ${m.offload.cache_misses} · DMA ${fmtMiB(m.offload.bytes_transferred_to_vram)}`;
            } else {
              el("metricHitRate").textContent = "Resident";
              el("metricOffloadDetail").textContent = "all experts resident";
            }

            el("metricKV").textContent = `${(m.kv_precision || "f32").toUpperCase()} · ${fmtMiB(m.last_kv_cache_bytes || 0)}`;
            if (m.sparse) {
              const ratio = ((m.sparse.kv_read_ratio || 1) * 100).toFixed(1);
              el("metricSparse").textContent =
                `sparse ${m.sparse.sparse_queries} / dense ${m.sparse.dense_queries} (${ratio}%)`;
            }

            const rssText = m.host_rss_bytes ? `RSS ${fmtMiB(m.host_rss_bytes)}` : "RSS --";
            const vramText = m.vram_bytes ? `VRAM ${fmtMiB(m.vram_bytes)}` : "CPU";
            el("metricMem").textContent = rssText;
            el("metricTotals").textContent =
              `${vramText} · ${m.total_requests} req · ${m.total_completion_tokens} tok`;
          } catch (_) {
            el("statusDot").classList.remove("online");
          }
        }

        function appendMessageElement(role, initialText) {
          const wrap = document.createElement("div");
          wrap.className = "msg " + role;
          const roleLabel = document.createElement("div");
          roleLabel.className = "msg-role";
          roleLabel.textContent = role;
          wrap.appendChild(roleLabel);

          let reasoningBody = null;
          let reasoningBox = null;
          if (role === "assistant") {
            reasoningBox = document.createElement("details");
            reasoningBox.className = "reasoning";
            reasoningBox.style.display = "none";
            const summary = document.createElement("summary");
            summary.textContent = "Thinking (reasoning_content)";
            reasoningBody = document.createElement("div");
            reasoningBody.className = "reasoning-body";
            reasoningBox.appendChild(summary);
            reasoningBox.appendChild(reasoningBody);
            wrap.appendChild(reasoningBox);
          }

          const contentDiv = document.createElement("div");
          contentDiv.textContent = initialText || "";
          wrap.appendChild(contentDiv);

          const box = el("messages");
          box.appendChild(wrap);
          box.scrollTop = box.scrollHeight;
          return { wrap, contentDiv, reasoningBox, reasoningBody };
        }

        async function sendChat(text) {
          const trimmed = text.trim();
          if (!trimmed || activeAbort) return;

          appendMessageElement("user", trimmed);
          historyMessages.push({ role: "user", content: trimmed });

          const ui = appendMessageElement("assistant", "");
          const payloadMessages = [];
          const sys = el("systemPrompt").value.trim();
          if (sys) payloadMessages.push({ role: "system", content: sys });
          for (const m of historyMessages) payloadMessages.push(m);

          activeAbort = new AbortController();
          el("sendBtn").disabled = true;
          el("stopBtn").disabled = false;

          let fullContent = "";
          let fullReasoning = "";

          try {
            const res = await fetch("/v1/chat/completions", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              signal: activeAbort.signal,
              body: JSON.stringify({
                model: currentModel,
                messages: payloadMessages,
                stream: true,
                max_tokens: parseInt(el("maxTokens").value, 10) || 256,
                temperature: parseFloat(el("temperature").value) || 0,
                reasoning_effort: el("reasoningEffort").value,
              }),
            });

            if (!res.ok) {
              ui.contentDiv.textContent = "Error: HTTP " + res.status;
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
                    fullReasoning += delta.reasoning_content;
                    ui.reasoningBox.style.display = "block";
                    ui.reasoningBody.textContent = fullReasoning;
                  }
                  if (delta.content) {
                    fullContent += delta.content;
                    ui.contentDiv.textContent = fullContent;
                  }
                  el("messages").scrollTop = el("messages").scrollHeight;
                }
              }
            }
            historyMessages.push({ role: "assistant", content: fullContent });
          } catch (err) {
            if (err.name === "AbortError") {
              ui.contentDiv.textContent = fullContent + "\n[stopped]";
            } else {
              ui.contentDiv.textContent = "Error: " + err.message;
            }
          } finally {
            activeAbort = null;
            el("sendBtn").disabled = false;
            el("stopBtn").disabled = true;
            refreshMetrics();
          }
        }

        el("chatForm").addEventListener("submit", (e) => {
          e.preventDefault();
          const input = el("prompt");
          const val = input.value;
          input.value = "";
          sendChat(val);
        });

        el("prompt").addEventListener("keydown", (e) => {
          if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
            e.preventDefault();
            el("chatForm").requestSubmit();
          }
        });

        el("stopBtn").addEventListener("click", () => {
          if (activeAbort) activeAbort.abort();
        });

        el("clearBtn").addEventListener("click", () => {
          historyMessages.length = 0;
          el("messages").textContent = "";
        });

        refreshMetrics();
        setInterval(refreshMetrics, 3000);
      </script>
    </body>
    </html>
    """#

  public static let indexHTMLData = Data(indexHTML.utf8)
}
