// Studio WebUI のチャットセッション管理・SSE ストリーミング・マルチモーダル添付 JS。
extension WebUI {
  internal static let scriptChat: String = #"""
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
            // Unordered list（空行を挟む loose リストも 1 つの <ul> として連続描画）
            if (/^[-*+]\s+/.test(trimmed)) {
              const ul = document.createElement("ul");
              while (i < lines.length) {
                const cur = lines[i].trim();
                if (/^[-*+]\s+/.test(cur)) {
                  const li = document.createElement("li");
                  li.innerHTML = renderInlineMarkdown(cur.replace(/^[-*+]\s+/, ""));
                  ul.appendChild(li);
                  i++;
                } else if (!cur && i + 1 < lines.length && /^[-*+]\s+/.test(lines[i + 1].trim())) {
                  i++;
                } else {
                  break;
                }
              }
              container.appendChild(ul);
              continue;
            }
            // Ordered list（空行を挟む loose 番号付きリストも 1 つの <ol> で連番維持・開始番号対応）
            if (/^\d+\.\s+/.test(trimmed)) {
              const ol = document.createElement("ol");
              const startMatch = trimmed.match(/^(\d+)\.\s+/);
              const startNum = startMatch ? parseInt(startMatch[1], 10) : 1;
              if (Number.isFinite(startNum) && startNum !== 1) {
                ol.start = startNum;
              }
              while (i < lines.length) {
                const cur = lines[i].trim();
                if (/^\d+\.\s+/.test(cur)) {
                  const li = document.createElement("li");
                  li.innerHTML = renderInlineMarkdown(cur.replace(/^\d+\.\s+/, ""));
                  ol.appendChild(li);
                  i++;
                } else if (!cur && i + 1 < lines.length && /^\d+\.\s+/.test(lines[i + 1].trim())) {
                  i++;
                } else {
                  break;
                }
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
              citations: (Array.isArray(m.citations) && m.citations.length > 0) ? m.citations : null,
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
              m.reasoning_duration_sec,
              m.citations || []
            );
            if (m.role === "assistant") {
              attachAssistantActions(ui, m.content || "", isLast, i);
            } else if (m.role === "user") {
              attachUserActions(ui, i);
            }
          }
          updateChatToolbarState();
          updateContextMeter();
          requestAnimationFrame(() => {
            const msgBox = el("messages");
            if (msgBox) msgBox.scrollTop = msgBox.scrollHeight;
          });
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
          requestAnimationFrame(() => {
            const msgBox = el("messages");
            if (msgBox) msgBox.scrollTop = msgBox.scrollHeight;
          });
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

        function renderCitationsInto(container, citations) {
          if (!container) return;
          container.textContent = "";
          if (!Array.isArray(citations) || citations.length === 0) {
            container.style.display = "none";
            return;
          }
          container.style.display = "block";
          const summary = document.createElement("summary");
          summary.textContent = `ローカル参照元（${citations.length} 件）`;
          container.appendChild(summary);
          const list = document.createElement("div");
          list.className = "rag-citation-list";
          for (const c of citations) {
            const card = document.createElement("div");
            card.className = "rag-citation-card";
            const head = document.createElement("div");
            head.className = "rag-citation-head";
            const loc = document.createElement("span");
            loc.textContent = `[${c.index}] ${c.path}:${c.start_line}-${c.end_line}`;
            const score = document.createElement("span");
            score.textContent = `score ${Number(c.score || 0).toFixed(2)}`;
            head.append(loc, score);
            const pre = document.createElement("pre");
            pre.className = "rag-citation-snippet";
            pre.textContent = c.snippet || "";
            card.append(head, pre);
            list.appendChild(card);
          }
          container.appendChild(list);
        }

        function appendMessageElement(role, initialText, initialReasoning, initialImages, reasoningDurationSec, initialCitations) {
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
          let citationsBox = null;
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

          if (role === "assistant") {
            citationsBox = document.createElement("details");
            citationsBox.className = "rag-citations-box";
            citationsBox.style.display = "none";
            if (Array.isArray(initialCitations) && initialCitations.length > 0) {
              renderCitationsInto(citationsBox, initialCitations);
            }
            wrap.appendChild(citationsBox);
          }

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
            citationsBox,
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
          let responseCitations = [];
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
                  if (parsed && parsed.error && parsed.error.message) {
                    throw new Error(parsed.error.message);
                  }
                  if (Array.isArray(parsed.citations) && parsed.citations.length > 0) {
                    responseCitations = parsed.citations;
                    if (ui.citationsBox) {
                      renderCitationsInto(ui.citationsBox, responseCitations);
                    }
                  }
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
              citations: responseCitations.length > 0 ? responseCitations : undefined,
              created_at: Math.floor(Date.now() / 1000),
            });
            // 再描画時にユーザー発言の「編集して再送信」「削除」が有効になるよう先に activeAbort を解除する。
            activeAbort = null;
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
                activeAbort = null;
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

        // MARK: - Local Folder RAG Panel

        let ragState = {
          enabled: false,
          folders: [],
          top_k: 4,
          max_context_chars: 6000,
          file_count: 0,
          chunk_count: 0,
        };

        function renderRAGPanel() {
          const toggle = el("ragEnabledToggle");
          const statusLine = el("ragStatusLine");
          const folderList = el("ragFolderList");
          const topKInput = el("ragTopKInput");
          const maxCharsInput = el("ragMaxCharsInput");
          if (!toggle || !statusLine || !folderList) return;

          toggle.checked = !!ragState.enabled;
          if (topKInput) topKInput.value = String(ragState.top_k || 4);
          if (maxCharsInput) maxCharsInput.value = String(ragState.max_context_chars || 6000);

          const warnText =
            Array.isArray(ragState.warnings) && ragState.warnings.length > 0
              ? ` · ⚠ ${ragState.warnings[0]}`
              : "";
          statusLine.textContent =
            `${ragState.enabled ? "有効" : "無効"} · ${ragState.file_count || 0} files · ${ragState.chunk_count || 0} chunks${warnText}`;

          folderList.textContent = "";
          const folders = Array.isArray(ragState.folders) ? ragState.folders : [];
          if (!folders.length) {
            folderList.innerHTML = `<div class="session-empty">登録フォルダはありません</div>`;
            return;
          }
          folders.forEach((folderPath, idx) => {
            const row = document.createElement("div");
            row.className = "rag-folder-item";
            const label = document.createElement("span");
            label.className = "rag-folder-path";
            label.title = folderPath;
            label.textContent = folderPath;
            const rmBtn = document.createElement("button");
            rmBtn.type = "button";
            rmBtn.className = "sm danger";
            rmBtn.textContent = "×";
            rmBtn.title = "このフォルダを削除";
            rmBtn.addEventListener("click", () => {
              ragState.folders.splice(idx, 1);
              renderRAGPanel();
            });
            row.append(label, rmBtn);
            folderList.appendChild(row);
          });
        }

        async function refreshRAGStatus() {
          try {
            const res = await fetch("/api/rag/status", { cache: "no-store" });
            if (!res.ok) return;
            ragState = await res.json();
            renderRAGPanel();
          } catch (_) {}
        }

        async function saveRAGSettings(showFeedback) {
          const payload = {
            enabled: !!(el("ragEnabledToggle") && el("ragEnabledToggle").checked),
            folders: Array.isArray(ragState.folders) ? ragState.folders : [],
            top_k: parseInt((el("ragTopKInput") && el("ragTopKInput").value) || "4", 10) || 4,
            max_context_chars:
              parseInt((el("ragMaxCharsInput") && el("ragMaxCharsInput").value) || "6000", 10) || 6000,
          };
          try {
            const res = await fetch("/api/rag/settings", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify(payload),
            });
            if (!res.ok) {
              showToast("RAG 設定の保存に失敗しました");
              return;
            }
            ragState = await res.json();
            renderRAGPanel();
            if (showFeedback) {
              showToast(`RAG インデックスを更新しました（${ragState.file_count} files / ${ragState.chunk_count} chunks）`);
            }
          } catch (_) {
            showToast("RAG 設定の保存に失敗しました");
          }
        }

        async function runRAGReindex() {
          try {
            const res = await fetch("/api/rag/reindex", { method: "POST" });
            if (!res.ok) return;
            ragState = await res.json();
            renderRAGPanel();
            showToast(`再インデックス完了（${ragState.file_count} files / ${ragState.chunk_count} chunks）`);
          } catch (_) {}
        }

        async function runRAGTestSearch() {
          const q = (el("ragTestQueryInput") && el("ragTestQueryInput").value || "").trim();
          const box = el("ragTestResults");
          if (!box) return;
          if (!q) {
            box.textContent = "";
            return;
          }
          try {
            const res = await fetch("/api/rag/search", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({ query: q, top_k: parseInt((el("ragTopKInput") && el("ragTopKInput").value) || "4", 10) || 4 }),
            });
            if (!res.ok) return;
            const data = await res.json();
            box.textContent = "";
            if (!data.citations || !data.citations.length) {
              box.innerHTML = `<div class="session-empty">一致するチャンクが見つかりませんでした</div>`;
              return;
            }
            for (const c of data.citations) {
              const card = document.createElement("div");
              card.className = "rag-citation-card";
              const head = document.createElement("div");
              head.className = "rag-citation-head";
              head.textContent = `[${c.index}] ${c.path}:${c.start_line}-${c.end_line} (${Number(c.score || 0).toFixed(2)})`;
              const pre = document.createElement("pre");
              pre.className = "rag-citation-snippet";
              pre.textContent = c.snippet || "";
              card.append(head, pre);
              box.appendChild(card);
            }
          } catch (_) {}
        }

        if (el("ragAddFolderBtn") && el("ragFolderInput")) {
          el("ragAddFolderBtn").addEventListener("click", () => {
            const val = el("ragFolderInput").value.trim();
            if (!val) return;
            if (!Array.isArray(ragState.folders)) ragState.folders = [];
            if (!ragState.folders.includes(val)) {
              ragState.folders.push(val);
            }
            el("ragFolderInput").value = "";
            renderRAGPanel();
            saveRAGSettings(true);
          });
        }
        if (el("ragEnabledToggle")) {
          el("ragEnabledToggle").addEventListener("change", () => saveRAGSettings(true));
        }
        if (el("ragSaveBtn")) {
          el("ragSaveBtn").addEventListener("click", () => saveRAGSettings(true));
        }
        if (el("ragReindexBtn")) {
          el("ragReindexBtn").addEventListener("click", runRAGReindex);
        }
        if (el("ragTestSearchBtn")) {
          el("ragTestSearchBtn").addEventListener("click", runRAGTestSearch);
        }
        if (el("ragTestQueryInput")) {
          el("ragTestQueryInput").addEventListener("keydown", (e) => {
            if (e.key === "Enter") {
              e.preventDefault();
              runRAGTestSearch();
            }
          });
        }
        refreshRAGStatus();

    """# + "\n"
}
