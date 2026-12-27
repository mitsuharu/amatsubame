// Studio WebUI の状態ポーリング・ローカルモデル管理・プリセット・設定／ハーネス JS。
extension WebUI {
  internal static let scriptCore: String = #"""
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
          if (typeof hideParamTooltip === "function") hideParamTooltip();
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
          const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
          const tempVal = parseFloat(el("temperature").value);
          const topPVal = parseFloat(el("topP").value);
          const topKVal = parseInt(el("topK").value, 10);
          const minPVal = parseFloat(el("minP").value);
          const presVal = parseFloat(el("presencePenalty").value);
          const freqVal = parseFloat(el("frequencyPenalty").value);
          const repVal = parseFloat(el("repetitionPenalty").value);
          const maxTokVal = parseInt(el("maxTokens").value, 10);
          return {
            temperature: Number.isFinite(tempVal) ? clamp(tempVal, 0, 2) : RECOMMENDED_SAMPLING.temperature,
            top_p: Number.isFinite(topPVal) ? clamp(topPVal, 0.01, 1) : RECOMMENDED_SAMPLING.top_p,
            top_k: Number.isFinite(topKVal) ? Math.max(0, topKVal) : RECOMMENDED_SAMPLING.top_k,
            min_p: Number.isFinite(minPVal) ? clamp(minPVal, 0, 1) : RECOMMENDED_SAMPLING.min_p,
            presence_penalty: Number.isFinite(presVal)
              ? clamp(presVal, -2, 2)
              : RECOMMENDED_SAMPLING.presence_penalty,
            frequency_penalty: Number.isFinite(freqVal)
              ? clamp(freqVal, -2, 2)
              : RECOMMENDED_SAMPLING.frequency_penalty,
            repetition_penalty: Number.isFinite(repVal) && repVal > 0
              ? clamp(repVal, 0.01, 100)
              : RECOMMENDED_SAMPLING.repetition_penalty,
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
            rag: (typeof ragState !== "undefined" && ragState)
              ? {
                  enabled: !!ragState.enabled,
                  folders: Array.isArray(ragState.folders) ? ragState.folders : [],
                  top_k: Number(ragState.top_k) || 4,
                  max_context_chars: Number(ragState.max_context_chars) || 6000,
                }
              : ((currentSettings && currentSettings.rag) || { enabled: false, folders: [], top_k: 4, max_context_chars: 6000 }),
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

    """# + "\n"
}
