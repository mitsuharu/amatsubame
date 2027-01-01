// Studio WebUI のリアルタイムモニター・エクスポート・テーマ・ツールチップ・初期化 JS。
extension WebUI {
  internal static let scriptMonitorAndInit: String = #"""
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
        let isStoreManagedDistribution = false;
        let availableUpdateTarget = false;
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
            el("aboutRepoRoot").textContent = info.install_repo_root || "未登録（プリビルド / パッケージ版）";
            el("aboutConfigPathField").value = info.config_path || "";
            if (el("updateChannelSelect") && info.update_channel) {
              el("updateChannelSelect").value = info.update_channel;
            }
            const distChannel = info.distribution_channel || "standalone";
            isStoreManagedDistribution = distChannel !== "standalone";
            canSelfUpdate = Boolean(info.can_self_update) && !isStoreManagedDistribution;

            const distTag = el("aboutDistributionTag");
            if (distTag) {
              if (distChannel === "mac_app_store") {
                distTag.textContent = "Mac App Store";
                distTag.style.display = "inline-flex";
              } else if (distChannel === "microsoft_store") {
                distTag.textContent = "Microsoft Store";
                distTag.style.display = "inline-flex";
              } else {
                distTag.style.display = "none";
              }
            }

            if (isStoreManagedDistribution) {
              if (el("updateChannelField")) el("updateChannelField").style.display = "none";
              if (el("aboutRepoRootRow")) el("aboutRepoRootRow").style.display = "none";
              if (el("updateActionRow")) el("updateActionRow").style.display = "none";
              if (el("engineUpdateHintRow")) el("engineUpdateHintRow").style.display = "none";
              if (el("updateCardDesc")) {
                el("updateCardDesc").textContent = "このビルドはストア経由で配信・署名されています。セキュリティと整合性のためアプリ内自己更新は無効化されています。";
              }
              el("updateStatusPill").className = "pill ok";
              el("updateStatusText").textContent = "ストア管理";
              el("updateMessageLine").textContent = info.store_update_guidance || "アップデートはご利用のストアアプリから行ってください。";
            } else {
              if (el("updateChannelField")) el("updateChannelField").style.display = "";
              if (el("aboutRepoRootRow")) el("aboutRepoRootRow").style.display = "";
              if (el("updateActionRow")) el("updateActionRow").style.display = "";
              if (el("engineUpdateHintRow")) el("engineUpdateHintRow").style.display = "flex";
              el("runUpdateBtn").disabled = !canSelfUpdate || !availableUpdateTarget || !!updatePollTimer;
            }
            return info;
          } catch (_) {}
        }

        async function checkForUpdates() {
          if (isStoreManagedDistribution) return;
          const btn = el("checkUpdateBtn");
          const channel = selectedUpdateChannel();
          availableUpdateTarget = false;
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
            availableUpdateTarget = Boolean(data.update_available && (data.latest_commit || data.target_ref));
            availableTargetRef = data.update_available ? (data.target_ref || null) : null;
            previousCommit = data.current_commit;
            el("runUpdateBtn").disabled = !canSelfUpdate || !availableUpdateTarget;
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
          availableUpdateTarget = false;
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
          if (!canSelfUpdate || !availableUpdateTarget || updatePollTimer) return;
          const channel = selectedUpdateChannel();
          const targetRef = availableTargetRef;
          const label = channel === "nightly" ? "Nightly (origin/main)" : `Stable (${targetRef || "最新リリース"})`;
          if (!confirm(`${label} へのアップデートを開始します。Windows ではビルド完了後にサーバーが自動再起動し実行中の推論が中断されます。Linux / macOS では完了後にサーバーを再起動すると新版が反映されます。続行しますか？`)) return;
          availableUpdateTarget = false;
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
          availableUpdateTarget = false;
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
          const samplingParts = [];
          if (typeof entry.temperature === "number") samplingParts.push(`temp=${entry.temperature}`);
          if (typeof entry.top_p === "number") samplingParts.push(`top_p=${entry.top_p}`);
          if (typeof entry.top_k === "number") samplingParts.push(`top_k=${entry.top_k}`);
          if (typeof entry.presence_penalty === "number" && entry.presence_penalty !== 0) {
            samplingParts.push(`pres=${entry.presence_penalty}`);
          }
          if (typeof entry.frequency_penalty === "number" && entry.frequency_penalty !== 0) {
            samplingParts.push(`freq=${entry.frequency_penalty}`);
          }
          if (typeof entry.repetition_penalty === "number" && entry.repetition_penalty !== 1) {
            samplingParts.push(`rep=${entry.repetition_penalty}`);
          }
          const samplingMeta = samplingParts.length ? ` · ${samplingParts.join(" ")}` : "";
          el("devLogDetailMeta").textContent =
            `model=${entry.model} · messages=${entry.message_count} · images=${entry.image_count} · prompt=${entry.prompt_tokens} (cached ${entry.cached_tokens}) · completion=${entry.completion_tokens} · ${(entry.duration_ms || 0).toFixed(1)} ms${samplingMeta}${toolNames}`;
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
            meta: "0.01 〜 1.0",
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

        let hideParamTooltip = () => {};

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
          hideParamTooltip = hideTip;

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
}
