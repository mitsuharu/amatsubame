(() => {
  const I18N = {
    ja: {
      "nav.features": "特長",
      "nav.install": "インストール",
      "nav.verify": "署名・検証",
      "nav.support": "サポート",
      "nav.privacy": "プライバシー",
      "hero.badge.swift": "Swift 6 ネイティブ",
      "hero.badge.deps": "推論コア外部依存ゼロ",
      "hero.badge.license": "MIT ライセンス",
      "hero.badge.version": "最新リリースを確認中...",
      "hero.title": "あなたのマシンで完結する、高速ローカル LLM 推論エンジン ＆ Studio",
      "hero.sub": "amatsubame は Swift 6 で一から設計・実装したローカル LLM 推論エンジン兼デスクトップアプリです。Apple Silicon（Metal 4）と Windows / Linux（Vulkan Compute + AVX2 SIMD）のネイティブ最適化により、Qwen4-35B-A3B クラスのモデルをクラウドなしで高速実行できます。",
      "hero.cta.install": "インストール手順を見る",
      "hero.cta.releases": "GitHub Releases",
      "hero.cta.source": "ソースコードを見る",
      "metric.privacy.label": "プライバシー",
      "metric.privacy.val": "100% ローカル・収集ゼロ",
      "metric.backends.label": "GPU バックエンド",
      "metric.backends.val": "Metal 4 / Vulkan / CPU SIMD",
      "metric.api.label": "エコシステム互換",
      "metric.api.val": "OpenAI 互換 API・ハーネス連携",
      "metric.trust.label": "配布の信頼性",
      "metric.trust.val": "macOS 公証・SHA-256・Sigstore",
      "features.title": "amatsubame の特長",
      "features.sub": "推論コア（テンソル・量子化・オフロード管理・Metal / Vulkan カーネル・モデルグラフ）を外部推論ランタイムに頼らず自前実装しています。",
      "feat.1.title": "純 Swift 6 ネイティブ実装",
      "feat.1.desc": "Python や外部推論ランタイムの事前導入は不要です。シングルバイナリ＋必要最小限のシェーダー構成で素早く起動します。",
      "feat.2.title": "Metal 4 ＆ Vulkan ハイブリッド最適化",
      "feat.2.desc": "Apple Silicon では Unified Memory ゼロコピー mmap と Metal 4 Neural Accelerator を活用。Windows / Linux では Vulkan CoopMat + ハイブリッド MoE オフロードにより 12〜16 GB VRAM でも大規模 MoE モデルが軽快に動作します。",
      "feat.3.title": "amatsubame Studio デスクトップ UI",
      "feat.3.desc": "チャット履歴管理、思考プロセス表示、モデル管理・ダウンロード、ローカルフォルダ RAG（BM25 引用付き）、VRAM / トークン速度モニターを 1 つのアプリに統合しています。",
      "feat.4.title": "OpenAI 互換 API ＆ ハーネス連携",
      "feat.4.desc": "tools / tool_calls・reasoning_content・JSON 構造化出力・Vision 入力に対応。Codex CLI / OpenCode / Continue / Aider / Cline / dsh 用の設定スニペットを自動生成できます。",
      "feat.5.title": "署名・公証・来歴証明つき配布",
      "feat.5.desc": "macOS Direct 版は Developer ID 署名＋Apple 公証（Notarization）＋Staple 済み。全 OS 成果物に SHA-256 チェックサムと GitHub Artifact Attestations（Sigstore）を付与しています。",
      "feat.6.title": "プライバシー最優先設計",
      "feat.6.desc": "プロンプト・会話ログ・ローカル文書はすべて端末内に保存され、外部サーバーへ送信されません。API サーバーも既定では 127.0.0.1 にのみバインドします。",
      "install.title": "インストール手順",
      "install.sub": "お使いの OS を選ぶと、推奨される導入方法とコマンドが表示されます。Swift ツールチェーンの事前インストールは不要です。",
      "tab.macos": "macOS (Apple Silicon)",
      "tab.windows": "Windows (x86_64)",
      "tab.linux": "Linux / Ubuntu (x86_64)",
      "tag.recommended": "おすすめ",
      "tag.cli": "CLI / 開発者向け",
      "macos.dmg.title": "Direct .dmg インストーラ（Studio アプリ）",
      "macos.dmg.desc": "Apple Silicon（M1〜M5 / macOS 14 以降）向け。Developer ID 署名・Apple 公証済みのため Gatekeeper 警告なしで導入できます。",
      "macos.dmg.step1": "GitHub Releases から amatsubame-vX.Y.Z-macos-arm64.dmg をダウンロードします。",
      "macos.dmg.step2": "DMG を開き、Amatsubame.app を Applications フォルダへドラッグします。",
      "macos.dmg.step3": "Applications から Amatsubame を起動するとネイティブ Studio ウィンドウが開きます。",
      "macos.dmg.btn": "macOS 向け最新リリースを開く",
      "macos.brew.title": "Homebrew / CLI プリビルド（.tar.gz）",
      "macos.brew.desc": "ターミナルから amatsubame コマンド（CLI・OpenAI API サーバー・Studio）を直接利用したい方向けです。",
      "win.setup.title": "Windows インストーラー（.exe）",
      "win.setup.desc": "Windows 10 / 11（x86_64・Vulkan GPU / CPU 自動対応）向け。管理者権限不要で導入でき、スタートメニュー（アプリ一覧）・アンインストーラー・ユーザー PATH を自動登録します。",
      "win.setup.step1": "GitHub Releases から amatsubame-vX.Y.Z-windows-x86_64-setup.exe をダウンロードして実行します。",
      "win.setup.step2": "ウィザード完了後、スタートメニューの「amatsubame Studio」をクリックすると Studio が開きます（amatsubame update で最新版へ更新可能）。",
      "win.zip.title": "Portable プリビルド（.zip）＆ CLI / winget",
      "win.zip.desc": "展開して amatsubame.exe をダブルクリックするだけで Studio が起動します。winget やリポジトリの自動導入スクリプトも利用できます。",
      "win.zip.btn": "Windows 向け最新リリースを開く",
      "linux.deb.title": "Ubuntu / Debian パッケージ（.deb）",
      "linux.deb.desc": "Ubuntu 24.04 / 26.04（x86_64）向け。/usr/bin/amatsubame とデスクトップランチャーを自動登録します。",
      "linux.tar.title": "スタンドアロン .tar.gz / Homebrew",
      "linux.tar.desc": "Swift 未導入の Linux 環境でも動作するランタイム同梱アーカイブ、または Homebrew で導入できます。",
      "quickstart.title": "導入後のクイックスタート",
      "quickstart.desc": "インストール後、まずは Studio アプリまたは OpenAI 互換 API サーバーを起動してモデルを読み込みます。",
      "quickstart.note": "GPU 推論の要件：macOS は Apple Silicon（macOS 14+ / Metal 3・M5 は Metal 4 自動有効化）、Windows / Linux は Vulkan 1.2+ 対応 GPU ドライバ（未搭載環境では CPU SIMD バックエンドへ自動フォールバック）が必要です。",
      "verify.title": "ダウンロードファイルの検証・セキュリティ",
      "verify.sub": "すべての公開アーカイブは GitHub Actions 上でビルドされ、SHA-256 チェックサムおよび GitHub Artifact Attestations（Sigstore Build Provenance）で改ざんがないことを検証できます。",
      "verify.att.title": "GitHub Artifact Attestations（全 OS 共通）",
      "verify.att.desc": "GitHub CLI（gh）を使い、対象ファイルが mitsuharu/amatsubame の公式ワークフローで生成されたことを暗号学的に検証できます。",
      "verify.mac.title": "macOS 署名・公証 ＆ SHA-256 検証",
      "verify.mac.desc": "macOS の DMG / .app の Developer ID 署名・Apple 公証チケット、および SHA256SUMS.txt の一致を確認できます。",
      "support.title": "サポート・ドキュメント",
      "support.sub": "不具合報告・機能要望・導入時の質問は GitHub Issues またはドキュメントをご参照ください。",
      "support.issues.title": "不具合報告・質問（GitHub Issues）",
      "support.issues.desc": "OS・GPU・モデル形式（GGUF など）とログを添えて Issue を作成してください。",
      "support.issues.link": "GitHub Issues を開く →",
      "support.docs.title": "セットアップ・学習ドキュメント",
      "support.docs.desc": "詳細な環境構築・アーキテクチャ・パフォーマンス実測値・学習教材（docs/learn/）を公開しています。",
      "support.docs.link": "リポジトリのドキュメントを見る →",
      "support.privacy.title": "プライバシーポリシー",
      "support.privacy.desc": "データ収集ゼロ・ローカル保存方針・ネットワーク通信が発生する条件を明文化しています。",
      "support.privacy.link": "プライバシーポリシーを読む →",
      "footer.copy": "MIT License · Built from scratch in Swift 6",
      "copy": "コピー",
      "copied": "コピー済み",

      /* Privacy Page */
      "privacy.title": "プライバシーポリシー",
      "privacy.meta": "最終更新日: 2027 年 1 月 1 日 · 対象アプリ: amatsubame / amatsubame Studio (Bundle ID: app.amatsubame.studio)",
      "privacy.s1.h": "1. 基本方針（データ収集ゼロ）",
      "privacy.s1.p": "amatsubame および amatsubame Studio（以下「本アプリ」）は、ユーザーのプライバシーを最優先に設計された 100% ローカル実行型の LLM 推論エンジンです。開発者は、本アプリを通じて個人情報、プロンプト、生成された応答、チャット履歴、添付画像、ローカル RAG 対象文書、使用統計（テレメトリ）、クラッシュレポートを一切収集・送信・保存・販売しません。",
      "privacy.s2.h": "2. 端末内に保存されるデータ",
      "privacy.s2.p": "本アプリの動作に必要なデータは以下のとおりすべてユーザーの端末内にのみ保存され、ユーザー自身がいつでも閲覧・削除できます。",
      "privacy.s2.li1": "アプリ設定・エンジン設定（config.json）",
      "privacy.s2.li2": "会話セッション履歴（sessions/）",
      "privacy.s2.li3": "推論高速化用キャッシュ（prompt-cache/・pipeline-cache/）",
      "privacy.s2.li4": "ユーザーがダウンロードまたは指定したローカルモデルファイル（GGUF 等）",
      "privacy.s2.p2": "保存先は通常配布版では ~/.amatsubame/、macOS App Sandbox 環境ではアプリコンテナ内の Application Support/amatsubame/ です。",
      "privacy.s3.h": "3. ネットワーク通信が発生する条件",
      "privacy.s3.p": "本アプリはバックグラウンドで勝手に外部へ情報を送信しません。ネットワーク通信は以下のとおりユーザーが明示的に操作した場合、またはローカルループバック通信に限定されます。",
      "privacy.s3.li1": "モデルダウンロード：ユーザーが Studio UI 等から Hugging Face のモデルダウンロードを実行した場合（対象リポジトリとの通信のみ）",
      "privacy.s3.li2": "アップデート確認（スタンドアロン配布版のみ）：ユーザーが更新確認または amatsubame update を実行した場合（GitHub Releases API との通信のみ）",
      "privacy.s3.li3": "ローカル API / Studio UI：既定では端末内のループバック（127.0.0.1）のみに待ち受けます。LAN 共有（--host 0.0.0.0）はユーザーが明示的に指定した場合に限り有効になります。",
      "privacy.s4.h": "4. 第三者への提供・外部解析ツール",
      "privacy.s4.p": "本アプリには広告 SDK、アナリティクス SDK、トラッキングツールは一切組み込まれていません。第三者へのデータ提供も行いません。",
      "privacy.s5.h": "5. 児童のプライバシー",
      "privacy.s5.p": "本アプリは年齢を問わず一切の個人情報を収集しないため、13 歳未満の児童からも個人情報を収集することはありません。",
      "privacy.s6.h": "6. 免責事項・オープンソースライセンス",
      "privacy.s6.p": "本アプリは MIT License のもと「現状有姿（AS IS）」で提供されます。ローカルで実行する外部 LLM モデルのライセンス遵守および生成内容の確認はユーザーの責任において行ってください。",
      "privacy.s7.h": "7. 本ポリシーの変更",
      "privacy.s7.p": "本ポリシーの内容は必要に応じて改定される場合があります。重要な変更がある場合は本ページおよび公式リポジトリにて告知します。",
      "privacy.s8.h": "8. お問い合わせ・サポート",
      "privacy.s8.p": "開発者（Mitsuharu Emoto）への本ポリシー・本アプリに関するお問い合わせは、公式 GitHub リポジトリの Issues（https://github.com/mitsuharu/amatsubame/issues）よりご連絡ください。"
    },
    en: {
      "nav.features": "Features",
      "nav.install": "Install",
      "nav.verify": "Verify",
      "nav.support": "Support",
      "nav.privacy": "Privacy",
      "hero.badge.swift": "Pure Swift 6",
      "hero.badge.deps": "Zero Inference Dependencies",
      "hero.badge.license": "MIT License",
      "hero.badge.version": "Checking latest release...",
      "hero.title": "Fast Local LLM Inference Engine & Studio Built from Scratch in Swift 6",
      "hero.sub": "amatsubame is a native local LLM inference engine and desktop Studio app engineered in Swift 6. With native Metal 4 on Apple Silicon and Vulkan Compute + AVX2 SIMD hybrid MoE offload on Windows & Linux, you can run models like Qwen4-35B-A3B privately on your own hardware.",
      "hero.cta.install": "Get Started",
      "hero.cta.releases": "GitHub Releases",
      "hero.cta.source": "View on GitHub",
      "metric.privacy.label": "Privacy",
      "metric.privacy.val": "100% Local · Zero Telemetry",
      "metric.backends.label": "Backends",
      "metric.backends.val": "Metal 4 / Vulkan Compute / CPU SIMD",
      "metric.api.label": "Compatibility",
      "metric.api.val": "OpenAI-Compatible API & Agent Harnesses",
      "metric.trust.label": "Supply Chain",
      "metric.trust.val": "Apple Notarized · SHA-256 · Sigstore",
      "features.title": "Why amatsubame",
      "features.sub": "Every core component—tensors, quantization, tiered MoE offload, Metal & Vulkan kernels, and model graphs—is implemented from scratch without external inference runtimes.",
      "feat.1.title": "Pure Swift 6 Native Core",
      "feat.1.desc": "No Python, CUDA toolkit, or external inference runtime required. Launches fast with a self-contained binary and shader bundle.",
      "feat.2.title": "Metal 4 & Vulkan Hybrid Acceleration",
      "feat.2.desc": "Uses Unified Memory zero-copy mmap and Metal 4 Neural Accelerators on Apple Silicon, and Vulkan CoopMat + hybrid MoE offload on Windows/Linux for 12–16 GB VRAM GPUs.",
      "feat.3.title": "amatsubame Studio Desktop App",
      "feat.3.desc": "Includes native chat sessions, reasoning display, GGUF model manager, Local Folder RAG with BM25 citations, and real-time VRAM / tok/s monitoring.",
      "feat.4.title": "OpenAI-Compatible API & Harnesses",
      "feat.4.desc": "Supports tools / tool_calls, reasoning_content, JSON structured outputs, and Vision inputs, with one-click configs for Codex CLI, OpenCode, Continue, Aider, Cline, and dsh.",
      "feat.5.title": "Signed, Notarized & Attested Releases",
      "feat.5.desc": "macOS Direct builds are Developer ID signed, Apple notarized, and stapled. All release artifacts ship with SHA-256 checksums and GitHub Artifact Attestations (Sigstore).",
      "feat.6.title": "Privacy by Design",
      "feat.6.desc": "Prompts, chat histories, and local RAG documents never leave your machine. The built-in API server binds strictly to 127.0.0.1 by default.",
      "install.title": "Installation",
      "install.sub": "Select your operating system below for installation steps and commands. No Swift toolchain is required.",
      "tab.macos": "macOS (Apple Silicon)",
      "tab.windows": "Windows (x86_64)",
      "tab.linux": "Linux / Ubuntu (x86_64)",
      "tag.recommended": "Recommended",
      "tag.cli": "CLI / Developers",
      "macos.dmg.title": "Direct .dmg Installer (Studio App)",
      "macos.dmg.desc": "For Apple Silicon Macs (M1–M5, macOS 14+). Signed with Developer ID and notarized by Apple for smooth Gatekeeper launch.",
      "macos.dmg.step1": "Download amatsubame-vX.Y.Z-macos-arm64.dmg from GitHub Releases.",
      "macos.dmg.step2": "Open the DMG and drag Amatsubame.app into your Applications folder.",
      "macos.dmg.step3": "Launch Amatsubame from Applications to open the native Studio window.",
      "macos.dmg.btn": "Open Latest macOS Release",
      "macos.brew.title": "Homebrew / CLI Prebuilt (.tar.gz)",
      "macos.brew.desc": "Ideal if you want the amatsubame CLI, OpenAI-compatible server, and Studio from Terminal.",
      "win.setup.title": "Windows Installer (.exe)",
      "win.setup.desc": "For Windows 10 / 11 (x86_64, Vulkan GPU / automatic CPU fallback). Installs per-user with no admin prompt, registering the Start Menu app shortcut, Uninstaller, and user PATH.",
      "win.setup.step1": "Download and run amatsubame-vX.Y.Z-windows-x86_64-setup.exe from GitHub Releases.",
      "win.setup.step2": "After finishing the wizard, open amatsubame Studio from the Start Menu (update anytime via amatsubame update).",
      "win.zip.title": "Portable Prebuilt (.zip) & CLI / winget",
      "win.zip.desc": "Extract and double-click amatsubame.exe to launch Studio directly. winget and the repository install script are also supported.",
      "win.zip.btn": "Open Latest Windows Release",
      "linux.deb.title": "Ubuntu / Debian Package (.deb)",
      "linux.deb.desc": "For Ubuntu 24.04 / 26.04 (x86_64). Registers /usr/bin/amatsubame and the desktop launcher automatically.",
      "linux.tar.title": "Standalone .tar.gz / Homebrew",
      "linux.tar.desc": "Use the self-contained archive with bundled Swift runtime libraries, or install via Homebrew on Linux.",
      "quickstart.title": "Quick Start",
      "quickstart.desc": "After installing, launch the desktop Studio or start the local OpenAI-compatible API server:",
      "quickstart.note": "GPU requirements: Apple Silicon (macOS 14+ / Metal 3, Metal 4 auto-enabled on M5) on macOS, or a Vulkan 1.2+ capable GPU driver on Windows/Linux (automatically falls back to CPU SIMD when no GPU is present).",
      "verify.title": "Verification & Security",
      "verify.sub": "All official release assets are built on GitHub Actions and verified via SHA-256 checksums and GitHub Artifact Attestations (Sigstore Build Provenance).",
      "verify.att.title": "GitHub Artifact Attestations (All OS)",
      "verify.att.desc": "Use GitHub CLI (gh) to cryptographically verify that your downloaded archive was built by the official mitsuharu/amatsubame workflow.",
      "verify.mac.title": "macOS Notarization & SHA-256 Check",
      "verify.mac.desc": "Verify the Apple notarization staple, Developer ID code signature, and SHA256SUMS.txt checksum.",
      "support.title": "Support & Documentation",
      "support.sub": "Need help, found a bug, or want to request a feature? Reach out via GitHub Issues or browse the documentation.",
      "support.issues.title": "Bug Reports & Questions (GitHub Issues)",
      "support.issues.desc": "Please include your OS, GPU model, GGUF quantization format, and relevant logs.",
      "support.issues.link": "Open GitHub Issues →",
      "support.docs.title": "Setup & Architecture Docs",
      "support.docs.desc": "Explore setup guides, architecture specs, benchmarks, and learning articles in docs/learn/.",
      "support.docs.link": "Browse Repository Docs →",
      "support.privacy.title": "Privacy Policy",
      "support.privacy.desc": "Read our zero-telemetry commitment, local storage locations, and network behavior details.",
      "support.privacy.link": "Read Privacy Policy →",
      "footer.copy": "MIT License · Built from scratch in Swift 6",
      "copy": "Copy",
      "copied": "Copied",

      /* Privacy Page */
      "privacy.title": "Privacy Policy",
      "privacy.meta": "Last updated: January 1, 2027 · Applies to: amatsubame / amatsubame Studio (Bundle ID: app.amatsubame.studio)",
      "privacy.s1.h": "1. Zero Data Collection",
      "privacy.s1.p": "amatsubame and amatsubame Studio (the \"App\") are 100% local LLM inference tools designed with privacy first. The developer does not collect, transmit, store, sell, or share any personal data, prompts, model outputs, chat histories, attached images, local RAG documents, telemetry, or crash reports.",
      "privacy.s2.h": "2. Local-Only Data Storage",
      "privacy.s2.p": "All data created or used by the App remains strictly on your local device and can be inspected or deleted at any time:",
      "privacy.s2.li1": "Application and engine configuration (config.json)",
      "privacy.s2.li2": "Saved chat sessions (sessions/)",
      "privacy.s2.li3": "Local performance caches (prompt-cache/ and pipeline-cache/)",
      "privacy.s2.li4": "Model weight files (e.g., GGUF) downloaded or selected by you",
      "privacy.s2.p2": "By default, data is stored in ~/.amatsubame/ for standalone builds, or inside Application Support/amatsubame/ within the app container on sandboxed macOS builds.",
      "privacy.s3.h": "3. When Network Access Occurs",
      "privacy.s3.p": "The App never phones home in the background. Network activity occurs strictly in the following cases:",
      "privacy.s3.li1": "User-initiated model downloads: When you explicitly download a model from Hugging Face inside the App.",
      "privacy.s3.li2": "User-initiated update checks (standalone builds only): When you click Check for Updates or run amatsubame update (queries GitHub Releases API).",
      "privacy.s3.li3": "Localhost server: The Studio UI and OpenAI-compatible API listen only on 127.0.0.1 by default. LAN access (--host 0.0.0.0) is enabled only if you explicitly request it.",
      "privacy.s4.h": "4. Third-Party Services & Tracking",
      "privacy.s4.p": "The App contains no advertising SDKs, analytics trackers, or third-party data brokers.",
      "privacy.s5.h": "5. Children's Privacy",
      "privacy.s5.p": "Because the App collects zero personal data from any user, it does not knowingly collect personal information from children under 13.",
      "privacy.s6.h": "6. Disclaimer & Open-Source License",
      "privacy.s6.p": "The App is provided \"AS IS\" under the MIT License. Users are responsible for complying with the licenses of any third-party LLM weights they load locally and for reviewing generated outputs.",
      "privacy.s7.h": "7. Changes to This Policy",
      "privacy.s7.p": "This Privacy Policy may be updated as needed. Material updates will be posted on this page and in the official repository.",
      "privacy.s8.h": "8. Contact & Support",
      "privacy.s8.p": "For questions regarding this Privacy Policy or the App, please contact the developer (Mitsuharu Emoto) via GitHub Issues: https://github.com/mitsuharu/amatsubame/issues"
    }
  };

  function resolveInitialLang() {
    const params = new URLSearchParams(window.location.search);
    const q = params.get("lang");
    if (q === "ja" || q === "en") return q;
    try {
      const saved = localStorage.getItem("amatsubame-site-lang");
      if (saved === "ja" || saved === "en") return saved;
    } catch (_) {}
    return (navigator.language || "").toLowerCase().startsWith("ja") ? "ja" : "en";
  }

  let currentLang = resolveInitialLang();

  function applyLang(lang) {
    currentLang = lang === "en" ? "en" : "ja";
    document.documentElement.lang = currentLang;
    const dict = I18N[currentLang];
    document.querySelectorAll("[data-i18n]").forEach((node) => {
      const key = node.getAttribute("data-i18n");
      if (dict[key] !== undefined) {
        node.textContent = dict[key];
      }
    });
    const langBtn = document.getElementById("langToggleBtn");
    if (langBtn) {
      langBtn.textContent = currentLang === "ja" ? "EN" : "日本語";
      langBtn.setAttribute("aria-label", currentLang === "ja" ? "Switch to English" : "日本語に切り替え");
    }
    document.querySelectorAll(".copy-btn").forEach((btn) => {
      if (!btn.classList.contains("copied")) {
        btn.textContent = dict["copy"];
      }
    });
    try {
      localStorage.setItem("amatsubame-site-lang", currentLang);
    } catch (_) {}
    if (window.__amatsubameLatestTag) {
      updateVersionBadge(window.__amatsubameLatestTag);
    }
  }

  function resolveInitialTheme() {
    try {
      const saved = localStorage.getItem("amatsubame-site-theme");
      if (saved === "light" || saved === "dark") return saved;
    } catch (_) {}
    return window.matchMedia && window.matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark";
  }

  function applyTheme(theme) {
    const resolved = theme === "light" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", resolved);
    const btn = document.getElementById("themeToggleBtn");
    if (btn) {
      btn.textContent = resolved === "light" ? "☾" : "☀";
      btn.title = resolved === "light" ? "Dark theme" : "Light theme";
    }
    try {
      localStorage.setItem("amatsubame-site-theme", resolved);
    } catch (_) {}
  }

  function selectOsTab(os) {
    document.querySelectorAll(".os-tab").forEach((btn) => {
      const active = btn.getAttribute("data-os") === os;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", active ? "true" : "false");
    });
    document.querySelectorAll(".os-panel").forEach((panel) => {
      panel.classList.toggle("active", panel.getAttribute("data-os-panel") === os);
    });
  }

  function detectVisitorOs() {
    const ua = (navigator.userAgent || "").toLowerCase();
    if (ua.includes("mac os") || ua.includes("macintosh")) return "macos";
    if (ua.includes("windows")) return "windows";
    if (ua.includes("linux") || ua.includes("x11")) return "linux";
    return "macos";
  }

  function updateVersionBadge(tag) {
    window.__amatsubameLatestTag = tag;
    const el = document.getElementById("latestVersionBadge");
    if (el) {
      el.textContent = currentLang === "ja" ? `最新リリース: ${tag}` : `Latest: ${tag}`;
    }
    const cleanVer = tag.replace(/^v/, "");
    document.querySelectorAll("[data-ver-template]").forEach((node) => {
      const tpl = node.getAttribute("data-ver-template");
      if (tpl) {
        node.textContent = tpl.replace(/__TAG__/g, tag).replace(/__VER__/g, cleanVer);
      }
    });
  }

  async function fetchLatestRelease() {
    const badge = document.getElementById("latestVersionBadge");
    if (!badge) return;
    try {
      const res = await fetch("https://api.github.com/repos/mitsuharu/amatsubame/releases/latest", {
        headers: { Accept: "application/vnd.github+json" }
      });
      if (!res.ok) throw new Error("HTTP " + res.status);
      const data = await res.json();
      if (data && typeof data.tag_name === "string" && /^v\d+\.\d+\.\d+$/.test(data.tag_name)) {
        updateVersionBadge(data.tag_name);
        return;
      }
    } catch (_) {}
    updateVersionBadge("v1.0.3");
  }

  document.addEventListener("DOMContentLoaded", () => {
    applyTheme(resolveInitialTheme());
    applyLang(currentLang);

    const langBtn = document.getElementById("langToggleBtn");
    if (langBtn) {
      langBtn.addEventListener("click", () => applyLang(currentLang === "ja" ? "en" : "ja"));
    }

    const themeBtn = document.getElementById("themeToggleBtn");
    if (themeBtn) {
      themeBtn.addEventListener("click", () => {
        const cur = document.documentElement.getAttribute("data-theme");
        applyTheme(cur === "light" ? "dark" : "light");
      });
    }

    const tabs = document.querySelectorAll(".os-tab");
    if (tabs.length > 0) {
      tabs.forEach((btn) => {
        btn.addEventListener("click", () => selectOsTab(btn.getAttribute("data-os")));
      });
      selectOsTab(detectVisitorOs());
    }

    document.querySelectorAll(".copy-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const code = btn.parentElement && btn.parentElement.querySelector("pre");
        if (!code) return;
        try {
          await navigator.clipboard.writeText(code.textContent.trim());
          btn.classList.add("copied");
          btn.textContent = I18N[currentLang]["copied"];
          setTimeout(() => {
            btn.classList.remove("copied");
            btn.textContent = I18N[currentLang]["copy"];
          }, 1600);
        } catch (_) {}
      });
    });

    fetchLatestRelease();
  });
})();
