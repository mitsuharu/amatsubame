import Foundation

// DeepSeek Harness (`dsh`) の ~/.dsh/settings.yaml へそのまま貼り付けて使える
// プロバイダー設定 YAML・環境変数・テスト用 curl コマンドを生成するヘルパ。
public struct DeepSeekHarnessConfig: Sendable, Codable, Equatable {
  public let providerKey: String
  public let displayName: String
  public let baseURL: String
  public let apiKeyEnv: String
  public let modelId: String
  public let modelDisplayName: String
  public let yaml: String
  public let shellExport: String
  public let curlExample: String

  enum CodingKeys: String, CodingKey {
    case providerKey = "provider_key"
    case displayName = "display_name"
    case baseURL = "base_url"
    case apiKeyEnv = "api_key_env"
    case modelId = "model_id"
    case modelDisplayName = "model_display_name"
    case yaml
    case shellExport = "shell_export"
    case curlExample = "curl_example"
  }

  public static func generate(
    host: String = "127.0.0.1",
    port: UInt16 = 8080,
    modelId: String,
    modelDisplayName: String? = nil,
    providerKey: String = "amatsubame-local",
    displayName: String = "Amatsubame Local",
    apiKeyEnv: String = "AMATSUBAME_API_KEY"
  ) -> DeepSeekHarnessConfig {
    let resolvedHost = (host == "0.0.0.0" || host.isEmpty) ? "127.0.0.1" : host
    let baseURL = "http://\(resolvedHost):\(port)/v1"
    let resolvedModel = modelId.isEmpty ? "Qwen4-35B-A3B-UD-Q4_K_M" : modelId
    let resolvedModelName = modelDisplayName ?? resolvedModel

    let yaml = """
      # ~/.dsh/settings.yaml に追記してください
      llm-pi-ai:
        providers:
          \(providerKey):
            displayName: "\(escapeQuoted(displayName))"
            api: openai-completions
            baseURL: "\(escapeQuoted(baseURL))"
            apiKeyEnv: "\(escapeQuoted(apiKeyEnv))"
            models:
              - id: "\(escapeQuoted(resolvedModel))"
                name: "\(escapeQuoted(resolvedModelName))"
      """

    let shellExport = "export \(apiKeyEnv)=local"

    let curlExample = """
      curl -sS "\(baseURL)/chat/completions" \\
        -H "Content-Type: application/json" \\
        -H "Authorization: Bearer local" \\
        -d '{
          "model": "\(escapeQuoted(resolvedModel))",
          "messages": [{"role": "user", "content": "こんにちは！"}],
          "stream": true
        }'
      """

    return DeepSeekHarnessConfig(
      providerKey: providerKey,
      displayName: displayName,
      baseURL: baseURL,
      apiKeyEnv: apiKeyEnv,
      modelId: resolvedModel,
      modelDisplayName: resolvedModelName,
      yaml: yaml,
      shellExport: shellExport,
      curlExample: curlExample
    )
  }

  fileprivate static func escapeQuoted(_ text: String) -> String {
    text
      .replacingOccurrences(of: "\\", with: "\\\\")
      .replacingOccurrences(of: "\"", with: "\\\"")
  }
}

// MARK: - マルチハーネス設定ジェネレータ（dsh / OpenCode / Continue / Aider / Cline）

public struct HarnessConfigEntry: Sendable, Codable, Equatable {
  public let id: String
  public let name: String
  public let configPath: String
  public let format: String
  public let description: String
  public let snippet: String
  public let command: String?

  enum CodingKeys: String, CodingKey {
    case id
    case name
    case configPath = "config_path"
    case format
    case description
    case snippet
    case command
  }

  public init(
    id: String,
    name: String,
    configPath: String,
    format: String,
    description: String,
    snippet: String,
    command: String? = nil
  ) {
    self.id = id
    self.name = name
    self.configPath = configPath
    self.format = format
    self.description = description
    self.snippet = snippet
    self.command = command
  }
}

public struct HarnessConfigBundle: Sendable, Codable, Equatable {
  public let baseURL: String
  public let modelId: String
  public let curlExample: String
  public let harnesses: [HarnessConfigEntry]

  enum CodingKeys: String, CodingKey {
    case baseURL = "base_url"
    case modelId = "model_id"
    case curlExample = "curl_example"
    case harnesses
  }

  public static func generate(
    host: String = "127.0.0.1",
    port: UInt16 = 8080,
    modelId: String
  ) -> HarnessConfigBundle {
    let dsh = DeepSeekHarnessConfig.generate(host: host, port: port, modelId: modelId)
    let baseURL = dsh.baseURL
    let model = dsh.modelId
    let escapedURL = DeepSeekHarnessConfig.escapeQuoted(baseURL)
    let escapedModel = DeepSeekHarnessConfig.escapeQuoted(model)

    // 1. DeepSeek Harness (dsh)
    let dshEntry = HarnessConfigEntry(
      id: "dsh",
      name: "DeepSeek Harness (dsh)",
      configPath: "~/.dsh/settings.yaml",
      format: "yaml",
      description:
        "DeepSeek Harness のカスタムプロバイダー設定です。tools / tool_calls と reasoning_content の履歴再生に対応します。",
      snippet: dsh.yaml,
      command: dsh.shellExport
    )

    // 2. OpenCode (公式 https://opencode.ai/config.json の Config.ProviderEncoded 準拠)
    let opencodeJSON = """
      {
        "$schema": "https://opencode.ai/config.json",
        "model": "amatsubame/\(escapedModel)",
        "providers": {
          "amatsubame": {
            "name": "Amatsubame Local",
            "package": "@ai-sdk/openai-compatible",
            "env": ["AMATSUBAME_API_KEY"],
            "settings": {
              "baseURL": "\(escapedURL)"
            },
            "compatibility": {
              "reasoningField": "reasoning_content"
            },
            "models": {
              "\(escapedModel)": {
                "name": "\(escapedModel)"
              }
            }
          }
        }
      }
      """
    let opencodeEntry = HarnessConfigEntry(
      id: "opencode",
      name: "OpenCode",
      configPath: "~/.config/opencode/opencode.json（またはプロジェクト直下の opencode.json）",
      format: "json",
      description:
        "OpenCode の公式 JSON Schema 準拠設定です。reasoning_content と OpenAI 互換ツール呼び出しをそのまま利用できます。",
      snippet: opencodeJSON,
      command: "export AMATSUBAME_API_KEY=local && opencode"
    )

    // 3. Continue (VS Code / JetBrains)
    let continueYAML = """
      # ~/.continue/config.yaml
      name: Amatsubame Local
      version: 1.0.0
      schema: v1

      models:
        - name: \(escapedModel) (amatsubame)
          provider: openai
          model: "\(escapedModel)"
          apiBase: "\(escapedURL)"
          apiKey: "local"
          roles:
            - chat
            - edit
            - apply
            - summarize
      """
    let continueEntry = HarnessConfigEntry(
      id: "continue",
      name: "Continue (VS Code / JetBrains)",
      configPath: "~/.continue/config.yaml",
      format: "yaml",
      description: "VS Code / JetBrains 拡張 Continue からローカル推論モデルをチャット・編集・要約に利用する設定です。",
      snippet: continueYAML,
      command: nil
    )

    // 4. Aider (CLI コーディングエージェント)
    let aiderSnippet = """
      export OPENAI_API_BASE="\(escapedURL)"
      export OPENAI_API_KEY="local"
      aider --model "openai/\(escapedModel)"
      """
    let aiderEntry = HarnessConfigEntry(
      id: "aider",
      name: "Aider",
      configPath: "シェル環境変数 / ~/.aider.conf.yml",
      format: "sh",
      description: "ターミナルから git 連携コーディングを行う Aider を amatsubame へ接続するコマンドです。",
      snippet: aiderSnippet,
      command:
        "aider --openai-api-base \"\(escapedURL)\" --openai-api-key local --model \"openai/\(escapedModel)\""
    )

    // 5. OpenAI Codex CLI (Responses API: wire_api = "responses")
    let codexTOML = """
      # ~/.codex/config.toml
      model = "\(escapedModel)"
      model_provider = "amatsubame"

      [model_providers.amatsubame]
      name = "Amatsubame Local"
      base_url = "\(escapedURL)"
      wire_api = "responses"
      env_key = "AMATSUBAME_API_KEY"
      """
    let codexEntry = HarnessConfigEntry(
      id: "codex",
      name: "OpenAI Codex CLI",
      configPath: "~/.codex/config.toml",
      format: "toml",
      description:
        "OpenAI Codex CLI から Responses API（POST /v1/responses）経由でローカル推論モデルへ直接接続する設定です。",
      snippet: codexTOML,
      command: "export AMATSUBAME_API_KEY=local && codex"
    )

    // 6. Cline / Roo Code (VS Code)
    let clineSnippet = """
      API Provider : OpenAI Compatible
      Base URL     : \(baseURL)
      API Key      : local
      Model ID     : \(model)
      """
    let clineEntry = HarnessConfigEntry(
      id: "cline",
      name: "Cline / Roo Code (VS Code)",
      configPath: "VS Code 拡張設定画面 → API Provider: OpenAI Compatible",
      format: "text",
      description: "Cline または Roo Code の設定画面で「OpenAI Compatible」を選び、以下の 4 項目を入力してください。",
      snippet: clineSnippet,
      command: nil
    )

    return HarnessConfigBundle(
      baseURL: baseURL,
      modelId: model,
      curlExample: dsh.curlExample,
      harnesses: [dshEntry, codexEntry, opencodeEntry, continueEntry, aiderEntry, clineEntry]
    )
  }

  public func entry(for id: String) -> HarnessConfigEntry? {
    harnesses.first { $0.id.lowercased() == id.lowercased() }
  }
}
