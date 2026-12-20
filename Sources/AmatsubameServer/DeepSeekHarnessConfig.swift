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
            displayName: "\(escapeYAML(displayName))"
            api: openai-completions
            baseURL: "\(escapeYAML(baseURL))"
            apiKeyEnv: "\(escapeYAML(apiKeyEnv))"
            models:
              - id: "\(escapeYAML(resolvedModel))"
                name: "\(escapeYAML(resolvedModelName))"
      """

    let shellExport = "export \(apiKeyEnv)=local"

    let curlExample = """
      curl -sS "\(baseURL)/chat/completions" \\
        -H "Content-Type: application/json" \\
        -H "Authorization: Bearer local" \\
        -d '{
          "model": "\(escapeYAML(resolvedModel))",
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

  private static func escapeYAML(_ text: String) -> String {
    text
      .replacingOccurrences(of: "\\", with: "\\\\")
      .replacingOccurrences(of: "\"", with: "\\\"")
  }
}
