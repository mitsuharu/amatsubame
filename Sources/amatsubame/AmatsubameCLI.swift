import AmatsubameCore

@main
struct AmatsubameCLI {
  static func main() {
    let args = Array(CommandLine.arguments.dropFirst())
    if args.contains("--version") || args.contains("-v") {
      print("\(AmatsubameInfo.name) \(AmatsubameInfo.version)")
      return
    }
    print(
      """
      \(AmatsubameInfo.name) \(AmatsubameInfo.version) (target: \(AmatsubameInfo.targetModel))
      Usage: amatsubame [--version | --help]
      """
    )
  }
}
