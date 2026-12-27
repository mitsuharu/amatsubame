import Foundation

// Prefill チャンク・デコーダ層・Vision ブロック境界へ伝播させるスレッドセーフなキャンセル通知トークン。
// 明示的な cancel() 呼び出しに加え、HTTP ソケット切断検知プローブを任意に組み合わせられる。
public final class InferenceCancellationToken: @unchecked Sendable {
  private let lock = NSLock()
  private var cancelledFlag = false
  private let probe: (@Sendable () -> Bool)?

  public init(probe: (@Sendable () -> Bool)? = nil) {
    self.probe = probe
  }

  public func cancel() {
    lock.lock()
    cancelledFlag = true
    lock.unlock()
  }

  public var isCancelled: Bool {
    lock.lock()
    let local = cancelledFlag
    lock.unlock()
    if local { return true }
    if let probe, probe() {
      cancel()
      return true
    }
    return false
  }
}
