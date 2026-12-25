import Foundation

// NSLock で保護されたスレッドセーフな可変状態ボックス。
// `@unchecked Sendable` をこの 1 型へ閉じ込めることで、利用側ストアが
// 素の `Sendable` として Strict Concurrency に適合できるようにする。
// macOS 15+ 限定の `Synchronization.Mutex` ではなく `NSLock` を用いる理由は、
// Package.swift が最小デプロイメントターゲットを固定せず Linux / Windows / macOS
// 共通の Swift 6.0+ 環境で警告なくビルドできるようにするため。
public final class LockedBox<Value>: @unchecked Sendable {
  private let lock = NSLock()
  private var value: Value

  public init(_ initialValue: Value) {
    self.value = initialValue
  }

  public func withLock<R>(_ body: (inout Value) throws -> R) rethrows -> R {
    lock.lock()
    defer { lock.unlock() }
    return try body(&value)
  }
}

extension LockedBox where Value: Sendable {
  public func read() -> Value {
    withLock { $0 }
  }
}
