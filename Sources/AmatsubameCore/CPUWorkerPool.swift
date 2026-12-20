import CAmatsubameSIMD
import Foundation

// Linux / Windows / macOS 共通で動作する超低レイテンシ常駐ワーカースレッドプール。
// 推論中の連続ディスパッチ（1 トークンあたり 80 バリア）では C11 アトミックスピンで
// ~0.5us 同期を実現し、アイドル時（数 ms 経過後）は NSCondition へ自動スリープして CPU 負荷を 0% に保つ。
public final class CPUWorkerPool: @unchecked Sendable {
  public static let shared = CPUWorkerPool()

  private final class SharedState: @unchecked Sendable {
    let threadCount: Int
    let barrierPtr: UnsafeMutablePointer<amatsubame_barrier_state>
    let workerCond = NSCondition()
    var count: Int = 0
    var rangeBody: (@Sendable (Int, Int) -> Void)?

    init(threadCount: Int) {
      self.threadCount = threadCount
      self.barrierPtr = UnsafeMutablePointer<amatsubame_barrier_state>.allocate(capacity: 1)
      amatsubame_barrier_init(barrierPtr)
    }

    deinit {
      barrierPtr.deallocate()
    }
  }

  public let threadCount: Int

  // 推論の層間待機（GPU 非 MoE 演算 ~0.2-1.5ms）をカバーしつつ、アイドル時は速やかにスリープするスピン回数。
  private static let workerSpinCount: Int32 = 120_000

  private let invokeLock = NSLock()
  private let state: SharedState

  public init(threadCount: Int? = nil) {
    let envCount = ProcessInfo.processInfo.environment["AMATSUBAME_CPU_THREADS"].flatMap(Int.init)
    let hwThreads = max(1, ProcessInfo.processInfo.activeProcessorCount)
    // 物理コア相当（論理スレッドの半分〜最大 8）を既定にし、メモリ帯域競合とキャッシュスラッシングを抑える。
    let defaultCount = max(1, min(8, hwThreads >= 12 ? (hwThreads / 2) : hwThreads))
    let resolved = max(1, threadCount ?? envCount ?? defaultCount)
    self.threadCount = resolved
    let sharedState = SharedState(threadCount: resolved)
    self.state = sharedState

    if resolved > 1 {
      for workerIndex in 1..<resolved {
        let thread = Thread {
          Self.workerLoop(state: sharedState, workerIndex: workerIndex)
        }
        thread.name = "amatsubame-cpu-worker-\(workerIndex)"
        thread.start()
      }
    }
  }

  deinit {
    state.workerCond.lock()
    amatsubame_barrier_shutdown(state.barrierPtr)
    state.workerCond.broadcast()
    state.workerCond.unlock()
  }

  // [0..<count) を threadCount 並列の範囲 [start, end) として実行する（1 スレッド 1 呼び出し）。
  public func parallelForRange(
    count: Int,
    minChunkPerThread: Int = 1,
    _ body: @escaping @Sendable (Int, Int) -> Void
  ) {
    guard count > 0 else { return }
    if threadCount <= 1 || count < minChunkPerThread * 2 {
      body(0, count)
      return
    }

    let activeThreads = min(threadCount, max(1, count / max(minChunkPerThread, 1)))
    if activeThreads <= 1 {
      body(0, count)
      return
    }

    // 同一スレッドからの再入や複数リクエスト競合時は直列フォールバックしてデッドロックを防ぐ。
    guard invokeLock.try() else {
      body(0, count)
      return
    }
    defer { invokeLock.unlock() }

    let workerCount = Int32(threadCount - 1)
    state.count = count
    state.rangeBody = body
    _ = amatsubame_barrier_publish(state.barrierPtr, workerCount)

    // スリープ中のワーカーがいる場合のみ futex / NSCondition を叩く（推論中はゼロカーネルコール）。
    if amatsubame_barrier_has_sleepers(state.barrierPtr) != 0 {
      state.workerCond.lock()
      state.workerCond.broadcast()
      state.workerCond.unlock()
    }

    // Worker 0（呼び出しスレッド）担当範囲を即座に実行する。
    let w0End = count / threadCount
    if w0End > 0 {
      body(0, w0End)
    }

    amatsubame_barrier_wait_done(state.barrierPtr)
    state.rangeBody = nil
  }

  // [0..<count) を要素単位で並列実行する便宜ラッパー。
  public func parallelFor(
    count: Int,
    minChunkPerThread: Int = 1,
    _ body: @escaping @Sendable (Int) -> Void
  ) {
    parallelForRange(count: count, minChunkPerThread: minChunkPerThread) { start, end in
      var i = start
      while i < end {
        body(i)
        i += 1
      }
    }
  }

  private static func workerLoop(state: SharedState, workerIndex: Int) {
    var seenGeneration: UInt64 = 0
    let totalWorkers = state.threadCount
    let st = state.barrierPtr

    while true {
      let wokenBySpin = amatsubame_barrier_worker_spin_wait(
        st,
        seenGeneration,
        workerSpinCount
      )
      if wokenBySpin == 0 {
        // スピン上限を超えたためスリープへ移行する（Dekker SEQ_CST 順序で起床取りこぼしを防止）。
        state.workerCond.lock()
        amatsubame_barrier_inc_sleepers(st)
        while amatsubame_barrier_load_gen(st) == seenGeneration
          && amatsubame_barrier_is_shutdown(st) == 0
        {
          state.workerCond.wait()
        }
        amatsubame_barrier_dec_sleepers(st)
        state.workerCond.unlock()
      }

      if amatsubame_barrier_is_shutdown(st) != 0 {
        return
      }

      seenGeneration = amatsubame_barrier_load_gen(st)
      let count = state.count
      var body = state.rangeBody
      let start = (count * workerIndex) / totalWorkers
      let end = (count * (workerIndex + 1)) / totalWorkers
      if start < end, let fn = body {
        fn(start, end)
      }
      // 完了通知の前にクロージャ参照を手放し、メインスレッド解放時の競合を防ぐ。
      body = nil
      amatsubame_barrier_worker_done(st)
    }
  }
}
