import Foundation

#if canImport(Darwin)
  import Darwin
#elseif canImport(Glibc)
  import Glibc
#elseif os(Windows)
  import WinSDK
#endif

public enum MemoryAdvice: Sendable, Hashable {
  case normal
  case sequential
  case random
  case willNeed
}

// 読み取り専用のメモリマップ領域を管理する。
// 初期化後は不変であるため複数スレッドから安全に同時読み取りできる。
public final class MappedFile: @unchecked Sendable {
  public let url: URL
  public let byteCount: Int

  #if canImport(Darwin) || canImport(Glibc)
    private let basePointer: UnsafeMutableRawPointer?
  #elseif os(Windows)
    private let basePointer: UnsafeMutableRawPointer?
    private let mappingHandle: HANDLE?
    private let fileHandle: HANDLE?
    private let readHandleLock = NSLock()
    private var readHandlePool: [HANDLE] = []
  #else
    private let mappedData: Data
  #endif

  public init(contentsOf url: URL) throws {
    self.url = url

    #if canImport(Darwin) || canImport(Glibc)
      let path = url.path
      let fd = open(path, O_RDONLY)
      guard fd >= 0 else {
        throw WeightsError.fileOpenFailed(path: path, reason: String(cString: strerror(errno)))
      }
      defer { close(fd) }

      var statInfo = stat()
      guard fstat(fd, &statInfo) == 0 else {
        throw WeightsError.fileOpenFailed(path: path, reason: String(cString: strerror(errno)))
      }
      guard statInfo.st_size >= 0 else {
        throw WeightsError.fileOpenFailed(path: path, reason: "Negative file size reported.")
      }
      let size = Int(statInfo.st_size)
      self.byteCount = size

      // POSIX mmap はサイズ 0 に対して EINVAL を返すため、空ファイルはマップせず nil を保持する。
      if size == 0 {
        self.basePointer = nil
        return
      }

      let mapped = mmap(nil, size, PROT_READ, MAP_PRIVATE, fd, 0)
      if mapped == MAP_FAILED || mapped == nil {
        throw WeightsError.memoryMapFailed(path: path, reason: String(cString: strerror(errno)))
      }
      self.basePointer = mapped
    #elseif os(Windows)
      // Windows では Swift Foundation の Data(contentsOf:options:.mappedIfSafe) が大容量ファイルを
      // 真のメモリマップにせず全量ヒープコピーするため、Win32 CreateFileMappingW / MapViewOfFile を直接使う。
      let widePath: [UInt16] = url.standardizedFileURL.withUnsafeFileSystemRepresentation { cStr in
        guard let cStr else {
          return Array(url.path.utf16) + [0]
        }
        return Array(String(cString: cStr).utf16) + [0]
      }
      let shareFlags = DWORD(FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE)
      let flags = DWORD(FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN)
      let hFile = widePath.withUnsafeBufferPointer { ptr in
        CreateFileW(
          ptr.baseAddress,
          DWORD(GENERIC_READ),
          shareFlags,
          nil,
          DWORD(OPEN_EXISTING),
          flags,
          nil
        )
      }
      guard let hFile, hFile != INVALID_HANDLE_VALUE else {
        throw WeightsError.fileOpenFailed(
          path: url.path,
          reason: "CreateFileW failed (error \(GetLastError()))"
        )
      }

      var fileSize = LARGE_INTEGER()
      guard GetFileSizeEx(hFile, &fileSize) else {
        let err = GetLastError()
        CloseHandle(hFile)
        throw WeightsError.fileOpenFailed(
          path: url.path,
          reason: "GetFileSizeEx failed (error \(err))"
        )
      }
      guard fileSize.QuadPart >= 0 else {
        CloseHandle(hFile)
        throw WeightsError.fileOpenFailed(path: url.path, reason: "Negative file size reported.")
      }
      let size = Int(fileSize.QuadPart)
      self.byteCount = size

      // Win32 CreateFileMappingW はサイズ 0 に対してエラーを返すため、空ファイルはマップせず nil を保持する。
      if size == 0 {
        CloseHandle(hFile)
        self.basePointer = nil
        self.mappingHandle = nil
        self.fileHandle = nil
        return
      }

      guard let hMap = CreateFileMappingW(hFile, nil, DWORD(PAGE_READONLY), 0, 0, nil) else {
        let err = GetLastError()
        CloseHandle(hFile)
        throw WeightsError.memoryMapFailed(
          path: url.path,
          reason: "CreateFileMappingW failed (error \(err))"
        )
      }

      guard let view = MapViewOfFile(hMap, DWORD(FILE_MAP_READ), 0, 0, 0) else {
        let err = GetLastError()
        CloseHandle(hMap)
        CloseHandle(hFile)
        throw WeightsError.memoryMapFailed(
          path: url.path,
          reason: "MapViewOfFile failed (error \(err))"
        )
      }

      self.basePointer = view
      self.mappingHandle = hMap
      self.fileHandle = hFile
    #else
      do {
        let data = try Data(contentsOf: url, options: .mappedIfSafe)
        self.mappedData = data
        self.byteCount = data.count
      } catch {
        throw WeightsError.fileOpenFailed(path: url.path, reason: String(describing: error))
      }
    #endif
  }

  deinit {
    #if canImport(Darwin) || canImport(Glibc)
      if let pointer = basePointer, byteCount > 0 {
        munmap(pointer, byteCount)
      }
    #elseif os(Windows)
      readHandleLock.lock()
      let pooledHandles = readHandlePool
      readHandlePool.removeAll()
      readHandleLock.unlock()
      for h in pooledHandles {
        CloseHandle(h)
      }
      if let pointer = basePointer {
        UnmapViewOfFile(pointer)
      }
      if let hMap = mappingHandle {
        CloseHandle(hMap)
      }
      if let hFile = fileHandle {
        CloseHandle(hFile)
      }
    #endif
  }

  public func withUnsafeBytes<R>(_ body: (UnsafeRawBufferPointer) throws -> R) rethrows -> R {
    #if canImport(Darwin) || canImport(Glibc) || os(Windows)
      let buffer = UnsafeRawBufferPointer(start: basePointer, count: byteCount)
      return try body(buffer)
    #else
      return try mappedData.withUnsafeBytes(body)
    #endif
  }

  /// ゼロコピー GPU マッピング（Apple Silicon Metal `makeBuffer(bytesNoCopy:)` 等）向けの読み取り専用ベースポインタ。
  public var readOnlyBasePointer: UnsafeRawPointer? {
    #if canImport(Darwin) || canImport(Glibc) || os(Windows)
      return basePointer.map { UnsafeRawPointer($0) }
    #else
      return nil
    #endif
  }

  /// Windows 上で MapViewOfFile の 4 KiB ソフトページフォルト（WorkingSetLock 競合）を迂回し、
  /// プール済み独立 HANDLE による ReadFile でファイル区間を直接 destination（Vulkan ステージング等）へ読み込む。
  /// 複数 GPU ロードスレッドから同時に安全に呼び出せる。非対応プラットフォームでは false を返す。
  public static var supportsDirectRead: Bool {
    #if os(Windows)
      return true
    #else
      return false
    #endif
  }

  public func readDirect(
    offset: Int,
    into destination: UnsafeMutableRawPointer,
    count: Int
  ) -> Bool {
    guard offset >= 0, count >= 0, offset + count <= byteCount else { return false }
    if count == 0 { return true }
    #if os(Windows)
      readHandleLock.lock()
      var handle = readHandlePool.popLast()
      readHandleLock.unlock()

      if handle == nil {
        let widePath: [UInt16] = url.standardizedFileURL.withUnsafeFileSystemRepresentation {
          cStr in
          guard let cStr else {
            return Array(url.path.utf16) + [0]
          }
          return Array(String(cString: cStr).utf16) + [0]
        }
        let shareFlags = DWORD(FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE)
        let opened = widePath.withUnsafeBufferPointer { ptr in
          CreateFileW(
            ptr.baseAddress,
            DWORD(GENERIC_READ),
            shareFlags,
            nil,
            DWORD(OPEN_EXISTING),
            DWORD(FILE_ATTRIBUTE_NORMAL),
            nil
          )
        }
        guard let opened, opened != INVALID_HANDLE_VALUE else {
          return false
        }
        handle = opened
      }
      guard let hFile = handle else { return false }
      defer {
        readHandleLock.lock()
        readHandlePool.append(hFile)
        readHandleLock.unlock()
      }

      var li = LARGE_INTEGER()
      li.QuadPart = Int64(offset)
      guard SetFilePointerEx(hFile, li, nil, DWORD(FILE_BEGIN)) else {
        return false
      }

      var totalRead = 0
      let maxChunk = 32 * 1024 * 1024
      while totalRead < count {
        let toRead = min(maxChunk, count - totalRead)
        var bytesRead: DWORD = 0
        let ok = ReadFile(
          hFile,
          destination.advanced(by: totalRead),
          DWORD(toRead),
          &bytesRead,
          nil
        )
        if !ok || bytesRead == 0 {
          return false
        }
        totalRead += Int(bytesRead)
      }
      return true
    #else
      return false
    #endif
  }

  // OS のページキャッシュ先読み挙動へヒントを与える（Engram のランダム参照などに有効）。
  public func advise(_ advice: MemoryAdvice) {
    _ = advise(advice, offset: 0, length: byteCount)
  }

  /// 指定バイト範囲 `[offset, offset + length)` に対して OS のページキャッシュヒントを与える。
  /// - Linux / macOS: システムページ境界へアラインして `madvise` を呼ぶ。
  /// - Windows: `.willNeed` 時に `PrefetchVirtualMemory` で非同期先読みと PTE 展開を発行する。
  @discardableResult
  public func advise(_ advice: MemoryAdvice, offset: Int, length: Int) -> Bool {
    guard byteCount > 0, length > 0 else { return false }
    let clampedStart = max(0, min(offset, byteCount))
    let clampedEnd = max(clampedStart, min(clampedStart + length, byteCount))
    let clampedLen = clampedEnd - clampedStart
    guard clampedLen > 0 else { return false }

    #if canImport(Darwin) || canImport(Glibc)
      guard let pointer = basePointer else { return false }
      let flag: Int32
      switch advice {
      case .normal: flag = MADV_NORMAL
      case .sequential: flag = MADV_SEQUENTIAL
      case .random: flag = MADV_RANDOM
      case .willNeed: flag = MADV_WILLNEED
      }
      #if canImport(Darwin)
        let rawPageSize = Int(getpagesize())
      #else
        let rawPageSize = Int(sysconf(Int32(_SC_PAGESIZE)))
      #endif
      let pageSize = rawPageSize > 0 ? rawPageSize : 4096
      let alignedStart = clampedStart & ~(pageSize - 1)
      let alignedLen = clampedEnd - alignedStart
      return madvise(pointer.advanced(by: alignedStart), alignedLen, flag) == 0
    #elseif os(Windows)
      guard advice == .willNeed, let pointer = basePointer else { return false }
      var entry = WIN32_MEMORY_RANGE_ENTRY(
        VirtualAddress: pointer.advanced(by: clampedStart),
        NumberOfBytes: SIZE_T(clampedLen)
      )
      return PrefetchVirtualMemory(GetCurrentProcess(), 1, &entry, 0)
    #else
      return false
    #endif
  }

  /// 隣接または近接したバイト範囲（ギャップ `<= maxGapBytes`）を結合し、
  /// システムコール回数とランダム I/O 発行を削減する。
  public static func coalesceRanges(
    _ ranges: [Range<Int>],
    maxGapBytes: Int = 2 * 1024 * 1024
  ) -> [Range<Int>] {
    let valid = ranges.filter { $0.lowerBound < $0.upperBound }
      .sorted { lhs, rhs in
        if lhs.lowerBound != rhs.lowerBound {
          return lhs.lowerBound < rhs.lowerBound
        }
        return lhs.upperBound < rhs.upperBound
      }
    guard !valid.isEmpty else { return [] }
    let gap = max(0, maxGapBytes)
    var merged: [Range<Int>] = []
    merged.reserveCapacity(valid.count)
    var cur = valid[0]
    for next in valid.dropFirst() {
      if next.lowerBound <= cur.upperBound + gap {
        cur = cur.lowerBound..<max(cur.upperBound, next.upperBound)
      } else {
        merged.append(cur)
        cur = next
      }
    }
    merged.append(cur)
    return merged
  }

  /// 複数バイト範囲を近接結合したうえで `chunkBytes` 単位に分割し、
  /// キャンセルを確認しながら `.willNeed` 先読みを発行する。
  @discardableResult
  public func prefetchRanges(
    _ ranges: [Range<Int>],
    chunkBytes: Int = 16 * 1024 * 1024,
    maxGapBytes: Int = 2 * 1024 * 1024,
    isCancelled: () -> Bool = { false }
  ) -> Int {
    guard byteCount > 0, !ranges.isEmpty else { return 0 }
    let step = max(4096, chunkBytes)
    let merged = Self.coalesceRanges(ranges, maxGapBytes: maxGapBytes)
    var totalPrefetched = 0
    for range in merged {
      let start = max(0, min(range.lowerBound, byteCount))
      let end = max(start, min(range.upperBound, byteCount))
      var cursor = start
      while cursor < end {
        if isCancelled() {
          return totalPrefetched
        }
        let len = min(step, end - cursor)
        _ = advise(.willNeed, offset: cursor, length: len)
        totalPrefetched += len
        cursor += len
      }
    }
    return totalPrefetched
  }
}
