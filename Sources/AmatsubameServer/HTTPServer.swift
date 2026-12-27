import AmatsubameCore
import Foundation

#if canImport(Darwin)
  import Darwin
#elseif canImport(Glibc)
  import Glibc
#elseif canImport(WinSDK)
  import WinSDK
#endif

// Linux (Glibc) / macOS (Darwin) / Windows (WinSDK) のソケット API 差異を吸収する内部ヘルパ。

// 外部依存ゼロのクロスプラットフォーム HTTP/1.1 + SSE サーバー。
// /health, /v1/models, /v1/chat/completions（stream: true/false）を提供する。
public enum HTTPServerError: Error, Sendable, Equatable, CustomStringConvertible {
  case bindFailed(host: String, port: UInt16, reason: String)
  case listenFailed(reason: String)
  case invalidAddress(String)
  case connectFailed(host: String, port: UInt16, reason: String)

  public var description: String {
    switch self {
    case .bindFailed(let host, let port, let reason):
      return "Failed to bind HTTP server to \(host):\(port): \(reason)"
    case .listenFailed(let reason):
      return "Failed to listen on HTTP server socket: \(reason)"
    case .invalidAddress(let addr):
      return "Invalid IPv4 bind address '\(addr)'."
    case .connectFailed(let host, let port, let reason):
      return "Failed to connect to \(host):\(port): \(reason)"
    }
  }
}
private enum PlatformSocket {
  #if os(Windows)
    typealias Handle = SOCKET
    static let invalid: Handle = INVALID_SOCKET
  #else
    typealias Handle = Int32
    static let invalid: Handle = -1
  #endif

  static func ensureInitialized() {
    #if os(Windows)
      var wsaData = WSADATA()
      _ = WSAStartup(UInt16(0x0202), &wsaData)
    #endif
  }

  static func createTCP() -> Handle {
    ensureInitialized()
    #if os(Linux)
      return Glibc.socket(AF_INET, Int32(SOCK_STREAM.rawValue), 0)
    #elseif canImport(Darwin)
      return Darwin.socket(AF_INET, SOCK_STREAM, 0)
    #elseif os(Windows)
      return WinSDK.socket(AF_INET, SOCK_STREAM, IPPROTO_TCP.rawValue)
    #endif
  }

  static func setReuseAddr(_ sock: Handle) {
    var yes: Int32 = 1
    #if os(Windows)
      withUnsafePointer(to: &yes) { ptr in
        ptr.withMemoryRebound(to: CChar.self, capacity: MemoryLayout<Int32>.size) { cPtr in
          _ = setsockopt(sock, SOL_SOCKET, SO_REUSEADDR, cPtr, Int32(MemoryLayout<Int32>.size))
        }
      }
    #else
      _ = setsockopt(sock, SOL_SOCKET, SO_REUSEADDR, &yes, socklen_t(MemoryLayout<Int32>.size))
    #endif
  }

  static func setNoSigPipe(_ sock: Handle) {
    #if canImport(Darwin)
      var yes: Int32 = 1
      _ = setsockopt(sock, SOL_SOCKET, SO_NOSIGPIPE, &yes, socklen_t(MemoryLayout<Int32>.size))
    #endif
  }

  static func setNoDelay(_ sock: Handle) {
    var yes: Int32 = 1
    #if os(Windows)
      withUnsafePointer(to: &yes) { ptr in
        ptr.withMemoryRebound(to: CChar.self, capacity: MemoryLayout<Int32>.size) { cPtr in
          _ = setsockopt(
            sock, IPPROTO_TCP.rawValue, TCP_NODELAY, cPtr, Int32(MemoryLayout<Int32>.size))
        }
      }
    #else
      _ = setsockopt(
        sock, Int32(IPPROTO_TCP), TCP_NODELAY, &yes, socklen_t(MemoryLayout<Int32>.size))
    #endif
  }

  static func setRecvTimeout(_ sock: Handle, seconds: Int) {
    #if os(Windows)
      var ms: DWORD = DWORD(max(0, seconds) * 1000)
      withUnsafePointer(to: &ms) { ptr in
        ptr.withMemoryRebound(to: CChar.self, capacity: MemoryLayout<DWORD>.size) { cPtr in
          _ = setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, cPtr, Int32(MemoryLayout<DWORD>.size))
        }
      }
    #else
      var tv = timeval(tv_sec: seconds, tv_usec: 0)
      _ = setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, &tv, socklen_t(MemoryLayout<timeval>.size))
    #endif
  }

  // 非ブロッキングで対向クライアントの TCP FIN / RST を検知する（受信バッファは消費しない）。
  static func isPeerDisconnected(_ sock: Handle) -> Bool {
    #if os(Windows)
      var pfd = WSAPOLLFD(fd: sock, events: Int16(POLLRDNORM), revents: 0)
      let res = WSAPoll(&pfd, 1, 0)
      if res < 0 { return true }
      if res == 0 { return false }
      if (Int32(pfd.revents) & (POLLHUP | POLLERR | POLLNVAL)) != 0 {
        return true
      }
      if (Int32(pfd.revents) & POLLRDNORM) != 0 {
        var peekByte: CChar = 0
        let n = WinSDK.recv(sock, &peekByte, 1, MSG_PEEK)
        return n <= 0
      }
      return false
    #elseif os(Linux)
      var pfd = pollfd(fd: sock, events: Int16(POLLIN), revents: 0)
      let res = Glibc.poll(&pfd, 1, 0)
      if res < 0 { return true }
      if res == 0 { return false }
      if (Int32(pfd.revents) & (POLLHUP | POLLERR | POLLNVAL)) != 0 {
        return true
      }
      if (Int32(pfd.revents) & POLLIN) != 0 {
        var peekByte: UInt8 = 0
        let n = Glibc.recv(sock, &peekByte, 1, Int32(MSG_PEEK | MSG_DONTWAIT))
        return n <= 0
      }
      return false
    #else
      var pfd = pollfd(fd: sock, events: Int16(POLLIN), revents: 0)
      let res = Darwin.poll(&pfd, 1, 0)
      if res < 0 { return true }
      if res == 0 { return false }
      if (Int32(pfd.revents) & (POLLHUP | POLLERR | POLLNVAL)) != 0 {
        return true
      }
      if (Int32(pfd.revents) & POLLIN) != 0 {
        var peekByte: UInt8 = 0
        let n = Darwin.recv(sock, &peekByte, 1, MSG_PEEK | MSG_DONTWAIT)
        return n <= 0
      }
      return false
    #endif
  }

  static func parseIPv4(_ host: String) -> UInt32? {
    if host == "0.0.0.0" { return 0 }
    if host == "localhost" { return UInt32(0x7F00_0001).bigEndian }
    let parts = host.split(separator: ".")
    guard parts.count == 4 else { return nil }
    var octets: [UInt32] = []
    for p in parts {
      guard let v = UInt32(p), v <= 255 else { return nil }
      octets.append(v)
    }
    let hostOrder = (octets[0] << 24) | (octets[1] << 16) | (octets[2] << 8) | octets[3]
    return hostOrder.bigEndian
  }

  static func makeAddress(ipv4NetworkOrder: UInt32, port: UInt16) -> sockaddr_in {
    var addr = sockaddr_in()
    #if canImport(Darwin)
      addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
      addr.sin_family = sa_family_t(AF_INET)
      addr.sin_port = port.bigEndian
      addr.sin_addr = in_addr(s_addr: ipv4NetworkOrder)
    #elseif os(Linux)
      addr.sin_family = sa_family_t(AF_INET)
      addr.sin_port = port.bigEndian
      addr.sin_addr = in_addr(s_addr: ipv4NetworkOrder)
    #elseif os(Windows)
      addr.sin_family = ADDRESS_FAMILY(AF_INET)
      addr.sin_port = port.bigEndian
      addr.sin_addr.S_un.S_addr = ipv4NetworkOrder
    #endif
    return addr
  }

  static func bind(_ sock: Handle, ipv4NetworkOrder: UInt32, port: UInt16) -> Int32 {
    var addr = makeAddress(ipv4NetworkOrder: ipv4NetworkOrder, port: port)
    let len = MemoryLayout<sockaddr_in>.size
    return withUnsafePointer(to: &addr) { ptr in
      ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) { sockPtr in
        #if os(Windows)
          return WinSDK.bind(sock, sockPtr, Int32(len))
        #elseif os(Linux)
          return Glibc.bind(sock, sockPtr, socklen_t(len))
        #else
          return Darwin.bind(sock, sockPtr, socklen_t(len))
        #endif
      }
    }
  }

  static func boundPort(_ sock: Handle) -> UInt16 {
    var addr = sockaddr_in()
    #if os(Windows)
      var len = Int32(MemoryLayout<sockaddr_in>.size)
    #else
      var len = socklen_t(MemoryLayout<sockaddr_in>.size)
    #endif
    let res = withUnsafeMutablePointer(to: &addr) { ptr in
      ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) { sockPtr in
        getsockname(sock, sockPtr, &len)
      }
    }
    guard res == 0 else { return 0 }
    return UInt16(bigEndian: addr.sin_port)
  }

  static func listen(_ sock: Handle, backlog: Int32 = 64) -> Int32 {
    #if os(Windows)
      return WinSDK.listen(sock, backlog)
    #elseif os(Linux)
      return Glibc.listen(sock, backlog)
    #else
      return Darwin.listen(sock, backlog)
    #endif
  }

  static func accept(_ sock: Handle) -> Handle {
    #if os(Windows)
      return WinSDK.accept(sock, nil, nil)
    #elseif os(Linux)
      return Glibc.accept(sock, nil, nil)
    #else
      return Darwin.accept(sock, nil, nil)
    #endif
  }

  static func connect(_ sock: Handle, ipv4NetworkOrder: UInt32, port: UInt16) -> Int32 {
    var addr = makeAddress(ipv4NetworkOrder: ipv4NetworkOrder, port: port)
    let len = MemoryLayout<sockaddr_in>.size
    return withUnsafePointer(to: &addr) { ptr in
      ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) { sockPtr in
        #if os(Windows)
          return WinSDK.connect(sock, sockPtr, Int32(len))
        #elseif os(Linux)
          return Glibc.connect(sock, sockPtr, socklen_t(len))
        #else
          return Darwin.connect(sock, sockPtr, socklen_t(len))
        #endif
      }
    }
  }

  static func recvBytes(_ sock: Handle, maxBytes: Int) -> [UInt8]? {
    var buf = [UInt8](repeating: 0, count: maxBytes)
    let n: Int = buf.withUnsafeMutableBytes { raw in
      #if os(Windows)
        let cPtr = raw.baseAddress?.assumingMemoryBound(to: CChar.self)
        return Int(WinSDK.recv(sock, cPtr, Int32(maxBytes), 0))
      #elseif os(Linux)
        return Glibc.recv(sock, raw.baseAddress, maxBytes, 0)
      #else
        return Darwin.recv(sock, raw.baseAddress, maxBytes, 0)
      #endif
    }
    if n < 0 { return nil }
    if n == 0 { return [] }
    return Array(buf.prefix(n))
  }

  static func sendAll(_ sock: Handle, data: Data) -> Bool {
    if data.isEmpty { return true }
    return data.withUnsafeBytes { raw -> Bool in
      guard let base = raw.baseAddress else { return true }
      var sent = 0
      while sent < raw.count {
        let remaining = raw.count - sent
        let chunkPtr = base.advanced(by: sent)
        let n: Int
        #if os(Windows)
          let cPtr = chunkPtr.assumingMemoryBound(to: CChar.self)
          n = Int(WinSDK.send(sock, cPtr, Int32(remaining), 0))
        #elseif os(Linux)
          n = Glibc.send(sock, chunkPtr, remaining, Int32(MSG_NOSIGNAL))
        #else
          n = Darwin.send(sock, chunkPtr, remaining, 0)
        #endif
        if n <= 0 {
          return false
        }
        sent += n
      }
      return true
    }
  }

  static func shutdownAndClose(_ sock: Handle) {
    guard sock != invalid else { return }
    #if os(Windows)
      _ = WinSDK.shutdown(sock, SD_BOTH)
      _ = WinSDK.closesocket(sock)
    #elseif os(Linux)
      _ = Glibc.shutdown(sock, Int32(SHUT_RDWR))
      _ = Glibc.close(sock)
    #else
      _ = Darwin.shutdown(sock, SHUT_RDWR)
      _ = Darwin.close(sock)
    #endif
  }
}
public final class OpenAIHTTPServer: @unchecked Sendable {
  public let host: String
  public let actualPort: UInt16
  public let router: OpenAIRouter

  private let listenSocket: PlatformSocket.Handle
  private let stateLock = NSLock()
  private var isStopped = false

  public init(host: String = "127.0.0.1", port: UInt16 = 8080, router: OpenAIRouter) throws {
    guard let ip = PlatformSocket.parseIPv4(host) else {
      throw HTTPServerError.invalidAddress(host)
    }
    let sock = PlatformSocket.createTCP()
    guard sock != PlatformSocket.invalid else {
      throw HTTPServerError.bindFailed(host: host, port: port, reason: "socket() failed.")
    }
    PlatformSocket.setReuseAddr(sock)

    guard PlatformSocket.bind(sock, ipv4NetworkOrder: ip, port: port) == 0 else {
      PlatformSocket.shutdownAndClose(sock)
      throw HTTPServerError.bindFailed(host: host, port: port, reason: "bind() failed.")
    }
    guard PlatformSocket.listen(sock) == 0 else {
      PlatformSocket.shutdownAndClose(sock)
      throw HTTPServerError.listenFailed(reason: "listen() failed.")
    }

    self.host = host
    self.actualPort = PlatformSocket.boundPort(sock)
    self.router = router
    self.listenSocket = sock
  }

  deinit {
    stop()
  }

  // バックグラウンドスレッドで accept ループを開始する（テスト・埋め込み用途向け）。
  public func startInBackground() {
    Thread.detachNewThread { [weak self] in
      self?.runLoop()
    }
  }

  // 現在のスレッドでブロックしながらリクエストを受け付ける（amatsubame serve 向け）。
  public func runLoop() {
    while !stopped() {
      let client = PlatformSocket.accept(listenSocket)
      if client == PlatformSocket.invalid {
        if stopped() { break }
        continue
      }
      PlatformSocket.setNoSigPipe(client)
      PlatformSocket.setNoDelay(client)
      let currentRouter = router
      Thread.detachNewThread { [weak self] in
        let server = self
        Self.handleClient(
          socket: client,
          router: currentRouter,
          shouldStop: { server?.stopped() ?? true }
        )
      }
    }
  }

  public func stop() {
    stateLock.lock()
    let already = isStopped
    isStopped = true
    stateLock.unlock()
    if !already {
      PlatformSocket.shutdownAndClose(listenSocket)
    }
  }

  private func stopped() -> Bool {
    stateLock.lock()
    defer { stateLock.unlock() }
    return isStopped
  }

  // HTTP/1.1 Keep-Alive（アイドル 15 秒 / 最大 100 リクエスト）および
  // Prefill・Vision 実行中の対向ソケット切断検知（InferenceCancellationToken）を行う接続ループ。
  private static let keepAliveIdleTimeoutSeconds = 15
  private static let keepAliveMaxRequests = 100

  private static func rewriteResponseHeaderForKeepAlive(
    _ firstChunk: Data,
    remainingRequests: Int
  ) -> (data: Data, keptAlive: Bool) {
    let headerEndSep = Data("\r\n\r\n".utf8)
    guard let sepRange = firstChunk.range(of: headerEndSep) else {
      return (firstChunk, false)
    }
    let headerData = firstChunk[..<sepRange.lowerBound]
    guard let headerStr = String(data: headerData, encoding: .utf8) else {
      return (firstChunk, false)
    }
    let lower = headerStr.lowercased()
    // SSE ストリームまたは Content-Length 未指定応答はストリーム終端検知のため Connection: close を維持する。
    if lower.contains("content-type: text/event-stream") || !lower.contains("content-length:") {
      return (firstChunk, false)
    }
    let closeMarker = "\r\nConnection: close"
    guard let closeRange = headerStr.range(of: closeMarker) else {
      return (firstChunk, false)
    }
    let replacement =
      "\r\nConnection: keep-alive\r\nKeep-Alive: timeout=\(keepAliveIdleTimeoutSeconds), max=\(remainingRequests)"
    var updatedHead = headerStr
    updatedHead.replaceSubrange(closeRange, with: replacement)
    var out = Data(updatedHead.utf8)
    out.append(headerEndSep)
    if sepRange.upperBound < firstChunk.endIndex {
      out.append(firstChunk[sepRange.upperBound...])
    }
    return (out, true)
  }

  private static func handleClient(
    socket: PlatformSocket.Handle,
    router: OpenAIRouter,
    shouldStop: () -> Bool
  ) {
    defer { PlatformSocket.shutdownAndClose(socket) }
    PlatformSocket.setRecvTimeout(socket, seconds: keepAliveIdleTimeoutSeconds)

    var buffer = Data()
    var handledCount = 0

    while !shouldStop() && handledCount < keepAliveMaxRequests {
      switch HTTPParser.parseIncremental(buffer) {
      case .complete(let request, let consumedBytes):
        if consumedBytes >= buffer.count {
          buffer.removeAll(keepingCapacity: true)
        } else {
          buffer = Data(buffer.dropFirst(consumedBytes))
        }
        handledCount += 1
        let remaining = max(0, keepAliveMaxRequests - handledCount)
        let allowKeepAlive = request.wantsKeepAlive && remaining > 0 && !shouldStop()
        var isFirstChunk = true
        var keptAlive = false
        var sendFailed = false

        let cancelToken = InferenceCancellationToken(probe: {
          PlatformSocket.isPeerDisconnected(socket)
        })

        router.handle(request: request, cancellationToken: cancelToken) { chunk in
          let outbound: Data
          if isFirstChunk {
            isFirstChunk = false
            if allowKeepAlive {
              let rewritten = Self.rewriteResponseHeaderForKeepAlive(
                chunk,
                remainingRequests: remaining
              )
              outbound = rewritten.data
              keptAlive = rewritten.keptAlive
            } else {
              outbound = chunk
              keptAlive = false
            }
          } else {
            outbound = chunk
            keptAlive = false
          }
          let ok = PlatformSocket.sendAll(socket, data: outbound)
          if !ok { sendFailed = true }
          return ok
        }

        if !keptAlive || sendFailed {
          return
        }

      case .malformed(let reason):
        let errResp = HTTPResponse(
          statusCode: 400,
          statusText: "Bad Request",
          headers: [("Content-Type", "application/json; charset=utf-8")],
          body: (try? JSONEncoder().encode(OpenAIErrorResponse(message: reason))) ?? Data()
        )
        _ = PlatformSocket.sendAll(socket, data: errResp.serialize(keepAlive: false))
        return

      case .incomplete:
        guard let chunk = PlatformSocket.recvBytes(socket, maxBytes: 8192), !chunk.isEmpty else {
          return
        }
        buffer.append(contentsOf: chunk)
      }
    }
  }

  // テストおよびスモーク検証用のクロスプラットフォーム生 HTTP クライアントヘルパ。
  public static func sendRawHTTPRequest(
    host: String = "127.0.0.1",
    port: UInt16,
    rawRequest: Data
  ) throws -> Data {
    guard let ip = PlatformSocket.parseIPv4(host) else {
      throw HTTPServerError.invalidAddress(host)
    }
    let sock = PlatformSocket.createTCP()
    guard sock != PlatformSocket.invalid else {
      throw HTTPServerError.connectFailed(host: host, port: port, reason: "socket() failed.")
    }
    defer { PlatformSocket.shutdownAndClose(sock) }

    guard PlatformSocket.connect(sock, ipv4NetworkOrder: ip, port: port) == 0 else {
      throw HTTPServerError.connectFailed(host: host, port: port, reason: "connect() failed.")
    }
    guard PlatformSocket.sendAll(sock, data: rawRequest) else {
      throw HTTPServerError.connectFailed(host: host, port: port, reason: "send() failed.")
    }

    var response = Data()
    let headerEnd = Data("\r\n\r\n".utf8)
    var expectedTotalBytes: Int? = nil
    while let chunk = PlatformSocket.recvBytes(sock, maxBytes: 8192), !chunk.isEmpty {
      response.append(contentsOf: chunk)
      if expectedTotalBytes == nil, let sep = response.range(of: headerEnd) {
        let headText = String(decoding: response[..<sep.lowerBound], as: UTF8.self)
        let lower = headText.lowercased()
        if !lower.contains("content-type: text/event-stream") {
          for line in headText.components(separatedBy: "\r\n").dropFirst() {
            if let colon = line.firstIndex(of: ":") {
              let k = line[..<colon].trimmingCharacters(in: .whitespaces).lowercased()
              if k == "content-length",
                let v = Int(line[line.index(after: colon)...].trimmingCharacters(in: .whitespaces))
              {
                expectedTotalBytes = (sep.upperBound - response.startIndex) + v
                break
              }
            }
          }
        }
      }
      if let total = expectedTotalBytes, response.count >= total {
        break
      }
    }
    return response
  }

  // 1 本の TCP 接続上で複数の HTTP/1.1 Keep-Alive リクエストを連続送受信するテスト用ヘルパ。
  public static func sendRawHTTPRequestsOnSingleConnection(
    host: String = "127.0.0.1",
    port: UInt16,
    rawRequests: [Data]
  ) throws -> [Data] {
    guard let ip = PlatformSocket.parseIPv4(host) else {
      throw HTTPServerError.invalidAddress(host)
    }
    let sock = PlatformSocket.createTCP()
    guard sock != PlatformSocket.invalid else {
      throw HTTPServerError.connectFailed(host: host, port: port, reason: "socket() failed.")
    }
    defer { PlatformSocket.shutdownAndClose(sock) }
    PlatformSocket.setRecvTimeout(sock, seconds: 5)

    guard PlatformSocket.connect(sock, ipv4NetworkOrder: ip, port: port) == 0 else {
      throw HTTPServerError.connectFailed(host: host, port: port, reason: "connect() failed.")
    }

    var responses: [Data] = []
    var pending = Data()
    let headerEnd = Data("\r\n\r\n".utf8)

    for rawReq in rawRequests {
      guard PlatformSocket.sendAll(sock, data: rawReq) else {
        throw HTTPServerError.connectFailed(host: host, port: port, reason: "send() failed.")
      }
      while true {
        if let sep = pending.range(of: headerEnd) {
          let headText = String(decoding: pending[..<sep.lowerBound], as: UTF8.self)
          var contentLength = 0
          for line in headText.components(separatedBy: "\r\n").dropFirst() {
            if let colon = line.firstIndex(of: ":") {
              let k = line[..<colon].trimmingCharacters(in: .whitespaces).lowercased()
              if k == "content-length",
                let v = Int(line[line.index(after: colon)...].trimmingCharacters(in: .whitespaces))
              {
                contentLength = v
              }
            }
          }
          let totalNeeded = (sep.upperBound - pending.startIndex) + contentLength
          if pending.count >= totalNeeded {
            responses.append(Data(pending.prefix(totalNeeded)))
            pending = Data(pending.dropFirst(totalNeeded))
            break
          }
        }
        guard let chunk = PlatformSocket.recvBytes(sock, maxBytes: 8192), !chunk.isEmpty else {
          if !pending.isEmpty {
            responses.append(pending)
            pending.removeAll()
          }
          return responses
        }
        pending.append(contentsOf: chunk)
      }
    }
    return responses
  }
}
