import Foundation

/// 파이썬 스티칭 엔진과의 통신.
///
/// 엔진은 번들 안의 파이썬으로 로컬 주소에서만 돌고, 사용자에게는 보이지 않는다.
/// 앱이 직접 자식 프로세스로 띄우고 끝날 때 함께 정리한다. 브라우저는 쓰지 않는다.
final class Engine {

    enum EngineError: LocalizedError {
        case notRunning
        case http(Int, String)
        case decode(String)
        case job(String)
        case cancelled
        /// 엔진 프로세스가 작업 도중 죽었다. 메시지에 추정 원인과 로그 위치가 들어 있다.
        case crashed(String)

        var errorDescription: String? {
            switch self {
            case .notRunning:          return "엔진이 실행되지 않았습니다"
            case .http(let c, let m):   return m.isEmpty ? "서버 오류 (\(c))" : m
            case .decode(let m):        return "응답을 읽지 못했습니다: \(m)"
            case .job(let m):           return m
            case .cancelled:            return "취소했습니다"
            case .crashed(let m):       return m
            }
        }
    }

    private let stateLock = NSLock()
    private var process: Process?
    /// 엔진이 죽었을 때의 종료 정보. stop() 으로 끈 것은 기록하지 않는다.
    private var lastExit: (reason: Process.TerminationReason, status: Int32)?
    private var logHandle: FileHandle?
    private(set) var port: Int = 0
    private let session: URLSession
    private let probeSession: URLSession

    init() {
        let cfg = URLSessionConfiguration.ephemeral
        cfg.timeoutIntervalForRequest = 600
        cfg.timeoutIntervalForResource = 3600
        session = URLSession(configuration: cfg)

        let pcfg = URLSessionConfiguration.ephemeral
        pcfg.timeoutIntervalForRequest = 2
        pcfg.timeoutIntervalForResource = 2
        probeSession = URLSession(configuration: pcfg)
    }

    // MARK: - 로그

    /// 엔진의 데이터 폴더. 엔진(server._data_root)과 같은 규칙이다.
    static var dataDirURL: URL {
        if let d = ProcessInfo.processInfo.environment["MERIDIAN_DATA"], !d.isEmpty {
            return URL(fileURLWithPath: d)
        }
        let base = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
            ?? URL(fileURLWithPath: NSHomeDirectory()).appendingPathComponent("Library/Application Support")
        return base.appendingPathComponent("Meridian")
    }

    static var logURL: URL { dataDirURL.appendingPathComponent("engine.log") }

    /// 엔진의 출력과 오류를 받을 로그 파일을 연다. 열지 못하면 nil (그때는 버린다).
    ///
    /// 예전에는 출력을 버려서 엔진이 죽어도 이유를 알 길이 없었다.
    private func openLog() -> FileHandle? {
        let fm = FileManager.default
        let url = Self.logURL
        do {
            try fm.createDirectory(at: Self.dataDirURL, withIntermediateDirectories: true)
            // 한 파일이 끝없이 자라지 않게 5MB 가 넘으면 한 세대만 남기고 넘긴다
            if let size = (try? fm.attributesOfItem(atPath: url.path))?[.size] as? NSNumber,
               size.int64Value > 5_000_000 {
                let old = Self.dataDirURL.appendingPathComponent("engine.1.log")
                try? fm.removeItem(at: old)
                try? fm.moveItem(at: url, to: old)
            }
            if !fm.fileExists(atPath: url.path) {
                guard fm.createFile(atPath: url.path, contents: nil) else { return nil }
            }
            guard let h = FileHandle(forWritingAtPath: url.path) else { return nil }
            h.seekToEndOfFile()
            let stamp = ISO8601DateFormatter().string(from: Date())
            h.write(Data("\n=== 엔진 시작 \(stamp) ===\n".utf8))
            return h
        } catch {
            return nil
        }
    }

    /// 새 엔진 프로세스에 로그와 종료 감시를 붙인다. (비동기 문맥에서 잠금을 쓰지 않으려고 따로 뺐다)
    private func attachLog(to p: Process) {
        closeLog()
        stateLock.lock()
        lastExit = nil
        stateLock.unlock()
        let log = openLog()
        p.standardOutput = log ?? FileHandle.nullDevice
        p.standardError = log ?? FileHandle.nullDevice
        p.terminationHandler = { [weak self] proc in
            guard let self else { return }
            self.stateLock.lock()
            // stop() 은 process 를 먼저 비우므로, 여기서 아직 같은 프로세스면 우리가 끈 게 아니다
            if self.process === proc {
                self.lastExit = (proc.terminationReason, proc.terminationStatus)
            }
            self.stateLock.unlock()
        }
        stateLock.lock()
        logHandle = log
        stateLock.unlock()
    }

    private func closeLog() {
        stateLock.lock()
        let h = logHandle
        logHandle = nil
        stateLock.unlock()
        try? h?.close()
    }

    /// 엔진이 스스로 죽었다면 그 이유를 사람이 읽을 말로 돌려준다. 멀쩡하거나 우리가 끈 것이면 nil.
    func crashDescription() -> String? {
        stateLock.lock()
        let p = process
        let info = lastExit
        stateLock.unlock()
        if let p, p.isRunning { return nil }
        guard let info else { return nil }
        let head: String
        switch info.reason {
        case .uncaughtSignal where info.status == SIGKILL:
            head = "시스템이 엔진을 강제로 종료했습니다. 메모리가 부족했을 가능성이 큽니다. 다른 큰 앱을 닫거나 출력 크기를 줄여 다시 시도해 주세요."
        case .uncaughtSignal where info.status == SIGBUS:
            head = "디스크 공간이 부족했거나 임시 파일을 쓰지 못했을 수 있습니다."
        case .uncaughtSignal:
            head = "엔진이 예기치 않게 종료됐습니다 (신호 \(info.status))."
        default:
            head = "엔진이 예기치 않게 종료됐습니다 (코드 \(info.status))."
        }
        return head + "\n기록: " + Self.logURL.path
    }

    // MARK: - 수명 주기

    /// 번들 안의 파이썬으로 엔진을 띄우고 응답할 때까지 기다린다.
    ///
    /// `recover` 는 '내보내다 죽은 엔진을 되살리는 재시작' 일 때만 true 다. 아니면 엔진은 지난 세션이
    /// 남긴 복구 스냅숏을 버리고 시작한다 (엉뚱한 프로젝트가 되살아나는 것을 막는다).
    func start(recover: Bool = false) async throws {
        guard let res = Bundle.main.resourceURL else {
            throw EngineError.job("앱 리소스 폴더를 찾지 못했습니다")
        }
        let python = res.appendingPathComponent("venv/bin/python")
        guard FileManager.default.isExecutableFile(atPath: python.path) else {
            throw EngineError.job("번들 안에서 파이썬을 찾지 못했습니다:\n\(python.path)")
        }

        let chosenPort = Self.freePort()
        let p = Process()
        p.executableURL = python
        // -B / -s 로 앱 번들 내부에 .pyc 를 쓰지 않아 코드 서명이 깨지는 일을 막고,
        // 사용자 site-packages 와 외부 파이썬 환경변수를 차단한다.
        p.arguments = ["-B", "-s", "-m", "uvicorn", "meridian.server:app",
                       "--host", "127.0.0.1", "--port", "\(chosenPort)",
                       "--log-level", "warning"]
        p.currentDirectoryURL = res
        var env = ProcessInfo.processInfo.environment
        for k in ["PYTHONPATH", "PYTHONHOME", "PYTHONUSERBASE",
                  "DYLD_LIBRARY_PATH", "DYLD_FRAMEWORK_PATH", "DYLD_INSERT_LIBRARIES"] {
            env.removeValue(forKey: k)
        }
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        env["PYTHONNOUSERSITE"] = "1"
        env["PYTHONUNBUFFERED"] = "1"
        // OpenBLAS/OpenMP 스레드 충돌로 인한 scipy 최적화 데드락 방지
        env["OPENBLAS_NUM_THREADS"] = "1"
        env["OMP_NUM_THREADS"] = "1"
        // 앱이 강제 종료돼도 엔진이 혼자 남지 않도록 제 pid 를 알려 둔다
        env["MERIDIAN_PARENT_PID"] = "\(ProcessInfo.processInfo.processIdentifier)"
        // 셸에서 물려받은 값이 새 세션의 스냅숏을 살리지 못하게 매번 정한다
        env.removeValue(forKey: "MERIDIAN_RECOVER")
        if recover { env["MERIDIAN_RECOVER"] = "1" }
        p.environment = env
        attachLog(to: p)
        try p.run()
        setProcess(p, port: chosenPort)

        // 뜰 때까지 기다린다 (첫 실행은 임포트 때문에 몇 초 걸린다)
        for _ in 0..<160 {
            if let probeURL = makeURL("/api/project"),
               let (data, resp) = try? await probeSession.data(from: probeURL),
               (resp as? HTTPURLResponse)?.statusCode == 200,
               (try? JSONDecoder().decode(Project.self, from: data)) != nil {
                return
            }
            try? await Task.sleep(nanoseconds: 150_000_000)
            if !p.isRunning {
                stop()
                throw EngineError.job("엔진이 시작하자마자 종료됐습니다")
            }
        }
        stop()
        throw EngineError.job("엔진이 응답하지 않습니다")
    }

    func stop() {
        stateLock.lock()
        let p = process
        process = nil
        port = 0
        stateLock.unlock()
        defer { closeLog() }
        guard let p, p.isRunning else { return }
        p.terminate()
        // 곱게 끝나지 않으면 확실히 끊는다
        let deadline = Date().addingTimeInterval(3)
        while p.isRunning && Date() < deadline {
            usleep(80_000)
        }
        if p.isRunning { kill(p.processIdentifier, SIGKILL) }
    }

    private static func freePort() -> Int {
        // 커널에게 빈 포트를 하나 받아 그대로 쓴다
        let fd = socket(AF_INET, SOCK_STREAM, 0)
        defer { close(fd) }
        var addr = sockaddr_in()
        addr.sin_family = sa_family_t(AF_INET)
        addr.sin_port = 0
        addr.sin_addr.s_addr = inet_addr("127.0.0.1")
        var len = socklen_t(MemoryLayout<sockaddr_in>.size)
        withUnsafePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { _ = bind(fd, $0, len) }
        }
        var bound = sockaddr_in()
        withUnsafeMutablePointer(to: &bound) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) { _ = getsockname(fd, $0, &len) }
        }
        let p = Int(UInt16(bigEndian: bound.sin_port))
        return p > 0 ? p : 8756
    }

    // MARK: - 요청

    private func setProcess(_ p: Process?, port newPort: Int) {
        stateLock.lock()
        process = p
        port = newPort
        stateLock.unlock()
    }

    private func currentPort() -> Int {
        stateLock.lock()
        defer { stateLock.unlock() }
        return port
    }

    private func makeURL(_ path: String) -> URL? {
        let p = currentPort()
        guard p > 0 else { return nil }
        return URL(string: "http://127.0.0.1:\(p)\(path)")
    }

    func url(_ path: String) -> URL {
        makeURL(path) ?? URL(fileURLWithPath: "/")
    }

    private static func hasNonFiniteNumbers(_ value: Any) -> Bool {
        if let d = value as? Double { return !d.isFinite }
        if let f = value as? Float { return !f.isFinite }
        if let arr = value as? [Any] { return arr.contains(where: hasNonFiniteNumbers) }
        if let dict = value as? [String: Any] { return dict.values.contains(where: hasNonFiniteNumbers) }
        return false
    }

    private func send(_ method: String, _ path: String, body: Any? = nil) async throws -> Data {
        guard let targetURL = makeURL(path) else { throw EngineError.notRunning }
        var req = URLRequest(url: targetURL)
        req.httpMethod = method
        if let body {
            if Self.hasNonFiniteNumbers(body) || !JSONSerialization.isValidJSONObject(body) {
                throw EngineError.job("잘못된 숫자 입력이 포함되었습니다")
            }
            req.setValue("application/json", forHTTPHeaderField: "Content-Type")
            req.httpBody = try JSONSerialization.data(withJSONObject: body)
        }
        let (data, resp) = try await session.data(for: req)
        let code = (resp as? HTTPURLResponse)?.statusCode ?? 0
        guard (200..<300).contains(code) else {
            let detail = (try? JSONSerialization.jsonObject(with: data) as? [String: Any])?["detail"] as? String
            throw EngineError.http(code, detail ?? "")
        }
        return data
    }

    func getData(_ path: String) async throws -> Data {
        try await send("GET", path)
    }

    func get<T: Decodable>(_ path: String) async throws -> T {
        try decode(try await send("GET", path))
    }

    @discardableResult
    func post<T: Decodable>(_ path: String, _ body: Any = [:]) async throws -> T {
        try decode(try await send("POST", path, body: body))
    }

    @discardableResult
    func patch<T: Decodable>(_ path: String, _ body: Any = [:]) async throws -> T {
        try decode(try await send("PATCH", path, body: body))
    }

    /// GET 해서 사전 그대로 받는다. 실패하면 빈 사전 — 부가 정보용 통로다.
    func raw(_ path: String) async -> [String: Any] {
        guard let data = try? await send("GET", path) else { return [:] }
        return ((try? JSONSerialization.jsonObject(with: data)) as? [String: Any]) ?? [:]
    }

    /// JSON 이 아니라 바이트 그대로 받는다 (그림 한 장 등)
    func postData(_ path: String, _ body: Any = [:]) async throws -> Data {
        try await send("POST", path, body: body)
    }

    func postRaw(_ path: String, _ body: Any = [:]) async throws -> [String: Any] {
        let data = try await send("POST", path, body: body)
        return (try? JSONSerialization.jsonObject(with: data) as? [String: Any]) ?? [:]
    }

    func delete(_ path: String) async throws {
        _ = try await send("DELETE", path)
    }

    private func decode<T: Decodable>(_ data: Data) throws -> T {
        do { return try JSONDecoder().decode(T.self, from: data) }
        catch { throw EngineError.decode("\(error)") }
    }

    // MARK: - 오래 걸리는 작업

    /// 작업을 띄우고 끝날 때까지 진행률을 흘려보낸다.
    @discardableResult
    func run(_ path: String, _ body: Any = [:],
             onStart: ((String) -> Void)? = nil,
             onProgress: @escaping (Double, String) -> Void) async throws -> [String: Any] {
        let started: [String: Any]
        do { started = try await postRaw(path, body) }
        catch { throw await crashAware(error) }
        if started["cancelled"] as? Bool == true { return [:] }
        guard let jid = started["job"] as? String else { return started }
        // 취소 버튼이 이 id 로 서버에 중단을 알린다
        if let onStart { await MainActor.run { onStart(jid) } }

        while true {
            let data: Data
            do { data = try await send("GET", "/api/job/\(jid)") }
            catch { throw await crashAware(error) }
            guard let j = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
                throw EngineError.decode("작업 상태")
            }
            let frac = (j["frac"] as? Double) ?? 0
            let msg = (j["message"] as? String) ?? ""
            await MainActor.run { onProgress(frac, msg) }
            if (j["done"] as? Bool) == true {
                if (j["cancelled"] as? Bool) == true { throw EngineError.cancelled }
                if let err = j["error"] as? String, !err.isEmpty { throw EngineError.job(err) }
                return (j["result"] as? [String: Any]) ?? [:]
            }
            try await Task.sleep(nanoseconds: 140_000_000)
        }
    }

    /// 연결이 끊긴 오류는 엔진이 죽어서일 수 있다. 종료 정보가 잡히면 이유를 담은 오류로 바꾼다.
    private func crashAware(_ error: Error) async -> Error {
        if error is EngineError { return error }
        // 종료 핸들러가 정보를 남길 시간을 잠깐 준다
        try? await Task.sleep(nanoseconds: 300_000_000)
        if let msg = crashDescription() { return EngineError.crashed(msg) }
        return error
    }

    /// 돌고 있는 작업을 중단시킨다. 서버는 다음 진행 보고에서 스스로 풀린다.
    func cancel(job jid: String) async {
        _ = try? await send("POST", "/api/job/\(jid)/cancel")
    }
}
