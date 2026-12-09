using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using System.Net.Http;
using System.Net.Http.Json;
using System.Net.Sockets;
using System.Net;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading;
using System.Threading.Tasks;

namespace Meridian;

/// <summary>
/// 파이썬 스티칭 엔진과의 통신.
///
/// 맥 앱과 똑같은 구조다. 엔진은 같은 폴더의 engine\Meridian.exe 로 들어 있고,
/// 이 창이 자식 프로세스로 띄운다. 로컬 주소에서만 듣고, 화면은 HTTP 로만
/// 대화한다. 창이 죽으면 엔진도 같이 끝난다 (MERIDIAN_PARENT_PID).
/// </summary>
public sealed class Engine : IDisposable
{
    private readonly HttpClient _http = new() { Timeout = TimeSpan.FromMinutes(30) };
    private Process? _proc;

    public int Port { get; private set; }
    public string Base => $"http://127.0.0.1:{Port}";

    /// <summary>엔진 로그 위치. 엔진(launcher.py)이 여기에 쓴다.</summary>
    public static string LogPath => Path.Combine(
        Environment.GetEnvironmentVariable("LOCALAPPDATA")
            ?? Environment.GetFolderPath(Environment.SpecialFolder.UserProfile),
        "Meridian", "engine.log");

    /// <summary>작업 도중 엔진 프로세스가 죽었다. 메시지에 추정 원인과 로그 위치가 들어 있다.</summary>
    public sealed class EngineCrashedException : Exception
    {
        public EngineCrashedException(string message) : base(message) { }
    }

    /// <summary>엔진이 스스로 죽었다면 그 이유를 사람이 읽을 말로 돌려준다. 멀쩡하거나 우리가 끈 것이면 null.</summary>
    public string? CrashDescription()
    {
        var p = _proc;
        if (p is null) return null;
        int code;
        try
        {
            if (!p.HasExited) return null;
            code = p.ExitCode;
        }
        catch { return null; }
        string why;
        if (code == unchecked((int)0xC0000005)) why = "메모리 접근 오류";
        else if (code == unchecked((int)0xC00000FD)) why = "스택이 넘쳤습니다";
        else if (code == unchecked((int)0xC0000017) || code == unchecked((int)0xC000012D)) why = "메모리가 부족했습니다";
        else why = $"코드 {code}";
        return "엔진이 예기치 않게 종료됐습니다: " + why + "\n기록: " + LogPath;
    }

    /// <summary>죽은 엔진을 정리하고 새로 띄운다. 내보내다 죽은 엔진을 되살리는 재시작이다.</summary>
    public async Task RestartAsync()
    {
        CleanupProcess();
        await StartAsync(recover: true);
    }

    /// <summary>비어 있는 포트를 커널에게 하나 받아 그대로 쓴다.</summary>
    private static int FreePort()
    {
        var l = new TcpListener(IPAddress.Loopback, 0);
        l.Start();
        int port = ((IPEndPoint)l.LocalEndpoint).Port;
        l.Stop();
        return port;
    }

    private static string EngineExe()
    {
        string dir = AppContext.BaseDirectory;
        string bundled = Path.Combine(dir, "engine", "Meridian.exe");
        if (File.Exists(bundled)) return bundled;
        // 개발 중에는 소스 폴더에서 바로 돌린다
        string dev = Path.GetFullPath(Path.Combine(dir, "..", "..", "..", "..", "dist", "Meridian", "Meridian.exe"));
        return dev;
    }

    /// <param name="recover">
    /// 내보내다 죽은 엔진을 되살리는 재시작일 때만 true. 아니면 엔진은 지난 세션이 남긴
    /// 복구 스냅숏을 버리고 시작한다 (엉뚱한 프로젝트가 되살아나는 것을 막는다).
    /// </param>
    public async Task StartAsync(bool recover = false)
    {
        Port = FreePort();
        string exe = EngineExe();
        if (!File.Exists(exe))
            throw new FileNotFoundException($"엔진을 찾지 못했습니다:\n{exe}");

        var psi = new ProcessStartInfo(exe)
        {
            UseShellExecute = false,
            CreateNoWindow = true,
            WorkingDirectory = Path.GetDirectoryName(exe)!,
        };
        psi.Environment["MERIDIAN_ENGINE_ONLY"] = "1";
        psi.Environment["MERIDIAN_PORT"] = Port.ToString();
        psi.Environment["MERIDIAN_PARENT_PID"] = Environment.ProcessId.ToString();
        // 셸에서 물려받은 값이 새 세션의 스냅숏을 살리지 못하게 매번 정한다
        psi.Environment.Remove("MERIDIAN_RECOVER");
        if (recover) psi.Environment["MERIDIAN_RECOVER"] = "1";
        _proc = Process.Start(psi) ?? throw new Exception("엔진 프로세스를 시작할 수 없습니다");

        // 엔진이 대답하기 시작할 때까지 기다린다. 첫 실행은 풀어 놓는 데 시간이 걸린다.
        for (int i = 0; i < 400; i++)
        {
            if (_proc.HasExited)
            {
                CleanupProcess();
                throw new Exception("엔진이 시작하자마자 종료됐습니다");
            }
            try
            {
                using var cts = new System.Threading.CancellationTokenSource(TimeSpan.FromSeconds(2));
                using var r = await _http.GetAsync($"{Base}/api/project", cts.Token);
                if (r.IsSuccessStatusCode) return;
            }
            catch { /* 아직 안 떴다 */ }
            await Task.Delay(150);
        }
        CleanupProcess();
        throw new TimeoutException("엔진이 응답하지 않습니다");
    }

    private void CleanupProcess()
    {
        try { if (_proc is { HasExited: false }) _proc.Kill(entireProcessTree: true); } catch { }
        try { _proc?.Dispose(); } catch { }
        _proc = null;
        Port = 0;
    }

    // ---------------------------------------------------------------- 기본 통신

    public async Task<JsonNode?> GetAsync(string path)
        => JsonNode.Parse(await _http.GetStringAsync(Base + path));

    public async Task<JsonNode?> PostAsync(string path, object? body = null)
    {
        using var r = await _http.PostAsJsonAsync(Base + path, body ?? new { });
        await EnsureOkAsync(r);
        string s = await r.Content.ReadAsStringAsync();
        return string.IsNullOrWhiteSpace(s) ? null : JsonNode.Parse(s);
    }

    /// <summary>실패하면 엔진이 준 설명({"detail": ...})을 그대로 보여 준다.</summary>
    private static async Task EnsureOkAsync(HttpResponseMessage r)
    {
        if (r.IsSuccessStatusCode) return;
        string body = await r.Content.ReadAsStringAsync();
        string? detail = null;
        try { detail = JsonNode.Parse(body)?["detail"]?.ToString(); } catch { }
        throw new HttpRequestException(detail ?? $"엔진 오류 ({(int)r.StatusCode})");
    }

    public async Task<JsonNode?> PatchAsync(string path, object body)
    {
        using var req = new HttpRequestMessage(HttpMethod.Patch, Base + path)
        {
            Content = JsonContent.Create(body),
        };
        using var r = await _http.SendAsync(req);
        await EnsureOkAsync(r);
        string s = await r.Content.ReadAsStringAsync();
        return string.IsNullOrWhiteSpace(s) ? null : JsonNode.Parse(s);
    }

    public async Task DeleteAsync(string path)
    {
        using var r = await _http.DeleteAsync(Base + path);
        await EnsureOkAsync(r);
    }

    public Task<byte[]> BytesAsync(string path) => _http.GetByteArrayAsync(Base + path);

    /// <summary>끄는 동안 쓰는 한 장. 작업으로 돌리지 않고 그림이 바로 온다.</summary>
    public async Task<byte[]?> LiveFrameAsync(object body)
    {
        using var r = await _http.PostAsJsonAsync($"{Base}/api/live/frame", body);
        if (!r.IsSuccessStatusCode) return null;      // 409 = 원판 준비 중
        return await r.Content.ReadAsByteArrayAsync();
    }

    // ---------------------------------------------------------------- 오래 걸리는 작업

    public sealed class JobCancelledException : Exception { }

    /// <summary>작업을 띄우고 끝날 때까지 진행률을 흘려보낸다. 취소는 CancelJobAsync.</summary>
    public async Task<JsonNode?> RunAsync(string path, object? body,
                                          Action<double, string>? onProgress = null,
                                          Action<string>? onStart = null,
                                          CancellationToken ct = default)
    {
        var started = await GuardAsync(() => PostAsync(path, body), ct);
        if (started?["cancelled"]?.GetValue<bool>() == true) return null;
        string? jid = started?["job"]?.GetValue<string>();
        if (jid is null) return started;
        onStart?.Invoke(jid);

        while (true)
        {
            ct.ThrowIfCancellationRequested();
            var j = await GuardAsync(() => GetAsync($"/api/job/{jid}"), ct);
            double frac = j?["frac"]?.GetValue<double>() ?? 0;
            string msg = j?["message"]?.GetValue<string>() ?? "";
            onProgress?.Invoke(frac, msg);
            if (j?["done"]?.GetValue<bool>() == true)
            {
                if (j["cancelled"]?.GetValue<bool>() == true) throw new JobCancelledException();
                string? err = j["error"]?.GetValue<string>();
                if (!string.IsNullOrEmpty(err)) throw new Exception(err);
                return j["result"];
            }
            await Task.Delay(140, ct);
        }
    }

    /// <summary>
    /// 연결이 끊긴 오류는 엔진이 죽어서일 수 있다. 종료 정보가 잡히면 이유를 담은 오류로 바꿔 던진다.
    /// 사용자가 취소한 것(ct)은 건드리지 않는다.
    /// </summary>
    private async Task<T> GuardAsync<T>(Func<Task<T>> call, CancellationToken ct)
    {
        try
        {
            return await call();
        }
        catch (Exception ex) when (ex is HttpRequestException
                                   || (ex is TaskCanceledException && !ct.IsCancellationRequested))
        {
            await Task.Delay(300);        // 프로세스 종료 정보가 반영될 틈을 준다
            string? crash = CrashDescription();
            if (crash is not null) throw new EngineCrashedException(crash);
            throw;
        }
    }

    public async Task CancelJobAsync(string jid)
    {
        try { await PostAsync($"/api/job/{jid}/cancel"); } catch { }
    }

    public void Dispose()
    {
        CleanupProcess();
        _http.Dispose();
    }
}
