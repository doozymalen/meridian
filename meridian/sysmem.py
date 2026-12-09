"""남은 메모리에 맞춰 일을 나눈다.

엔진은 무거운 단계(특징점 검출, 미리보기 워핑, 최종 렌더)를 코어 수만큼 동시에
돌린다. 그런데 한 갈래가 수백 MB 를 쓰므로, 코어는 많고 메모리는 적은 PC
(예: 4GB 가상 머신)에서는 동시에 돌린 만큼 메모리가 모자라 엔진이 통째로
꺼진다. 오류를 남길 틈도 없이 꺼져서 사용자에게는 '연결 거부' 로만 보였다.

그래서 동시에 몇 갈래를 돌릴지 정할 때 코어 수와 함께 지금 남은 물리 메모리를 본다.
남은 양을 알 수 없으면 코어 수만 따른다 (예전과 같다).
"""

from __future__ import annotations

import os
import sys
import threading
from contextlib import contextmanager


def _win_status():
    """윈도우의 GlobalMemoryStatusEx 결과. 실패하면 None."""
    import ctypes

    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

    st = MEMORYSTATUSEX()
    st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
        return st
    return None


def total_mb() -> int | None:
    """설치된 물리 메모리(MB). 알 수 없으면 None."""
    try:
        if sys.platform == "win32":
            st = _win_status()
            return int(st.ullTotalPhys // (1024 * 1024)) if st else None
        if sys.platform.startswith("linux"):
            with open("/proc/meminfo") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        return int(line.split()[1]) // 1024
            return None
        if sys.platform == "darwin":
            return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") // (1024 * 1024))
    except Exception:
        return None
    return None


def _darwin_free_percent() -> int | None:
    """맥이 알려 주는 시스템 여유 메모리 비율(0~100). 못 읽으면 None."""
    import ctypes

    libc = ctypes.CDLL(None)
    val = ctypes.c_int(0)
    size = ctypes.c_size_t(ctypes.sizeof(val))
    if libc.sysctlbyname(b"kern.memorystatus_level", ctypes.byref(val),
                         ctypes.byref(size), None, 0) != 0:
        return None
    return val.value if 0 <= val.value <= 100 else None


def available_mb() -> int | None:
    """지금 쓸 수 있는 물리 메모리(MB). 알 수 없으면 None.

    MERIDIAN_AVAILABLE_MB 로 값을 정해 줄 수 있다 — 메모리가 작은 PC 를 흉내 내 시험할 때 쓴다.
    """
    env = os.environ.get("MERIDIAN_AVAILABLE_MB", "")
    if env.isascii() and env.isdigit():
        return int(env)
    try:
        if sys.platform == "win32":
            st = _win_status()
            return int(st.ullAvailPhys // (1024 * 1024)) if st else None
        if sys.platform.startswith("linux"):
            with open("/proc/meminfo") as f:
                for line in f:
                    if line.startswith("MemAvailable:"):
                        return int(line.split()[1]) // 1024
            return None
        if sys.platform == "darwin":
            # 맥은 압축 메모리와 스왑이 넉넉해 '남은 양' 이 늘 작게 잡힌다. 그래서 전체의 절반을 쓸
            # 수 있다고 봤는데, 고정 절반은 스왑이 가득 찬 16GB 맥에서 실제보다 크게 잡혀 워커가
            # 7개로 고정됐다. 시스템이 알려 주는 여유 비율을 따르되 [1/4, 1/2] 안으로 자른다.
            total = total_mb()
            if total is None:
                return None
            pct = _darwin_free_percent()
            if pct is None:
                return total // 2
            return int(min(max(total * pct / 100.0, total * 0.25), total * 0.5))
    except Exception:
        return None
    return None


def workers(mb_each: float, cap: int | None = None, share: float = 0.6) -> int:
    """한 갈래가 mb_each MB 를 쓸 때 동시에 몇 갈래를 돌릴지.

    코어 수(와 cap)를 넘지 않고, 남은 메모리의 share 비율 안에 들게 한다.
    최소 1. MERIDIAN_WORKERS 가 있으면 그 값을 따른다.
    """
    env = os.environ.get("MERIDIAN_WORKERS", "")
    if env.isascii() and env.isdigit() and int(env) > 0:
        return int(env)
    n = os.cpu_count() or 4
    if cap:
        n = min(n, cap)
    avail = available_mb()
    if avail is not None and mb_each > 0:
        n = min(n, int(avail * share // mb_each))
    return max(1, n)


def budget_mb(want: int, share: float = 0.4) -> int:
    """캐시처럼 '많을수록 빠른' 것에 줄 메모리. want 와 남은 양의 share 중 작은 쪽."""
    avail = available_mb()
    if avail is None:
        return want
    return min(want, max(128, int(avail * share)))


# 최종 렌더가 쓸 수 있는 메모리 상한. 같은 시각에 도는 타일들이 이 안에 들게 스케줄한다.
RENDER_BUDGET_FLOOR_MB = 1200


def render_budget_mb() -> int:
    """최종 렌더 전체(원본 캐시 + 디코딩 + 타일 작업 공간)에 줄 메모리(MB).

    MERIDIAN_RENDER_BUDGET_MB 가 있으면 그 값. 없으면 남은 양의 75% 와 전체의 35% 중 작은 쪽
    (16GB 맥에서 최대 약 5.7GB). 너무 작아져 한 타일도 못 돌리는 일이 없게 하한을 둔다.
    값을 알 수 없으면 4000.
    """
    env = os.environ.get("MERIDIAN_RENDER_BUDGET_MB", "")
    if env.isascii() and env.isdigit() and int(env) > 0:
        return int(env)
    avail, total = available_mb(), total_mb()
    caps = [c for c in (avail * 0.75 if avail is not None else None,
                        total * 0.35 if total is not None else None) if c is not None]
    if not caps:
        return 4000
    return max(RENDER_BUDGET_FLOOR_MB, int(min(caps)))


class MemoryGate:
    """동시에 잡을 메모리 총량을 capacity_mb 안으로 묶는 문턱.

    타일마다 겹치는 사진 수가 달라 쓰는 메모리도 다르다. 극지방처럼 겹침이 큰 타일이 한꺼번에
    몰려도 합이 예산을 넘지 않게, 모자라면 앞선 타일이 끝나길 기다린다.
    용량보다 큰 요청도 혼자일 때는 통과시킨다 (아니면 영영 못 지나가 멈춘다).
    """

    def __init__(self, capacity_mb: float):
        self.capacity = max(1.0, float(capacity_mb))
        self.used = 0.0
        self._cv = threading.Condition()

    def acquire(self, mb: float, stop_event: threading.Event | None = None) -> float | None:
        """mb 만큼 잡고 실제로 잡은 양을 돌려준다. stop_event 가 서면 None."""
        granted = min(max(0.0, float(mb)), self.capacity)
        with self._cv:
            while True:
                if stop_event is not None and stop_event.is_set():
                    return None
                if self.used <= 0 or self.used + granted <= self.capacity:
                    self.used += granted
                    return granted
                self._cv.wait(0.2)

    def release(self, granted: float) -> None:
        with self._cv:
            self.used = max(0.0, self.used - granted)
            self._cv.notify_all()


# 윈도우의 스레드 스택은 기본 1MB 다 (리눅스는 8MB). 구 전체 원판의 이음선 찾기처럼
# OpenCV 가 스택을 깊게 쓰는 무거운 작업은 넉넉한 스택이 있는 스레드에서 돌린다.
# 모든 스레드에 주면 안 된다 — 윈도우는 스택을 실제 메모리로 잡아 두므로, 서버가
# 띄우는 수십 개 스레드에 64MB 씩 줬더니 자원이 바닥나 엔진이 멈췄다.
HEAVY_STACK = 8 * 1024 * 1024
_stack_lock = threading.Lock()


def start_heavy_thread(target) -> threading.Thread:
    """무거운 작업용 스레드를 넉넉한 스택으로 띄운다. 다른 스레드의 스택은 그대로다."""
    with _stack_lock:
        try:
            old = threading.stack_size(HEAVY_STACK)
        except (ValueError, RuntimeError):
            old = None
        try:
            t = threading.Thread(target=target, daemon=True)
            t.start()
        finally:
            if old is not None:
                threading.stack_size(old)
    return t


@contextmanager
def heavy_stack():
    """이 안에서 만드는 스레드에 넉넉한 스택을 준다 (윈도우만).

    풀 스레드는 처음 일을 낼 때 만들어지므로, 제출 루프를 이걸로 감싸면 워커가 큰 스택으로 뜬다.
    맥·리눅스는 기본 스택이 이미 크다 (맥 16MB). 줄이면 오히려 해가 되므로 건드리지 않는다.
    """
    if sys.platform != "win32":
        yield
        return
    with _stack_lock:
        try:
            old = threading.stack_size(HEAVY_STACK)
        except (ValueError, RuntimeError):
            old = None
        try:
            yield
        finally:
            if old is not None:
                threading.stack_size(old)
