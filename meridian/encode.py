"""기가픽셀 캔버스를 메모리를 거의 쓰지 않고 PNG·TIFF 로 쓴다.

OpenCV 의 PNG 저장은 캔버스에 알파 한 겹을 더한 사본(화소당 4바이트)을 통째로 만든 뒤
압축해서, 2.5 기가픽셀이면 10GB 가 필요했다. TIFF 는 클래식 형식이라 결과가 4GiB 를
넘으면 중간에 멈추고 반쪽 파일을 남겼다. 여기서는 줄 묶음 단위로 읽어 압축한 조각을
차례로 이어 붙이므로 메모리는 묶음 몇 개 분량이면 되고, TIFF 는 클수록 BigTIFF 로 쓴다.

외부 의존성 없이 numpy 와 표준 zlib 만 쓴다.
"""

from __future__ import annotations

import collections
import os
import struct
import zlib
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from . import xmp

_PNG_SIG = b"\x89PNG\r\n\x1a\n"
_BAND_BYTES = 8 * 1024 * 1024       # PNG 한 묶음의 RGBA 크기
_STRIP_BYTES = 4 * 1024 * 1024      # TIFF 한 스트립의 RGB 크기
_FILTER_ELEMS = 1_000_000           # 필터 후보를 비교할 때 한 번에 펼치는 바이트 수 (임시 배열 상한)
_LEVEL = 6

_PNG_BPP = 4                        # RGBA 8비트 = 화소당 4바이트 (필터가 왼쪽 이웃을 보는 거리)


def _default_workers(workers: int | None) -> int:
    if workers and workers > 0:
        return workers
    return max(1, min(4, os.cpu_count() or 2))


def _run_ordered(n: int, work, consume, workers: int) -> None:
    """work(i) 를 풀에서 돌리고 결과를 i 순서대로 consume(i, 결과) 에 넘긴다.

    동시에 진행 중인 것은 2*workers 개까지만 둬서, 느린 디스크에 쓰는 동안 압축된 조각이
    메모리에 쌓이지 않게 한다. consume 에서 예외가 나면(취소 포함) 남은 일을 접고 그대로 올린다.
    """
    limit = 2 * workers
    pending: collections.deque = collections.deque()
    ex = ThreadPoolExecutor(max_workers=workers)
    try:
        nxt = 0
        while nxt < n or pending:
            while nxt < n and len(pending) < limit:
                pending.append((nxt, ex.submit(work, nxt)))
                nxt += 1
            i, fut = pending.popleft()
            consume(i, fut.result())
    except BaseException:
        for _, f in pending:
            f.cancel()
        raise
    finally:
        ex.shutdown(wait=True)


# ---------------------------------------------------------------- PNG

def _adler32_combine(a1: int, a2: int, len2: int) -> int:
    """adler32(A) = a1, adler32(B) = a2 일 때 adler32(A+B). zlib 의 adler32_combine 과 같다."""
    base = 65521
    rem = len2 % base
    s1 = a1 & 0xFFFF
    s2 = (rem * s1) % base
    s1 += (a2 & 0xFFFF) + base - 1
    s2 += ((a1 >> 16) & 0xFFFF) + ((a2 >> 16) & 0xFFFF) + base - rem
    if s1 >= base:
        s1 -= base
    if s1 >= base:
        s1 -= base
    if s2 >= (base << 1):
        s2 -= (base << 1)
    if s2 >= base:
        s2 -= base
    return s1 | (s2 << 16)


def _row_cost(f: np.ndarray) -> np.ndarray:
    """필터된 줄마다 '부호 있는 바이트 절댓값 합'. 값이 0 쪽으로 몰릴수록 작고 압축이 잘 된다."""
    return np.abs(f.view(np.int8), dtype=np.int16).sum(axis=1, dtype=np.int64)


def _filter_rows(raw: np.ndarray, prev: np.ndarray) -> np.ndarray:
    """줄마다 None/Sub/Up/Paeth 중 가장 싼 필터를 골라 (n, 1+L) 로 돌려준다.

    raw 와 prev 는 (n, L) uint8 이고 prev 는 바로 위 줄이다 (첫 줄이면 0).
    """
    n, L = raw.shape
    out = np.empty((n, L + 1), np.uint8)
    out[:, 0] = 0
    out[:, 1:] = raw
    best = _row_cost(raw)

    def take(ftype: int, cand: np.ndarray) -> None:
        nonlocal best
        c = _row_cost(cand)
        m = c < best
        if m.any():
            out[m, 0] = ftype
            out[m, 1:] = cand[m]
            best = np.where(m, c, best)

    sub = raw.copy()
    sub[:, _PNG_BPP:] -= raw[:, :-_PNG_BPP]                # uint8 은 256 에서 감긴다
    take(1, sub)
    del sub

    take(2, raw - prev)

    a = np.zeros((n, L), np.int16)
    a[:, _PNG_BPP:] = raw[:, :-_PNG_BPP]
    b = prev.astype(np.int16)
    c = np.zeros((n, L), np.int16)
    c[:, _PNG_BPP:] = prev[:, :-_PNG_BPP]
    pa = np.abs(b - c)
    pb = np.abs(a - c)
    pc = np.abs(a + b - c - c)
    use_a = (pa <= pb) & (pa <= pc)
    use_b = ~use_a & (pb <= pc)
    pred = np.where(use_a, a, np.where(use_b, b, c))
    take(4, ((raw.astype(np.int16) - pred) & 0xFF).astype(np.uint8))
    return out


def _bgr_to_rgba(dst: np.ndarray, bgr: np.ndarray, cov: np.ndarray) -> None:
    """dst (n, W*4) 에 BGR+알파를 RGBA 순서로 채운다."""
    v = dst.reshape(dst.shape[0], -1, 4)
    v[..., 0] = bgr[..., 2]
    v[..., 1] = bgr[..., 1]
    v[..., 2] = bgr[..., 0]
    v[..., 3] = cov


def _png_band(canvas, covered, y0: int, y1: int, last: bool) -> tuple[bytes, int, int]:
    """줄 [y0, y1) 을 필터하고 압축한다. (deflate 조각, 필터된 바이트의 adler32, 그 바이트 수)

    위쪽 줄은 묶음 밖이어도 캔버스에서 직접 읽으므로 묶음끼리 서로를 기다리지 않는다.
    조각마다 압축기를 새로 만들어 쓰고 Z_SYNC_FLUSH 로 바이트 경계에 맞춰 끝내므로, 이어
    붙이면 하나의 deflate 스트림이 된다 (마지막 조각만 Z_FINISH 로 스트림을 닫는다).
    """
    n = y1 - y0
    W = canvas.shape[1]
    L = W * 4
    ext = np.zeros((n + 1, L), np.uint8)                   # 0 번 줄이 묶음 바로 위 줄
    if y0 > 0:
        _bgr_to_rgba(ext[0:1], np.asarray(canvas[y0 - 1:y0]), np.asarray(covered[y0 - 1:y0]))
    _bgr_to_rgba(ext[1:], np.asarray(canvas[y0:y1]), np.asarray(covered[y0:y1]))

    comp = zlib.compressobj(_LEVEL, zlib.DEFLATED, -15)
    parts: list[bytes] = []
    adler, total = 1, 0
    step = max(1, _FILTER_ELEMS // L)
    for r0 in range(0, n, step):
        r1 = min(n, r0 + step)
        out = _filter_rows(ext[1 + r0:1 + r1], ext[r0:r1])
        adler = zlib.adler32(out, adler)
        total += out.size
        parts.append(comp.compress(out))
    parts.append(comp.flush(zlib.Z_FINISH if last else zlib.Z_SYNC_FLUSH))
    return b"".join(parts), adler, total


def _png_chunk(f, tag: bytes, data: bytes) -> None:
    f.write(struct.pack(">I", len(data)) + tag)
    f.write(data)
    f.write(struct.pack(">I", zlib.crc32(data, zlib.crc32(tag)) & 0xFFFFFFFF))


def write_png(path, canvas: np.ndarray, covered: np.ndarray, *,
              xmp_packet: bytes | None = None, progress=None,
              workers: int | None = None) -> None:
    """HxWx3 BGR 캔버스와 HxW 덮임 마스크를 RGBA 8비트 PNG 로 쓴다.

    덮이지 않은 곳은 투명하다 (크롭하기 전 상태를 그대로 보존한다). 화소는 OpenCV 가 BGRA 를
    저장할 때와 같다. progress(frac) 이 던지는 예외는 그대로 올라온다 (취소 통로).
    """
    H, W = canvas.shape[:2]
    if H < 1 or W < 1:
        raise ValueError("빈 캔버스는 저장할 수 없습니다")
    rows = max(1, _BAND_BYTES // (W * 4))
    nb = -(-H // rows)

    def work(i: int):
        y0 = i * rows
        return _png_band(canvas, covered, y0, min(H, y0 + rows), i == nb - 1)

    # 파일은 열어 둔 채 쓴다 — 윈도우의 한글 경로에서도 열린다
    with open(path, "wb") as f:
        f.write(_PNG_SIG)
        _png_chunk(f, b"IHDR", struct.pack(">IIBBBBB", W, H, 8, 6, 0, 0, 0))
        if xmp_packet:
            f.write(xmp.png_itxt_chunk(xmp_packet))
        state = {"adler": 1, "len": 0}

        def consume(i: int, res) -> None:
            data, ad, ln = res
            state["adler"] = ad if i == 0 else _adler32_combine(state["adler"], ad, ln)
            state["len"] += ln
            if i == 0:
                data = b"\x78\x9c" + data                   # zlib 머리 (기본 압축)
            if i == nb - 1:
                data += struct.pack(">I", state["adler"])   # zlib 꼬리
            _png_chunk(f, b"IDAT", data)
            if progress:
                progress((i + 1) / nb)

        _run_ordered(nb, work, consume, _default_workers(workers))
        _png_chunk(f, b"IEND", b"")
        f.flush()
        try:
            os.fsync(f.fileno())
        except OSError:
            pass


# ---------------------------------------------------------------- TIFF

def _tiff_strip(canvas, y0: int, y1: int) -> bytes:
    """줄 [y0, y1) 을 RGB 로 뒤집고 가로 차분(Predictor 2)을 건 뒤 zlib 으로 누른다."""
    rgb = np.array(canvas[y0:y1, :, ::-1])                 # BGR → RGB, 연속 사본
    d = np.empty_like(rgb)
    d[:, 0] = rgb[:, 0]
    np.subtract(rgb[:, 1:], rgb[:, :-1], out=d[:, 1:])      # uint8 은 256 에서 감긴다
    return zlib.compress(d, _LEVEL)


def _build_ifd(big: bool, base: int, w: int, h: int, rps: int,
               offsets: list[int], counts: list[int]) -> bytes:
    """IFD 와 칸에 안 들어가는 값들을 base 위치에 놓일 바이트로 만든다 (리틀엔디언)."""
    off_t, off_f = (16, "Q") if big else (4, "I")           # LONG8 / LONG
    entries = [                                              # (태그, 형식, 값 목록)
        (256, 4, [w]), (257, 4, [h]),
        (258, 3, [8, 8, 8]), (259, 3, [8]), (262, 3, [2]),
        (273, off_t, offsets), (277, 3, [3]), (278, 4, [rps]),
        (279, off_t, counts),
        (282, 5, [72, 1]), (283, 5, [72, 1]),
        (284, 3, [1]), (296, 3, [2]),
        (305, 2, b"Meridian\x00"), (317, 3, [2]),
    ]
    fmt = {3: "H", 4: "I", 5: "I", 16: "Q"}
    field = 8 if big else 4
    head = 8 if big else 2
    entry_size = 20 if big else 12
    tail = 8 if big else 4
    cursor = base + head + entry_size * len(entries) + tail
    table = b""
    extra = b""
    for tag, typ, vals in entries:
        if typ == 2:
            payload, count = bytes(vals), len(vals)
        else:
            payload, count = struct.pack("<" + fmt[typ] * len(vals), *vals), len(vals)
            if typ == 5:
                count //= 2
        if len(payload) <= field:
            value = payload.ljust(field, b"\x00")
        else:
            value = struct.pack("<" + ("Q" if big else "I"), cursor)
            extra += payload
            cursor += len(payload)
            if len(payload) & 1:                             # 값은 짝수 위치에 둔다
                extra += b"\x00"
                cursor += 1
        table += struct.pack("<HH" + ("Q" if big else "I"), tag, typ, count) + value
    count_field = struct.pack("<Q", len(entries)) if big else struct.pack("<H", len(entries))
    return count_field + table + b"\x00" * tail + extra


def write_tiff(path, canvas: np.ndarray, *, progress=None,
               workers: int | None = None, bigtiff: str = "auto") -> bool:
    """HxWx3 BGR 캔버스를 RGB 8비트 TIFF(Deflate + 가로 차분)로 쓴다. BigTIFF 로 썼으면 True.

    스트립을 쓰는 동안은 형식을 모르므로 파일 앞 16바이트를 비워 두고, 끝에서 결과 크기를 보고
    클래식(4GiB 미만) 이나 BigTIFF 를 골라 IFD 와 머리를 채운다.
    bigtiff 가 'always' 면 늘 BigTIFF 다.
    """
    H, W = canvas.shape[:2]
    if H < 1 or W < 1:
        raise ValueError("빈 캔버스는 저장할 수 없습니다")
    rps = max(1, _STRIP_BYTES // (W * 3))
    ns = -(-H // rps)

    def work(i: int) -> bytes:
        y0 = i * rps
        return _tiff_strip(canvas, y0, min(H, y0 + rps))

    with open(path, "wb") as f:
        f.write(b"\x00" * 16)
        offsets: list[int] = []
        counts: list[int] = []
        pos = [16]

        def consume(i: int, blob: bytes) -> None:
            offsets.append(pos[0])
            counts.append(len(blob))
            f.write(blob)
            pos[0] += len(blob)
            if pos[0] & 1:                                   # 다음 스트립도 짝수 위치에서 시작
                f.write(b"\x00")
                pos[0] += 1
            if progress:
                progress((i + 1) / ns)

        _run_ordered(ns, work, consume, _default_workers(workers))

        base = pos[0]
        # 클래식은 IFD 와 배열의 끝까지 32비트로 가리킬 수 있어야 한다 (IFD 는 많아야 수백 바이트 + 스트립당 8바이트)
        big = bigtiff == "always" or base + 512 + 8 * ns >= 2 ** 32 - 1
        ifd = _build_ifd(big, base, W, H, rps, offsets, counts)
        f.write(ifd)
        f.seek(0)
        if big:
            f.write(b"II" + struct.pack("<HHHQ", 43, 8, 0, base))
        else:
            f.write(b"II*\x00" + struct.pack("<I", base))
        f.flush()
        try:
            os.fsync(f.fileno())
        except OSError:
            pass
    return big
