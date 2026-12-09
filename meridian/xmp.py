"""GPano(XMP) 메타데이터 — FSPviewer 같은 파노라마 뷰어와 맞추기 위한 것.

FSPviewer 는 정방형도법(equirectangular) JPEG 을 읽는데, 360x180 을 다 채우지
못한 사진이면 '전체 구(球) 중 어디를 얼마나 덮고 있는지'를 알아야 제대로
띄운다. 그 정보를 담는 표준이 구글이 만든 GPano 스키마이고, 파노라마를 다루는
도구들이 두루 쓴다. 우리 PanoLayout 은 이미 full_w/full_h(전체 구)와 x0/y0/w/h(잘라
낸 영역)를 들고 있어서 그대로 옮기면 된다.

주의할 점이 하나 있다. 우리 full_w 는 hfov 만큼만 덮는 폭이라 부분 파노라마
에서는 360도 폭이 아니다. GPano 의 FullPanoWidthPixels 는 반드시 360도짜리
폭이어야 하므로, 세로(항상 180도)를 기준으로 다시 계산해 넘긴다.
"""

from __future__ import annotations

import os
import shutil
import struct
import uuid
import zlib
from pathlib import Path

XMP_NS = b"http://ns.adobe.com/xap/1.0/\x00"

_TEMPLATE = """<?xpacket begin="﻿" id="W5M0MpCehiHzreSzNTczkc9d"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/" x:xmptk="Meridian">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description rdf:about=""
    xmlns:GPano="http://ns.google.com/photos/1.0/panorama/"
{body}/>
 </rdf:RDF>
</x:xmpmeta>
<?xpacket end="w"?>"""


def gpano_fields(layout, width: int, height: int) -> dict[str, str] | None:
    """PanoLayout 에서 GPano 태그를 만든다. 정방형도법이 아니면 None."""
    if layout is None or layout.projection != "equirect":
        return None
    if layout.hfov <= 0 or layout.full_w < 2 or width < 1 or height < 1:
        return None

    # 화소 밀도(화소/도)로 360x180 전체 틀의 크기를 되짚는다. 우리 캔버스는
    # 화각을 고정하면 가로가 hfov, 세로가 vfov 만 덮으므로 full_h 를 180도로
    # 볼 수 없다. 캔버스 중심이 파노라마의 경도 0·위도 0 이다.
    ppd = layout.full_w / float(layout.hfov)
    pano_w = int(round(360.0 * ppd))
    pano_h = int(round(180.0 * ppd))
    left = int(round(pano_w / 2.0 - layout.full_w / 2.0)) + int(layout.x0)
    top = int(round(pano_h / 2.0 - layout.full_h / 2.0)) + int(layout.y0)

    # 출력 파일이 layout 과 다른 크기로 저장됐다면(리샘플) 비율을 맞춘다
    if width != int(layout.w) or height != int(layout.h):
        sx = width / float(max(1, layout.w))
        sy = height / float(max(1, layout.h))
        pano_w = int(round(pano_w * sx))
        pano_h = int(round(pano_h * sy))
        left = int(round(left * sx))
        top = int(round(top * sy))

    pano_w = max(pano_w, width)
    pano_h = max(pano_h, height)
    left = max(0, min(left, max(0, pano_w - width)))
    top = max(0, min(top, max(0, pano_h - height)))

    return {
        "UsePanoramaViewer": "True",
        "ProjectionType": "equirectangular",
        "CroppedAreaImageWidthPixels": str(width),
        "CroppedAreaImageHeightPixels": str(height),
        "FullPanoWidthPixels": str(pano_w),
        "FullPanoHeightPixels": str(pano_h),
        "CroppedAreaLeftPixels": str(left),
        "CroppedAreaTopPixels": str(top),
        "InitialViewHeadingDegrees": "0",
        "InitialViewPitchDegrees": "0",
        "InitialViewRollDegrees": "0",
        "InitialHorizontalFOVDegrees": "70",
    }


def _esc(v: str) -> str:
    return (v.replace("&", "&amp;").replace("<", "&lt;")
             .replace(">", "&gt;").replace('"', "&quot;"))


def build_packet(fields: dict[str, str]) -> bytes:
    # 속성 형태로 적는다 — GPano 명세가 보여 주는 형태다.
    # 태그를 먼저 닫아 버리면 항목이 전부 본문 텍스트가 되어 아무도 못 읽는다.
    body = "\n".join(f'    GPano:{k}="{_esc(v)}"' for k, v in fields.items())
    return _TEMPLATE.format(body=body).encode("utf-8")


# ---------------------------------------------------------------- JPEG

_CHUNK_BYTES = 4 * 1024 * 1024


def embed_jpeg(path, packet: bytes) -> bool:
    """JPEG 에 XMP 를 APP1 세그먼트로 스트리밍·원자적으로 끼워 넣는다.

    파일 전체를 메모리에 올리거나 원본을 먼저 잘라내지 않아 기가픽셀 파일도 안전하다.
    """
    path = Path(path)
    payload = XMP_NS + packet
    if len(payload) + 2 > 0xFFFF:
        return False                      # 65KB 넘는 XMP 는 분할 규약이 따로 있다
    segment = b"\xff\xe1" + struct.pack(">H", len(payload) + 2) + payload

    # 헤더 앞부분만 읽어 삽입·치환 위치를 찾는다 (실제 픽셀 본문은 스트리밍 복사).
    with open(path, "rb") as src:
        head = src.read(512 * 1024)
        if head[:2] != b"\xff\xd8":
            return False

        i = 2
        insert_at = 2
        skip_start = skip_end = None
        while i + 4 <= len(head):
            if head[i] != 0xFF:
                break
            marker = head[i + 1]
            if marker in (0xD8, 0xD9) or 0xD0 <= marker <= 0xD7:
                break
            seg_len = struct.unpack(">H", head[i + 2:i + 4])[0]
            if seg_len < 2:
                break
            end = i + 2 + seg_len
            if end > len(head):
                break
            if marker == 0xE1 and head[i + 4:i + 4 + len(XMP_NS)] == XMP_NS:
                skip_start, skip_end = i, end
                insert_at = i
                break
            if 0xE0 <= marker <= 0xEF:
                insert_at = end
                i = end
                continue
            break                         # SOF/DQT 등이 나오면 여기가 끝

        tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.xmp")
        try:
            with open(tmp, "wb") as dst:
                src.seek(0)
                if skip_start is not None:
                    if skip_start > 0:
                        dst.write(src.read(skip_start))
                    dst.write(segment)
                    src.seek(skip_end)
                else:
                    dst.write(src.read(insert_at))
                    dst.write(segment)
                shutil.copyfileobj(src, dst, _CHUNK_BYTES)
                dst.flush()
                os.fsync(dst.fileno())
            os.replace(tmp, path)
            return True
        except Exception:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            return False


# ---------------------------------------------------------------- PNG

_PNG_XMP_PREFIX = b"XML:com.adobe.xmp\x00"


def png_itxt_chunk(packet: bytes) -> bytes:
    """XMP 패킷을 담은 PNG iTXt 청크 한 개(길이·종류·본문·CRC)를 만든다."""
    body = (_PNG_XMP_PREFIX             # 키워드
            + b"\x00\x00"                 # 압축 안 함, 압축 방식 0
            + b"\x00\x00"                 # 언어 태그 없음, 번역된 키워드 없음
            + packet)
    return (struct.pack(">I", len(body)) + b"iTXt" + body
            + struct.pack(">I", zlib.crc32(b"iTXt" + body) & 0xFFFFFFFF))


def embed_png(path, packet: bytes) -> bool:
    """PNG 는 iTXt 청크에 스트리밍·원자적으로 넣는다."""
    path = Path(path)
    chunk = png_itxt_chunk(packet)

    with open(path, "rb") as src:
        sig_ihdr = src.read(33)
        if len(sig_ihdr) < 33 or sig_ihdr[:8] != b"\x89PNG\r\n\x1a\n" or sig_ihdr[12:16] != b"IHDR":
            return False
        ihdr_len = struct.unpack(">I", sig_ihdr[8:12])[0]
        at = 8 + 12 + ihdr_len            # signature(8) + IHDR(len+type+data+crc)
        tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.xmp")
        try:
            with open(tmp, "wb") as dst:
                src.seek(0)
                dst.write(src.read(at))
                dst.write(chunk)
                # IHDR 바로 뒤에 옛 XMP 청크가 이미 있다면 건너뛴다
                peek = src.read(8)
                if len(peek) == 8 and peek[4:8] == b"iTXt":
                    clen = struct.unpack(">I", peek[:4])[0]
                    tag_data = src.read(min(clen, len(_PNG_XMP_PREFIX)))
                    if tag_data == _PNG_XMP_PREFIX:
                        rem = clen - len(tag_data) + 4  # +4 CRC
                        src.seek(rem, 1)
                    else:
                        dst.write(peek)
                        dst.write(tag_data)
                else:
                    dst.write(peek)
                shutil.copyfileobj(src, dst, _CHUNK_BYTES)
                dst.flush()
                os.fsync(dst.fileno())
            os.replace(tmp, path)
            return True
        except Exception:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
            return False


def packet_for(layout, width: int, height: int) -> bytes | None:
    """레이아웃에서 바로 XMP 패킷을 만든다. 정방형도법이 아니면 None."""
    fields = gpano_fields(layout, width, height)
    return build_packet(fields) if fields else None


def embed(path, layout, width: int, height: int) -> bool:
    """확장자를 보고 알아서 넣는다. 못 넣으면 조용히 False."""
    fields = gpano_fields(layout, width, height)
    if not fields:
        return False
    packet = build_packet(fields)
    ext = Path(path).suffix.lower()
    try:
        if ext in (".jpg", ".jpeg"):
            return embed_jpeg(path, packet)
        if ext == ".png":
            return embed_png(path, packet)
    except Exception:
        return False
    return False
