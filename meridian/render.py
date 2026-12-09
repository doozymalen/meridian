"""렌더링 파이프라인 — 미리보기와 최종 출력.

미리보기는 프록시로 통째 처리하고, 최종은 타일 스트리밍으로 간다.
기가픽셀 캔버스를 메모리에 올릴 수 없기 때문인데, 그렇다고 타일마다 따로
노출 보정과 심 찾기를 하면 타일 경계가 드러난다. 그래서 순서를 이렇게 둔다.

  1. 프록시 해상도에서 전역으로 게인과 이음선을 구한다.
  2. 그 결과를 타일에 그대로 적용해 원본 해상도로 렌더한다.

이음선 마스크는 프록시 좌표에 있으므로 타일마다 확대해 쓴다. 이음선은 몇
픽셀 흔들려도 블렌딩이 덮으니 이 근사가 실제로 티나지 않는다.
"""

from __future__ import annotations

import errno
import gc
import itertools
import math
import os
import re
import shutil
import threading
import time
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .blend import (Patch, SeamWarp, _assign_clean_owners, apply_field,
                    apply_gains, apply_seam_warp, blend, compute_seam_warps,
                    dilate_feather_overlap, distance_partition, find_seams,
                    gains_to_ev, match_low_frequency,
                    refine_seams_around_warped, solve_gains)
from .camera import ImageParams, Lens, Rig
from .images import build_proxy, imwrite, read_image
from . import encode, photometric, sysmem
from .project import Project, RenderSettings
from . import xmp
from .warp import (PanoLayout, auto_center, compute_layout, fit_fov, warp_image,
                   warped_bounds)

INTERP = {"nearest": cv2.INTER_NEAREST, "linear": cv2.INTER_LINEAR,
          "cubic": cv2.INTER_CUBIC, "lanczos": cv2.INTER_LANCZOS4}

TILE = 1536               # 타일 한 변
TILE_MARGIN = 192         # 멀티밴드가 번지는 폭보다 넉넉히
SEAM_REFINE_RADIUS = 48   # 원본 해상도 이음선 재탐색 띠의 반폭 (글자 사이 틈까지 닿게)
TILE_SEAM_REFINE = True   # 타일마다 이음선을 다시 찾기 (가는 구조가 어긋난 곳만)
SEAM_REFINE_MAX_LAT = 60.0  # 이음선 재탐색은 수평선에서 위아래 이 각도 안에서만 (도)
GUIDE_DIM = 1800          # 최종 출력의 가이드(이음선·노출을 구하는 축소본) 긴 변
GUIDE_SEAM_DIM = 1200     # 그 가이드에서 이음선을 찾는 작업 해상도 긴 변
JPEG_MAX_SIDE = 65500             # libjpeg 가 한 변에 허용하는 최대 화소. 넘으면 인코더가 조용히 실패한다
TIFF_OPENCV_MAX_RAW = 2 * 1024 ** 3   # 비압축 크기가 이 이하면 OpenCV 로 쓴다 (클래식 4GiB 안에 든다). 넘으면 encode.write_tiff
REMAP_CHUNK = 16384               # cv2.remap 은 한 변이 32767 이상이면 실패한다 (OpenCV 5.0.0 실측)

# 최종 렌더의 메모리 배분. 예산 B (sysmem.render_budget_mb) 를 아래 몫으로 나눠
# 원본 캐시, 디코딩 임시 사본, 동시에 도는 타일이 서로 넘치지 않게 한다.
# 값은 16GB 맥에서 학교(29장 32MP)와 광주(20장 2.8MP) 세트로 잰 것이다. 렌더 직전 엔진 풋프린트가
# 750~900MB, 타일 하나가 겹침 5~13장에서 200~300MB 였다 (워커를 1·2·4·7 로 바꿔 최대 풋프린트의 차이로 잼).
RESERVE_MB = 900            # 파이썬·OpenCV·가이드 단계가 남기는 고정 몫
TILE_BASE_MB = 150          # 타일 하나가 겹치는 사진 수와 무관하게 쓰는 작업 공간 (멀티밴드 피라미드 등)
TILE_PER_IMAGE_MB = 20      # 타일에 겹치는 사진 한 장마다 더 쓰는 양 (워핑 조각과 마스크). 실측보다 조금 넉넉히
DECODE_SHARE = 0.15         # 원본을 읽어 줄이고 보정하는 동안의 임시 사본에 줄 몫
CACHE_SHARE = 0.30          # 디코딩한 원본을 붙들어 두는 캐시 몫
CACHE_MAX_MB = 5000         # 캐시 상한 (더 줘도 이득이 없다)
DECODE_PEAK_PLAIN = 2.5     # 보정이 없을 때 장당 디코딩 순간 최대치 (원본 대비 배수)
DECODE_PEAK_CORRECTED = 9.0 # 비네팅·노출·미광 보정이 있으면 float 사본이 생겨 훨씬 커진다


def _env_int(name: str) -> int:
    try:
        v = int(os.environ.get(name, ""))
        return v if v > 0 else 0
    except ValueError:
        return 0


def _worker_count() -> int:
    """타일을 동시에 몇 개 그릴지.

    코어 수만큼 띄우면 오히려 느려진다. 워핑 한 번이 32MP 원본을 무작위
    순서로 훑어 메모리 대역폭을 먼저 다 쓰기 때문이다. 8코어에서 재 보면
    워커 4개가 가장 빠르고 8개는 1.5배 도로 느려진다.
    """
    n = _env_int("MERIDIAN_WORKERS")
    if n:
        return n
    cpu = os.cpu_count() or 4
    # 현대 Apple Silicon 칩은 메모리 대역폭이 매우 커서 코어 전체를 써도 잘 버틴다.
    return max(1, cpu - 1)


def _decode_workers() -> int:
    """디코딩은 대역폭보다 CPU 에 묶여 있어 더 많이 띄워도 이득이다."""
    return max(1, min(8, os.cpu_count() or 4))


@dataclass
class RenderReport:
    width: int
    height: int
    images_used: int
    seconds: float
    path: str | None = None
    exposure_ev: list[float] | None = None
    tiles: int = 0
    bigtiff: bool = False           # TIFF 를 BigTIFF 로 썼는지 (일부 프로그램은 못 연다)
    workers: int = 0                # 동시에 돌린 타일 수의 상한


def ensure_fov(project: Project, center: tuple[float, ...] | None = None,
               store: bool = True) -> tuple[float, float]:
    """화각이 아직 없으면 지금 방향에서 사진이 다 들어가게 맞춰 저장한다.

    store=False 면 같은 값을 구하되 설정에는 쓰지 않는다. 지문을 계산하는 쪽(live.master_key)이
    잠금 없이 다른 스레드에서 불러도 프로젝트 설정을 건드리지 않게 하려는 것이다.
    """
    s = project.settings
    if s.hfov > 0 and s.vfov > 0:
        return s.hfov, s.vfov
    ap = project.aligned_params()
    if center is None:
        center = (project.layout.center if project.layout
                  else auto_center(ap, project.lenses, project.sizes()))
    fov = fit_fov(ap, project.lenses, project.sizes(), s.projection, center)
    if store:
        s.hfov, s.vfov = fov
    return fov


def _layout_for(project: Project, max_dim: int | None = None,
                center: tuple[float, ...] | None = None,
                fov: tuple[float, float] | None = None,
                store_fov: bool = True) -> PanoLayout:
    s = project.settings
    ap = project.aligned_params()
    if center is None and project.layout:
        center = project.layout.center
    if center is None:
        center = auto_center(ap, project.lenses, project.sizes())
    return compute_layout(
        ap, project.lenses, project.sizes(),
        projection=s.projection,
        center=center,
        max_dim=max_dim or (s.max_dim or None),
        scale_percent=s.scale_percent if max_dim is None else 100.0,
        out_width=s.out_width if max_dim is None else 0,
        fov=fov or ensure_fov(project, center, store=store_fov),
    )


# ---------------------------------------------------------------- 미리보기

def _preview_bands(project: Project, lay: PanoLayout, out: PanoLayout | None = None) -> int:
    """미리보기 멀티밴드 대역 수. 0 이면 blend 가 캔버스 크기에서 알아서 정한다.

    멀티밴드가 섞는 폭은 2^대역 화소다. 대역 수를 캔버스 크기만 보고 정하면 같은 6대역이
    미리보기(1700px)에서는 화면의 4% 인데 6000px 내보내기에서는 1% 라서, 경계가 미리보기에서만
    넓게 번졌다. 최종 타일은 번짐이 TILE_MARGIN 을 넘지 못해 대역 수를 늘릴 수 없으므로,
    미리보기를 출력 폭과의 비율만큼 줄여 화면 대비 섞이는 폭을 같게 맞춘다.
    사용자가 대역 수를 정했으면 그 값을 그대로 쓴다.
    """
    if project.settings.num_bands > 0:
        return project.settings.num_bands
    out = out or _layout_for(project)
    out_span = max(out.w, out.h)
    tile_span = min(out_span, TILE + 2 * TILE_MARGIN)
    bands_final = int(np.clip(np.log2(max(2, tile_span)) - 4, 1, 7))
    bands_final = min(bands_final, int(np.log2(TILE_MARGIN / 3.0)))
    # 섞이는 폭은 각도로 맞춘다. 캔버스 크기가 아니라 가운데의 화소 밀도(화소/라디안)로 비교해야
    # 화각이 다른 원판(극 둘레만 그린 작은 원판 등)도 같은 각도만큼 섞인다.
    ratio = _pixel_density(out) / max(_pixel_density(lay), 1e-6)
    shrink = int(round(np.log2(max(1.0, ratio))))
    return max(1, bands_final - shrink)


def _mismatch_zone(patches: list[Patch], orig_masks: list[np.ndarray],
                   canvas: tuple[int, int, int, int], thr: float = 12.0,
                   edge_thr: float = 2.5) -> np.ndarray | None:
    """두 사진이 겹친 곳 가운데 '가는 구조가 어긋난' 자리(캔버스 크기 bool). 없으면 None.

    시차로 어긋난 글자·가는 선이 있는 곳이다. 두 사진 모두 거기에 뚜렷한 가장자리가 있는데
    밝기가 서로 다른 곳만 고른다. 한쪽이 매끈하기만 한 곳(검은 천저, 맑은 하늘)은 비용이 거의
    같아 이음선이 아무 데로나 가고 타일마다 다르게 고르므로 여기서 뺀다.
    """
    x0, y0, cw, ch = canvas
    grays, grads = [], []
    for p in patches:
        g = cv2.cvtColor(p.image, cv2.COLOR_BGR2GRAY).astype(np.float32)
        gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
        grays.append(g)
        grads.append(cv2.GaussianBlur(np.hypot(gx, gy) / 8.0, (0, 0), 10.0))
    hit = np.zeros((ch, cw), np.float32)
    for a in range(len(patches)):
        for b in range(a + 1, len(patches)):
            pa, pb = patches[a], patches[b]
            ax, ay = pa.corner[0] - x0, pa.corner[1] - y0
            bx, by = pb.corner[0] - x0, pb.corner[1] - y0
            ix0, iy0 = max(ax, bx, 0), max(ay, by, 0)
            ix1 = min(ax + pa.mask.shape[1], bx + pb.mask.shape[1], cw)
            iy1 = min(ay + pa.mask.shape[0], by + pb.mask.shape[0], ch)
            if ix1 <= ix0 or iy1 <= iy0:
                continue
            sa = (slice(iy0 - ay, iy1 - ay), slice(ix0 - ax, ix1 - ax))
            sb = (slice(iy0 - by, iy1 - by), slice(ix0 - bx, ix1 - bx))
            both = (orig_masks[a][sa] > 0) & (orig_masks[b][sb] > 0)
            diff = cv2.GaussianBlur(np.abs(grays[a][sa] - grays[b][sb]), (0, 0), 3.0)
            edge = np.minimum(grads[a][sa], grads[b][sb])
            ok = both & (diff > thr) & (edge > edge_thr)
            hit[iy0:iy1, ix0:ix1] = np.maximum(hit[iy0:iy1, ix0:ix1], ok.astype(np.float32))
    zone = cv2.dilate(hit, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))) > 0
    return zone if zone.any() else None


def _low_latitude(lay: PanoLayout, rect: tuple[int, int, int, int], max_deg: float,
                  cell: int = 16) -> np.ndarray:
    """rect(캔버스 사각형) 안에서 수평선으로부터 max_deg 이내인 화소(bool). 성긴 격자로 재서 키운다."""
    from .camera import pano_grid_to_rays
    x0, y0, w, h = rect
    ls = lay.scaled(1.0 / cell)
    cw, chh = max(1, -(-w // cell)), max(1, -(-h // cell))
    roi = (int(round((x0 - lay.x0) / cell)) + ls.x0, int(round((y0 - lay.y0) / cell)) + ls.y0, cw, chh)
    rays, ok = pano_grid_to_rays(ls.projection, ls.full_w, ls.full_h, ls.hfov, ls.center, roi)
    low = ok & (np.abs(rays[..., 1]) < np.sin(np.radians(max_deg)))
    big = cv2.resize(low.astype(np.uint8), (cw * cell, chh * cell), interpolation=cv2.INTER_NEAREST) > 0
    return big[:h, :w]


def _pixel_density(lay: PanoLayout) -> float:
    """캔버스 가운데에서 1라디안이 몇 화소인지."""
    half = np.radians(np.clip(lay.hfov, 1.0, 358.0)) / 2.0
    if lay.projection == "stereographic":
        return lay.full_w / (4.0 * float(np.tan(half / 2.0)))
    if lay.projection == "rectilinear":
        return lay.full_w / (2.0 * float(np.tan(min(half, np.radians(89.0)))))
    return lay.full_w / (2.0 * half)               # 정방형·원통·어안


def render_preview(project: Project, cache_dir: Path, max_dim: int = 1400,
                   layout: PanoLayout | None = None,
                   show_seams: bool = False,
                   progress=None) -> tuple[np.ndarray, PanoLayout, list[float]]:
    """프록시로 빠르게 합성한다. UI 가 계속 부르는 경로라 속도가 우선이다."""
    lay = layout or _layout_for(project, max_dim=max_dim)
    ids = project.aligned_ids()
    if not ids:
        return np.zeros((10, 10, 3), np.uint8), lay, []

    # 360도로 감기는 캔버스는 좌우로 조금 넓게 그린다. 그래야 이음선 찾기와
    # 블렌딩이 경계를 건너 이어져, 왼쪽 끝과 오른쪽 끝이 실제로 맞물린다.
    pad = lay.wrap_pad()
    canvas = (lay.x0 - pad, lay.y0, lay.w + 2 * pad, lay.h)

    patches: list[Patch] = []
    stop = threading.Event()
    counter = itertools.count(1)

    def _warp_one(i: int) -> Patch | None:
        if stop.is_set():
            return None
        n = next(counter)
        if progress:
            progress("warp", n / len(ids), f"워핑 {n}/{len(ids)}")
        src = project.images[i]
        proxy, _ = build_proxy(src.path, cache_dir)
        vig, expo, flare = project.photometric_for(i)
        proxy = photometric.apply(proxy, vig, (src.width, src.height), expo, flare)
        img, mask, corner, score, polar = warp_image(
            proxy, project.params[i], project.lenses[project.params[i].lens_id],
            lay, src_size=(src.width, src.height), roi=canvas, interp=cv2.INTER_LINEAR,
            return_score=True, rig=project.rig, return_polar=True)
        if mask.size and mask.any():
            return Patch(i, img, mask, corner, score, polar)
        return None

    from concurrent.futures import as_completed
    with ThreadPoolExecutor(max_workers=sysmem.workers(80)) as pool:
        futures = [pool.submit(_warp_one, i) for i in ids]
        try:
            for fut in as_completed(futures):
                res = fut.result()
                if res:
                    patches.append(res)
        except BaseException:
            stop.set()
            for f in futures:
                f.cancel()
            raise
                
    # 순서 보장 (나중에 문제 생기지 않도록 원래 순서대로 정렬)
    patches.sort(key=lambda p: p.image_id)

    if not patches:
        return np.zeros((lay.h, lay.w, 3), np.uint8), lay, []

    evs: list[float] = []
    if project.settings.exposure == "auto":
        if progress:
            progress("exposure", 0.5, "노출 맞추는 중…")
        gains = solve_gains(patches, per_channel=project.settings.per_channel)
        evs = gains_to_ev(gains)
        apply_gains(patches, gains, project.exposure_ev)
    elif project.exposure_ev:
        apply_gains(patches, np.ones((len(patches), 3)), project.exposure_ev)

    if project.settings.low_freq > 0:
        if progress:
            progress("match", 0.65, "밝기 기울기 맞추는 중…")
        match_low_frequency(patches, canvas, strength=project.settings.low_freq,
                            wrap_width=lay.full_w if pad else 0)

    blend_orig_masks: list[np.ndarray] | None = None
    if project.settings.seam != "none" and len(patches) > 1:
        if progress:
            progress("seam", 0.7, "이음선 찾는 중…")
        orig_masks = [p.mask.copy() for p in patches]
        blend_orig_masks = orig_masks
        wrap_w = lay.full_w if pad else 0
        if project.settings.seam in ("dp_color_grad", "graphcut"):
            # 넉넉한 겹침 회랑을 남겨 DP/GraphCut 이 바닥 타일·건물 경계를 피해
            # 최적의 이음선을 고르게 하고, 그 주변의 시차 어긋남을 미세 정렬로 메운 뒤
            # 실제로 정렬된 이음선 띠 안에서 이음선을 한 번 더 다듬는다.
            eq_spec = ((lay.full_h / 2.0, lay.full_w / np.radians(lay.hfov))
                       if (lay.projection == "equirect" and lay.full_w > 0 and lay.hfov > 0)
                       else None)
            # 이음선 작업 해상도는 최종 출력의 가이드(render_final)와 같은 식으로 정한다.
            # 둘이 다른 해상도에서 이음선을 찾으면 같은 설정인데도 이음선 자리가 달라진다.
            seam_scale = float(np.clip(float(GUIDE_SEAM_DIM) / max(canvas[2], canvas[3], 1), 0.30, 0.65))
            distance_partition(patches, canvas, wrap_width=wrap_w, corridor=0.30,
                               equirect_lat_spec=eq_spec)
            find_seams(patches, project.settings.seam, work_scale=seam_scale,
                       canvas=canvas, wrap_width=wrap_w, orig_masks=orig_masks)
            seam_warps = {}
            if project.settings.seam_warp:
                seam_warps = compute_seam_warps(patches, orig_masks, canvas,
                                                wrap_width=wrap_w,
                                                work_max_dim=1000,
                                                equirect_lat_spec=eq_spec,
                                                two_pass=True)
            if seam_warps:
                # 최종 출력은 타일에서 변위를 TILE_MARGIN*0.78 출력 화소로 자른다. 미리보기도
                # 같은 비율로 잘라야 같은 결과가 나온다.
                out_w = max(1, _layout_for(project).w)
                max_disp = TILE_MARGIN * 0.78 * lay.w / out_w
                max_sw_disp = 0.0
                for p, om in zip(patches, orig_masks):
                    sw = seam_warps.get(p.image_id)
                    if sw is not None:
                        max_sw_disp = max(max_sw_disp, float(np.hypot(sw.dx, sw.dy).max()))
                        p.image = apply_seam_warp(p.image, om, p.corner, sw,
                                                  coord_scale=1.0,
                                                  interp=cv2.INTER_LINEAR,
                                                  max_disp_px=max_disp)
                if max_sw_disp >= 2.5:
                    refine_seams_around_warped(patches, orig_masks,
                                               project.settings.seam,
                                               work_scale=seam_scale, canvas=canvas,
                                               wrap_width=wrap_w,
                                               seam_warps=seam_warps)
        else:
            distance_partition(patches, canvas, wrap_width=wrap_w, corridor=0.0)
        if project.settings.blender == "feather":
            dilate_feather_overlap(patches, orig_masks, radius=10)

    outlines = [p.mask.copy() for p in patches] if show_seams else None
    if progress:
        progress("blend", 0.9, "합성 중…")
    out, out_mask = blend(patches, canvas,
                          mode=project.settings.blender,
                          num_bands=_preview_bands(project, lay),
                          orig_masks=blend_orig_masks)

    if outlines:
        out = _draw_seams(out, patches, outlines, lay, x_shift=pad)
    out_mask = np.asarray(out_mask)
    if out_mask.shape[:2] != out.shape[:2]:    # 혹시 크기가 어긋나면 채우지 않는다
        out_mask = np.full(out.shape[:2], 255, np.uint8)
    if pad:
        out = out[:, pad:pad + lay.w]          # 덧댄 부분을 잘라 낸다
        out_mask = out_mask[:, pad:pad + lay.w]
    out = np.ascontiguousarray(out)
    if project.settings.fill_gaps:
        extend_uncovered(out, out_mask)
    else:
        # 채우지 않기로 했으면 미리보기도 덮인 곳만 남긴다. 멀티밴드 합성은 사진
        # 가장자리 너머로 색을 번지게 하는데, 최종 출력은 덮인 곳만 옮겨 적으므로
        # 그 번짐을 그냥 두면 미리보기에만 빈 곳이 메워져 보인다.
        out[out_mask == 0] = 0


    return out, lay, evs


def _draw_seams(canvas: np.ndarray, patches: list[Patch], masks: list[np.ndarray],
                lay: PanoLayout, x_shift: int = 0) -> np.ndarray:
    """이음선을 눈으로 확인할 수 있게 윤곽을 그린다."""
    palette = [(80, 200, 255), (120, 255, 140), (255, 160, 90), (200, 130, 255),
               (110, 220, 255), (255, 210, 120)]
    over = canvas.copy()
    for k, (p, m) in enumerate(zip(patches, masks)):
        edge = cv2.morphologyEx(m, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
        ys, xs = np.where(edge > 0)
        if len(ys) == 0:
            continue
        gx = xs + p.corner[0] - lay.x0 + x_shift
        gy = ys + p.corner[1] - lay.y0
        keep = (gx >= 0) & (gy >= 0) & (gx < canvas.shape[1]) & (gy < canvas.shape[0])
        over[gy[keep], gx[keep]] = palette[k % len(palette)]
    return cv2.addWeighted(canvas, 0.45, over, 0.55, 0)

def extend_uncovered(canvas, covered, feather: float = 1.5, progress=None) -> None:
    """사진이 덮지 않은 곳을 가장 가까운 덮인 화소 색으로 채운다 (제자리 수정).

    미리보기와 내보내기가 다르게 보이던 원인이 여기였다. 미리보기는 합성할 때
    멀티밴드가 마스크 바깥으로 색을 번지게 해 빈 곳이 하늘색으로 메워져 보였고,
    내보내기는 타일마다 '덮인 곳' 만 캔버스에 옮겨 적어 빈 곳이 검게 남았다.
    번짐에 기대지 말고 두 경로가 같은 규칙으로 직접 채우게 한다.

    기가픽셀 캔버스를 통째로 메모리에 올릴 수 없으므로, 축소한 판에서 가장 가까운
    색을 구한 뒤 가로줄 단위로 되돌린다. 빈 곳은 하늘처럼 매끄러운 면이라 이
    근사가 눈에 띄지 않는다. 덮인 곳은 한 화소도 건드리지 않는다.

    progress(frac) 은 줄 묶음마다 불린다 (취소 통로). cv2.remap 은 한 변이 32767 이상이면
    실패하므로 열도 REMAP_CHUNK 폭으로 나눠 부른다 — 좌표는 절대값 그대로라 결과는 같다.
    """
    h, w = covered.shape[:2]
    step = max(1, int(np.ceil(max(w, h) / 2000.0)))
    small_cov = np.asarray(covered[::step, ::step])
    if small_cov.all() or not small_cov.any():
        return                                  # 다 덮였거나 아무것도 없다
    small_img = np.asarray(canvas[::step, ::step])

    holes = (small_cov == 0).astype(np.uint8)
    _, labels = cv2.distanceTransformWithLabels(
        holes, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.where(holes == 0)               # 덮인 화소들 (라벨 순서와 같다)
    filled = small_img[ys[labels - 1], xs[labels - 1]]
    if feather > 0:
        filled = cv2.GaussianBlur(filled, (0, 0), feather)

    band = min(REMAP_CHUNK, max(1, 4_000_000 // max(1, w)))   # 한 번에 다룰 줄 수
    for y0 in range(0, h, band):
        y1 = min(h, y0 + band)
        if progress:
            progress(y0 / h)
        gap = np.asarray(covered[y0:y1]) == 0
        if not gap.any():
            continue

        # 확대 시 줄마다 끊어 크기를 키우면 이음매가 생긴다. cv2.remap 으로
        # 전체 축소판(filled) 위에서의 float 좌표를 직접 구해 화소를 가져온다.
        map_y = np.arange(y0, y1, dtype=np.float32) / step
        block = np.asarray(canvas[y0:y1])
        for x0 in range(0, w, REMAP_CHUNK):
            x1 = min(w, x0 + REMAP_CHUNK)
            g = gap[:, x0:x1]
            if not g.any():
                continue
            map_x = np.arange(x0, x1, dtype=np.float32) / step
            mx, my = np.meshgrid(map_x, map_y)
            up = cv2.remap(filled, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            part = block[:, x0:x1]
            part[g] = up[g]
        canvas[y0:y1] = block
    if progress:
        progress(1.0)


# ---------------------------------------------------------------- 최종 출력

SCRATCH_GLOBS = ("canvas_*.dat", "canvas_*.mask")


def _remove_scratch(path: Path) -> bool:
    """렌더용 임시 캔버스 파일을 지운다.

    윈도우는 메모리 맵이 살아 있는 파일을 지우지 못한다(PermissionError).
    취소로 빠져나올 때는 아직 풀리지 않은 참조가 잠깐 남아 있을 수 있어,
    가비지 수집을 돌리고 몇 번 다시 해 본다. 그래도 안 되면 다음에 엔진이
    켜질 때 sweep_scratch 가 치운다.
    """
    for attempt in range(5):
        try:
            path.unlink(missing_ok=True)
            return True
        except PermissionError:
            gc.collect()
            time.sleep(0.1 * (attempt + 1))
    return False


def sweep_scratch(cache_dir: Path) -> None:
    """지난 실행이 남긴 임시 캔버스를 치운다 (수십 GB 가 될 수 있다).

    다른 엔진이 지금 쓰고 있는 파일이면 윈도우는 지우기를 거절하고, POSIX 는
    매핑이 풀릴 때까지 내용을 살려 두므로 어느 쪽이든 안전하다.
    """
    for pattern in SCRATCH_GLOBS:
        for f in Path(cache_dir).glob(pattern):
            try:
                f.unlink()
            except OSError:
                pass


class ExportError(Exception):
    """사용자에게 그대로 보여 줄 내보내기 오류. kind: jpeg_limit, disk_space, write_failed."""

    def __init__(self, message: str, kind: str):
        super().__init__(message)
        self.kind = kind


# 결과 파일의 화소당 바이트 추정치. 실제 파노라마에서 잰 값(JPEG 0.2, TIFF 1.0~1.3, PNG 1.1)에
# 합성 사진처럼 압축이 안 되는 경우를 감안해 넉넉히 잡았다.
_OUT_BYTES_PER_PX = {"jpg": 0.6, "tif": 2.2, "png": 3.0}
_GIB = 1024 ** 3


def _existing_parent(p: Path | str) -> Path:
    """아직 없는 폴더라면 있는 가장 가까운 윗 폴더 (볼륨을 알아내는 데 쓴다)."""
    p = Path(p).absolute()
    while not p.exists() and p.parent != p:
        p = p.parent
    return p


def _free_bytes(p: Path) -> int | None:
    """p 가 있는 볼륨의 남은 바이트. MERIDIAN_DISK_FREE_MB 로 정해 줄 수 있다 (시험용)."""
    env = os.environ.get("MERIDIAN_DISK_FREE_MB", "")
    if env.isascii() and env.isdigit():
        return int(env) * 1024 * 1024
    try:
        return shutil.disk_usage(p).free
    except OSError:
        return None


def _same_volume(a: Path, b: Path) -> bool:
    try:
        return os.stat(a).st_dev == os.stat(b).st_dev
    except OSError:
        return True                 # 모르면 같은 볼륨으로 보고 합쳐서 잰다 (더 보수적이다)


def export_issues(project: Project, cache_dir: Path, out_path: Path | str | None = None,
                  lay: PanoLayout | None = None, fmt: str | None = None) -> list[dict]:
    """이 크기·형식으로는 저장이 안 되는 이유들. 타일을 그리기 전에 몇 ms 로 알 수 있다.

    예전에는 수 분을 렌더한 뒤 마지막 저장에서야 '저장하지 못했습니다' 만 보였다.
    형식은 out_path 확장자를 먼저 보고, 없으면 fmt, 그것도 없으면 설정을 따른다.
    out_path 를 모르면(레이아웃 조회) 캐시 볼륨의 임시 캔버스만 따진다.
    """
    s = project.settings
    lay = lay or _layout_for(project)
    W, H = lay.w, lay.h
    ext = Path(out_path).suffix.lower().lstrip(".") if out_path else ""
    f = ext or (fmt or s.format or "jpg").lower().lstrip(".")
    f = {"jpeg": "jpg", "tiff": "tif"}.get(f, f)

    issues: list[dict] = []
    if f == "jpg" and max(W, H) > JPEG_MAX_SIDE:
        ok_w = math.floor(JPEG_MAX_SIDE * W / max(W, H))
        issues.append({"kind": "jpeg_limit", "message": (
            f"이 크기({W}×{H})는 JPEG로 저장할 수 없습니다. JPEG는 한 변이 최대 {JPEG_MAX_SIDE:,}픽셀입니다. "
            f"형식을 TIFF나 PNG로 바꾸거나 가로폭을 {ok_w:,}px 이하로 줄여 주세요.")})

    # 임시 캔버스는 화소당 4바이트(색 3 + 덮임 마스크 1)이고 여유를 1GiB 둔다
    canvas_b = 4.0 * W * H + _GIB
    out_b = W * H * _OUT_BYTES_PER_PX.get(f, 1.0)
    if f == "jpg" and s.gpano:
        out_b = out_b * 2 + 0.25 * _GIB       # XMP 를 끼우느라 결과 파일의 사본이 잠깐 하나 더 생긴다
    cache_vol = _existing_parent(cache_dir)
    if out_path is None:
        groups = [(cache_vol, canvas_b, 0.0)]
    else:
        out_vol = _existing_parent(Path(out_path).parent)
        groups = ([(cache_vol, canvas_b, out_b)] if _same_volume(cache_vol, out_vol)
                  else [(cache_vol, canvas_b, 0.0), (out_vol, 0.0, out_b)])
    for vol, c, o in groups:
        free = _free_bytes(vol)
        if free is not None and c + o > free:
            issues.append({"kind": "disk_space", "message": (
                f"디스크 공간이 부족합니다. 필요 약 {(c + o) / 1e9:.1f} GB"
                f"(임시 캔버스 {c / 1e9:.1f} GB + 결과 파일 약 {o / 1e9:.1f} GB), "
                f"남은 공간 {free / 1e9:.1f} GB. 출력 크기를 줄이거나 공간을 확보해 주세요.")})
            break
    return issues


def render_final(project: Project, out_path: Path, cache_dir: Path,
                 progress=None) -> RenderReport:
    """원본 해상도로 렌더해 파일로 쓴다.

    타일끼리는 서로를 건드리지 않으므로 스레드로 나눠 돌린다. 무거운 일은
    전부 OpenCV/numpy 안(GIL 밖)에서 벌어져 스레드로도 실제로 코어가 붙는다.
    다만 워커를 코어 수만큼 띄우면 오히려 느려진다 — 워핑은 32MP 원본을
    무작위로 훑어 메모리 대역폭에서 먼저 막히기 때문이다. 측정상 8코어에서
    워커 4개가 가장 빨랐고, 그때는 OpenCV 자체 스레드를 꺼야 한다.
    """
    import time
    t0 = time.time()
    s = project.settings
    lay = _layout_for(project)
    ids = project.aligned_ids()
    if not ids:
        raise ValueError("활성화된 이미지가 없습니다")

    # 크기와 형식이 저장 가능한지 타일을 그리기 전에 본다 — 수 분 뒤에야 실패하는 일을 막는다
    issues = export_issues(project, cache_dir, out_path, lay)
    if issues:
        raise ExportError("\n".join(i["message"] for i in issues), issues[0]["kind"])

    interp = INTERP.get(s.interpolation, cv2.INTER_CUBIC)
    # 동시에 돌 타일 수는 코어 수(MERIDIAN_WORKERS 가 상한)이고, 실제 메모리는 아래 MemoryGate 가 지킨다.
    max_workers = _worker_count()

    # 원본을 얼마나 미리 줄일지는 사진마다 따로 정한다 (아래 _source_scale).
    src_scales: dict[int, float] = {}

    def tick(stage: str, frac: float, message: str) -> None:
        """progress 가 취소 예외를 던지는 통로이기도 하다."""
        if progress:
            progress(stage, frac, message)

    # 1) 프록시에서 전역 게인과 이음선 마스크를 먼저 구한다
    tick("plan", 0.0, "노출과 이음선 계산 중…")
    guide_scale = min(1.0, float(GUIDE_DIM) / max(lay.w, lay.h))
    guide_lay = lay.scaled(guide_scale)
    guide_pad = guide_lay.wrap_pad()
    guide_canvas = (guide_lay.x0 - guide_pad, guide_lay.y0,
                    guide_lay.w + 2 * guide_pad, guide_lay.h)
    guides: dict[int, tuple[np.ndarray, tuple[int, int]]] = {}

    guide_counter = itertools.count(1)
    guide_lock = threading.Lock()

    def guide_patch(i: int) -> Patch | None:
        with guide_lock:                  # 사진마다 취소 지점을 둔다
            k = next(guide_counter)
        tick("plan", 0.02 * k / len(ids), f"가이드 {k}/{len(ids)}")
        src = project.images[i]
        proxy, _ = build_proxy(src.path, cache_dir)
        vig, expo, flare = project.photometric_for(i)
        proxy = photometric.apply(proxy, vig, (src.width, src.height), expo, flare)
        img, mask, corner, score, polar = warp_image(
            proxy, project.params[i], project.lenses[project.params[i].lens_id],
            guide_lay, src_size=(src.width, src.height), roi=guide_canvas, interp=cv2.INTER_LINEAR,
            return_score=True, rig=project.rig, return_polar=True)
        return Patch(i, img, mask, corner, score, polar) if (mask.size and mask.any()) else None

    with ThreadPoolExecutor(max_workers=_decode_workers()) as ex:
        gpatches = [p for p in ex.map(guide_patch, ids) if p is not None]

    gains = np.ones((len(gpatches), 3))
    if s.exposure == "auto" and len(gpatches) > 1:
        gains = solve_gains(gpatches, per_channel=s.per_channel)
    evs = gains_to_ev(gains)
    gain_by_id = {p.image_id: gains[k] for k, p in enumerate(gpatches)}
    apply_gains(gpatches, gains, project.exposure_ev)

    # 저주파 보정 필드도 여기서 한 번만 구해 타일마다 재사용한다.
    # 타일별로 따로 구하면 타일 경계에서 보정이 어긋나 새 이음매가 생긴다.
    fields: dict = {}
    if s.low_freq > 0 and len(gpatches) > 1:
        tick("plan", 0.05, "밝기 기울기 맞추는 중…")
        fields = match_low_frequency(gpatches, guide_canvas,
                                     strength=s.low_freq, return_fields=True,
                                     wrap_width=guide_lay.full_w if guide_pad else 0) or {}

    seam_warps: dict[int, SeamWarp] = {}
    guide_protect: np.ndarray | None = None     # 한 사진이 통째로 가진 어두운 물체 자리 (가이드 캔버스)
    if s.seam != "none" and len(gpatches) > 1:
        g_orig_masks = [p.mask.copy() for p in gpatches]
        g_wrap_w = guide_lay.full_w if guide_pad else 0
        if s.seam in ("dp_color_grad", "graphcut"):
            g_eq_spec = ((guide_lay.full_h / 2.0, guide_lay.full_w / np.radians(guide_lay.hfov))
                         if (guide_lay.projection == "equirect" and guide_lay.full_w > 0 and guide_lay.hfov > 0)
                         else None)
            g_seam_scale = float(np.clip(float(GUIDE_SEAM_DIM) / max(guide_canvas[2], guide_canvas[3], 1), 0.30, 0.65))
            guide_protect = distance_partition(gpatches, guide_canvas,
                                               wrap_width=g_wrap_w, corridor=0.30,
                                               equirect_lat_spec=g_eq_spec)
            find_seams(gpatches, s.seam, work_scale=g_seam_scale,
                       canvas=guide_canvas, wrap_width=g_wrap_w,
                       orig_masks=g_orig_masks)
            if s.seam_warp:
                seam_warps = compute_seam_warps(gpatches, g_orig_masks,
                                                guide_canvas, wrap_width=g_wrap_w,
                                                work_max_dim=1000,
                                                equirect_lat_spec=g_eq_spec,
                                                two_pass=True)
            if seam_warps:
                max_sw_disp = 0.0
                for p, om in zip(gpatches, g_orig_masks):
                    sw = seam_warps.get(p.image_id)
                    if sw is not None:
                        max_sw_disp = max(max_sw_disp, float(np.hypot(sw.dx, sw.dy).max()))
                        p.image = apply_seam_warp(p.image, om, p.corner, sw,
                                                  coord_scale=1.0,
                                                  interp=cv2.INTER_LINEAR)
                if max_sw_disp >= 2.5:
                    refine_seams_around_warped(gpatches, g_orig_masks, s.seam,
                                               work_scale=g_seam_scale, canvas=guide_canvas,
                                               wrap_width=g_wrap_w,
                                               seam_warps=seam_warps)
        else:
            distance_partition(gpatches, guide_canvas,
                               wrap_width=g_wrap_w, corridor=0.0)
    for p in gpatches:
        guides[p.image_id] = (p.mask, p.corner)
    del gpatches

    # 3) 이미지별 캔버스 점유 사각형을 미리 구해 타일마다 후보를 좁힌다
    cell = int(np.clip(-(-max(lay.w, lay.h) // 1500), 8, 64))
    grids: dict[int, np.ndarray] = {}
    rects: dict[int, tuple[int, int, int, int]] = {}
    for k, i in enumerate(ids, 1):
        tick("plan", 0.05, f"사진 범위 계산 {k}/{len(ids)}")
        src = project.images[i]
        g = _coverage_grid(project.params[i], project.lenses[project.params[i].lens_id],
                           lay, (src.width, src.height), cell, project.rig)
        if g is None:
            continue
        grids[i] = g
        r = _grid_box(g, lay, cell, (lay.x0, lay.y0, lay.w, lay.h))
        if r:
            rects[i] = r
            src_scales[i] = _source_scale(project.params[i],
                                          project.lenses[project.params[i].lens_id],
                                          lay, (src.width, src.height), r)

    # 타일마다 어떤 사진이 겹치는지 미리 구한다. 메모리 예산과 스케줄이 이 겹침 수를 쓴다.
    tiles_x = math.ceil(lay.w / TILE)
    tiles_y = math.ceil(lay.h / TILE)
    tile_plan: list[tuple] = []          # (타일 기하, {사진: 상자}, 겹치는 사진 목록)
    for ty in range(tiles_y):
        tick("plan", 0.05, f"타일 계획 {ty + 1}/{tiles_y}")
        for tx in range(tiles_x):
            tx0 = lay.x0 + tx * TILE
            ty0 = lay.y0 + ty * TILE
            tw = min(TILE, lay.x0 + lay.w - tx0)
            th = min(TILE, lay.y0 + lay.h - ty0)
            if tw <= 0 or th <= 0:
                continue
            # 블렌딩이 번지는 만큼 넓게 렌더하고 가운데만 취한다
            ex0, ey0 = tx0 - TILE_MARGIN, ty0 - TILE_MARGIN
            ew, eh = tw + 2 * TILE_MARGIN, th + 2 * TILE_MARGIN
            boxes = {}
            for i in ids:
                g = grids.get(i)
                b = _grid_box(g, lay, cell, (ex0, ey0, ew, eh)) if g is not None else None
                if b is not None:
                    boxes[i] = b
            tile_plan.append(((tx0, ty0, tw, th, ex0, ey0, ew, eh), boxes, list(boxes)))
    total_tiles = len(tile_plan)

    # 메모리 예산을 캐시, 디코딩 임시 사본, 동시에 도는 타일로 나눈다.
    # 예전에는 캐시만 따로 재서 겹침이 큰 타일(극지방)이 몰리면 합이 예산을 넘어 엔진이 꺼졌다.
    budget_mb = sysmem.render_budget_mb()
    used = list(grids)

    def src_mb(i: int) -> float:
        sc = src_scales.get(i, 1.0)
        sc = sc if sc < 0.9 else 1.0
        return project.images[i].width * project.images[i].height * 3 * sc * sc / 1e6

    def needs_correction(i: int) -> bool:
        vig, expo, flare = project.photometric_for(i)
        return bool(vig.active) or abs(expo - 1.0) >= 1e-3 or flare > 1e-5

    max_src_mb = max((src_mb(i) for i in used), default=1.0)
    decode_mb = max_src_mb * (DECODE_PEAK_CORRECTED if any(needs_correction(i) for i in used)
                              else DECODE_PEAK_PLAIN)
    cache_mb = (_env_int("MERIDIAN_CACHE_MB")
                or max(2 * max_src_mb, min(CACHE_SHARE * budget_mb, CACHE_MAX_MB)))

    def tile_mb(n_members: int) -> float:
        return TILE_BASE_MB + n_members * TILE_PER_IMAGE_MB

    pool_mb = max(tile_mb(1), budget_mb - RESERVE_MB - DECODE_SHARE * budget_mb - cache_mb)
    decode_slots = max(1, min(max_workers, int(DECODE_SHARE * budget_mb // max(1.0, decode_mb))))
    gate = sysmem.MemoryGate(pool_mb)
    decode_sem = threading.Semaphore(decode_slots)
    overlaps = [len(m) for _, _, m in tile_plan if m]
    print(f"[render] {lay.w}x{lay.h} 타일 {total_tiles} "
          f"겹침 평균 {(sum(overlaps) / len(overlaps) if overlaps else 0):.1f}/최대 {max(overlaps, default=0)} "
          f"예산 {budget_mb}MB 캐시 {cache_mb:.0f}MB 타일풀 {pool_mb:.0f}MB "
          f"디코딩동시 {decode_slots} 워커 {max_workers}", flush=True)

    # 이웃한 타일은 대체로 같은 원본들을 쓴다. 한 장만 붙들고 있으면 타일이
    # 바뀔 때마다 디코딩을 처음부터 다시 해서 전체 시간이 몇 배가 된다.
    # 장 수가 아니라 실제 바이트로 제한한다 (사진마다 줄인 정도가 다르다).
    cache: "OrderedDict[int, np.ndarray]" = OrderedDict()
    cache_limit_bytes = int(cache_mb * 1e6)
    cache_size = [0]
    cache_lock = threading.Lock()
    decode_locks: dict[int, threading.Lock] = {}
    counter = itertools.count(1)
    stop = threading.Event()

    def full_image(i: int) -> np.ndarray:
        """원본을 디코딩해 들고 있는다. 같은 장을 두 스레드가 겹쳐 읽지 않는다."""
        with cache_lock:
            hit = cache.get(i)
            if hit is not None:
                cache.move_to_end(i)
                return hit
            lock = decode_locks.setdefault(i, threading.Lock())
        with lock:
            with cache_lock:
                hit = cache.get(i)
                if hit is not None:
                    cache.move_to_end(i)
                    return hit
            src = project.images[i]
            vig, expo, flare = project.photometric_for(i)
            # 디코딩은 원본 대비 몇 배의 임시 사본을 만든다. 동시에 몇 장까지 허용할지 예산이 정한다.
            with decode_sem:
                arr = read_image(src.path)
                sc = src_scales.get(i, 1.0)
                if sc < 0.9:
                    arr = cv2.resize(arr, (max(16, round(arr.shape[1] * sc)),
                                           max(16, round(arr.shape[0] * sc))),
                                     interpolation=cv2.INTER_AREA)
                # 비네팅은 여기서 한 번만 걷어내고 타일마다 재사용한다. warp_image 는
                # src_size 로 원본 크기를 받으므로 줄여 놔도 좌표는 그대로 맞는다.
                arr = photometric.apply(arr, vig, (src.width, src.height), expo, flare)
            with cache_lock:
                cache[i] = arr
                cache.move_to_end(i)
                cache_size[0] += arr.nbytes
                # 밀려난 배열도 쓰고 있는 스레드가 참조를 쥐고 있으니 안전하다. 한 장은 남긴다.
                while cache_size[0] > cache_limit_bytes and len(cache) > 1:
                    _, old = cache.popitem(last=False)
                    cache_size[0] -= old.nbytes
            return arr

    def render_tile(geom: tuple, boxes: dict, members: list[int]) -> None:
        tx0, ty0, tw, th, ex0, ey0, ew, eh = geom
        patches: list[Patch] = []
        orig_masks: list[np.ndarray] = []
        guide_scores: list[np.ndarray] = []
        for i in members:
            src = project.images[i]
            # 이 사진이 실제로 닿는 곳만 워핑한다. 타일 전체를 넘기면 닿지도
            # 않는 화소까지 역투영을 계산하느라 몇 배를 더 쓴다.
            sub = boxes[i]
            if sub is None:
                continue
            img, orig_mask, corner = warp_image(
                full_image(i), project.params[i],
                project.lenses[project.params[i].lens_id],
                lay, src_size=(src.width, src.height), roi=sub, interp=interp,
                rig=project.rig)
            if not (orig_mask.size and orig_mask.any()):
                continue
            gscore = None
            if s.seam != "none" and guides:
                gscore = _upsample_guide_mask(orig_mask.shape[:2], corner,
                                              guides.get(i), guide_scale)
                if gscore is not None and not (gscore > 0).any() and len(members) > 1:
                    continue
                if gscore is None:
                    gscore = np.zeros_like(orig_mask)
            p = Patch(i, img, orig_mask.copy(), corner)
            if i in gain_by_id or project.exposure_ev:
                apply_gains([p], np.array([gain_by_id.get(i, np.ones(3))]),
                            project.exposure_ev)
            if i in fields:
                p.image = apply_field(p.image, p.corner, fields[i],
                                      (guide_canvas[0], guide_canvas[1]),
                                      coord_scale=guide_scale)
            sw = seam_warps.get(i)
            if sw is not None:
                p.image = apply_seam_warp(p.image, orig_mask, corner, sw,
                                          coord_scale=guide_scale, interp=interp,
                                          max_disp_px=TILE_MARGIN * 0.78)
            patches.append(p)
            orig_masks.append(orig_mask)
            if gscore is not None:
                guide_scores.append(gscore)

        if not patches:
            return
        if s.seam != "none" and guides and len(guide_scores) == len(patches):
            _assign_clean_owners(patches, guide_scores, (ex0, ey0, ew, eh))
            kept = [(p, om) for p, om in zip(patches, orig_masks) if p.mask.any()]
            if not kept:
                return
            patches = [p for p, _ in kept]
            orig_masks = [om for _, om in kept]
            if TILE_SEAM_REFINE and len(patches) > 1 and s.seam in ("dp_color_grad", "graphcut"):
                # 가이드 이음선은 1800px 에서 찾아 몇 배 키운 것이라 몇 화소씩 어긋난다. 글자처럼
                # 가는 것은 그 어긋남에 반으로 잘려 나갔다. 이음선 주변 좁은 띠만 열어 원본
                # 해상도로 다시 찾으면 글자 사이나 무늬 없는 곳으로 비켜 간다.
                # 다만 두 사진이 거의 같은 곳(검은 천저, 맑은 하늘)에서는 비용이 다 같아 이음선이
                # 아무 데로나 가고 타일마다 다르게 고르므로, 두 사진이 실제로 어긋난 곳만 연다.
                zone = _mismatch_zone(patches, orig_masks, (ex0, ey0, ew, eh))
                if zone is not None:
                    # 극(천정·천저) 둘레는 모든 사진의 가장자리가 모이고 내용이 거의 같아서
                    # 다시 찾은 이음선이 타일마다 다르다. 가이드 소유자를 그대로 둔다.
                    zone &= _low_latitude(lay, (ex0, ey0, ew, eh), SEAM_REFINE_MAX_LAT)
                if zone is not None and guide_protect is not None:
                    # 가이드가 한 사진에 통째로 맡긴 어두운 물체(레일 등)는 다시 열지 않는다. 열면 원본
                    # 해상도에서 이음선이 물체를 가로질러 미리보기와 다른 결과가 된다.
                    zone &= ~_tile_view(guide_protect, guide_canvas, guide_scale, (ex0, ey0, ew, eh))
                if zone is not None and zone.any():
                    refine_seams_around_warped(patches, orig_masks, s.seam, work_scale=1.0,
                                               canvas=(ex0, ey0, ew, eh),
                                               radius=SEAM_REFINE_RADIUS, zone=zone)
            if s.blender == "feather" and len(patches) > 1:
                dilate_feather_overlap(patches, orig_masks, radius=10)
        tile_img, tile_mask = blend(patches, (ex0, ey0, ew, eh),
                                    mode=s.blender, num_bands=s.num_bands,
                                    orig_masks=orig_masks)
        # 가운데 영역만 캔버스에 쓴다 — 타일끼리 겹치지 않아 잠글 필요가 없다
        cx, cy = tx0 - ex0, ty0 - ey0
        crop = tile_img[cy:cy + th, cx:cx + tw]
        cmask = tile_mask[cy:cy + th, cx:cx + tw]
        dy, dx = ty0 - lay.y0, tx0 - lay.x0
        sel = cmask > 0
        canvas[dy:dy + th, dx:dx + tw][sel] = crop[sel]
        covered[dy:dy + th, dx:dx + tw][sel] = 255

    def do_tile(idx: int) -> None:
        if stop.is_set():                 # 취소됐으면 남은 타일은 그냥 흘려보낸다
            return
        geom, boxes, members = tile_plan[idx]
        n = next(counter)
        tick("render", n / total_tiles,
             f"타일 {n}/{total_tiles} — 이미지 {len(members)}장")
        if not members:
            return
        # 겹치는 사진이 많은 타일일수록 메모리를 더 쓴다. 합이 풀을 넘으면 앞선 타일이 끝나길 기다린다.
        granted = gate.acquire(tile_mb(len(members)), stop)
        if granted is None:
            return
        try:
            render_tile(geom, boxes, members)
        finally:
            gate.release(granted)

    # 2) 캔버스를 디스크에 잡는다 — 기가픽셀도 메모리를 넘기지 않는다.
    # 정리하는 try/finally 안에서 잡는다. 계획 단계(tick)에서 취소되면 파일이 남아
    # 윈도우(NTFS)에서는 크기만큼 디스크를 차지한 채 버려진다. 두 번째 할당이
    # 디스크 부족으로 실패해도 첫 파일이 새지 않는다. render_tile 은 이 아래에서 실행된다.
    canvas_path = Path(cache_dir) / f"canvas_{uuid.uuid4().hex[:12]}.dat"
    canvas = covered = None
    prev_cv_threads = cv2.getNumThreads()
    try:
        canvas = np.memmap(canvas_path, dtype=np.uint8, mode="w+", shape=(lay.h, lay.w, 3))
        covered = np.memmap(canvas_path.with_suffix(".mask"), dtype=np.uint8,
                            mode="w+", shape=(lay.h, lay.w))
        try:
            if max_workers > 1:
                # 타일마다 스레드를 쓰는 동안 OpenCV 가 또 코어를 나눠 가지면
                # 서로 밀어내기만 한다. 바깥 병렬이 더 크게 이긴다.
                cv2.setNumThreads(1)
                with ThreadPoolExecutor(max_workers=max_workers) as ex:
                    # 윈도우는 워커 스레드의 기본 스택이 1MB 라 원본 해상도 이음선 재탐색이 모자란다
                    with sysmem.heavy_stack():
                        futures = [ex.submit(do_tile, k) for k in range(len(tile_plan))]
                    try:
                        for fut in futures:
                            fut.result()      # 예외(취소 포함)를 여기서 받는다
                    except BaseException:
                        # 취소라면 남은 수백 개 타일을 기다려 줄 이유가 없다
                        stop.set()
                        for f in futures:
                            f.cancel()
                        raise
            else:
                for k in range(len(tile_plan)):
                    do_tile(k)
        finally:
            cv2.setNumThreads(prev_cv_threads)
            cache.clear()

        canvas.flush()
        covered.flush()

        # 미리보기와 같은 규칙으로 빈 곳을 채운다 (위 extend_uncovered 설명 참고)
        if s.fill_gaps:
            tick("save", 0.95, "빈 곳 채우는 중…")
            extend_uncovered(canvas, covered,
                             progress=lambda f: tick("save", 0.95 + 0.02 * f, "빈 곳 채우는 중…"))
            canvas.flush()

        tick("save", 0.97, "파일로 쓰는 중…")
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        wrote = _write_image(np.asarray(canvas), np.asarray(covered), out_path, s, lay,
                             progress=lambda f: tick("save", 0.97 + 0.03 * f, "파일로 쓰는 중…"))
    finally:
        # 기가픽셀 캔버스는 디스크에 수십 GB 다. 취소로 빠져나가도 지워야 한다.
        canvas = covered = None
        _remove_scratch(canvas_path)
        _remove_scratch(canvas_path.with_suffix(".mask"))

    print(f"[render] 완료 {time.time() - t0:.0f}초", flush=True)
    return RenderReport(width=lay.w, height=lay.h, images_used=len(ids),
                        seconds=time.time() - t0, path=str(out_path),
                        exposure_ev=evs, tiles=total_tiles,
                        bigtiff=bool(wrote.get("bigtiff")), workers=max_workers)


def _coverage_grid(params: ImageParams, lens: Lens, lay: PanoLayout,
                   src_size: tuple[int, int], cell: int,
                   rig: "Rig | None" = None) -> np.ndarray | None:
    """이 사진이 캔버스의 어느 칸을 덮는지 성긴 격자로 잰다.

    예전에는 사진이 차지하는 범위를 테두리 표본의 '사각형' 하나로 잡았다. 그런데
    리틀 플래닛(스테레오)처럼 사진이 고리 모양으로 퍼지는 투영에서는 실제 덮는 모양이
    사각형과 전혀 다르다. 그 사각형으로 타일의 후보를 고르면 덮고 있는 사진을
    빠뜨려, 내보내기에만 검은 구멍이 남았다 (미리보기는 캔버스를 통째로 그려서
    멀쩡했다). 모양을 그대로 재면 이런 어긋남이 없다.
    """
    from .camera import (lens_inverse_lut, pano_grid_to_rays, parallax_rays,
                         rays_to_pixels, rotation_matrix)
    cw = max(1, -(-lay.w // cell))
    ch = max(1, -(-lay.h // cell))
    ls = lay.scaled(1.0 / cell)
    roi = (ls.x0, ls.y0, cw, ch)
    rays, ok = pano_grid_to_rays(ls.projection, ls.full_w, ls.full_h, ls.hfov,
                                 ls.center, roi)
    ow, oh = src_size
    R = rotation_matrix(params.yaw, params.pitch, params.roll)
    if rig is not None and rig.active():
        rays = parallax_rays(rays, R, rig)      # 바닥은 시차만큼 덮는 자리가 달라진다
    px, valid = rays_to_pixels(rays, lens, ow, oh, R,
                               lens_inverse_lut(lens.a, lens.b, lens.c))
    inside = (ok & valid & (px[..., 0] >= 0) & (px[..., 1] >= 0)
              & (px[..., 0] < ow) & (px[..., 1] < oh))
    if not inside.any():
        return None
    # 격자 한 칸은 실제 화소 cell 개다. 한 칸 번져 두어 경계에서 놓치지 않게 한다.
    return cv2.dilate(inside.astype(np.uint8),
                      cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))) > 0


def _grid_box(grid: np.ndarray, lay: PanoLayout, cell: int,
              roi: tuple[int, int, int, int]) -> tuple[int, int, int, int] | None:
    """roi 안에서 이 사진이 실제로 덮는 부분만 추려 돌려준다. 하나도 없으면 None."""
    x0, y0, w, h = roi
    cx0 = max(0, (x0 - lay.x0) // cell)
    cy0 = max(0, (y0 - lay.y0) // cell)
    cx1 = min(grid.shape[1], -(-(x0 + w - lay.x0) // cell))
    cy1 = min(grid.shape[0], -(-(y0 + h - lay.y0) // cell))
    if cx1 <= cx0 or cy1 <= cy0:
        return None
    sub = grid[cy0:cy1, cx0:cx1]
    if not sub.any():
        return None
    ys, xs = np.where(sub)
    bx0 = lay.x0 + (cx0 + int(xs.min())) * cell
    by0 = lay.y0 + (cy0 + int(ys.min())) * cell
    bx1 = lay.x0 + (cx0 + int(xs.max()) + 1) * cell
    by1 = lay.y0 + (cy0 + int(ys.max()) + 1) * cell
    return _intersect((x0, y0, w, h), (bx0, by0, bx1 - bx0, by1 - by0))


def _source_scale(params: ImageParams, lens: Lens, lay: PanoLayout,
                  src_size: tuple[int, int],
                  rect: tuple[int, int, int, int]) -> float:
    """이 사진의 원본을 워핑 전에 얼마까지 줄여도 되는지.

    출력이 원본보다 작으면 미리 줄여 둬야 한다. 3200만 화소를 작은 캔버스로
    바로 워핑하면 화소 하나만 집어 오는 점 샘플링이 되어 계단과 잡음이 남고,
    프록시를 쓰는 미리보기와 다르게 보인다.

    다만 줄이는 정도를 캔버스 전체 평균으로 정하면 안 된다. 스테레오(리틀
    플래닛)는 가장자리로 갈수록 몇 배씩 확대되는 투영이라, 평균에 맞추면 바깥쪽
    하늘과 건물에 쓸 화소가 모자라 흐려진다. 그래서 이 사진이 덮는 영역을
    거칠게 훑어 '출력 1화소가 원본 몇 화소에 해당하는지' 를 재고, 그 값이 가장
    작은 곳 — 가장 크게 확대되는 곳 — 에 맞춘다. 거기서 모자라지 않으면
    나머지는 전부 넉넉하다.
    """
    from .camera import (lens_inverse_lut, pano_grid_to_rays, rays_to_pixels,
                         rotation_matrix)
    x0, y0, w, h = rect
    if w < 4 or h < 4:
        return 1.0
    s = min(1.0, 96.0 / max(w, h))
    ls = lay.scaled(s)
    roi = (int(round(x0 * s)), int(round(y0 * s)),
           max(3, int(round(w * s))), max(3, int(round(h * s))))
    R = rotation_matrix(params.yaw, params.pitch, params.roll)
    rays, ok = pano_grid_to_rays(ls.projection, ls.full_w, ls.full_h, ls.hfov,
                                 ls.center, roi)
    ow, oh = src_size
    px, valid = rays_to_pixels(rays, lens, ow, oh, R, lens_inverse_lut(lens.a, lens.b, lens.c))
    good = (ok & valid & (px[..., 0] >= 0) & (px[..., 1] >= 0)
            & (px[..., 0] < ow) & (px[..., 1] < oh))

    # 이웃한 격자점 사이의 원본 거리. 격자 한 칸은 출력 1/s 화소다.
    dx = np.linalg.norm(px[:, 1:] - px[:, :-1], axis=-1) * s
    dy = np.linalg.norm(px[1:, :] - px[:-1, :], axis=-1) * s
    gx = good[:, 1:] & good[:, :-1]
    gy = good[1:, :] & good[:-1, :]
    steps = np.concatenate([dx[gx], dy[gy]])
    steps = steps[np.isfinite(steps) & (steps > 0)]
    if steps.size < 8:
        return 1.0
    # 가장 확대되는 곳을 기준으로 삼되, 가장자리 격자 몇 개의 튀는 값은 뺀다
    footprint = float(np.percentile(steps, 2))
    # 출력 1화소에 원본이 1.4화소 이상 남도록 한다 — 보간이 흐려지지 않는 선
    return float(np.clip(1.4 / footprint, 0.02, 1.0))


def _intersect(a: tuple[int, int, int, int],
               b: tuple[int, int, int, int]) -> tuple[int, int, int, int] | None:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x0, y0 = max(ax, bx), max(ay, by)
    x1, y1 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1 - x0, y1 - y0


def _rect_overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return not (ax + aw <= bx or bx + bw <= ax or ay + ah <= by or by + bh <= ay)


def _upsample_guide_mask(shape: tuple[int, int], corner: tuple[int, int],
                         guide: tuple[np.ndarray, tuple[int, int]] | None,
                         guide_scale: float) -> np.ndarray | None:
    """프록시에서 구한 이음선 마스크를 이 타일 조각 크기의 연속 점수로 확대한다."""
    if guide is None:
        return None
    gmask, gcorner = guide
    h, w = shape
    gx = corner[0] * guide_scale - gcorner[0]
    gy = corner[1] * guide_scale - gcorner[1]
    M = np.array([[1.0 / guide_scale, 0.0, -gx / guide_scale],
                  [0.0, 1.0 / guide_scale, -gy / guide_scale]], np.float32)
    return cv2.warpAffine(gmask, M, (w, h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def _tile_view(guide_map: np.ndarray, guide_canvas: tuple[int, int, int, int], guide_scale: float,
               rect: tuple[int, int, int, int]) -> np.ndarray:
    """가이드 캔버스 크기의 bool 지도를 타일 사각형(출력 해상도) 크기로 펼친다. 가이드 밖은 False."""
    x0, y0, w, h = rect
    M = np.array([[guide_scale, 0.0, x0 * guide_scale - guide_canvas[0]],
                  [0.0, guide_scale, y0 * guide_scale - guide_canvas[1]]], np.float32)
    out = cv2.warpAffine(guide_map.astype(np.uint8), M, (w, h),
                         flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return out > 0


def _apply_guide_mask(mask: np.ndarray, corner: tuple[int, int],
                      guide: tuple[np.ndarray, tuple[int, int]] | None,
                      guide_scale: float) -> np.ndarray:
    """프록시에서 구한 이음선 마스크를 이 타일 조각에 입힌다."""
    up = _upsample_guide_mask(mask.shape[:2], corner, guide, guide_scale)
    if up is None:
        return mask
    return ((up > 110) & (mask > 0)).astype(np.uint8) * 255


def sweep_output_tmp(path: Path) -> int:
    """엔진이 죽거나 앱이 끝나 결과 폴더에 남은 임시 파일을 지운다. 지운 개수를 돌려준다.

    path 는 내보내려던 결과 파일의 경로다. 실패·취소는 _write_image 가 스스로 지우지만, 프로세스가
    죽으면 그럴 틈이 없다. 수 GB 가 될 수 있고, 윈도우는 점으로 시작해도 숨기지 않는다.
    이름 규칙이 정확히 맞는 것만 지운다 (_write_image 의 tmp 이름과 맞춰 둘 것).
    JPEG 에 GPano 를 끼울 때 xmp.embed_jpeg 가 결과 크기만 한 사본을 `.{tmp 이름}.{hex8}.xmp`
    로 따로 만든다(앞 점이 두 개). 그 사본은 꼬리가 있을 때만 맞는다.
    """
    path = Path(path)
    suffix = re.escape(path.suffix) if path.suffix else r"\.[A-Za-z0-9]+"
    core = rf"{re.escape(path.stem)}\.meridian-[0-9a-f]{{8}}{suffix}"
    pat = re.compile(rf"^(?:\.{core}|\.\.{core}\.[0-9a-f]{{8}}\.xmp)$")
    n = 0
    try:
        for f in path.parent.iterdir():
            if pat.match(f.name):
                try:
                    f.unlink()
                    n += 1
                except OSError:
                    pass
    except OSError:
        return n
    if n:
        print(f"[meridian] 끊긴 내보내기가 남긴 임시 파일 {n}개를 지웠습니다: {path.parent}", flush=True)
    return n


def _write_image(canvas: np.ndarray, covered: np.ndarray, path: Path,
                 s: RenderSettings, layout: PanoLayout | None = None,
                 progress=None) -> dict:
    """캔버스를 파일로 쓴다. 같은 폴더의 임시 파일에 쓴 뒤 바꿔 넣으므로, 실패하거나 취소돼도
    기존 결과 파일은 그대로고 반쪽짜리 파일도 남지 않는다. 반환: {'bigtiff': bool}."""
    path = Path(path)
    ext = path.suffix.lower().lstrip(".") or s.format
    ext = {"jpeg": "jpg", "tiff": "tif"}.get(ext, ext)
    # 같은 확장자로 쓴다 — OpenCV 가 확장자를 보고 인코더를 고른다
    tmp = path.with_name(f".{path.stem}.meridian-{uuid.uuid4().hex[:8]}{path.suffix or '.' + ext}")
    h, w = canvas.shape[:2]
    info = {"bigtiff": False}
    try:
        if ext == "tif":
            if w * h * 3 <= TIFF_OPENCV_MAX_RAW:
                ok = imwrite(tmp, canvas, [cv2.IMWRITE_TIFF_COMPRESSION, 5])     # LZW
            else:
                # 클래식 TIFF 는 4GiB 에서 멈춘다. 클수록 BigTIFF 로 쓴다.
                info["bigtiff"] = encode.write_tiff(tmp, canvas, progress=progress)
                ok = True
        elif ext == "png":
            # 덮이지 않은 곳은 투명하게 — 크롭 전 상태를 보존한다. 알파를 붙인 사본을 만들지 않고 줄 묶음으로 쓴다.
            packet = xmp.packet_for(layout, w, h) if s.gpano else None
            encode.write_png(tmp, canvas, covered, xmp_packet=packet, progress=progress)
            ok = True
        else:
            ok = imwrite(tmp, canvas,
                         [cv2.IMWRITE_JPEG_QUALITY, int(np.clip(s.quality, 1, 100))])
            # 파노라마 뷰어(FSPviewer 등)가 구(球) 위 어디를 덮은 사진인지 알 수 있게
            # GPano 태그를 심는다. 실패해도 사진 자체는 멀쩡하니 막지 않는다.
            if ok and s.gpano:
                xmp.embed(tmp, layout, w, h)
        if not ok:
            raise ExportError(f"파일을 저장하지 못했습니다: {path}\n"
                              "자세한 내용은 엔진 기록(engine.log)에 있습니다.", "write_failed")
        os.replace(tmp, path)
    except BaseException as e:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        if isinstance(e, OSError) and not isinstance(e, ExportError):
            if e.errno == errno.ENOSPC:
                raise ExportError(f"디스크 공간이 부족해 파일을 저장하지 못했습니다: {path}",
                                  "disk_space") from e
            raise ExportError(f"파일을 저장하지 못했습니다: {path}\n{e.strerror or e}",
                              "write_failed") from e
        raise
    return info
