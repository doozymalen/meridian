"""노출 보정 · 심 찾기 · 블렌딩.

세 단계가 결과물의 '티 안 나는 정도'를 결정한다.

  노출 보정 : 장마다 다른 밝기를 겹침 영역 기준으로 맞춘다.
  심 찾기   : 겹침 안에서 이음선을 물체를 피해 지나가게 놓는다.
  블렌딩    : 남은 차이를 주파수 대역별로 섞어 이음선을 지운다.

심 찾기와 블렌딩은 OpenCV 의 검증된 구현을 쓰고, 노출 보정만 직접 푼다.
이미지별 게인을 EV 로 환산해 UI 에 보여주고 사용자가 손볼 수 있어야 해서다.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree


@dataclass
class Patch:
    """캔버스 위에 놓인 워핑 결과 한 장."""

    image_id: int
    image: np.ndarray                 # BGR uint8
    mask: np.ndarray                  # 0/255 uint8
    corner: tuple[int, int]           # 캔버스 기준 (x, y)

    @property
    def rect(self) -> tuple[int, int, int, int]:
        h, w = self.mask.shape[:2]
        return (self.corner[0], self.corner[1], w, h)


@dataclass
class SeamWarp:
    """이음선 주변의 시차 어긋남을 메우는 연속 변위 필드."""

    dx: np.ndarray                    # 기준 캔버스 픽셀 단위 가로 변위 (float32)
    dy: np.ndarray                    # 기준 캔버스 픽셀 단위 세로 변위 (float32)
    corner: tuple[int, int]           # 기준 캔버스상 패치 좌상단 (x, y)
    ref_size: tuple[int, int]         # 기준 캔버스상 패치 크기 (w, h)


# ---------------------------------------------------------------- 노출 보정

def solve_gains(patches: list[Patch], per_channel: bool = True,
                sigma_n: float = 5.0 / 255.0, sigma_g: float = 0.12,
                max_side: int = 400) -> np.ndarray:
    """겹침 영역의 밝기를 맞추는 이미지별 게인을 최소자승으로 푼다.

    Brown & Lowe 의 이득 보상식이다. 각 쌍의 겹침에서 평균 밝기가 같아지도록
    하되, 게인이 1 에서 멀어지는 것에 벌점을 줘 전체가 어두워지는 표류를 막는다.
    per_channel 이면 채널별로 풀어 화이트밸런스 차이까지 잡는다.
    """
    n = len(patches)
    ch = 3 if per_channel else 1
    gains = np.ones((n, 3), np.float64)
    if n < 2:
        return gains

    # 속도를 위해 모든 패치를 동일한 비율로 축소해 겹침 좌표를 정확히 맞춘다
    max_patch_side = max((max(p.mask.shape[:2]) for p in patches), default=1)
    s = min(1.0, max_side / max(1, max_patch_side))
    small: list[tuple[np.ndarray, np.ndarray, tuple[int, int], float]] = []
    for p in patches:
        h, w = p.mask.shape[:2]
        if s < 1.0:
            img = cv2.resize(p.image, (max(1, round(w * s)), max(1, round(h * s))),
                             interpolation=cv2.INTER_AREA)
            msk = cv2.resize(p.mask, (max(1, round(w * s)), max(1, round(h * s))),
                             interpolation=cv2.INTER_NEAREST)
        else:
            img, msk = p.image, p.mask
        small.append((img.astype(np.float64) / 255.0, msk > 0, p.corner, s))

    sums = np.zeros((n, n, 3))        # sums[i][j] = 겹침에서 i 의 평균 밝기
    counts = np.zeros((n, n))
    for i in range(n):
        ia, ma, (ax, ay), sa = small[i]
        ha_i, wa_i = ma.shape
        ax_s, ay_s = ax * sa, ay * sa
        for j in range(i + 1, n):
            # 바운딩 박스로 빠르게 걸러 겹치지 않는 쌍은 건너뛴다
            ib, mb, (bx, by), sb = small[j]
            hb_j, wb_j = mb.shape
            bx_s, by_s = bx * sb, by * sb
            if ax_s + wa_i <= bx_s or bx_s + wb_j <= ax_s:
                continue
            if ay_s + ha_i <= by_s or by_s + hb_j <= ay_s:
                continue
            r = _overlap(small[i], small[j])
            if r is None:
                continue
            (ai, aj, npx) = r
            if npx < 12:
                continue
            counts[i, j] = counts[j, i] = npx
            sums[i, j] = ai
            sums[j, i] = aj

    sn2, sg2 = sigma_n ** 2, sigma_g ** 2
    for c in range(ch):
        A = np.zeros((n, n))
        b = np.zeros(n)
        for i in range(n):
            for j in range(n):
                if i == j or counts[i, j] <= 0:
                    continue
                N = counts[i, j]
                Iij, Iji = sums[i, j][c], sums[j, i][c]
                A[i, i] += N * (Iij * Iij / sn2 + 1.0 / sg2)
                A[i, j] -= N * (Iij * Iji) / sn2
                b[i] += N / sg2
        if not np.any(counts):
            break
        A += np.eye(n) * 1e-9
        try:
            g = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            g = np.ones(n)
        g = np.clip(g, 0.25, 4.0)
        if per_channel:
            gains[:, c] = g
        else:
            gains[:] = g[:, None]
            break

    # 전체가 밝아지거나 어두워지는 쪽으로 쏠리지 않게 중앙값을 1 로 맞춘다
    gains /= max(1e-6, float(np.median(gains)))
    return np.clip(gains, 0.25, 4.0)


def _overlap(a, b):
    """두 축소 패치의 겹침에서 각자의 평균 색을 구한다."""
    ia, ma, (ax, ay), sa = a
    ib, mb, (bx, by), sb = b
    ax, ay = ax * sa, ay * sa
    bx, by = bx * sb, by * sb
    ha, wa = ma.shape
    hb, wb = mb.shape

    x0, y0 = max(ax, bx), max(ay, by)
    x1, y1 = min(ax + wa, bx + wb), min(ay + ha, by + hb)
    if x1 - x0 < 1 or y1 - y0 < 1:
        return None
    axs, ays = int(round(x0 - ax)), int(round(y0 - ay))
    bxs, bys = int(round(x0 - bx)), int(round(y0 - by))
    w, h = int(x1 - x0), int(y1 - y0)
    w = min(w, wa - axs, wb - bxs)
    h = min(h, ha - ays, hb - bys)
    if w < 1 or h < 1:
        return None

    sub_ma = ma[ays:ays + h, axs:axs + w]
    sub_mb = mb[bys:bys + h, bxs:bxs + w]
    both = sub_ma & sub_mb
    npx = int(both.sum())
    if npx == 0:
        return None
    va = ia[ays:ays + h, axs:axs + w][both].mean(axis=0)
    vb = ib[bys:bys + h, bxs:bxs + w][both].mean(axis=0)
    return va, vb, npx


def apply_gains(patches: list[Patch], gains: np.ndarray,
                extra_ev: dict[int, float] | None = None) -> None:
    """게인을 픽셀에 반영한다. extra_ev 는 사용자가 손으로 준 보정값."""
    for k, p in enumerate(patches):
        g = gains[k].astype(np.float32)
        if extra_ev and p.image_id in extra_ev:
            g = g * float(2.0 ** extra_ev[p.image_id])
        if np.allclose(g, 1.0, atol=1e-3):
            continue
        img = p.image.astype(np.float32)
        img *= g[None, None, :]
        p.image = np.clip(img, 0, 255).astype(np.uint8)


def gains_to_ev(gains: np.ndarray) -> list[float]:
    """게인을 사람이 읽는 EV 로. UI 표시용."""
    lum = gains.mean(axis=1)
    return [float(np.log2(max(1e-6, g))) for g in lum]


# ---------------------------------------------------------------- 저주파 맞춤

def match_low_frequency(patches: list[Patch], canvas: tuple[int, int, int, int],
                        strength: float = 1.0, work_max: int = 448,
                        smooth: float = 0.16, limit: float = 1.9,
                        return_fields: bool = False, wrap_width: int = 0):
    """이미지 '안에서' 변하는 밝기 차이를 서로 맞춘다.

    이미지당 상수 게인으로는 하늘처럼 화면을 가로질러 완만하게 변하는 차이를
    잡을 수 없다. 편광, 태양 방향, 비네팅 잔차가 겹치면 같은 하늘도 장마다
    기울기가 달라지고, 그 차이가 이음선을 따라 쐐기 모양 얼룩으로 드러난다.

    그래서 겹쳐 놓은 모든 패치의 평균을 기준으로 삼고, 각 패치가 그 기준과
    어긋난 비율의 '저주파 성분만' 뽑아 되돌린다. 고주파는 손대지 않으므로
    구름이나 벽돌 무늬 같은 실제 디테일은 그대로 남는다.

    wrap_width 는 360도에 해당하는 캔버스 폭이다. 보정 필드를 만드는 흐리기
    반경은 캔버스 폭의 몇 분의 일이나 되므로, 감싸기를 모르면 왼쪽 끝과
    오른쪽 끝에 서로 다른 보정이 걸려 파노라마를 빙 돌렸을 때 그 자리에
    한 줄이 남는다.
    """
    fields: dict[int, tuple[np.ndarray, tuple[int, int], float]] = {}
    if len(patches) < 2 or strength <= 0:
        return fields if return_fields else None
    x0, y0, cw, ch = canvas
    scale = min(1.0, work_max / max(1, max(cw, ch)))
    sw, sh = max(8, round(cw * scale)), max(8, round(ch * scale))
    period = int(round(wrap_width * scale)) if wrap_width else 0
    wrap = 0 < period <= sw

    def blur(a: np.ndarray, sigma: float) -> np.ndarray:
        if not wrap:
            return cv2.GaussianBlur(a, (0, 0), sigma)
        ext = np.hstack([a[:, sw - period:], a, a[:, :period]])
        return cv2.GaussianBlur(ext, (0, 0), sigma)[:, period:period + sw]

    # 1) 축소 캔버스에 전부 더해 평균(기준)을 만든다
    acc = np.zeros((sh, sw, 3), np.float32)
    cnt = np.zeros((sh, sw, 1), np.float32)
    placed: list[tuple[np.ndarray, np.ndarray, int, int]] = []
    for p in patches:
        ph, pw = p.mask.shape[:2]
        nw, nh = max(1, round(pw * scale)), max(1, round(ph * scale))
        im = cv2.resize(p.image, (nw, nh), interpolation=cv2.INTER_AREA).astype(np.float32)
        mk = cv2.resize(p.mask, (nw, nh), interpolation=cv2.INTER_AREA)
        dx = int(round((p.corner[0] - x0) * scale))
        dy = int(round((p.corner[1] - y0) * scale))
        placed.append((im, mk, dx, dy))
        sx0, sy0 = max(0, -dx), max(0, -dy)
        dx0, dy0 = max(0, dx), max(0, dy)
        w = min(nw - sx0, sw - dx0)
        h = min(nh - sy0, sh - dy0)
        if w <= 0 or h <= 0:
            continue
        wgt = (mk[sy0:sy0 + h, sx0:sx0 + w].astype(np.float32) / 255.0)[:, :, None]
        acc[dy0:dy0 + h, dx0:dx0 + w] += im[sy0:sy0 + h, sx0:sx0 + w] * wgt
        cnt[dy0:dy0 + h, dx0:dx0 + w] += wgt
    ref = acc / np.maximum(cnt, 1e-3)

    # 2) 패치마다 기준과의 비율을 구하고 저주파만 남긴다.
    #    비율과 흐리기는 캔버스 전체에서 처리해야 감싸기를 반영할 수 있다.
    sigma = max(2.0, smooth * max(sw, sh))
    for p, (im, mk, dx, dy) in zip(patches, placed):
        nh, nw = im.shape[:2]
        sx0, sy0 = max(0, -dx), max(0, -dy)
        dx0, dy0 = max(0, dx), max(0, dy)
        w = min(nw - sx0, sw - dx0)
        h = min(nh - sy0, sh - dy0)
        if w <= 4 or h <= 4:
            continue

        own_f = np.zeros((sh, sw, 3), np.float32)
        vm_f = np.zeros((sh, sw, 1), np.float32)
        own_f[dy0:dy0 + h, dx0:dx0 + w] = im[sy0:sy0 + h, sx0:sx0 + w]
        valid = ((mk[sy0:sy0 + h, sx0:sx0 + w] > 200)
                 & (cnt[dy0:dy0 + h, dx0:dx0 + w, 0] > 1.2))
        if valid.sum() < 32:
            continue
        vm_f[dy0:dy0 + h, dx0:dx0 + w, 0] = valid.astype(np.float32)

        ratio = np.where(own_f > 1.0, ref / np.maximum(own_f, 1.0), 1.0).astype(np.float32)
        # 자르기는 반드시 마스크를 곱하기 '전'에 한다. 순서를 바꾸면 무효 영역의
        # 0 이 하한값으로 잘려 들어가 흐리기를 오염시키고, 보정이 거꾸로 걸린다.
        ratio = np.clip(ratio, 1.0 / limit, limit)
        bn = blur(ratio * vm_f, sigma)
        # 가중치는 채널이 같으므로 한 장만 흐리면 된다 (세 번 하면 그만큼 느리다)
        bd = blur(vm_f[:, :, 0], sigma)[:, :, None]
        field_f = np.where(bd > 1e-3, bn / np.maximum(bd, 1e-3), 1.0)
        field_f = 1.0 + (field_f - 1.0) * float(strength)
        field_f = np.clip(field_f, 1.0 / limit, limit)

        # 패치 좌표로 되가져온다
        full = np.ones((nh, nw, 3), np.float32)
        full[sy0:sy0 + h, sx0:sx0 + w] = field_f[dy0:dy0 + h, dx0:dx0 + w]
        if return_fields:
            # 최종 렌더는 타일 단위라 같은 필드를 나중에 다시 써야 한다.
            fields[p.image_id] = (full, (dx, dy), scale)
        up = cv2.resize(full, (p.mask.shape[1], p.mask.shape[0]), interpolation=cv2.INTER_LINEAR)
        out = p.image.astype(np.float32) * up
        p.image = np.clip(out, 0, 255).astype(np.uint8)

    return fields if return_fields else None


def apply_field(img: np.ndarray, corner: tuple[int, int],
                field: tuple[np.ndarray, tuple[int, int], float],
                canvas_origin: tuple[int, int],
                coord_scale: float = 1.0) -> np.ndarray:
    """미리 구해 둔 저주파 보정 필드를 이 조각에 입힌다 (타일 렌더용)."""
    arr, (fx, fy), scale = field
    eff = scale * coord_scale
    if eff <= 1e-9 or arr.size == 0:
        return img
    h, w = img.shape[:2]
    # 이 조각(원본 좌표)이 가이드 좌표계를 거쳐 필드 좌표계에서 차지하는 위치
    gx = (corner[0] * coord_scale - canvas_origin[0]) * scale - fx
    gy = (corner[1] * coord_scale - canvas_origin[1]) * scale - fy
    M = np.array([[1.0 / eff, 0.0, -gx / eff],
                  [0.0, 1.0 / eff, -gy / eff]], np.float32)
    up = cv2.warpAffine(arr, M, (w, h), flags=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE)
    return np.clip(img.astype(np.float32) * up, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- 심 찾기

def _assign_clean_owners(patches: list[Patch], score_maps: list[np.ndarray],
                         canvas: tuple[int, int, int, int],
                         wrap_width: int = 0) -> None:
    """확대된 이음선/거리 점수를 전체 캔버스에서 단일 소유자(서로소)로 분할한다.

    패치마다 마스크를 부풀려 겹쳐 두면 MultiBandBlender 가 고주파 대역까지
    50:50 으로 섞어 시차 구간에 6~10px 이중 잔상(고스트 띠)이 남는다.
    반대로 단순 이진화하면 경계에 한두 픽셀 빈틈이 생겨 검은 실선이 뜬다.
    모든 유효 픽셀을 점수 최고 패치에 배타적으로 배정하면 빈틈도 고스트 띠도
    함께 사라지며, 360도 덧댐 구간도 좌우 동일 소유자로 일관되게 맞물린다.
    """
    x0, y0, cw, ch = canvas
    if cw <= 0 or ch <= 0:
        return
    score = np.full((ch, cw), -1, np.int16)
    owner = np.full((ch, cw), -1, np.int16)

    for k, (p, up) in enumerate(zip(patches, score_maps)):
        ph, pw = p.mask.shape[:2]
        dx, dy = p.corner[0] - x0, p.corner[1] - y0
        sx0, sy0 = max(0, -dx), max(0, -dy)
        dx0, dy0 = max(0, dx), max(0, dy)
        rw = min(pw - sx0, cw - dx0)
        rh = min(ph - sy0, ch - dy0)
        if rw <= 0 or rh <= 0:
            continue
        valid = p.mask[sy0:sy0 + rh, sx0:sx0 + rw] > 0
        u_sub = up[sy0:sy0 + rh, sx0:sx0 + rw].astype(np.int16)
        win = valid & (u_sub > score[dy0:dy0 + rh, dx0:dx0 + rw])
        score[dy0:dy0 + rh, dx0:dx0 + rw][win] = u_sub[win]
        owner[dy0:dy0 + rh, dx0:dx0 + rw][win] = k

    if wrap_width and 0 < wrap_width < cw:
        pad_l = (cw - wrap_width) // 2
        pad_r = cw - wrap_width - pad_l
        if pad_l > 0 and pad_l <= wrap_width:
            owner[:, :pad_l] = owner[:, wrap_width:wrap_width + pad_l]
        if pad_r > 0 and pad_l + pad_r <= cw:
            owner[:, pad_l + wrap_width:] = owner[:, pad_l:pad_l + pad_r]

    for k, p in enumerate(patches):
        ph, pw = p.mask.shape[:2]
        dx, dy = p.corner[0] - x0, p.corner[1] - y0
        sx0, sy0 = max(0, -dx), max(0, -dy)
        dx0, dy0 = max(0, dx), max(0, dy)
        rw = min(pw - sx0, cw - dx0)
        rh = min(ph - sy0, ch - dy0)
        nm = np.zeros_like(p.mask)
        if rw > 0 and rh > 0:
            keep = (owner[dy0:dy0 + rh, dx0:dx0 + rw] == k) & (p.mask[sy0:sy0 + rh, sx0:sx0 + rw] > 0)
            nm[sy0:sy0 + rh, sx0:sx0 + rw] = keep.astype(np.uint8) * 255
        p.mask = nm


def distance_partition(patches: list[Patch], canvas: tuple[int, int, int, int],
                       work_scale: float = 0.35, wrap_width: int = 0,
                       corridor: float = 0.0,
                       equirect_lat_spec: tuple[float, float] | None = None) -> None:
    """각 화소를 '자기 안쪽 깊숙이 있는' 사진에게 준다.

    천정이나 바닥처럼 모든 사진의 가장자리가 한데 모이는 곳에서는, 쌍끼리
    이음선을 찾는 방식이 경계를 잘게 쪼갠다. 그러면 구름처럼 장마다 모습이
    다른 대상이 여러 조각으로 맞붙어 원호 모양 경계가 그대로 드러난다.

    corridor > 0 을 주면 보로노이 경계 안팎의 넉넉한 회랑(예: 0.45)을 남겨
    후속 DP/GraphCut 이 바닥 타일·건물 경계를 피해 최적의 이음선을 고를 수
    있게 한다. equirect_lat_spec 이 주어지면 극점(삼각대·천저) 근처에서
    회랑 폭을 좁혀 비스듬한 가장자리 사진이 중앙을 끌고 다니지 못하게 한다.
    corridor <= 0 이면 깨끗한 단일 소유자 분할로 마무리한다.
    """
    if len(patches) < 2:
        return
    x0, y0, cw, ch = canvas
    scale = float(np.clip(work_scale, 0.05, 1.0))
    sw, sh = max(8, round(cw * scale)), max(8, round(ch * scale))
    period = int(round(wrap_width * scale)) if wrap_width else 0
    wrap = 0 < period <= sw

    best_d = np.zeros((sh, sw), np.float32)
    best_i = np.full((sh, sw), -1, np.int16)
    dists: list[np.ndarray | None] = []
    boxes: list[tuple[int, int, int, int]] = []

    for k, p in enumerate(patches):
        ph, pw = p.mask.shape[:2]
        nw, nh = max(1, round(pw * scale)), max(1, round(ph * scale))
        mk = cv2.resize(p.mask, (nw, nh), interpolation=cv2.INTER_NEAREST)
        dx = int(round((p.corner[0] - x0) * scale))
        dy = int(round((p.corner[1] - y0) * scale))
        boxes.append((dx, dy, nw, nh))

        # 캔버스 전체에 놓고 깊이를 잰다. 패치 조각마다 따로 재면 감싸기를
        # 반영할 수 없고, 조각 경계가 가짜 '가장자리'가 된다.
        full = np.zeros((sh, sw), np.uint8)
        sx0, sy0 = max(0, -dx), max(0, -dy)
        dx0, dy0 = max(0, dx), max(0, dy)
        w = min(nw - sx0, sw - dx0)
        h = min(nh - sy0, sh - dy0)
        if w <= 0 or h <= 0:
            dists.append(None)
            continue
        full[dy0:dy0 + h, dx0:dx0 + w] = mk[sy0:sy0 + h, sx0:sx0 + w]

        if wrap:
            # 좌우로 한 바퀴만큼 이어 붙여 재고 가운데만 되가져온다
            ext = np.hstack([full[:, sw - period:], full, full[:, :period]])
            d = cv2.distanceTransform((ext > 0).astype(np.uint8), cv2.DIST_L2, 3)
            dist = d[:, period:period + sw]
        else:
            dist = cv2.distanceTransform((full > 0).astype(np.uint8), cv2.DIST_L2, 3)

        if equirect_lat_spec is not None:
            # 등장방형 위/아래 사진은 고위도에서 수평으로 크게 늘어나므로 픽셀 거리를
            # 각 패치의 최대 깊이로 정규화해 지평선 건물·문구 영역을 빼앗지 않게 한다.
            dmax = float(dist.max())
            if dmax > 1e-3:
                dist = dist / dmax

        dists.append(dist if corridor > 0.0 else None)
        win = dist > best_d
        best_d[win] = dist[win]
        best_i[win] = k

    if corridor > 0.0:
        pw_row = (_polar_weights_1d(sh, y0, ch, equirect_lat_spec, lat_start=62.0, lat_end=76.0)
                  if equirect_lat_spec is not None else None)
        if pw_row is not None:
            base_corr = min(float(corridor), 0.06)
            eff_corr = (base_corr + (float(corridor) - base_corr) * pw_row)[:, None]
            thresh = best_d * np.clip(1.0 - eff_corr, 0.05, 0.99)
        else:
            thresh = best_d * float(np.clip(1.0 - corridor, 0.05, 0.99))
        for k, p in enumerate(patches):
            if dists[k] is None:
                p.mask[:] = 0
                continue
            ph, pw = p.mask.shape[:2]
            dx, dy, nw, nh = boxes[k]
            keep_full = ((best_i == k) | ((dists[k] > 0) & (dists[k] >= thresh))).astype(np.uint8) * 255
            own = np.zeros((nh, nw), np.uint8)
            sx0, sy0 = max(0, -dx), max(0, -dy)
            dx0, dy0 = max(0, dx), max(0, dy)
            w = min(nw - sx0, sw - dx0)
            h = min(nh - sy0, sh - dy0)
            if w > 0 and h > 0:
                own[sy0:sy0 + h, sx0:sx0 + w] = keep_full[dy0:dy0 + h, dx0:dx0 + w]
            up = cv2.resize(own, (pw, ph), interpolation=cv2.INTER_LINEAR)
            p.mask = ((up > 80) & (p.mask > 0)).astype(np.uint8) * 255
        return

    upsampled: list[np.ndarray] = []
    for k, p in enumerate(patches):
        ph, pw = p.mask.shape[:2]
        dx, dy, nw, nh = boxes[k]
        own_full = (best_i == k).astype(np.uint8) * 255
        own = np.zeros((nh, nw), np.uint8)
        sx0, sy0 = max(0, -dx), max(0, -dy)
        dx0, dy0 = max(0, dx), max(0, dy)
        w = min(nw - sx0, sw - dx0)
        h = min(nh - sy0, sh - dy0)
        if w > 0 and h > 0:
            own[sy0:sy0 + h, sx0:sx0 + w] = own_full[dy0:dy0 + h, dx0:dx0 + w]
        upsampled.append(cv2.resize(own, (pw, ph), interpolation=cv2.INTER_LINEAR))
    _assign_clean_owners(patches, upsampled, canvas, wrap_width=wrap_width)


def _local_norm_gray(gray: np.ndarray, mask: np.ndarray, sigma: float = 16.0) -> np.ndarray:
    """국소 평균·표준편차 정규화로 비네팅·노출 차이를 지우고 바닥/건물 구조 대비를 살린다."""
    g = gray.astype(np.float32)
    m = (mask > 0).astype(np.float32)
    wb = cv2.GaussianBlur(m, (0, 0), sigma)
    gb = cv2.GaussianBlur(g * m, (0, 0), sigma) / np.maximum(wb, 1e-4)
    hi = (g - gb) * m
    var = cv2.GaussianBlur(hi * hi, (0, 0), sigma) / np.maximum(wb, 1e-4)
    lstd = np.sqrt(np.maximum(var, 0.0) + 80.0)
    return np.where(mask > 0, np.clip(128.0 + 45.0 * (hi / lstd), 0.0, 255.0), 128.0).astype(np.uint8)


def find_seams(patches: list[Patch], method: str = "dp_color_grad",
               work_scale: float = 0.25,
               canvas: tuple[int, int, int, int] | None = None,
               wrap_width: int = 0,
               orig_masks: list[np.ndarray] | None = None) -> None:
    """겹침 안에서 이음선을 정하고 patches 의 마스크를 그에 맞게 깎는다.

    축소본에서 찾은 이음선을 전체 해상도 캔버스 기준 단일 소유자로 복원해,
    마스크 빈틈(검은 실선)과 과도한 겹침(이중 잔상)을 모두 막는다.
    임시 저주파 밝기 평탄화를 거쳐 비네팅에 속지 않으면서 매끈한 면과 거시 대비를 보존한다.
    """
    if len(patches) < 2 or method == "none":
        return
    if method not in SAFE_SEAM_FINDERS:
        method = "dp_color_grad"      # 옛 프로젝트에 남은 값이 들어와도 안전하게
    scale = float(np.clip(work_scale, 0.05, 1.0))

    if canvas is None:
        min_x = min(p.corner[0] for p in patches)
        min_y = min(p.corner[1] for p in patches)
        max_x = max(p.corner[0] + p.mask.shape[1] for p in patches)
        max_y = max(p.corner[1] + p.mask.shape[0] for p in patches)
        canvas = (min_x, min_y, max_x - min_x, max_y - min_y)

    has_orig = orig_masks is not None and len(orig_masks) == len(patches)
    eq_patches, small_masks, corners, shapes = [], [], [], []
    for k, p in enumerate(patches):
        h, w = p.mask.shape[:2]
        nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
        im_s = cv2.resize(p.image, (nw, nh), interpolation=cv2.INTER_AREA)
        om = orig_masks[k] if has_orig else p.mask
        om_s = cv2.resize(om, (nw, nh), interpolation=cv2.INTER_NEAREST)
        sm_s = cv2.resize(p.mask, (nw, nh), interpolation=cv2.INTER_NEAREST)
        corner_s = (int(round(p.corner[0] * scale)), int(round(p.corner[1] * scale)))
        eq_patches.append(Patch(p.image_id, im_s.copy(), om_s.copy(), corner_s))
        small_masks.append(sm_s)
        corners.append(corner_s)
        shapes.append((w, h))

    s_canvas = (
        int(round(canvas[0] * scale)),
        int(round(canvas[1] * scale)),
        max(1, int(round(canvas[2] * scale))),
        max(1, int(round(canvas[3] * scale))),
    )
    s_wrap = int(round(wrap_width * scale)) if wrap_width else 0
    match_low_frequency(
        eq_patches, s_canvas,
        strength=1.0,
        work_max=min(256, max(s_canvas[2], s_canvas[3])),
        smooth=0.15,
        limit=1.6,
        wrap_width=s_wrap,
    )
    small_imgs = [ep.image.astype(np.float32) for ep in eq_patches]

    finder = _make_finder(method)
    if finder is None:
        return
    try:
        seamed = finder.find(small_imgs, corners, small_masks)
    except cv2.error:
        return
    if seamed is None:
        seamed = small_masks
    seamed = [np.asarray(m.get() if hasattr(m, "get") else m) for m in seamed]

    upsampled = [cv2.resize(sm, (w, h), interpolation=cv2.INTER_LINEAR)
                 for sm, (w, h) in zip(seamed, shapes)]
    _assign_clean_owners(patches, upsampled, canvas, wrap_width=wrap_width)


def refine_seams_around_warped(patches: list[Patch], orig_masks: list[np.ndarray],
                               method: str, work_scale: float,
                               canvas: tuple[int, int, int, int],
                               wrap_width: int = 0,
                               seam_warps: dict[int, SeamWarp] | None = None) -> None:
    """시차 미세 정렬이 실제로 변위를 준 이음선 주변 좁은 띠만 열어 잔여 끊김을 피한다."""
    if len(patches) < 2 or method not in ("dp_color_grad", "graphcut"):
        return
    x0, y0, cw, ch = canvas
    rad = int(np.clip(round(min(cw, ch) * 0.022), 8, 20))
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad + 1, 2 * rad + 1))

    warped_zone: np.ndarray | None = None
    if seam_warps is not None:
        warped_zone = np.zeros((ch, cw), bool)
        for p in patches:
            sw = seam_warps.get(p.image_id)
            if sw is None:
                continue
            ph, pw = p.mask.shape[:2]
            mag_sw = np.hypot(sw.dx, sw.dy)
            if mag_sw.shape != (ph, pw):
                mag_sw = cv2.resize(mag_sw, (pw, ph), interpolation=cv2.INTER_LINEAR)
            active = mag_sw >= 0.75
            if not active.any():
                continue
            dx, dy = p.corner[0] - x0, p.corner[1] - y0
            sx0, sy0 = max(0, -dx), max(0, -dy)
            dx0, dy0 = max(0, dx), max(0, dy)
            rw = min(pw - sx0, cw - dx0)
            rh = min(ph - sy0, ch - dy0)
            if rw > 0 and rh > 0:
                warped_zone[dy0:dy0 + rh, dx0:dx0 + rw] |= active[sy0:sy0 + rh, sx0:sx0 + rw]
        if not warped_zone.any():
            return
        warped_zone = cv2.dilate(warped_zone.astype(np.uint8), kern) > 0

    for p, om in zip(patches, orig_masks):
        if not p.mask.any():
            continue
        dil = cv2.dilate(p.mask, kern) > 0
        if warped_zone is not None:
            ph, pw = p.mask.shape[:2]
            dx, dy = p.corner[0] - x0, p.corner[1] - y0
            sx0, sy0 = max(0, -dx), max(0, -dy)
            dx0, dy0 = max(0, dx), max(0, dy)
            rw = min(pw - sx0, cw - dx0)
            rh = min(ph - sy0, ch - dy0)
            wz_local = np.zeros((ph, pw), bool)
            if rw > 0 and rh > 0:
                wz_local[sy0:sy0 + rh, sx0:sx0 + rw] = warped_zone[dy0:dy0 + rh, dx0:dx0 + rw]
            new_mask = (p.mask > 0) | (dil & wz_local & (om > 0))
            p.mask = new_mask.astype(np.uint8) * 255
        else:
            p.mask = (dil & (om > 0)).astype(np.uint8) * 255

    find_seams(patches, method, work_scale=work_scale, canvas=canvas,
               wrap_width=wrap_width, orig_masks=orig_masks)


def dilate_feather_overlap(patches: list[Patch], orig_masks: list[np.ndarray],
                           radius: int = 10) -> None:
    """Feather 블렌더처럼 실제 겹침 폭이 필요한 모드를 위해 이음선 경계를 살짝 넓힌다."""
    if radius <= 0 or len(patches) < 2 or len(orig_masks) != len(patches):
        return
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1))
    for p, om in zip(patches, orig_masks):
        if not p.mask.any():
            continue
        dil = cv2.dilate(p.mask, kern)
        p.mask = ((dil > 0) & (om > 0)).astype(np.uint8) * 255


def _directional_pullback_scale(mask_f: np.ndarray, fx: np.ndarray,
                                fy: np.ndarray) -> np.ndarray:
    """변위가 마스크 밖으로 나가는 위치의 연속 이분 탐색 축소 비율(0..1)을 구한다."""
    h, w = mask_f.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    inside = cv2.remap(mask_f, xx + fx, yy + fy,
                       cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    bad = inside < 0.95
    if not bad.any():
        return np.ones((h, w), np.float32)
    lo = np.where(bad, 0.0, 1.0).astype(np.float32)
    hi = np.ones((h, w), np.float32)
    for _ in range(6):
        mid = 0.5 * (lo + hi)
        in_m = cv2.remap(mask_f, xx + fx * mid, yy + fy * mid,
                         cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        ok = in_m >= 0.95
        lo = np.where(bad & ok, mid, lo)
        hi = np.where(bad & (~ok), mid, hi)
    return np.minimum(lo, cv2.GaussianBlur(lo, (5, 5), 0))


def _directional_pullback(mask_f: np.ndarray, fx: np.ndarray,
                          fy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """변위가 실제로 마스크 밖으로 나가는 방향/위치만 연속 이분 탐색으로 당겨 접힘 없이 경계를 보존한다."""
    scale = _directional_pullback_scale(mask_f, fx, fy)
    return fx * scale, fy * scale


def _match_sift_inliers(kpa_pts: np.ndarray, da: np.ndarray | None,
                        kpb_pts: np.ndarray, db: np.ndarray | None,
                        max_shift: float,
                        bf: cv2.BFMatcher) -> tuple[np.ndarray, np.ndarray] | None:
    """겹침 ROI 내부의 SIFT 특징을 매칭하고 모델 없는 공간 이웃 중앙값으로 아웃라이어를 거른다."""
    if da is None or db is None or len(da) < 12 or len(db) < 12:
        return None
    raw = bf.knnMatch(da, db, k=2)
    ms = [pair[0] for pair in raw if len(pair) == 2 and pair[0].distance < 0.78 * pair[1].distance]
    if len(ms) < 8:
        return None
    pa = kpa_pts[[m.queryIdx for m in ms]]
    pb = kpb_pts[[m.trainIdx for m in ms]]
    sh = pb - pa
    ok = np.hypot(sh[:, 0], sh[:, 1]) <= max_shift
    pa, pb, sh = pa[ok], pb[ok], sh[ok]
    if len(pa) < 8 or float(np.percentile(np.hypot(sh[:, 0], sh[:, 1]), 90)) < 2.5:
        return None

    dmat = np.hypot(pa[:, None, 0] - pa[None, :, 0], pa[:, None, 1] - pa[None, :, 1])
    k_nn = min(9, len(pa) - 1)
    keep = np.zeros(len(pa), bool)
    for i in range(len(pa)):
        nn = np.argpartition(dmat[i], k_nn)[:k_nn + 1]
        nn = nn[nn != i][:k_nn]
        med = np.median(sh[nn], axis=0)
        tol = max(6.0, 0.22 * float(np.hypot(med[0], med[1])))
        if float(np.hypot(sh[i, 0] - med[0], sh[i, 1] - med[1])) <= tol:
            keep[i] = True
    pa, pb = pa[keep], pb[keep]
    if len(pa) < 6:
        return None
    if len(pa) > 160:
        sub = np.linspace(0, len(pa) - 1, 160, dtype=int)
        pa, pb = pa[sub], pb[sub]
    return pa, pb


def _fit_tps_field(src_pts: np.ndarray, shifts: np.ndarray,
                   rw: int, rh: int, max_shift: float) -> tuple[np.ndarray, np.ndarray] | None:
    """SIFT 인라이어 변위를 국소 지지 감쇠가 붙은 박판 스플라인(TPS) 초기장으로 보간한다."""
    try:
        smooth = float(np.clip(1.5 * len(src_pts), 8.0, 25.0))
        rbf = RBFInterpolator(src_pts, shifts, kernel="thin_plate_spline", smoothing=smooth)
        gh, gw = max(8, rh // 8), max(8, rw // 8)
        gy, gx = np.meshgrid(np.linspace(0.0, rh - 1.0, gh, dtype=np.float32),
                             np.linspace(0.0, rw - 1.0, gw, dtype=np.float32), indexing="ij")
        q = np.stack([gx, gy], axis=-1).reshape(-1, 2)
        pred_c = rbf(q).reshape(gh, gw, 2).astype(np.float32)
        d_nn = cKDTree(src_pts).query(q)[0].reshape(gh, gw).astype(np.float32)
        r_flat = max(20.0, 0.06 * min(rw, rh))
        r_decay = max(32.0, 0.12 * min(rw, rh))
        supp = np.exp(-0.5 * (np.maximum(0.0, d_nn - r_flat) / r_decay) ** 2).astype(np.float32)
        pred_c *= supp[..., None]
        fx0 = cv2.resize(pred_c[..., 0], (rw, rh), interpolation=cv2.INTER_LINEAR)
        fy0 = cv2.resize(pred_c[..., 1], (rw, rh), interpolation=cv2.INTER_LINEAR)
        mag = np.hypot(fx0, fy0)
        over = mag > max_shift
        if over.any():
            sc = max_shift / np.maximum(mag[over], 1e-6)
            fx0[over] *= sc
            fy0[over] *= sc
        return fx0, fy0
    except Exception:
        return None


def _polar_weights_1d(sh: int, y0_canvas: int, ch_canvas: int,
                      equirect_lat_spec: tuple[float, float] | None,
                      lat_start: float = 65.0,
                      lat_end: float = 76.0) -> np.ndarray | None:
    """정방형도법(equirect) 극점(|위도| lat_start..lat_end 도) 근처에서 횡변위를 부드럽게 감쇠시킨다."""
    if equirect_lat_spec is None or sh <= 0 or ch_canvas <= 0:
        return None
    y_equator, px_per_rad = equirect_lat_spec
    if px_per_rad <= 1e-6:
        return None
    y_full = y0_canvas + (np.arange(sh, dtype=np.float32) + 0.5) * (ch_canvas / float(sh))
    abs_lat_deg = np.degrees(np.abs((y_full - y_equator) / px_per_rad))
    span = max(1.0, float(lat_end - lat_start))
    t = np.clip((abs_lat_deg - float(lat_start)) / span, 0.0, 1.0)
    return (1.0 - (3.0 * t * t - 2.0 * t * t * t)).astype(np.float32)


def _enforce_smooth_warp(fx: np.ndarray, fy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """미분동형사상(detJ >= 0.42)과 전단 상한(<= 0.58)을 국소 영역만 골라 부드럽게 다듬는다."""
    if fx.shape[0] < 2 or fx.shape[1] < 2:
        return fx, fy
    for _ in range(8):
        jxx = 1.0 + np.gradient(fx, axis=1)
        jyy = 1.0 + np.gradient(fy, axis=0)
        jxy = np.gradient(fx, axis=0)
        jyx = np.gradient(fy, axis=1)
        det_j = jxx * jyy - jxy * jyx
        local_shear = np.maximum(
            np.maximum(np.abs(jxx - 1.0), np.abs(jyy - 1.0)),
            np.maximum(np.abs(jxy), np.abs(jyx)),
        )
        bad = (det_j < 0.42) | (local_shear > 0.58)
        if not bad.any():
            break
        m_bad = np.clip(cv2.GaussianBlur(bad.astype(np.float32), (0, 0), 5.0) * 3.0, 0.0, 1.0)
        fx_s = cv2.GaussianBlur(fx, (0, 0), 3.0) * 0.85
        fy_s = cv2.GaussianBlur(fy, (0, 0), 3.0) * 0.85
        fx = fx * (1.0 - m_bad) + fx_s * m_bad
        fy = fy * (1.0 - m_bad) + fy_s * m_bad
    return fx, fy


def _compute_warp_pass(patches: list[Patch], orig_masks: list[np.ndarray],
                       canvas: tuple[int, int, int, int],
                       use_sift: bool = True, work_max_dim: int = 720,
                       max_shift_frac: float = 0.11,
                       band_frac: float = 0.22,
                       equirect_lat_spec: tuple[float, float] | None = None
                       ) -> dict[int, tuple[np.ndarray, np.ndarray, float, np.ndarray]]:
    """한 번의 하이브리드(SIFT-TPS + 풀해상도 DIS + 국소원색 검증 + 대칭 중점 누적) 패스로 변위장을 구한다."""
    x0, y0, cw, ch = canvas
    scale = min(1.0, float(work_max_dim) / max(cw, ch))
    sw, sh = max(16, round(cw * scale)), max(16, round(ch * scale))
    max_shift = float(np.clip(min(sw, sh) * max_shift_frac, 24.0 if use_sift else 12.0, 72.0))
    band_px = float(np.clip(min(sw, sh) * band_frac, 50.0 if use_sift else 36.0, 180.0))
    polar_row = _polar_weights_1d(sh, y0, ch, equirect_lat_spec)

    def _prep_patch(k_p_om):
        k, p, om = k_p_om
        ph, pw = p.mask.shape[:2]
        nw, nh = max(1, round(pw * scale)), max(1, round(ph * scale))
        dx = int(round((p.corner[0] - x0) * scale))
        dy = int(round((p.corner[1] - y0) * scale))
        im_s = cv2.resize(p.image, (nw, nh), interpolation=cv2.INTER_AREA)
        if im_s.dtype != np.uint8:
            im_s = np.clip(im_s, 0, 255).astype(np.uint8)
        im_bgr = cv2.cvtColor(im_s, cv2.COLOR_GRAY2BGR) if im_s.ndim == 2 else im_s
        om_s = cv2.resize(om, (nw, nh), interpolation=cv2.INTER_NEAREST) > 0
        sm_s = cv2.resize(p.mask, (nw, nh), interpolation=cv2.INTER_NEAREST) > 0
        gray_s = cv2.cvtColor(im_bgr, cv2.COLOR_BGR2GRAY)
        norm_s = _local_norm_gray(gray_s, om_s.astype(np.uint8) * 255, sigma=16.0)
        if use_sift:
            sift_local = cv2.SIFT_create(700)
            kp, des = sift_local.detectAndCompute(norm_s, om_s.astype(np.uint8) * 255)
            pts_kp = np.float32([pt.pt for pt in kp]) if kp else np.zeros((0, 2), np.float32)
        else:
            pts_kp, des = np.zeros((0, 2), np.float32), None
        return norm_s, im_bgr.astype(np.float32), om_s, sm_s, (dx, dy, nw, nh), pts_kp, des

    items_prep = [(k, p, om) for k, (p, om) in enumerate(zip(patches, orig_masks))]
    if len(items_prep) >= 4:
        prep_workers = min(len(items_prep), max(1, (os.cpu_count() or 4) - 1))
        with ThreadPoolExecutor(max_workers=prep_workers) as pool:
            prepped = list(pool.map(_prep_patch, items_prep))
    else:
        prepped = [_prep_patch(it) for it in items_prep]

    s_norms = [x[0] for x in prepped]
    s_bgrs = [x[1] for x in prepped]
    s_origs = [x[2] for x in prepped]
    s_boxes = [x[4] for x in prepped]
    s_kpts = [x[5] for x in prepped]
    s_desc = [x[6] for x in prepped]
    owner = np.full((sh, sw), -1, np.int32)
    for k, (_, _, _, sm_s, (dx, dy, nw, nh), _, _) in enumerate(prepped):
        sx0, sy0 = max(0, -dx), max(0, -dy)
        dx0, dy0 = max(0, dx), max(0, dy)
        rw = min(nw - sx0, sw - dx0)
        rh = min(nh - sy0, sh - dy0)
        if rw > 0 and rh > 0:
            owner[dy0:dy0 + rh, dx0:dx0 + rw][sm_s[sy0:sy0 + rh, sx0:sx0 + rw]] = k

    stride = len(patches) + 1
    pairs_coords: dict[tuple[int, int], list[np.ndarray]] = {}
    for axis in (0, 1):
        a_map, b_map = (owner[:, :-1], owner[:, 1:]) if axis == 0 else (owner[:-1, :], owner[1:, :])
        ys, xs = np.where((a_map >= 0) & (b_map >= 0) & (a_map != b_map))
        if not len(ys):
            continue
        u, v = a_map[ys, xs], b_map[ys, xs]
        lo, hi = np.minimum(u, v), np.maximum(u, v)
        keys = lo.astype(np.int64) * stride + hi.astype(np.int64)
        for key in np.unique(keys):
            sel = keys == key
            pairs_coords.setdefault((int(key // stride), int(key % stride)), []).append(
                np.stack([xs[sel], ys[sel]], axis=1))

    if not pairs_coords:
        return {}

    acc_x = [np.zeros((b[3], b[2]), np.float32) for b in s_boxes]
    acc_y = [np.zeros((b[3], b[2]), np.float32) for b in s_boxes]
    acc_w = [np.zeros((b[3], b[2]), np.float32) for b in s_boxes]
    seam_bin = [np.zeros((b[3], b[2]), np.uint8) for b in s_boxes]

    pad_roi = int(np.ceil(max_shift * 1.3)) + 20

    def _solve_pair(item):
        (a_id, b_id), chunks = item
        pts = np.vstack(chunks)
        if len(pts) < 10:
            return None
        ax, ay, aw, ah = s_boxes[a_id]
        bx, by, bw, bh = s_boxes[b_id]
        rx0 = max(ax, bx, int(pts[:, 0].min()) - pad_roi)
        ry0 = max(ay, by, int(pts[:, 1].min()) - pad_roi)
        rx1 = min(ax + aw, bx + bw, int(pts[:, 0].max()) + pad_roi + 1)
        ry1 = min(ay + ah, by + bh, int(pts[:, 1].max()) + pad_roi + 1)
        rw, rh = rx1 - rx0, ry1 - ry0
        if rw < 16 or rh < 16:
            return None

        pw_roi: np.ndarray | None = None
        if polar_row is not None:
            pw_roi = polar_row[np.clip(np.arange(ry0, ry1), 0, sh - 1)][:, None]
            if float(pw_roi.max()) < 0.02:
                return None

        oa = s_origs[a_id][ry0 - ay:ry1 - ay, rx0 - ax:rx1 - ax]
        ob = s_origs[b_id][ry0 - by:ry1 - by, rx0 - bx:rx1 - bx]
        ov = oa & ob
        if int(ov.sum()) < 64:
            return None

        s_mask = np.zeros((rh, rw), np.uint8)
        s_mask[np.clip(pts[:, 1] - ry0, 0, rh - 1), np.clip(pts[:, 0] - rx0, 0, rw - 1)] = 255
        d_s = cv2.distanceTransform((s_mask == 0).astype(np.uint8), cv2.DIST_L2, 3)
        strip_w = np.where(d_s <= 22.0, np.exp(-0.5 * (d_s / 9.0) ** 2), 0.0).astype(np.float32)

        ga = s_norms[a_id][ry0 - ay:ry1 - ay, rx0 - ax:rx1 - ax]
        gb = s_norms[b_id][ry0 - by:ry1 - by, rx0 - bx:rx1 - bx]
        err_before_p = cv2.GaussianBlur(np.abs(ga.astype(np.float32) - gb.astype(np.float32)), (5, 5), 1.0)
        if not use_sift:
            near = (d_s <= 10.0) & ov
            if near.any() and float(np.percentile(err_before_p[near], 95)) < 6.0:
                return None

        dis_local = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        try:
            dis_local.setFinestScale(0)
            dis_local.setVariationalRefinementIterations(4)
        except AttributeError:
            pass
        bf_local = cv2.BFMatcher(cv2.NORM_L2) if use_sift else None

        def run_flow(ga_r: np.ndarray, gb_r: np.ndarray, ov_r: np.ndarray,
                     init: tuple[np.ndarray, np.ndarray] | None) -> np.ndarray:
            rh_f, rw_f = ga_r.shape[:2]
            if init is not None:
                fx0, fy0 = init
                yy_f, xx_f = np.mgrid[0:rh_f, 0:rw_f].astype(np.float32)
                gb_w = cv2.remap(gb_r, xx_f + fx0, yy_f + fy0, cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_REPLICATE)
                ga_i = ga_r.copy()
                ga_i[~ov_r] = 128
                gb_w[~ov_r] = 128
                df = dis_local.calc(ga_i, gb_w, None)
                return np.stack([fx0 + df[..., 0], fy0 + df[..., 1]], axis=-1)
            ga_i = ga_r.copy()
            gb_i = gb_r.copy()
            ga_i[~ov_r] = 128
            gb_i[~ov_r] = 128
            return dis_local.calc(ga_i, gb_i, None)

        init_ab: tuple[np.ndarray, np.ndarray] | None = None
        init_ba: tuple[np.ndarray, np.ndarray] | None = None
        if use_sift and bf_local is not None:
            def slice_kpts(pid: int, px: int, py: int):
                kp_p, des_p = s_kpts[pid], s_desc[pid]
                if des_p is None or len(kp_p) == 0:
                    return np.zeros((0, 2), np.float32), None
                lx = kp_p[:, 0] - (rx0 - px)
                ly = kp_p[:, 1] - (ry0 - py)
                in_r = (lx >= 0) & (lx < rw) & (ly >= 0) & (ly < rh)
                if not in_r.any():
                    return np.zeros((0, 2), np.float32), None
                idx_r = np.where(in_r)[0]
                yi = ly[idx_r].astype(int)
                xi = lx[idx_r].astype(int)
                keep_k = ov[yi, xi]
                if pw_roi is not None:
                    keep_k &= pw_roi[yi, 0] >= 0.15
                idx_r = idx_r[keep_k]
                if len(idx_r) == 0:
                    return np.zeros((0, 2), np.float32), None
                return np.stack([lx[idx_r], ly[idx_r]], axis=1), des_p[idx_r]

            kpa_r, da_r = slice_kpts(a_id, ax, ay)
            kpb_r, db_r = slice_kpts(b_id, bx, by)
            matched = _match_sift_inliers(kpa_r, da_r, kpb_r, db_r, max_shift, bf_local)
            if matched is not None:
                pa_m, pb_m = matched
                init_ab = _fit_tps_field(pa_m, pb_m - pa_m, rw, rh, max_shift)
                init_ba = _fit_tps_field(pb_m, pa_m - pb_m, rw, rh, max_shift)
                if pw_roi is not None:
                    if init_ab is not None:
                        init_ab = (init_ab[0] * pw_roi, init_ab[1] * pw_roi)
                    if init_ba is not None:
                        init_ba = (init_ba[0] * pw_roi, init_ba[1] * pw_roi)

        f_ab = run_flow(ga, gb, ov, init_ab)
        f_ba = run_flow(gb, ga, ov, init_ba)

        # 국소 저주파 게인 평탄화로 양지·음지 경계에서도 원색 일관성을 정확히 검증한다
        ia = s_bgrs[a_id][ry0 - ay:ry1 - ay, rx0 - ax:rx1 - ax]
        ib = s_bgrs[b_id][ry0 - by:ry1 - by, rx0 - bx:rx1 - bx]
        ov_f = ov.astype(np.float32)
        w_lf = np.maximum(cv2.GaussianBlur(ov_f, (0, 0), 28.0), 1e-4)[..., None]
        la = cv2.GaussianBlur(ia * ov_f[..., None], (0, 0), 28.0) / w_lf
        lb = cv2.GaussianBlur(ib * ov_f[..., None], (0, 0), 28.0) / w_lf
        g_loc = np.clip(la / np.maximum(lb, 10.0), 0.70, 1.45).astype(np.float32)
        ib_eq = np.clip(ib * g_loc, 0.0, 255.0)
        raw_before_p = cv2.GaussianBlur(np.abs(ia - ib_eq).mean(axis=2), (5, 5), 1.0)

        yy_r, xx_r = np.mgrid[0:rh, 0:rw].astype(np.float32)
        oa_f = ov_f if False else oa.astype(np.float32)
        ob_f = ob.astype(np.float32)

        def _eval_dir(g_src: np.ndarray, g_dst: np.ndarray,
                      i_src: np.ndarray, i_dst: np.ndarray,
                      o_dst_f: np.ndarray, f_fwd: np.ndarray, f_bwd: np.ndarray):
            fx_d = f_fwd[..., 0].astype(np.float32)
            fy_d = f_fwd[..., 1].astype(np.float32)
            mag_d = np.hypot(fx_d, fy_d)
            tx, ty = xx_r + fx_d, yy_r + fy_d
            in_end = cv2.remap(o_dst_f, tx, ty, cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=0.0) > 0.9
            bwx = cv2.remap(f_bwd[..., 0], tx, ty, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            bwy = cv2.remap(f_bwd[..., 1], tx, ty, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            fb_d = np.hypot(fx_d + bwx, fy_d + bwy)
            g_w = cv2.remap(g_dst, tx, ty, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            i_w = cv2.remap(i_dst, tx, ty, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            ea_p = cv2.GaussianBlur(np.abs(g_src.astype(np.float32) - g_w.astype(np.float32)), (5, 5), 1.0)
            ra_p = cv2.GaussianBlur(np.abs(i_src - i_w).mean(axis=2), (5, 5), 1.0)
            raw_ok_d = (
                (ra_p <= 24.0)
                & ((mag_d < 1.2)
                   | ((ra_p <= raw_before_p + 2.0)
                      & ((ra_p <= raw_before_p * 0.88 + 1.5) | (raw_before_p <= 12.0))))
            )
            good_d = (
                ov & in_end
                & (mag_d <= max_shift)
                & (fb_d <= np.maximum(3.0, 0.22 * mag_d))
                & (ea_p <= 26.0)
                & raw_ok_d
                & ((mag_d < 0.25)
                   | ((mag_d < 1.5) & (err_before_p >= 3.5)
                      & (err_before_p - ea_p >= 1.4) & (ea_p <= err_before_p * 0.78))
                   | ((err_before_p >= 4.5)
                      & (err_before_p - ea_p >= 2.2) & (ea_p <= err_before_p * 0.75)))
            )
            conf_d = (
                good_d.astype(np.float32)
                * np.exp(-0.5 * (fb_d / 3.2) ** 2)
                * np.exp(-0.5 * (ea_p / 16.0) ** 2)
                * np.exp(-0.5 * (ra_p / 14.0) ** 2)
            )
            if pw_roi is not None:
                conf_d *= pw_roi
            return fx_d, fy_d, mag_d, fb_d, good_d, conf_d

        fx_ab, fy_ab, mag_ab, fb_ab, good_ab, conf_ab = _eval_dir(ga, gb, ia, ib_eq, ob_f, f_ab, f_ba)
        fx_ba, fy_ba, _, _, good_ba, conf_ba = _eval_dir(gb, ga, ib_eq, ia, oa_f, f_ba, f_ab)
        if int(good_ab.sum()) + int(good_ba.sum()) < 24:
            return None

        sum_xa = np.zeros((rh, rw), np.float32)
        sum_ya = np.zeros((rh, rw), np.float32)
        sum_xb = np.zeros((rh, rw), np.float32)
        sum_yb = np.zeros((rh, rw), np.float32)
        sum_w = np.zeros((rh, rw), np.float32)

        def _deposit_dir(conf_d: np.ndarray, fx_d: np.ndarray, fy_d: np.ndarray, src_is_a: bool) -> None:
            ys_s, xs_s = np.where(conf_d > 0.03)
            if len(xs_s) == 0:
                return
            xs_f = xs_s.astype(np.float32)
            ys_f = ys_s.astype(np.float32)
            fxs = fx_d[ys_s, xs_s]
            fys = fy_d[ys_s, xs_s]
            cs = conf_d[ys_s, xs_s]
            s_self = np.full(len(xs_s), 0.5, np.float32)
            mx = xs_f + s_self * fxs
            my = ys_f + s_self * fys
            xm = np.clip(np.round(mx).astype(np.int32), 0, rw - 1)
            ym = np.clip(np.round(my).astype(np.int32), 0, rh - 1)
            in_b = (mx >= -0.49) & (mx <= rw - 0.51) & (my >= -0.49) & (my <= rh - 0.51)
            need = (~in_b) | (~ov[ym, xm])
            for cand_s in (0.25, 0.75, 0.10, 0.90, 0.0):
                if not need.any():
                    break
                mx_c = xs_f[need] + cand_s * fxs[need]
                my_c = ys_f[need] + cand_s * fys[need]
                xm_c = np.clip(np.round(mx_c).astype(np.int32), 0, rw - 1)
                ym_c = np.clip(np.round(my_c).astype(np.int32), 0, rh - 1)
                ok_c = ((mx_c >= -0.49) & (mx_c <= rw - 0.51)
                        & (my_c >= -0.49) & (my_c <= rh - 0.51) & ov[ym_c, xm_c])
                if ok_c.any():
                    idx_u = np.flatnonzero(need)[ok_c]
                    s_self[idx_u] = cand_s
                    xm[idx_u] = xm_c[ok_c]
                    ym[idx_u] = ym_c[ok_c]
                    need[idx_u] = False
            w = 0.5 * cs * strip_w[ym, xm]
            nz = w > 0.0
            if not nz.any():
                return
            w = w[nz]
            s_nz = s_self[nz]
            fx_nz = fxs[nz]
            fy_nz = fys[nz]
            flat = ym[nz].astype(np.int64) * rw + xm[nz].astype(np.int64)
            if src_is_a:
                dx_a, dy_a = -s_nz * fx_nz, -s_nz * fy_nz
                dx_b, dy_b = (1.0 - s_nz) * fx_nz, (1.0 - s_nz) * fy_nz
            else:
                dx_a, dy_a = (1.0 - s_nz) * fx_nz, (1.0 - s_nz) * fy_nz
                dx_b, dy_b = -s_nz * fx_nz, -s_nz * fy_nz
            sum_xa[:] += np.bincount(flat, weights=dx_a * w, minlength=rh * rw).reshape(rh, rw)
            sum_ya[:] += np.bincount(flat, weights=dy_a * w, minlength=rh * rw).reshape(rh, rw)
            sum_xb[:] += np.bincount(flat, weights=dx_b * w, minlength=rh * rw).reshape(rh, rw)
            sum_yb[:] += np.bincount(flat, weights=dy_b * w, minlength=rh * rw).reshape(rh, rw)
            sum_w[:] += np.bincount(flat, weights=w, minlength=rh * rw).reshape(rh, rw)

        _deposit_dir(conf_ab, fx_ab, fy_ab, True)
        _deposit_dir(conf_ba, fx_ba, fy_ba, False)

        c_s = cv2.GaussianBlur(sum_w, (5, 5), 0)
        active_m = (strip_w > 0.02) & (c_s > 0.02)
        xa_s = np.where(active_m, cv2.GaussianBlur(sum_xa, (5, 5), 0), 0.0).astype(np.float32)
        ya_s = np.where(active_m, cv2.GaussianBlur(sum_ya, (5, 5), 0), 0.0).astype(np.float32)
        xb_s = np.where(active_m, cv2.GaussianBlur(sum_xb, (5, 5), 0), 0.0).astype(np.float32)
        yb_s = np.where(active_m, cv2.GaussianBlur(sum_yb, (5, 5), 0), 0.0).astype(np.float32)
        w_strip = np.where(active_m, c_s, 0.0).astype(np.float32)

        # 평탄한 회색 바닥이 아니라 실제로 텍스처가 분명한 원경·건물 글씨 등만 0 변위 닻으로 고정한다
        lum_a = ia.mean(axis=2)
        lum_b = ib_eq.mean(axis=2)
        gxa = cv2.Sobel(lum_a, cv2.CV_32F, 1, 0, ksize=3)
        gya = cv2.Sobel(lum_a, cv2.CV_32F, 0, 1, ksize=3)
        gxb = cv2.Sobel(lum_b, cv2.CV_32F, 1, 0, ksize=3)
        gyb = cv2.Sobel(lum_b, cv2.CV_32F, 0, 1, ksize=3)
        tex_mag = cv2.GaussianBlur(np.maximum(np.hypot(gxa, gya), np.hypot(gxb, gyb)), (5, 5), 1.0)
        anchor_0 = np.where(
            (strip_w > 0.15) & ov & (c_s <= 0.02)
            & (tex_mag >= 10.0) & (err_before_p <= 6.0) & (raw_before_p <= 8.0)
            & (mag_ab <= 1.2) & (fb_ab <= 1.8),
            0.75 * strip_w, 0.0,
        ).astype(np.float32)
        if pw_roi is not None:
            anchor_0 = np.where((pw_roi < 0.05) & ov, 0.90, anchor_0).astype(np.float32)
        w_tot = w_strip + anchor_0
        return (a_id, b_id, ry0, ry1, rx0, rx1,
                xa_s, ya_s, xb_s, yb_s, w_tot, s_mask)

    pair_items = list(pairs_coords.items())
    if len(pair_items) > 1:
        pair_workers = min(len(pair_items), max(1, (os.cpu_count() or 4) - 1))
        with ThreadPoolExecutor(max_workers=pair_workers) as pool:
            pair_results = list(pool.map(_solve_pair, pair_items))
    else:
        pair_results = [_solve_pair(pair_items[0])]

    for res in pair_results:
        if res is None:
            continue
        a_id, b_id, ry0, ry1, rx0, rx1, xa, ya, xb, yb, w_tot, s_mask = res
        ax, ay = s_boxes[a_id][0], s_boxes[a_id][1]
        bx, by = s_boxes[b_id][0], s_boxes[b_id][1]
        acc_x[a_id][ry0 - ay:ry1 - ay, rx0 - ax:rx1 - ax] += xa
        acc_y[a_id][ry0 - ay:ry1 - ay, rx0 - ax:rx1 - ax] += ya
        acc_w[a_id][ry0 - ay:ry1 - ay, rx0 - ax:rx1 - ax] += w_tot
        seam_bin[a_id][ry0 - ay:ry1 - ay, rx0 - ax:rx1 - ax] |= s_mask

        acc_x[b_id][ry0 - by:ry1 - by, rx0 - bx:rx1 - bx] += xb
        acc_y[b_id][ry0 - by:ry1 - by, rx0 - bx:rx1 - bx] += yb
        acc_w[b_id][ry0 - by:ry1 - by, rx0 - bx:rx1 - bx] += w_tot
        seam_bin[b_id][ry0 - by:ry1 - by, rx0 - bx:rx1 - bx] |= s_mask

    out_fields: dict[int, tuple[np.ndarray, np.ndarray, float, np.ndarray]] = {}
    s_hi = max(8.0, band_px * 0.50)
    s_md = max(4.0, band_px * 0.14)
    s_lo = max(1.8, band_px * 0.04)
    for k, p in enumerate(patches):
        if not seam_bin[k].any() or float(acc_w[k].max()) < 1e-4:
            continue
        wb_hi = cv2.GaussianBlur(acc_w[k], (0, 0), s_hi)
        fx = cv2.GaussianBlur(acc_x[k], (0, 0), s_hi) / np.maximum(wb_hi, 1e-5)
        fy = cv2.GaussianBlur(acc_y[k], (0, 0), s_hi) / np.maximum(wb_hi, 1e-5)
        for sig, k_blend in ((s_md, 0.015), (s_lo, 0.012)):
            wb_s = cv2.GaussianBlur(acc_w[k], (0, 0), sig)
            fx_s = cv2.GaussianBlur(acc_x[k], (0, 0), sig) / np.maximum(wb_s, 1e-5)
            fy_s = cv2.GaussianBlur(acc_y[k], (0, 0), sig) / np.maximum(wb_s, 1e-5)
            alpha_s = np.clip(wb_s / (wb_s + k_blend), 0.0, 1.0)
            fx = alpha_s * fx_s + (1.0 - alpha_s) * fx
            fy = alpha_s * fy_s + (1.0 - alpha_s) * fy

        support = np.clip(wb_hi / 0.003, 0.0, 1.0)
        d_seam = cv2.distanceTransform((seam_bin[k] == 0).astype(np.uint8), cv2.DIST_L2, 3)
        decay = 0.5 * (1.0 + np.cos(np.pi * np.clip(d_seam / band_px, 0.0, 1.0)))
        fx *= decay * support
        fy *= decay * support

        if polar_row is not None:
            ay_p, ah_p = s_boxes[k][1], s_boxes[k][3]
            pw_patch = polar_row[np.clip(np.arange(ay_p, ay_p + ah_p), 0, sh - 1)][:, None]
            fx *= pw_patch
            fy *= pw_patch

        om_f = s_origs[k].astype(np.float32)
        fx, fy = _directional_pullback(om_f, fx, fy)
        fx, fy = _enforce_smooth_warp(fx, fy)

        if float(np.hypot(fx, fy).max()) / scale < 0.25:
            continue
        out_fields[p.image_id] = (fx, fy, scale, om_f)
    return out_fields


def _gate_nonregressing_warps(warps: dict[int, SeamWarp], patches: list[Patch],
                              orig_masks: list[np.ndarray],
                              canvas: tuple[int, int, int, int],
                              work_max_dim: int) -> dict[int, SeamWarp]:
    """최종 평활화된 워프가 이미 잘 맞은 원경 건물·문구·처마를 악화시키지 않게 걸러낸다."""
    if not warps or len(patches) < 2:
        return warps
    x0, y0, cw, ch = canvas
    gate_max = min(1600.0, max(float(work_max_dim) * 1.6, 800.0))
    scale = min(1.0, gate_max / max(cw, ch, 1))
    sw, sh = max(16, round(cw * scale)), max(16, round(ch * scale))

    owner = np.full((sh, sw), -1, np.int16)
    s_grays: list[np.ndarray] = []
    s_origs: list[np.ndarray] = []
    s_boxes: list[tuple[int, int, int, int]] = []
    s_fx: dict[int, np.ndarray] = {}
    s_fy: dict[int, np.ndarray] = {}
    id_to_k = {pt.image_id: k for k, pt in enumerate(patches)}

    for k, (pt, om) in enumerate(zip(patches, orig_masks)):
        ph, pw = pt.mask.shape[:2]
        nw, nh = max(1, round(pw * scale)), max(1, round(ph * scale))
        dx = int(round((pt.corner[0] - x0) * scale))
        dy = int(round((pt.corner[1] - y0) * scale))
        s_boxes.append((dx, dy, nw, nh))
        im_s = cv2.resize(pt.image, (nw, nh), interpolation=cv2.INTER_AREA)
        om_s = cv2.resize(om, (nw, nh), interpolation=cv2.INTER_NEAREST)
        g_raw = cv2.cvtColor(im_s, cv2.COLOR_BGR2GRAY)
        s_grays.append(_local_norm_gray(g_raw, om_s, sigma=14.0).astype(np.float32))
        s_origs.append(om_s > 0)
        sm = cv2.resize(pt.mask, (nw, nh), interpolation=cv2.INTER_NEAREST) > 0
        sx0, sy0 = max(0, -dx), max(0, -dy)
        dx0, dy0 = max(0, dx), max(0, dy)
        rw, rh = min(nw - sx0, sw - dx0), min(nh - sy0, sh - dy0)
        if rw > 0 and rh > 0:
            owner[dy0:dy0 + rh, dx0:dx0 + rw][sm[sy0:sy0 + rh, sx0:sx0 + rw]] = k
        sw_p = warps.get(pt.image_id)
        if sw_p is not None:
            s_fx[k] = cv2.resize(sw_p.dx, (nw, nh), interpolation=cv2.INTER_LINEAR) * scale
            s_fy[k] = cv2.resize(sw_p.dy, (nw, nh), interpolation=cv2.INTER_LINEAR) * scale

    pairs: dict[tuple[int, int], list[np.ndarray]] = {}
    for o1, o2 in ((owner[:, :-1], owner[:, 1:]), (owner[:-1, :], owner[1:, :])):
        ys, xs = np.where((o1 >= 0) & (o2 >= 0) & (o1 != o2))
        if len(ys) == 0:
            continue
        a_v, b_v = o1[ys, xs], o2[ys, xs]
        lo, hi = np.minimum(a_v, b_v), np.maximum(a_v, b_v)
        for pair in set(zip(lo.tolist(), hi.tolist())):
            m = (lo == pair[0]) & (hi == pair[1])
            if pair not in pairs:
                pairs[pair] = [ys[m], xs[m]]
            else:
                pairs[pair][0] = np.concatenate([pairs[pair][0], ys[m]])
                pairs[pair][1] = np.concatenate([pairs[pair][1], xs[m]])

    keep_maps = {k: np.ones((s_boxes[k][3], s_boxes[k][2]), np.float32) for k in s_fx}
    strip_rad = max(8, round(min(sw, sh) * 0.025))
    damp_sigma = max(12.0, strip_rad * 1.6)

    for (ka, kb), (ys, xs) in pairs.items():
        if ka not in s_fx and kb not in s_fx:
            continue
        ax, ay, aw, ah = s_boxes[ka]
        bx, by, bw, bh = s_boxes[kb]
        rx0 = max(ax, bx, int(xs.min()) - strip_rad * 2)
        ry0 = max(ay, by, int(ys.min()) - strip_rad * 2)
        rx1 = min(ax + aw, bx + bw, int(xs.max()) + strip_rad * 2 + 1)
        ry1 = min(ay + ah, by + bh, int(ys.max()) + strip_rad * 2 + 1)
        rw, rh = rx1 - rx0, ry1 - ry0
        if rw < 8 or rh < 8:
            continue
        ov = s_origs[ka][ry0 - ay:ry1 - ay, rx0 - ax:rx1 - ax] & s_origs[kb][ry0 - by:ry1 - by, rx0 - bx:rx1 - bx]
        if int(ov.sum()) < 32:
            continue

        ga = s_grays[ka][ry0 - ay:ry1 - ay, rx0 - ax:rx1 - ax]
        gb = s_grays[kb][ry0 - by:ry1 - by, rx0 - bx:rx1 - bx]
        yy_r, xx_r = np.mgrid[0:rh, 0:rw].astype(np.float32)
        if ka in s_fx:
            fxa = s_fx[ka][ry0 - ay:ry1 - ay, rx0 - ax:rx1 - ax]
            fya = s_fy[ka][ry0 - ay:ry1 - ay, rx0 - ax:rx1 - ax]
            ga_w = cv2.remap(ga, xx_r + fxa, yy_r + fya, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        else:
            fxa = fya = np.zeros((rh, rw), np.float32)
            ga_w = ga
        if kb in s_fx:
            fxb = s_fx[kb][ry0 - by:ry1 - by, rx0 - bx:rx1 - bx]
            fyb = s_fy[kb][ry0 - by:ry1 - by, rx0 - bx:rx1 - bx]
            gb_w = cv2.remap(gb, xx_r + fxb, yy_r + fyb, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        else:
            fxb = fyb = np.zeros((rh, rw), np.float32)
            gb_w = gb

        s_mask = np.zeros((rh, rw), np.uint8)
        ly, lx = ys - ry0, xs - rx0
        in_r = (ly >= 0) & (ly < rh) & (lx >= 0) & (lx < rw)
        s_mask[ly[in_r], lx[in_r]] = 1
        d_s = cv2.distanceTransform((s_mask == 0).astype(np.uint8), cv2.DIST_L2, 3)
        near_s = (d_s <= strip_rad) & ov

        e_bef = cv2.GaussianBlur(np.abs(ga - gb), (5, 5), 1.0)
        e_aft = cv2.GaussianBlur(np.abs(ga_w - gb_w), (5, 5), 1.0)
        rel_mag = np.hypot(fxa - fxb, fya - fyb)

        worse = near_s & (rel_mag >= 0.40) & (e_aft > e_bef + 2.5)
        if not worse.any():
            continue
        improved = near_s & (rel_mag >= 0.40) & (e_aft < e_bef - 2.5)
        bad_f = cv2.GaussianBlur(worse.astype(np.float32), (0, 0), damp_sigma)
        good_f = cv2.GaussianBlur(improved.astype(np.float32), (0, 0), damp_sigma)
        ratio = bad_f / np.maximum(bad_f + good_f, 1e-4)
        strength = np.clip(bad_f / 0.025, 0.0, 1.0) * np.clip((ratio - 0.30) / 0.35, 0.0, 1.0)
        keep_roi = 1.0 - strength
        if ka in keep_maps:
            keep_maps[ka][ry0 - ay:ry1 - ay, rx0 - ax:rx1 - ax] = np.minimum(
                keep_maps[ka][ry0 - ay:ry1 - ay, rx0 - ax:rx1 - ax], keep_roi)
        if kb in keep_maps:
            keep_maps[kb][ry0 - by:ry1 - by, rx0 - bx:rx1 - bx] = np.minimum(
                keep_maps[kb][ry0 - by:ry1 - by, rx0 - bx:rx1 - bx], keep_roi)

    out: dict[int, SeamWarp] = {}
    for pt in patches:
        pid = pt.image_id
        sw_p = warps.get(pid)
        if sw_p is None:
            continue
        k = id_to_k[pid]
        km = keep_maps.get(k)
        if km is not None and float(km.min()) < 0.99:
            km_up = cv2.resize(km, (sw_p.dx.shape[1], sw_p.dx.shape[0]), interpolation=cv2.INTER_LINEAR)
            dx_n = (sw_p.dx * km_up).astype(np.float32)
            dy_n = (sw_p.dy * km_up).astype(np.float32)
            dx_n, dy_n = _enforce_smooth_warp(dx_n, dy_n)
            if float(np.hypot(dx_n, dy_n).max()) >= 0.25:
                out[pid] = SeamWarp(dx=dx_n, dy=dy_n, corner=sw_p.corner, ref_size=sw_p.ref_size)
        else:
            out[pid] = sw_p
    return out


def compute_seam_warps(patches: list[Patch], orig_masks: list[np.ndarray],
                       canvas: tuple[int, int, int, int],
                       wrap_width: int = 0, work_max_dim: int = 720,
                       max_shift_frac: float = 0.11,
                       band_frac: float = 0.22,
                       equirect_lat_spec: tuple[float, float] | None = None,
                       two_pass: bool = True) -> dict[int, SeamWarp]:
    """이음선을 사이에 둔 두 사진의 국소 시차 어긋남을 하이브리드 광학 흐름으로 맞춘다.

    1단계에서 SIFT-TPS + 국소정규화 DIS 로 근경 바닥의 큰 시차까지 붙인 뒤,
    two_pass 이고 1단계 변위가 큰 경우에만 2단계 잔차 DIS 로 남은 어긋남을 메운다.
    """
    if len(patches) < 2 or len(orig_masks) != len(patches):
        return {}
    x0, y0, cw, ch = canvas
    if cw < 16 or ch < 16:
        return {}

    f1 = _compute_warp_pass(patches, orig_masks, canvas, use_sift=True,
                            work_max_dim=work_max_dim,
                            max_shift_frac=max_shift_frac,
                            band_frac=band_frac,
                            equirect_lat_spec=equirect_lat_spec)
    if not f1:
        return {}

    max_d1 = max(float(np.hypot(fx, fy).max()) / sc for fx, fy, sc, _ in f1.values())
    f2: dict[int, tuple[np.ndarray, np.ndarray, float, np.ndarray]] = {}
    if two_pass and max_d1 >= 2.5:
        p_tmp: list[Patch] = []
        for p, om in zip(patches, orig_masks):
            im = p.image
            if p.image_id in f1:
                fx1, fy1, sc1, _ = f1[p.image_id]
                sw1 = SeamWarp(
                    dx=(fx1 / sc1).astype(np.float32),
                    dy=(fy1 / sc1).astype(np.float32),
                    corner=p.corner,
                    ref_size=(p.image.shape[1], p.image.shape[0]),
                )
                im = apply_seam_warp(im, om, p.corner, sw1)
            p_tmp.append(Patch(p.image_id, im, p.mask, p.corner))

        f2 = _compute_warp_pass(p_tmp, orig_masks, canvas, use_sift=False,
                                work_max_dim=work_max_dim,
                                max_shift_frac=0.045, band_frac=0.14,
                                equirect_lat_spec=equirect_lat_spec)

    warps: dict[int, SeamWarp] = {}
    for p in patches:
        pid = p.image_id
        if pid not in f1 and pid not in f2:
            continue
        if pid in f1 and pid in f2:
            fx1, fy1, sc, om_f = f1[pid]
            fx2, fy2, _, _ = f2[pid]
            if fx2.shape != fx1.shape:
                fx2 = cv2.resize(fx2, (fx1.shape[1], fx1.shape[0]), interpolation=cv2.INTER_LINEAR)
                fy2 = cv2.resize(fy2, (fy1.shape[1], fy1.shape[0]), interpolation=cv2.INTER_LINEAR)
            yy, xx = np.mgrid[0:fx1.shape[0], 0:fx1.shape[1]].astype(np.float32)
            fx = cv2.remap(fx1, xx + fx2, yy + fy2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) + fx2
            fy = cv2.remap(fy1, xx + fx2, yy + fy2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) + fy2
            fx, fy = _directional_pullback(om_f, fx, fy)
        elif pid in f1:
            fx, fy, sc, _ = f1[pid]
        else:
            fx, fy, sc, _ = f2[pid]

        if equirect_lat_spec is not None:
            p_rows = _polar_weights_1d(fx.shape[0], p.corner[1], p.image.shape[0], equirect_lat_spec)
            if p_rows is not None:
                fx *= p_rows[:, None]
                fy *= p_rows[:, None]

        fx, fy = _enforce_smooth_warp(fx, fy)

        fx_ref = (fx / sc).astype(np.float32)
        fy_ref = (fy / sc).astype(np.float32)
        if float(np.hypot(fx_ref, fy_ref).max()) < 0.25:
            continue
        ph, pw = p.image.shape[:2]
        warps[pid] = SeamWarp(
            dx=fx_ref,
            dy=fy_ref,
            corner=p.corner,
            ref_size=(pw, ph),
        )
    return _gate_nonregressing_warps(warps, patches, orig_masks, canvas, work_max_dim)


def apply_seam_warp(img: np.ndarray, orig_mask: np.ndarray,
                    corner: tuple[int, int], sw: SeamWarp,
                    coord_scale: float = 1.0, interp: int = cv2.INTER_LINEAR,
                    max_disp_px: float = 0.0) -> np.ndarray:
    """계산된 시차 보정 변위 필드를 미리보기 패치 또는 최종 타일 조각에 적용한다."""
    h, w = img.shape[:2]
    if h < 1 or w < 1 or coord_scale <= 1e-9:
        return img
    sw_h, sw_w = sw.dx.shape[:2]
    ref_w, ref_h = sw.ref_size
    if sw_w < 1 or sw_h < 1 or ref_w < 1 or ref_h < 1:
        return img

    sx = (sw_w / ref_w) * coord_scale
    sy = (sw_h / ref_h) * coord_scale
    tx0 = (corner[0] * coord_scale - sw.corner[0]) * (sw_w / ref_w)
    ty0 = (corner[1] * coord_scale - sw.corner[1]) * (sw_h / ref_h)
    M_inv = np.array([[sx, 0.0, tx0], [0.0, sy, ty0]], np.float32)
    flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP

    dx_t = cv2.warpAffine(sw.dx, M_inv, (w, h), flags=flags,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0.0) / coord_scale
    dy_t = cv2.warpAffine(sw.dy, M_inv, (w, h), flags=flags,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0.0) / coord_scale

    mag = np.hypot(dx_t, dy_t)
    if max_disp_px > 0.0:
        over = mag > max_disp_px
        if over.any():
            scale_clamp = max_disp_px / np.maximum(mag[over], 1e-6)
            dx_t[over] *= scale_clamp
            dy_t[over] *= scale_clamp
            mag = np.hypot(dx_t, dy_t)

    max_m = float(mag.max())
    if max_m < 0.2:
        return img

    x_idx = np.arange(w, dtype=np.float32)
    y_idx = np.arange(h, dtype=np.float32)
    has_hole = orig_mask.size == h * w and not orig_mask.all()
    b = min(max(1, int(np.ceil(max_m)) + 1), min(h, w))
    oob = (float((dx_t[:, :b] + x_idx[:b][None, :]).min()) < 0.0
           or float((dx_t[:, w - b:] + x_idx[w - b:][None, :]).max()) > w - 1.0
           or float((dy_t[:b, :] + y_idx[:b][:, None]).min()) < 0.0
           or float((dy_t[h - b:, :] + y_idx[h - b:][:, None]).max()) > h - 1.0)
    if has_hole or oob:
        if max(h, w) > 400:
            ps = 360.0 / max(h, w)
            sw_p, sh_p = max(8, round(w * ps)), max(8, round(h * ps))
            if orig_mask.size == h * w:
                valid_s = cv2.resize(orig_mask, (sw_p, sh_p), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            else:
                valid_s = np.ones((sh_p, sw_p), np.float32)
            dx_s = cv2.resize(dx_t, (sw_p, sh_p), interpolation=cv2.INTER_LINEAR) * (sw_p / float(w))
            dy_s = cv2.resize(dy_t, (sw_p, sh_p), interpolation=cv2.INTER_LINEAR) * (sh_p / float(h))
            scale_s = _directional_pullback_scale(valid_s, dx_s, dy_s)
            if float(scale_s.min()) < 0.999:
                scale_full = cv2.resize(scale_s, (w, h), interpolation=cv2.INTER_LINEAR)
                dx_t *= scale_full
                dy_t *= scale_full
        else:
            valid_f = ((orig_mask > 0).astype(np.float32) if orig_mask.size == h * w
                       else np.ones((h, w), np.float32))
            dx_t, dy_t = _directional_pullback(valid_f, dx_t, dy_t)

    dx_t += x_idx[None, :]
    dy_t += y_idx[:, None]
    if max(h, w) > 400 and (has_hole or oob):
        np.clip(dx_t, 0.0, float(w - 1), out=dx_t)
        np.clip(dy_t, 0.0, float(h - 1), out=dy_t)

    return cv2.remap(img, dx_t, dy_t, interp, borderMode=cv2.BORDER_REPLICATE)


# OpenCV 5 의 Python 바인딩에서 VoronoiSeamFinder 와 NoSeamFinder 는 find()
# 호출 시 널 포인터를 건드려 프로세스째 죽는다(SIGSEGV). 세그폴트는 예외로
# 잡을 수 없으므로 아예 부르지 않는 것 말고는 막을 방법이 없다.
SAFE_SEAM_FINDERS = {"distance", "dp_color_grad", "graphcut", "none"}


def _make_finder(method: str):
    try:
        if method == "graphcut":
            return cv2.detail_GraphCutSeamFinder("COST_COLOR_GRAD")
        if method == "none":
            return None               # 마스크를 그대로 둔다 (NoSeamFinder 호출 금지)
        return cv2.detail_DpSeamFinder("COLOR_GRAD")
    except cv2.error:
        return None


# ---------------------------------------------------------------- 블렌딩

def _extrapolate_edges(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """MultiBandBlender 의 치명적 단점인 검은 후광(Dark Halo) 번짐을 막기 위해,
    마스크 바깥쪽의 검은 허공을 가장자리 색상으로 부드럽게 채워 넣는다."""
    if mask.all():
        return img

    # 경계가 뭉개지지 않도록 최대 220px 축소판에서 최근접 마스크를 유지하며 인페인팅한다.
    h, w = img.shape[:2]
    scale = min(0.20, 220.0 / max(1, max(h, w)))
    sh, sw = max(2, int(round(h * scale))), max(2, int(round(w * scale)))

    small_img = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
    small_mask = cv2.resize(mask, (sw, sh), interpolation=cv2.INTER_NEAREST) > 0
    if not small_mask.any():
        small_mask = cv2.resize(mask, (sw, sh), interpolation=cv2.INTER_AREA) > 0
    if not small_mask.any():
        return img

    inpaint_mask = (~small_mask).astype(np.uint8) * 255
    if not inpaint_mask.any():
        return img

    small_img[~small_mask] = 0
    inpainted = cv2.inpaint(small_img, inpaint_mask, 3, cv2.INPAINT_TELEA)
    inpainted_full = cv2.resize(inpainted, (w, h), interpolation=cv2.INTER_LINEAR)

    out = img.copy()
    out[mask == 0] = inpainted_full[mask == 0]
    return out


def _ghost_safe_ext_masks(usable_pairs: list[tuple[Patch, np.ndarray | None]],
                          canvas: tuple[int, int, int, int]) -> list[np.ndarray]:
    """이음선 바깥 원본 영역(om & ~p.mask) 중 다른 사진과 구조적으로 어긋난 고스트 구간은
    제외해 멀티밴드 중·고주파 번짐을 막고, 실제로 잘 맞은 인접 객체만 외삽에 보존한다."""
    x0, y0, cw, ch = canvas
    scale = min(1.0, 768.0 / max(1, max(cw, ch)))
    sw, sh = max(4, round(cw * scale)), max(4, round(ch * scale))
    comp_s = np.zeros((sh, sw, 3), np.uint8)
    cov_s = np.zeros((sh, sw), bool)

    shrunk_patches: list[tuple[np.ndarray, np.ndarray, tuple[int, int, int, int]]] = []
    for p, _ in usable_pairs:
        ph, pw = p.mask.shape[:2]
        nw, nh = max(1, round(pw * scale)), max(1, round(ph * scale))
        dx = int(round((p.corner[0] - x0) * scale))
        dy = int(round((p.corner[1] - y0) * scale))
        im_s = cv2.resize(p.image, (nw, nh), interpolation=cv2.INTER_AREA)
        if im_s.ndim == 2:
            im_s = cv2.cvtColor(im_s, cv2.COLOR_GRAY2BGR)
        pm_s = cv2.resize(p.mask, (nw, nh), interpolation=cv2.INTER_NEAREST) > 0
        shrunk_patches.append((im_s, pm_s, (dx, dy, nw, nh)))

        sx0, sy0 = max(0, -dx), max(0, -dy)
        dx0, dy0 = max(0, dx), max(0, dy)
        rw = min(nw - sx0, sw - dx0)
        rh = min(nh - sy0, sh - dy0)
        if rw > 0 and rh > 0:
            m = pm_s[sy0:sy0 + rh, sx0:sx0 + rw]
            if m.any():
                comp_s[dy0:dy0 + rh, dx0:dx0 + rw][m] = im_s[sy0:sy0 + rh, sx0:sx0 + rw][m]
                cov_s[dy0:dy0 + rh, dx0:dx0 + rw][m] = True

    kern3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    out_masks: list[np.ndarray] = []
    for (p, om), (im_s, pm_s, (dx, dy, nw, nh)) in zip(usable_pairs, shrunk_patches):
        if om is None or om.shape != p.mask.shape:
            out_masks.append(p.mask)
            continue
        sx0, sy0 = max(0, -dx), max(0, -dy)
        dx0, dy0 = max(0, dx), max(0, dy)
        rw = min(nw - sx0, sw - dx0)
        rh = min(nh - sy0, sh - dy0)
        if rw <= 0 or rh <= 0:
            out_masks.append(om)
            continue

        om_s = cv2.resize(om, (nw, nh), interpolation=cv2.INTER_NEAREST) > 0
        ov_sub = om_s[sy0:sy0 + rh, sx0:sx0 + rw] & cov_s[dy0:dy0 + rh, dx0:dx0 + rw]
        outside_sub = ov_sub & (~pm_s[sy0:sy0 + rh, sx0:sx0 + rw])
        if not outside_sub.any():
            out_masks.append(om)
            continue

        im_sub = im_s[sy0:sy0 + rh, sx0:sx0 + rw].astype(np.float32)
        comp_sub = comp_s[dy0:dy0 + rh, dx0:dx0 + rw].astype(np.float32)
        diff_sub = im_sub - comp_sub
        ov_f = ov_sub.astype(np.float32)
        w_lf = np.maximum(cv2.GaussianBlur(ov_f, (0, 0), 20.0), 1e-4)[..., None]
        lf_diff = cv2.GaussianBlur(diff_sub * ov_f[..., None], (0, 0), 20.0) / w_lf
        struct_diff = np.abs(diff_sub - lf_diff).mean(axis=2)
        abs_diff = np.abs(diff_sub).mean(axis=2)
        ghost_sub = outside_sub & ((struct_diff > 12.0) | (abs_diff > 32.0))
        if not ghost_sub.any():
            out_masks.append(om)
            continue

        ghost_s = np.zeros((nh, nw), np.uint8)
        ghost_s[sy0:sy0 + rh, sx0:sx0 + rw][ghost_sub] = 255
        ghost_s = cv2.dilate(ghost_s, kern3)
        ghost_full = cv2.resize(ghost_s, (p.mask.shape[1], p.mask.shape[0]),
                                interpolation=cv2.INTER_LINEAR) > 80
        safe_mask = ((p.mask > 0) | ((om > 0) & (~ghost_full))).astype(np.uint8) * 255
        out_masks.append(safe_mask)
    return out_masks


def blend(patches: list[Patch], canvas: tuple[int, int, int, int],
          mode: str = "multiband", num_bands: int = 5,
          feather_sharpness: float = 0.02,
          orig_masks: list[np.ndarray] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """패치들을 하나의 캔버스로 합친다. (BGR uint8, 마스크) 를 돌려준다."""
    x0, y0, cw, ch = canvas
    has_orig = orig_masks is not None and len(orig_masks) == len(patches)
    usable_pairs = [
        (p, orig_masks[k] if has_orig else None)
        for k, p in enumerate(patches)
        if p.mask.size and p.mask.any()
    ]
    if not usable_pairs or cw < 1 or ch < 1:
        return np.zeros((max(1, ch), max(1, cw), 3), np.uint8), np.zeros((max(1, ch), max(1, cw)), np.uint8)

    if mode == "none" or len(usable_pairs) == 1:
        out = np.zeros((ch, cw, 3), np.uint8)
        acc = np.zeros((ch, cw), np.uint8)
        for p, _ in usable_pairs:
            _paste(out, acc, p, x0, y0)
        return out, acc

    try:
        if mode == "feather":
            blender = cv2.detail_FeatherBlender()
            blender.setSharpness(feather_sharpness)
        else:
            blender = cv2.detail_MultiBandBlender()
            # 대역 수가 너무 많으면 느리고, 작은 타일에서는 피라미드 크기가 모자란다
            auto = int(np.clip(np.log2(max(cw, ch)) - 4, 1, 7))
            max_bands = max(1, int(np.log2(max(2, min(cw, ch)))) - 1)
            want = num_bands if num_bands > 0 else auto
            blender.setNumBands(min(want, max_bands))

        ext_masks = (_ghost_safe_ext_masks(usable_pairs, canvas)
                     if (mode == "multiband" and has_orig and len(usable_pairs) > 1)
                     else None)

        blender.prepare((x0, y0, cw, ch))
        for idx, (p, om) in enumerate(usable_pairs):
            if mode == "multiband":
                if ext_masks is not None:
                    ext_mask = ext_masks[idx]
                else:
                    ext_mask = om if (om is not None and om.shape == p.mask.shape) else p.mask
                feed_img = _extrapolate_edges(p.image, ext_mask)
            else:
                feed_img = p.image
            blender.feed(feed_img.astype(np.int16), p.mask, p.corner)

        result, result_mask = blender.blend(None, None)
        result = np.clip(np.asarray(result), 0, 255).astype(np.uint8)
        return result, np.asarray(result_mask)
    except cv2.error:
        out = np.zeros((ch, cw, 3), np.uint8)
        acc = np.zeros((ch, cw), np.uint8)
        for p, _ in usable_pairs:
            _paste(out, acc, p, x0, y0)
        return out, acc


def _paste(dst: np.ndarray, acc: np.ndarray, p: Patch, x0: int, y0: int) -> None:
    ph, pw = p.mask.shape[:2]
    dx, dy = p.corner[0] - x0, p.corner[1] - y0
    sx0, sy0 = max(0, -dx), max(0, -dy)
    dx0, dy0 = max(0, dx), max(0, dy)
    w = min(pw - sx0, dst.shape[1] - dx0)
    h = min(ph - sy0, dst.shape[0] - dy0)
    if w <= 0 or h <= 0:
        return
    m = p.mask[sy0:sy0 + h, sx0:sx0 + w] > 0
    dst[dy0:dy0 + h, dx0:dx0 + w][m] = p.image[sy0:sy0 + h, sx0:sx0 + w][m]
    acc[dy0:dy0 + h, dx0:dx0 + w][m] = 255
