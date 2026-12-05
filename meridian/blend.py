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
from scipy import sparse
from scipy.interpolate import RBFInterpolator
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree


@dataclass
class Patch:
    """캔버스 위에 놓인 워핑 결과 한 장."""

    image_id: int
    image: np.ndarray                 # BGR uint8
    mask: np.ndarray                  # 0/255 uint8
    corner: tuple[int, int]           # 캔버스 기준 (x, y)
    # 사진 안쪽 깊이 점수(uint16, mask 와 같은 크기). 원본 사진 좌표에서 잰 값이라 투영과
    # 해상도에 상관없다. 있으면 distance_partition 이 캔버스 화소 거리 대신 쓴다.
    score: np.ndarray | None = None
    # 극지방 표시(uint8 0/255, mask 와 같은 크기). 워핑 때 월드 광선의 |위도|가 문턱 이상인 화소를 적어 둔다
    # (warp.warp_image 의 return_polar). 투영과 해상도에 상관없이 같은 장소를 가리키므로, 어두운 물체의
    # 통째 소유(_one_sided_dark_objects)를 천정·천저 둘레로 한정할 때 쓴다. 없으면 한정하지 않는다.
    polar: np.ndarray | None = None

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
    # (색, 마스크, 모서리, 배율, 극지방 표시 또는 None)
    small: list[tuple[np.ndarray, np.ndarray, tuple[int, int], float, np.ndarray | None]] = []
    for p in patches:
        h, w = p.mask.shape[:2]
        pol = p.polar
        if s < 1.0:
            size = (max(1, round(w * s)), max(1, round(h * s)))
            img = cv2.resize(p.image, size, interpolation=cv2.INTER_AREA)
            msk = cv2.resize(p.mask, size, interpolation=cv2.INTER_NEAREST)
            if pol is not None:
                pol = cv2.resize(pol, size, interpolation=cv2.INTER_NEAREST)
        else:
            img, msk = p.image, p.mask
        small.append((img.astype(np.float64) / 255.0, msk > 0, p.corner, s,
                      pol > 0 if pol is not None else None))

    sums = np.zeros((n, n, 3))        # sums[i][j] = 겹침에서 i 의 평균 밝기
    counts = np.zeros((n, n))
    for i in range(n):
        ia, ma, (ax, ay), sa, _ = small[i]
        ha_i, wa_i = ma.shape
        ax_s, ay_s = ax * sa, ay * sa
        for j in range(i + 1, n):
            # 바운딩 박스로 빠르게 걸러 겹치지 않는 쌍은 건너뛴다
            ib, mb, (bx, by), sb, _ = small[j]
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
    ia, ma, (ax, ay), sa, pza = a
    ib, mb, (bx, by), sb, pzb = b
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
    sub_a = ia[ays:ays + h, axs:axs + w]
    sub_b = ib[bys:bys + h, bxs:bxs + w]
    keep = both
    # 한쪽에서만 어두운 큰 물체(삼각대 밑 레일 등)는 노출 차이가 아니라 서로 다른 피사체다. 평균에 넣으면 그
    # 사진이 어둡다고 읽혀 게인이 크게 올라가고, 그 사진이 가진 주변 바닥이 환하게 뜬다. 이음선 소유권과 같은
    # 판정(_one_sided_dark_objects)으로 겹침에서 그 물체를 뺀다. 소유권과 같은 곳에서만 빼도록 극지방 표시가
    # 있으면 극지방 안의 어두운 화소만 본다. 밤 장면이나 역광처럼 노출 차이로 어두운 지평선 쪽까지 물체로
    # 보면 게인 풀이에서 그 영역이 통째로 빠진다. 어두운 화소가 없을 때는 비싼 판정을 건너뛴다.
    # 최소 크기만은 소유권과 일부러 다르다. 소유권은 사진이 덮은 넓이의 비율이라 작은 삼각대 다리나 행인을 그냥
    # 두지만, 여기서는 겹침 넓이의 비율이다. 평균이 틀어지는 정도가 그 물체가 겹침에서 차지하는 몫에 비례해서,
    # 겹침이 좁으면 사진 전체로는 작은 물체도 평균을 크게 끌기 때문이다(사진 기준으로 맞춰 재 보니 비네팅과
    # 자동 노출을 켠 측정에서 라이브 원판과 최종 출력의 평균 차이가 오히려 늘었다).
    thr = DARK_OBJ_V / 255.0
    sub_pa = pza[ays:ays + h, axs:axs + w] if pza is not None else None
    sub_pb = pzb[bys:bys + h, bxs:bxs + w] if pzb is not None else None
    dark_a = (sub_a.max(axis=2) < thr) & both
    dark_b = (sub_b.max(axis=2) < thr) & both
    if sub_pa is not None:
        dark_a &= sub_pa
    if sub_pb is not None:
        dark_b &= sub_pb
    if dark_a.any() or dark_b.any():
        full = both.astype(np.uint8) * 255
        pair = [Patch(0, np.clip(sub_a * 255.0, 0, 255).astype(np.uint8), full, (0, 0),
                      polar=sub_pa.astype(np.uint8) * 255 if sub_pa is not None else None),
                Patch(1, np.clip(sub_b * 255.0, 0, 255).astype(np.uint8), full, (0, 0),
                      polar=sub_pb.astype(np.uint8) * 255 if sub_pb is not None else None)]
        for obj in _one_sided_dark_objects(pair, [(0, 0, w, h)] * 2, [full, full], h, w):
            if obj is not None:
                keep = keep & ~obj
    npx = int(keep.sum())
    if npx == 0:
        return None
    return sub_a[keep].mean(axis=0), sub_b[keep].mean(axis=0), npx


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

def _grow_owners_into_gaps(owner: np.ndarray, patches: list[Patch],
                           fallback_masks: list[np.ndarray],
                           canvas: tuple[int, int, int, int], steps: int = 6) -> None:
    """소유자 없는 화소(틈)를 맞닿은 이웃 소유자 쪽으로 번지게 채운다. owner 를 제자리에서 고친다.

    틈은 맞닿은 두 경계가 서로 다른 격자에서 반올림되어 한두 화소 폭으로 생긴다. 점수 동률로 아무 사진에나
    주면 한 화소 두께의 엉뚱한 소유 띠가 멀티밴드에서 밝은 실선이 되므로, 틈은 가장 가까운 이웃에게 준다.
    그 사진의 원래 유효 영역 안에서만 번진다.
    """
    x0, y0, _, _ = canvas
    kern = np.ones((3, 3), np.uint8)
    for _ in range(steps):
        grown = cv2.dilate(owner, kern)             # 3x3 이웃 가운데 가장 큰 번호
        ys, xs = np.nonzero((owner < 0) & (grown >= 0))
        if len(ys) == 0:
            return
        labs = grown[ys, xs]
        changed = False
        for k in np.unique(labs):
            sel = labs == k
            fm = fallback_masks[int(k)]
            py = ys[sel] - (patches[int(k)].corner[1] - y0)
            px = xs[sel] - (patches[int(k)].corner[0] - x0)
            inb = (py >= 0) & (py < fm.shape[0]) & (px >= 0) & (px < fm.shape[1])
            ok = np.zeros(len(py), bool)
            ok[inb] = fm[py[inb], px[inb]] > 0
            if ok.any():
                owner[ys[sel][ok], xs[sel][ok]] = k
                changed = True
        if not changed:
            return


def _assign_clean_owners(patches: list[Patch], score_maps: list[np.ndarray],
                         canvas: tuple[int, int, int, int],
                         wrap_width: int = 0,
                         fallback_masks: list[np.ndarray] | None = None) -> None:
    """확대된 이음선/거리 점수를 전체 캔버스에서 단일 소유자(서로소)로 분할한다.

    패치마다 마스크를 부풀려 겹쳐 두면 MultiBandBlender 가 고주파 대역까지
    50:50 으로 섞어 시차 구간에 6~10px 이중 잔상(고스트 띠)이 남는다.
    반대로 단순 이진화하면 경계에 한두 픽셀 빈틈이 생겨 검은 실선이 뜬다.
    모든 유효 픽셀을 점수 최고 패치에 배타적으로 배정하면 빈틈도 고스트 띠도
    함께 사라지며, 360도 덧댐 구간도 좌우 동일 소유자로 일관되게 맞물린다.

    fallback_masks(패치마다의 원래 유효 영역)를 주면, 현재 마스크 어디에도 안 든 화소(회랑이 서로 겹치지
    않고 맞닿은 경계에서 작업 해상도 반올림 탓에 생기는 한두 화소 틈)도 맞닿은 이웃 소유자에게 준다.
    이웃으로 닿지 않는 나머지만 점수가 높은 쪽에 준다.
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

    if fallback_masks is not None and len(fallback_masks) == len(patches):
        left = owner < 0
        if left.any():
            _grow_owners_into_gaps(owner, patches, fallback_masks, canvas)
            left = owner < 0
        if left.any():
            score2 = np.full((ch, cw), -1, np.int16)
            for k, (p, up) in enumerate(zip(patches, score_maps)):
                ph, pw = p.mask.shape[:2]
                dx, dy = p.corner[0] - x0, p.corner[1] - y0
                sx0, sy0 = max(0, -dx), max(0, -dy)
                dx0, dy0 = max(0, dx), max(0, dy)
                rw = min(pw - sx0, cw - dx0)
                rh = min(ph - sy0, ch - dy0)
                if rw <= 0 or rh <= 0:
                    continue
                valid = ((fallback_masks[k][sy0:sy0 + rh, sx0:sx0 + rw] > 0)
                         & left[dy0:dy0 + rh, dx0:dx0 + rw])
                u_sub = up[sy0:sy0 + rh, sx0:sx0 + rw].astype(np.int16)
                win = valid & (u_sub > score2[dy0:dy0 + rh, dx0:dx0 + rw])
                score2[dy0:dy0 + rh, dx0:dx0 + rw][win] = u_sub[win]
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
            ok_mask = fallback_masks[k] if fallback_masks is not None and len(fallback_masks) == len(patches) else p.mask
            keep = (owner[dy0:dy0 + rh, dx0:dx0 + rw] == k) & (ok_mask[sy0:sy0 + rh, sx0:sx0 + rw] > 0)
            nm[sy0:sy0 + rh, sx0:sx0 + rw] = keep.astype(np.uint8) * 255
        p.mask = nm


# 한 사진에서만 어두운 큰 물체(삼각대 밑 슬라이더 레일처럼 실제로 찍힌 피사체)는 통째로 그 사진이 갖는다.
# 이웃 사진은 시차 때문에 그 자리의 바닥을 보여 주므로, 이음선이 어두운 덩어리 가운데를 지나면 레일이
# 임의의 선으로 잘리고 그 경계가 멀티밴드에서 계단 모양 단단한 모서리로 남는다. 물체를 통째로 한 사진에
# 주면 이음선은 물체의 실제 가장자리나 그 바깥 바닥을 따라간다. 칠하거나 메우는 것이 아니라 소유자만 정한다.
# 삼각대 레일은 천저 둘레에만 있으므로 극지방(Patch.polar, |위도| >= 45도)의 화소만 본다. 캔버스 전체로
# 보면 밤 장면이나 역광처럼 사진마다 노출이 크게 달라 한쪽만 어두운 지평선 쪽이 '물체'로 읽혀, 이음선이
# 그 영역을 통째로 한 사진에 몰아주기 때문이다.
DARK_OBJ_V = 40            # 이보다 어두우면(채널 최댓값, 8비트) 어두운 화소
DARK_OBJ_GAP = 60          # 겹친 다른 사진이 이만큼 이상 밝으면 '한쪽만' 어두운 것
DARK_OBJ_MIN_FRAC = 0.02   # 그 사진이 덮은 넓이 대비 최소 크기. 이보다 작은 삼각대 다리·행인은 그냥 둔다
DARK_OBJ_REACH = 0.075     # 덩어리와 이만큼(덩어리 한 변 길이 대비)까지 떨어진 어두운 조각은 같은 물체로 본다


def _one_sided_dark_objects(patches: list[Patch], boxes: list[tuple[int, int, int, int]],
                            fulls: list[np.ndarray | None], sh: int, sw: int
                            ) -> list[np.ndarray | None]:
    """사진마다 '그 사진에서만 어두운 큰 덩어리'(작업 해상도 캔버스 크기 bool)를 구한다. 없으면 None.

    min(Va, Vb) < DARK_OBJ_V 이고 |Va - Vb| > DARK_OBJ_GAP 인 화소 가운데 어두운 쪽이 이 사진인 곳이다.
    가는 흰 선이나 나사 같은 밝은 구멍은 메워서 덩어리 하나로 보고, 가장자리의 반그림자까지 조금 부풀린다.

    Patch.polar 가 있는 사진은 극지방 화소만 어두운 화소로 센다(없으면 전체). 같은 장소는 같은 광선이라
    미리보기·라이브 원판·극 원판·최종 가이드 어디서 불러도 같은 곳이 후보가 된다.
    덩어리의 최소 넓이는 넘겨 받은 영역에서 그 사진이 덮은 넓이의 DARK_OBJ_MIN_FRAC 이다.
    """
    top1 = np.full((sh, sw), -1, np.int16)      # 화소마다 가장 밝은 값, 그 사진, 두 번째로 밝은 값
    top2 = np.full((sh, sw), -1, np.int16)
    arg1 = np.full((sh, sw), -1, np.int16)
    vmaps: list[np.ndarray | None] = []
    polars: list[np.ndarray | None] = []        # 사진마다 극지방 화소(bool). None 이면 한정하지 않는다
    for k, p in enumerate(patches):
        if fulls[k] is None:
            vmaps.append(None)
            polars.append(None)
            continue
        dx, dy, nw, nh = boxes[k]
        v_small = cv2.resize(p.image, (nw, nh), interpolation=cv2.INTER_AREA).max(axis=2)
        v = np.full((sh, sw), -1, np.int16)
        sx0, sy0 = max(0, -dx), max(0, -dy)
        dx0, dy0 = max(0, dx), max(0, dy)
        w, h = min(nw - sx0, sw - dx0), min(nh - sy0, sh - dy0)
        v[dy0:dy0 + h, dx0:dx0 + w] = v_small[sy0:sy0 + h, sx0:sx0 + w]
        v[fulls[k] == 0] = -1
        vmaps.append(v)
        if p.polar is not None:
            pz = np.zeros((sh, sw), bool)
            pz_small = cv2.resize(p.polar, (nw, nh), interpolation=cv2.INTER_NEAREST) > 0
            pz[dy0:dy0 + h, dx0:dx0 + w] = pz_small[sy0:sy0 + h, sx0:sx0 + w]
            polars.append(pz)
        else:
            polars.append(None)
        first = v > top1
        top2 = np.where(first, top1, np.where(v > top2, v, top2))
        arg1 = np.where(first, k, arg1).astype(np.int16)
        top1 = np.where(first, v, top1)

    side = min(sh, sw)
    close_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(2, round(side * 0.012)) + 1,) * 2)
    grow_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(1, round(side * 0.006)) + 1,) * 2)
    edge_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    out: list[np.ndarray | None] = []
    for k, v in enumerate(vmaps):
        if v is None:
            out.append(None)
            continue
        others = np.where(arg1 == k, top2, top1)
        dark = (v >= 0) & (v < DARK_OBJ_V) & (others - v > DARK_OBJ_GAP)
        if polars[k] is not None:
            dark &= polars[k]
        min_area = DARK_OBJ_MIN_FRAC * float((v >= 0).sum())
        if float(dark.sum()) < min_area:
            out.append(None)
            continue
        dark_u8 = dark.astype(np.uint8)
        closed = cv2.morphologyEx(dark_u8, cv2.MORPH_CLOSE, close_k)
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        # 레일에 매달린 케이블처럼 덩어리에서 떨어진 어두운 조각은, 간격이 물체 크기의 일정 비율 안이면 같은
        # 물체로 묶는다. 간격을 캔버스 변이 아니라 물체 크기에 맞추는 것은, 같은 장면이 미리보기·극 원판·
        # 최종 가이드에서 서로 다른 배율로 그려져도 케이블이 한쪽에서만 빠지지 않게 하려는 것이다.
        ext = max((np.sqrt(cv2.contourArea(c)) for c in contours), default=0.0)
        reach = int(round(DARK_OBJ_REACH * ext))
        if reach > (close_k.shape[0] - 1) // 2:
            reach_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1,) * 2)
            closed = cv2.morphologyEx(dark_u8, cv2.MORPH_CLOSE, reach_k)
            contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        blob = np.zeros((sh, sw), np.uint8)
        for c in contours:
            if cv2.contourArea(c) >= min_area:
                cv2.drawContours(blob, [c], -1, 1, cv2.FILLED)     # 안쪽 구멍도 함께 메운다
        if not blob.any():
            out.append(None)
            continue
        # 사진 가장자리 두어 화소는 뺀다. 거기서는 작업 해상도 마스크와 원래 마스크가 한두 화소 어긋나서,
        # 이웃 사진의 점수를 0 으로 눌러 두면 소유자 없는 가는 선(검은 실선)이 남는다.
        inner = cv2.erode((v >= 0).astype(np.uint8), edge_k) > 0
        out.append((cv2.dilate(blob, grow_k) > 0) & inner)
    return out


def distance_partition(patches: list[Patch], canvas: tuple[int, int, int, int],
                       work_scale: float = 0.35, wrap_width: int = 0,
                       corridor: float = 0.0,
                       equirect_lat_spec: tuple[float, float] | None = None) -> np.ndarray | None:
    """각 화소를 '자기 안쪽 깊숙이 있는' 사진에게 준다.

    천정이나 바닥처럼 모든 사진의 가장자리가 한데 모이는 곳에서는, 쌍끼리
    이음선을 찾는 방식이 경계를 잘게 쪼갠다. 그러면 구름처럼 장마다 모습이
    다른 대상이 여러 조각으로 맞붙어 원호 모양 경계가 그대로 드러난다.

    corridor > 0 을 주면 보로노이 경계 안팎의 넉넉한 회랑(예: 0.45)을 남겨
    후속 DP/GraphCut 이 바닥 타일·건물 경계를 피해 최적의 이음선을 고를 수
    있게 한다. equirect_lat_spec 이 주어지면 극점(삼각대·천저) 근처에서
    회랑 폭을 좁혀 비스듬한 가장자리 사진이 중앙을 끌고 다니지 못하게 한다.
    corridor <= 0 이면 깨끗한 단일 소유자 분할로 마무리한다.

    한 사진에서만 어두운 큰 물체(_one_sided_dark_objects)는 통째로 그 사진이 갖는다. 극지방(Patch.polar)
    안의 물체만 해당한다. 그런 물체가 있으면 그 자리(캔버스 크기 bool)를 돌려준다. 타일 렌더가 이음선을
    원본 해상도로 다시 찾을 때 이 자리를 건드리지 않게 하려는 것이다. 없으면 None.
    """
    if len(patches) < 2:
        return None
    x0, y0, cw, ch = canvas
    scale = float(np.clip(work_scale, 0.05, 1.0))
    sw, sh = max(8, round(cw * scale)), max(8, round(ch * scale))
    period = int(round(wrap_width * scale)) if wrap_width else 0
    wrap = 0 < period <= sw
    # 모든 패치에 사진 안쪽 점수가 있으면 캔버스 화소 거리 대신 그걸 쓴다. 화소 거리는 투영마다
    # 늘어나는 정도가 달라(정방형은 극에서 가로로 늘고 입체투영은 바깥이 늘어난다) 같은 사진이
    # 천저를 미리보기에서는 옆 사진에게, 최종에서는 천저 사진에게 내줬다. 점수는 사진 좌표에서
    # 잰 값이라 소유 규칙이 투영과 해상도에 상관없이 같고, 정방형 위도 정규화와 극점 회랑
    # 좁히기 같은 투영별 보정도 필요 없다.
    use_score = all(p.score is not None for p in patches)
    if use_score:
        equirect_lat_spec = None

    best_d = np.zeros((sh, sw), np.float32)
    best_i = np.full((sh, sw), -1, np.int16)
    dists: list[np.ndarray | None] = []
    boxes: list[tuple[int, int, int, int]] = []
    fulls: list[np.ndarray | None] = []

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
            fulls.append(None)
            continue
        full[dy0:dy0 + h, dx0:dx0 + w] = mk[sy0:sy0 + h, sx0:sx0 + w]

        if use_score:
            sc = cv2.resize(p.score, (nw, nh), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 65535.0
            dist = np.zeros((sh, sw), np.float32)
            dist[dy0:dy0 + h, dx0:dx0 + w] = sc[sy0:sy0 + h, sx0:sx0 + w]
            dist[full == 0] = 0.0
        elif wrap:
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

        dists.append(dist)
        fulls.append(full)

    protect: np.ndarray | None = None
    if use_score:
        # 어두운 큰 물체는 그 사진이 통째로 갖는다 (다른 사진의 점수를 0 으로, 그 사진은 어느 점수보다 높게)
        dark = _one_sided_dark_objects(patches, boxes, fulls, sh, sw)
        for k, dm in enumerate(dark):
            if dm is not None:
                for j, d in enumerate(dists):
                    if d is not None and j != k:
                        d[dm] = 0.0
        for k, dm in enumerate(dark):
            if dm is not None:
                dists[k][dm] = 2.0
        held = [dm for dm in dark if dm is not None]
        if held:
            union = np.logical_or.reduce(held).astype(np.uint8)
            protect = cv2.resize(union, (cw, ch), interpolation=cv2.INTER_NEAREST) > 0

    for k, dist in enumerate(dists):
        if dist is None:
            continue
        win = dist > best_d
        best_d[win] = dist[win]
        best_i[win] = k

    if corridor <= 0.0:
        dists = [None] * len(dists)       # 회랑이 없으면 아래 경로가 점수 배열을 쓰지 않는다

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
        return protect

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
    return protect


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
    _assign_clean_owners(patches, upsampled, canvas, wrap_width=wrap_width,
                         fallback_masks=orig_masks if has_orig else None)


def refine_seams_around_warped(patches: list[Patch], orig_masks: list[np.ndarray],
                               method: str, work_scale: float,
                               canvas: tuple[int, int, int, int],
                               wrap_width: int = 0,
                               seam_warps: dict[int, SeamWarp] | None = None,
                               radius: int | None = None,
                               zone: np.ndarray | None = None) -> None:
    """시차 미세 정렬이 실제로 변위를 준 이음선 주변 좁은 띠만 열어 잔여 끊김을 피한다.

    radius 를 주면 띠의 반폭(화소)을 그 값으로 쓴다. 원본 해상도에서 이음선을 다시 찾을 때처럼
    캔버스가 커서 기본 폭(8~20px)으로는 글자 사이 같은 틈에 닿지 못할 때 넓힌다.
    zone(캔버스 크기의 bool)을 주면 그 안에서만 띠를 연다. 밖은 지금의 단일 소유자를 그대로 둔다.
    """
    if len(patches) < 2 or method not in ("dp_color_grad", "graphcut"):
        return
    x0, y0, cw, ch = canvas
    rad = int(radius) if radius else int(np.clip(round(min(cw, ch) * 0.022), 8, 20))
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
    elif zone is not None:
        if zone.shape != (ch, cw) or not zone.any():
            return
        warped_zone = zone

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


def _extract_seam_pairs(owner: np.ndarray) -> dict[tuple[int, int], tuple[np.ndarray, np.ndarray]]:
    """오너십 맵에서 서로 다른 두 이미지가 맞닿는 모든 4-연결 이음선 좌표를 추출한다."""
    pairs: dict[tuple[int, int], tuple[list[np.ndarray], list[np.ndarray]]] = {}
    for o1, o2 in ((owner[:, :-1], owner[:, 1:]), (owner[:-1, :], owner[1:, :])):
        ys, xs = np.where((o1 >= 0) & (o2 >= 0) & (o1 != o2))
        if len(ys) == 0:
            continue
        a_v, b_v = o1[ys, xs], o2[ys, xs]
        lo, hi = np.minimum(a_v, b_v), np.maximum(a_v, b_v)
        for pair in set(zip(lo.tolist(), hi.tolist())):
            m = (lo == pair[0]) & (hi == pair[1])
            entry = pairs.get(pair)
            if entry is None:
                pairs[pair] = ([ys[m]], [xs[m]])
            else:
                entry[0].append(ys[m])
                entry[1].append(xs[m])
    return {
        pair: (np.concatenate(ys_list), np.concatenate(xs_list))
        for pair, (ys_list, xs_list) in pairs.items()
    }


def _mesh_bilinear_weights(lx: np.ndarray, ly: np.ndarray,
                           nw: int, nh: int, gx: int, gy: int, off: int):
    """패치 로컬 좌표 `(lx, ly)` 에 대응하는 2D 이중선형 메쉬 정점 인덱스와 가중치를 계산한다."""
    u = np.clip(lx / max(nw - 1, 1) * (gx - 1), 0.0, gx - 1.0001)
    v = np.clip(ly / max(nh - 1, 1) * (gy - 1), 0.0, gy - 1.0001)
    ix = np.floor(u).astype(np.int32)
    iy = np.floor(v).astype(np.int32)
    fu = u - ix
    fv = v - iy
    v00 = off + iy * gx + ix
    return (
        (v00, v00 + 1, v00 + gx, v00 + gx + 1),
        ((1.0 - fu) * (1.0 - fv), fu * (1.0 - fv), (1.0 - fu) * fv, fu * fv),
    )


def _accum_coupled_terms(mat_rows: list[np.ndarray], mat_cols: list[np.ndarray],
                         mat_vals: list[np.ndarray],
                         rhs_idx: list[np.ndarray], rhs_vx: list[np.ndarray],
                         rhs_vy: list[np.ndarray],
                         va_idx, va_w, vb_idx, vb_w,
                         weight: np.ndarray, tx: np.ndarray, ty: np.ndarray) -> None:
    """결합 선형항 `weight * ||(u_b - u_a) - (tx, ty)||^2` 의 희소 정규방정식을 벡터화해 누적한다."""
    idx_m = np.stack([*vb_idx, *va_idx], axis=1)
    w_m = np.stack([*vb_w, *(-w_ for w_ in va_w)], axis=1)
    rhs_idx.append(idx_m.ravel())
    rhs_vx.append((w_m * (weight * tx)[:, None]).ravel())
    rhs_vy.append((w_m * (weight * ty)[:, None]).ravel())
    mat_rows.append(np.repeat(idx_m, 8, axis=1).ravel())
    mat_cols.append(np.tile(idx_m, (1, 8)).ravel())
    mat_vals.append((weight[:, None, None] * (w_m[:, :, None] * w_m[:, None, :])).ravel())


def _gate_nonregressing_warps(warps: dict[int, SeamWarp], patches: list[Patch],
                              orig_masks: list[np.ndarray],
                              canvas: tuple[int, int, int, int],
                              work_max_dim: int,
                              equirect_lat_spec: tuple[float, float] | None = None
                              ) -> dict[int, SeamWarp]:
    """최종 평활화된 워프가 이미 잘 맞은 원경 건물·문구·처마(e_bef <= 13)를 악화시키지 않게 걸러낸다."""
    if not warps or len(patches) < 2:
        return warps
    x0, y0, cw, ch = canvas
    gate_max = min(1600.0, max(float(work_max_dim) * 1.6, 800.0))
    scale = min(1.0, gate_max / max(cw, ch, 1))
    sw, sh = max(16, round(cw * scale)), max(16, round(ch * scale))

    owner = np.full((sh, sw), -1, np.int16)
    s_boxes: list[tuple[int, int, int, int]] = []
    s_fx: dict[int, np.ndarray] = {}
    s_fy: dict[int, np.ndarray] = {}
    id_to_k = {pt.image_id: k for k, pt in enumerate(patches)}

    def _prep_gate(item):
        k, pt, om = item
        ph, pw = pt.mask.shape[:2]
        nw, nh = max(1, round(pw * scale)), max(1, round(ph * scale))
        dx = int(round((pt.corner[0] - x0) * scale))
        dy = int(round((pt.corner[1] - y0) * scale))
        im_s = cv2.resize(pt.image, (nw, nh), interpolation=cv2.INTER_AREA)
        if im_s.dtype != np.uint8:
            im_s = np.clip(im_s, 0, 255).astype(np.uint8)
        g_raw = im_s if im_s.ndim == 2 else cv2.cvtColor(im_s, cv2.COLOR_BGR2GRAY)
        om_s = cv2.resize(om, (nw, nh), interpolation=cv2.INTER_NEAREST)
        g_norm = _local_norm_gray(g_raw, om_s, sigma=14.0).astype(np.float32)
        sm = cv2.resize(pt.mask, (nw, nh), interpolation=cv2.INTER_NEAREST) > 0
        return (dx, dy, nw, nh), g_norm, om_s > 0, sm

    cpu_workers = max(1, (os.cpu_count() or 4) - 1)
    gate_items = [(k, pt, om) for k, (pt, om) in enumerate(zip(patches, orig_masks))]
    if len(gate_items) >= 4:
        with ThreadPoolExecutor(max_workers=min(len(gate_items), cpu_workers)) as pool:
            prepped = list(pool.map(_prep_gate, gate_items))
    else:
        prepped = [_prep_gate(it) for it in gate_items]

    s_grays = [x[1] for x in prepped]
    s_origs = [x[2] for x in prepped]
    for k, (box, _, _, sm) in enumerate(prepped):
        s_boxes.append(box)
        dx, dy, nw, nh = box
        sx0, sy0 = max(0, -dx), max(0, -dy)
        dx0, dy0 = max(0, dx), max(0, dy)
        rw, rh = min(nw - sx0, sw - dx0), min(nh - sy0, sh - dy0)
        if rw > 0 and rh > 0:
            owner[dy0:dy0 + rh, dx0:dx0 + rw][sm[sy0:sy0 + rh, sx0:sx0 + rw]] = k
        sw_p = warps.get(patches[k].image_id)
        if sw_p is not None:
            s_fx[k] = cv2.resize(sw_p.dx, (nw, nh), interpolation=cv2.INTER_LINEAR) * scale
            s_fy[k] = cv2.resize(sw_p.dy, (nw, nh), interpolation=cv2.INTER_LINEAR) * scale

    pairs = _extract_seam_pairs(owner)
    keep_maps = {k: np.ones((s_boxes[k][3], s_boxes[k][2]), np.float32) for k in s_fx}
    strip_rad = max(8, round(min(sw, sh) * 0.025))
    damp_sigma = max(12.0, strip_rad * 1.5)

    def _eval_gate_pair(item):
        (ka, kb), (ys, xs) = item
        if ka not in s_fx and kb not in s_fx:
            return None
        ax, ay, aw, ah = s_boxes[ka]
        bx, by, bw, bh = s_boxes[kb]
        rx0 = max(ax, bx, int(xs.min()) - strip_rad * 2)
        ry0 = max(ay, by, int(ys.min()) - strip_rad * 2)
        rx1 = min(ax + aw, bx + bw, int(xs.max()) + strip_rad * 2 + 1)
        ry1 = min(ay + ah, by + bh, int(ys.max()) + strip_rad * 2 + 1)
        rw, rh = rx1 - rx0, ry1 - ry0
        if rw < 8 or rh < 8:
            return None
        ov = s_origs[ka][ry0 - ay:ry1 - ay, rx0 - ax:rx1 - ax] & s_origs[kb][ry0 - by:ry1 - by, rx0 - bx:rx1 - bx]
        if int(ov.sum()) < 32:
            return None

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

        rel_mag = np.hypot(fxa - fxb, fya - fyb)
        if float(rel_mag[ov].max()) < 0.40:
            return None

        s_mask = np.zeros((rh, rw), np.uint8)
        ly, lx = ys - ry0, xs - rx0
        in_r = (ly >= 0) & (ly < rh) & (lx >= 0) & (lx < rw)
        s_mask[ly[in_r], lx[in_r]] = 1
        d_s = cv2.distanceTransform((s_mask == 0).astype(np.uint8), cv2.DIST_L2, 3)
        near_s = (d_s <= strip_rad) & ov

        e_bef = cv2.GaussianBlur(np.abs(ga - gb), (5, 5), 1.0)
        e_aft = cv2.GaussianBlur(np.abs(ga_w - gb_w), (5, 5), 1.0)

        # 이미 잘 맞은(e_bef <= 13) 구간만 감쇠해, 시차가 큰 광장 바닥 보정은 보존한다.
        worse = near_s & (rel_mag >= 0.40) & (e_bef <= 13.0) & (e_aft > e_bef + 3.0)
        if not worse.any():
            return None
        improved = near_s & (rel_mag >= 0.40) & (e_aft < e_bef - 2.5)
        bad_f = cv2.GaussianBlur(worse.astype(np.float32), (0, 0), damp_sigma)
        good_f = cv2.GaussianBlur(improved.astype(np.float32), (0, 0), damp_sigma)
        ratio = bad_f / np.maximum(bad_f + good_f, 1e-4)
        strength = np.clip(bad_f / 0.025, 0.0, 1.0) * np.clip((ratio - 0.35) / 0.35, 0.0, 1.0)
        return ka, kb, rx0, ry0, rx1, ry1, 1.0 - strength

    pair_list = sorted(pairs.items())
    if len(pair_list) > 1:
        with ThreadPoolExecutor(max_workers=min(len(pair_list), cpu_workers)) as pool:
            gate_results = list(pool.map(_eval_gate_pair, pair_list))
    elif pair_list:
        gate_results = [_eval_gate_pair(pair_list[0])]
    else:
        gate_results = []

    for res in gate_results:
        if res is None:
            continue
        ka, kb, rx0, ry0, rx1, ry1, keep_roi = res
        ax, ay = s_boxes[ka][0], s_boxes[ka][1]
        bx, by = s_boxes[kb][0], s_boxes[kb][1]
        if ka in keep_maps:
            keep_maps[ka][ry0 - ay:ry1 - ay, rx0 - ax:rx1 - ax] = np.minimum(
                keep_maps[ka][ry0 - ay:ry1 - ay, rx0 - ax:rx1 - ax], keep_roi)
        if kb in keep_maps:
            keep_maps[kb][ry0 - by:ry1 - by, rx0 - bx:rx1 - bx] = np.minimum(
                keep_maps[kb][ry0 - by:ry1 - by, rx0 - bx:rx1 - bx], keep_roi)

    def _finish_gate(pt: Patch):
        pid = pt.image_id
        sw_p = warps.get(pid)
        if sw_p is None:
            return None
        k = id_to_k[pid]
        km = keep_maps.get(k)
        if km is not None and float(km.min()) < 0.99:
            km_up = cv2.resize(km, (sw_p.dx.shape[1], sw_p.dx.shape[0]), interpolation=cv2.INTER_LINEAR)
            dx_n = (sw_p.dx * km_up).astype(np.float32)
            dy_n = (sw_p.dy * km_up).astype(np.float32)
            dx_n, dy_n = _enforce_smooth_warp(dx_n, dy_n)
            if equirect_lat_spec is not None:
                p_rows = _polar_weights_1d(dx_n.shape[0], sw_p.corner[1], sw_p.ref_size[1], equirect_lat_spec)
                if p_rows is not None:
                    dx_n *= p_rows[:, None]
                    dy_n *= p_rows[:, None]
            if float(np.hypot(dx_n, dy_n).max()) >= 0.25:
                return pid, SeamWarp(dx=dx_n, dy=dy_n, corner=sw_p.corner, ref_size=sw_p.ref_size)
            return None
        return pid, sw_p

    if len(patches) >= 4:
        with ThreadPoolExecutor(max_workers=min(len(patches), cpu_workers)) as pool:
            finished = list(pool.map(_finish_gate, patches))
    else:
        finished = [_finish_gate(pt) for pt in patches]
    return {item[0]: item[1] for item in finished if item is not None}


def compute_seam_warps(patches: list[Patch], orig_masks: list[np.ndarray],
                       canvas: tuple[int, int, int, int],
                       wrap_width: int = 0, work_max_dim: int = 720,
                       max_shift_frac: float = 0.12,
                       band_frac: float = 0.22,
                       equirect_lat_spec: tuple[float, float] | None = None,
                       two_pass: bool = True) -> dict[int, SeamWarp]:
    """모든 패치의 2D 이중선형 메쉬를 단일 결합 희소 선형계(spsolve)로 동시 최적화해 시차 이음선을 메운다."""
    if len(patches) < 2 or len(orig_masks) != len(patches):
        return {}
    x0, y0, cw, ch = canvas
    if cw < 16 or ch < 16:
        return {}

    scale = min(1.0, float(work_max_dim) / max(cw, ch, 1))
    sw, sh = max(16, round(cw * scale)), max(16, round(ch * scale))
    max_shift = float(np.clip(min(sw, sh) * max_shift_frac, 28.0, 90.0))
    band_px = float(np.clip(min(sw, sh) * band_frac, 48.0, 180.0))
    polar_row = _polar_weights_1d(sh, y0, ch, equirect_lat_spec)

    wrap_xs: list[float] = []
    if wrap_width and 0 < wrap_width < cw:
        pad_l = (cw - wrap_width) // 2
        wrap_xs = [pad_l * scale, (pad_l + wrap_width) * scale]

    lat_deg_row: np.ndarray | None = None
    if equirect_lat_spec is not None and ch > 0:
        y_eq, px_per_rad = equirect_lat_spec
        if px_per_rad > 1e-6:
            y_full = y0 + (np.arange(sh, dtype=np.float32) + 0.5) * (ch / float(sh))
            lat_deg_row = np.degrees((y_eq - y_full) / px_per_rad)

    n_p = len(patches)
    s_boxes: list[tuple[int, int, int, int]] = []
    s_origs: list[np.ndarray] = []
    orig_bgrs: list[np.ndarray] = []
    owner = np.full((sh, sw), -1, np.int16)

    for k, (pt, om) in enumerate(zip(patches, orig_masks)):
        ph, pw = pt.mask.shape[:2]
        nw, nh = max(1, round(pw * scale)), max(1, round(ph * scale))
        dx = int(round((pt.corner[0] - x0) * scale))
        dy = int(round((pt.corner[1] - y0) * scale))
        s_boxes.append((dx, dy, nw, nh))
        om_s = cv2.resize(om, (nw, nh), interpolation=cv2.INTER_NEAREST) > 0
        sm_s = cv2.resize(pt.mask, (nw, nh), interpolation=cv2.INTER_NEAREST) > 0
        im_s = cv2.resize(pt.image, (nw, nh), interpolation=cv2.INTER_AREA)
        if im_s.dtype != np.uint8:
            im_s = np.clip(im_s, 0, 255).astype(np.uint8)
        if im_s.ndim == 2:
            im_s = cv2.cvtColor(im_s, cv2.COLOR_GRAY2BGR)
        s_origs.append(om_s)
        orig_bgrs.append(im_s)
        sx0, sy0 = max(0, -dx), max(0, -dy)
        dx0, dy0 = max(0, dx), max(0, dy)
        rw, rh = min(nw - sx0, sw - dx0), min(nh - sy0, sh - dy0)
        if rw > 0 and rh > 0:
            owner[dy0:dy0 + rh, dx0:dx0 + rw][sm_s[sy0:sy0 + rh, sx0:sx0 + rw]] = k

    pairs_coords = _extract_seam_pairs(owner)
    if not pairs_coords:
        return {}
    pair_items = sorted(pairs_coords.items())

    high_res = work_max_dim >= 900
    cell = max(8, round(min(sw, sh) / (42.0 if high_res else 28.0)))
    mesh_dims: list[tuple[int, int, int]] = []
    total_v = 0
    for k in range(n_p):
        _, _, nw, nh = s_boxes[k]
        gx = max(2, int(np.ceil((nw - 1) / cell)) + 1)
        gy = max(2, int(np.ceil((nh - 1) / cell)) + 1)
        mesh_dims.append((gx, gy, total_v))
        total_v += gx * gy

    seam_bin = [np.zeros((s_boxes[k][3], s_boxes[k][2]), np.uint8) for k in range(n_p)]
    for (a_id, b_id), (ys, xs) in pair_items:
        for pid in (a_id, b_id):
            px, py, pw_s, ph_s = s_boxes[pid]
            ly, lx = ys - py, xs - px
            inr = (ly >= 0) & (ly < ph_s) & (lx >= 0) & (lx < pw_s)
            seam_bin[pid][ly[inr], lx[inr]] = 1

    seam_decays: list[np.ndarray | None] = [None] * n_p
    om_fs = [s_origs[k].astype(np.float32) for k in range(n_p)]
    polar_patches: list[np.ndarray | None] = [
        (polar_row[np.clip(np.arange(s_boxes[k][1], s_boxes[k][1] + s_boxes[k][3]), 0, sh - 1)][:, None]
         if polar_row is not None else None)
        for k in range(n_p)
    ]

    lam_smooth = 1.6
    lam_bend_plaza = 6.0 if high_res else 0.0
    lam_reg = 0.06
    lam_polar = 14.0
    lam_edge = 4.0
    h_rows: list[np.ndarray] = []
    h_cols: list[np.ndarray] = []
    h_vals: list[np.ndarray] = []
    diag_base = np.full(total_v, lam_reg, np.float64)

    def _add_stencil(idx_list: list[np.ndarray], coef_list: list[float], w_arr: np.ndarray) -> None:
        m = len(idx_list)
        idx_m = np.stack(idx_list, axis=1)
        c_m = np.array(coef_list, dtype=np.float64)[None, :]
        h_rows.append(np.repeat(idx_m, m, axis=1).ravel())
        h_cols.append(np.tile(idx_m, (1, m)).ravel())
        h_vals.append((w_arr[:, None, None] * (c_m[:, :, None] * c_m[:, None, :])).ravel())

    for k in range(n_p):
        dx, dy, nw, nh = s_boxes[k]
        gx, gy, off = mesh_dims[k]
        ix_h = np.arange(gx - 1)[None, :]
        iy_h = np.arange(gy)[:, None]
        i1 = (off + iy_h * gx + ix_h).ravel()
        i2 = i1 + 1
        w = np.full(len(i1), lam_smooth, np.float64)
        h_rows.extend((i1, i2, i1, i2))
        h_cols.extend((i1, i2, i2, i1))
        h_vals.extend((w, w, -w, -w))

        ix_v = np.arange(gx)[None, :]
        iy_v = np.arange(gy - 1)[:, None]
        i1 = (off + iy_v * gx + ix_v).ravel()
        i2 = i1 + gx
        w = np.full(len(i1), lam_smooth, np.float64)
        h_rows.extend((i1, i2, i1, i2))
        h_cols.extend((i1, i2, i2, i1))
        h_vals.extend((w, w, -w, -w))

        vx = np.linspace(0, nw - 1, gx)
        vy = np.linspace(0, nh - 1, gy)
        vxx, vyy = np.meshgrid(vx, vy)
        vxi = np.clip(np.round(vxx).astype(np.int32), 0, nw - 1)
        vyi = np.clip(np.round(vyy).astype(np.int32), 0, nh - 1)
        vid = (off + np.arange(gy * gx)).ravel()

        # 근경 광장(lat <= -8°)에만 2차 박판 굽힘 평활화를 적용해 타일 꺾임을 펴고, 지평선·건물은 0으로 격리한다.
        if lam_bend_plaza > 0.0:
            if lat_deg_row is not None:
                cy_g = np.clip(np.round(dy + vy).astype(np.int32), 0, sh - 1)
                bend_row = lam_bend_plaza * np.clip((-lat_deg_row[cy_g] - 8.0) / 8.0, 0.0, 1.0).astype(np.float64)
            else:
                bend_row = np.full(gy, lam_bend_plaza * 0.5, np.float64)
            if gx >= 3:
                w_xx = np.broadcast_to(bend_row[:, None], (gy, gx - 2)).ravel()
                nz = w_xx > 1e-4
                if nz.any():
                    c0 = (off + np.arange(gy)[:, None] * gx + np.arange(gx - 2)[None, :]).ravel()[nz]
                    _add_stencil([c0, c0 + 1, c0 + 2], [1.0, -2.0, 1.0], w_xx[nz])
            if gy >= 3:
                w_yy = np.broadcast_to(bend_row[1:-1, None], (gy - 2, gx)).ravel()
                nz = w_yy > 1e-4
                if nz.any():
                    c0 = (off + np.arange(gy - 2)[:, None] * gx + np.arange(gx)[None, :]).ravel()[nz]
                    _add_stencil([c0, c0 + gx, c0 + 2 * gx], [1.0, -2.0, 1.0], w_yy[nz])
            if gx >= 2 and gy >= 2:
                br_mid = 0.5 * (bend_row[:-1] + bend_row[1:])
                w_xy = np.broadcast_to((2.0 * br_mid)[:, None], (gy - 1, gx - 1)).ravel()
                nz = w_xy > 1e-4
                if nz.any():
                    c0 = (off + np.arange(gy - 1)[:, None] * gx + np.arange(gx - 1)[None, :]).ravel()[nz]
                    _add_stencil([c0, c0 + 1, c0 + gx, c0 + gx + 1], [1.0, -1.0, -1.0, 1.0], w_xy[nz])

        if polar_row is not None:
            cy_v = np.clip(np.round(dy + vyy).astype(np.int32), 0, sh - 1).ravel()
            pw_v = polar_row[cy_v]
            diag_base[vid] += lam_polar * (1.0 - pw_v) ** 2

        d_edge = cv2.distanceTransform(s_origs[k].astype(np.uint8), cv2.DIST_L2, 3)
        near_edge = np.clip(1.0 - d_edge[vyi, vxi].ravel() / 12.0, 0.0, 1.0)
        diag_base[vid] += lam_edge * (near_edge ** 2)

        if seam_bin[k].any():
            d_sm = cv2.distanceTransform((seam_bin[k] == 0).astype(np.uint8), cv2.DIST_L2, 3)
            far_sm = np.clip((d_sm[vyi, vxi].ravel() - band_px * 0.55) / (band_px * 0.45), 0.0, 1.0)
            diag_base[vid] += 3.0 * (far_sm ** 2)
            seam_decays[k] = (0.5 * (1.0 + np.cos(np.pi * np.clip(d_sm / band_px, 0.0, 1.0)))).astype(np.float32)

        # 360도 감김(x=0 / wrap_width) 경계 정점은 0에 고정해 경계부 pullback 물결을 막는다.
        if wrap_xs:
            cx_v = (dx + vxx).ravel()
            for wx in wrap_xs:
                near_w = np.clip(1.0 - np.abs(cx_v - wx) / 18.0, 0.0, 1.0)
                diag_base[vid] += 40.0 * (near_w ** 2)

    H_base = sparse.coo_matrix(
        (np.concatenate(h_vals), (np.concatenate(h_rows), np.concatenate(h_cols))),
        shape=(total_v, total_v),
    ).tocsc() + sparse.diags(diag_base, format="csc")

    pin_w = np.zeros(total_v, np.float64)
    p0_rows: list[np.ndarray] = []
    p0_cols: list[np.ndarray] = []
    p0_vals: list[np.ndarray] = []
    p0_rhs_x = np.zeros(total_v, np.float64)
    p0_rhs_y = np.zeros(total_v, np.float64)
    cum_ux = np.zeros(total_v, np.float64)
    cum_uy = np.zeros(total_v, np.float64)
    cum_fx = [np.zeros((s_boxes[k][3], s_boxes[k][2]), np.float32) for k in range(n_p)]
    cum_fy = [np.zeros((s_boxes[k][3], s_boxes[k][2]), np.float32) for k in range(n_p)]
    H_pin_rel = None

    sift_n = 900 if high_res else 600
    max_data_pts = 1500 if high_res else 700
    max_pin_pts = 1500 if high_res else 700
    max_sky_pts = 600 if high_res else 300
    dis_preset = (cv2.DISOPTICAL_FLOW_PRESET_MEDIUM
                  if high_res else cv2.DISOPTICAL_FLOW_PRESET_FAST)
    cpu_workers = max(1, (os.cpu_count() or 4) - 1)
    sky_kern_lo = np.ones((35, 35), np.uint8)
    sky_kern_hi = np.ones((19, 19), np.uint8)
    bldg_kern = np.ones((13, 13), np.uint8)

    pass0_bgrs: list[np.ndarray] | None = None
    pass0_norms: list[np.ndarray] | None = None

    for pass_idx in range(2 if two_pass else 1):
        use_sift = (pass_idx == 0)
        p_max_shift = max_shift if pass_idx == 0 else max_shift * 0.55

        def _prep_patch(k: int):
            _, _, nw, nh = s_boxes[k]
            warped = pass_idx > 0 and float(np.hypot(cum_fx[k], cum_fy[k]).max()) >= 0.2
            if not warped and pass0_bgrs is not None and pass0_norms is not None:
                return pass0_bgrs[k], pass0_norms[k], None, None
            if warped:
                yy, xx = np.mgrid[0:nh, 0:nw].astype(np.float32)
                im_w = cv2.remap(orig_bgrs[k], xx + cum_fx[k], yy + cum_fy[k],
                                 cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            else:
                im_w = orig_bgrs[k]
            om_u8 = s_origs[k].astype(np.uint8) * 255
            nm = _local_norm_gray(cv2.cvtColor(im_w, cv2.COLOR_BGR2GRAY), om_u8, sigma=16.0)
            if use_sift:
                sift = cv2.SIFT_create(sift_n)
                kp, des = sift.detectAndCompute(nm, om_u8)
                kpts = np.float32([q.pt for q in kp]) if kp else np.zeros((0, 2), np.float32)
            else:
                kpts, des = None, None
            return im_w.astype(np.float32), nm, kpts, des

        if n_p >= 4:
            with ThreadPoolExecutor(max_workers=min(n_p, cpu_workers)) as pool:
                prepped = list(pool.map(_prep_patch, range(n_p)))
        else:
            prepped = [_prep_patch(k) for k in range(n_p)]

        cur_bgrs = [x[0] for x in prepped]
        cur_norms = [x[1] for x in prepped]
        cur_kpts = [x[2] for x in prepped]
        cur_desc = [x[3] for x in prepped]
        if use_sift:
            pass0_bgrs = cur_bgrs
            pass0_norms = cur_norms

        def _solve_pair(item):
            (a_id, b_id), (ys, xs) = item
            if len(xs) < 10:
                return None
            ax, ay, aw, ah = s_boxes[a_id]
            bx, by, bw, bh = s_boxes[b_id]
            pad_r = max(24, int(round(p_max_shift * 1.4)))
            rx0 = max(ax, bx, int(xs.min()) - pad_r)
            ry0 = max(ay, by, int(ys.min()) - pad_r)
            rx1 = min(ax + aw, bx + bw, int(xs.max()) + pad_r + 1)
            ry1 = min(ay + ah, by + bh, int(ys.max()) + pad_r + 1)
            rw, rh = rx1 - rx0, ry1 - ry0
            if rw < 16 or rh < 16:
                return None
            oa = s_origs[a_id][ry0 - ay:ry1 - ay, rx0 - ax:rx1 - ax]
            ob = s_origs[b_id][ry0 - by:ry1 - by, rx0 - bx:rx1 - bx]
            ov = oa & ob
            if int(ov.sum()) < 80:
                return None

            s_mask = np.zeros((rh, rw), np.uint8)
            ly, lx = ys - ry0, xs - rx0
            in_r = (ly >= 0) & (ly < rh) & (lx >= 0) & (lx < rw)
            s_mask[ly[in_r], lx[in_r]] = 1
            if not s_mask.any():
                return None
            d_s = cv2.distanceTransform((s_mask == 0).astype(np.uint8), cv2.DIST_L2, 3)

            ga = cur_norms[a_id][ry0 - ay:ry1 - ay, rx0 - ax:rx1 - ax]
            gb = cur_norms[b_id][ry0 - by:ry1 - by, rx0 - bx:rx1 - bx]
            err_bef = cv2.GaussianBlur(np.abs(ga.astype(np.float32) - gb.astype(np.float32)), (5, 5), 1.0)
            if (not use_sift) and (not high_res):
                near = (d_s <= 10.0) & ov
                if near.any() and float(np.percentile(err_bef[near], 99)) < 7.5:
                    return None

            ia = cur_bgrs[a_id][ry0 - ay:ry1 - ay, rx0 - ax:rx1 - ax]
            ib = cur_bgrs[b_id][ry0 - by:ry1 - by, rx0 - bx:rx1 - bx]

            # 1/4 축소판에서 저주파 밝기 기울기를 구해 연산량을 줄이면서도 동일한 평탄화를 얻는다.
            ov_f = ov.astype(np.float32)
            rw4, rh4 = max(4, rw // 4), max(4, rh // 4)
            ov4 = cv2.resize(ov_f, (rw4, rh4), interpolation=cv2.INTER_AREA)
            w_lf4 = np.maximum(cv2.GaussianBlur(ov4, (0, 0), 7.0), 1e-4)[..., None]
            la4 = cv2.GaussianBlur(cv2.resize(ia * ov_f[..., None], (rw4, rh4), interpolation=cv2.INTER_AREA), (0, 0), 7.0) / w_lf4
            lb4 = cv2.GaussianBlur(cv2.resize(ib * ov_f[..., None], (rw4, rh4), interpolation=cv2.INTER_AREA), (0, 0), 7.0) / w_lf4
            g_loc = cv2.resize(np.clip(la4 / np.maximum(lb4, 10.0), 0.70, 1.45).astype(np.float32),
                               (rw, rh), interpolation=cv2.INTER_LINEAR)
            ib_eq = np.clip(ib * g_loc, 0.0, 255.0).astype(np.float32)

            pw_roi = (polar_row[np.clip(np.arange(ry0, ry1), 0, sh - 1)][:, None]
                      if polar_row is not None else None)
            lum_a = ia.mean(axis=2)
            lum_b = ib_eq.mean(axis=2)
            gxa = cv2.Sobel(lum_a, cv2.CV_32F, 1, 0, ksize=3)
            gya = cv2.Sobel(lum_a, cv2.CV_32F, 0, 1, ksize=3)
            gxb = cv2.Sobel(lum_b, cv2.CV_32F, 1, 0, ksize=3)
            gyb = cv2.Sobel(lum_b, cv2.CV_32F, 0, 1, ksize=3)
            tex_mag = cv2.GaussianBlur(np.maximum(np.hypot(gxa, gya), np.hypot(gxb, gyb)), (5, 5), 1.0)

            sky_blue = ((ia[..., 0] > ia[..., 2] + 15.0) & (ia[..., 0] > 130.0)) | (
                (ib[..., 0] > ib[..., 2] + 15.0) & (ib[..., 0] > 130.0))
            if lat_deg_row is not None:
                lat_roi = lat_deg_row[np.clip(np.arange(ry0, ry1), 0, sh - 1)][:, None]
                lat_max = float(lat_roi.max())
                if lat_max > 4.0 and bool(sky_blue.any()):
                    bright = np.minimum(lum_a, lum_b) > 160.0
                    is_cloud_or_sky = np.zeros_like(sky_blue)
                    # 상층 건물(lat > 18°)의 외벽·옥상은 엣지 가드로 보호하고, 지평선(+4..+18°) 글레어는 보수적 잠금을 유지한다.
                    if lat_max > 18.0:
                        bldg_edge = cv2.dilate((tex_mag >= 7.5).astype(np.uint8), bldg_kern) > 0
                        sky_near_hi = cv2.dilate(sky_blue.astype(np.uint8), sky_kern_hi) > 0
                        is_cloud_or_sky |= (lat_roi > 18.0) & (~bldg_edge) & (sky_blue | (sky_near_hi & bright))
                    if float(lat_roi.min()) <= 18.0:
                        sky_near_lo = cv2.dilate(sky_blue.astype(np.uint8), sky_kern_lo) > 0
                        is_cloud_or_sky |= (lat_roi > 4.0) & (lat_roi <= 18.0) & (sky_blue | (sky_near_lo & bright))
                else:
                    is_cloud_or_sky = (lat_roi > 4.0) & sky_blue
            else:
                is_cloud_or_sky = sky_blue

            strip_r = max(12.0, min(sw, sh) * 0.045)
            strip_w = np.exp(-0.5 * (d_s / strip_r) ** 2).astype(np.float32) * ov_f

            init_ab = init_ba = None
            if use_sift:
                bf = cv2.BFMatcher(cv2.NORM_L2)

                def _slice_kp(pid: int, px: int, py: int):
                    kp_p, des_p = cur_kpts[pid], cur_desc[pid]
                    if des_p is None or kp_p is None or len(kp_p) == 0:
                        return np.zeros((0, 2), np.float32), None
                    kx = kp_p[:, 0] - (rx0 - px)
                    ky = kp_p[:, 1] - (ry0 - py)
                    inr = (kx >= 0) & (kx < rw) & (ky >= 0) & (ky < rh)
                    if not inr.any():
                        return np.zeros((0, 2), np.float32), None
                    idx = np.where(inr)[0]
                    yi, xi = ky[idx].astype(int), kx[idx].astype(int)
                    keep = ov[yi, xi] & (~is_cloud_or_sky[yi, xi])
                    if pw_roi is not None:
                        keep &= pw_roi[yi, 0] >= 0.15
                    idx = idx[keep]
                    if len(idx) == 0:
                        return np.zeros((0, 2), np.float32), None
                    return np.stack([kx[idx], ky[idx]], axis=1), des_p[idx]

                kpa, da = _slice_kp(a_id, ax, ay)
                kpb, db = _slice_kp(b_id, bx, by)
                matched = _match_sift_inliers(kpa, da, kpb, db, p_max_shift, bf)
                if matched is not None:
                    pa_m, pb_m = matched
                    init_ab = _fit_tps_field(pa_m, pb_m - pa_m, rw, rh, p_max_shift)
                    init_ba = _fit_tps_field(pb_m, pa_m - pb_m, rw, rh, p_max_shift)

            yy_r, xx_r = np.mgrid[0:rh, 0:rw].astype(np.float32)
            dis = cv2.DISOpticalFlow_create(dis_preset)
            try:
                dis.setFinestScale(0)
            except AttributeError:
                pass

            def _run_flow(g1: np.ndarray, g2: np.ndarray,
                          init_uv: tuple[np.ndarray, np.ndarray] | None) -> np.ndarray:
                g1i = np.where(ov, g1, 128).astype(np.uint8)
                g2i = np.where(ov, g2, 128).astype(np.uint8)
                if init_uv is not None:
                    fx0, fy0 = init_uv
                    g2w = cv2.remap(g2i, xx_r + fx0, yy_r + fy0, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                    g2w[~ov] = 128
                    df = dis.calc(g1i, g2w, None)
                    return np.stack([fx0 + df[..., 0], fy0 + df[..., 1]], axis=-1)
                return dis.calc(g1i, g2i, None)

            f_ab = _run_flow(ga, gb, init_ab)
            f_ba = _run_flow(gb, ga, init_ba)
            raw_bef = cv2.GaussianBlur(np.abs(ia - ib_eq).mean(axis=2), (5, 5), 1.0)
            oa_f, ob_f = oa.astype(np.float32), ob.astype(np.float32)
            gx_a, gy_a, off_a = mesh_dims[a_id]
            gx_b, gy_b, off_b = mesh_dims[b_id]
            rw2, rh2 = max(4, rw // 2), max(4, rh // 2)

            d_rows: list[np.ndarray] = []
            d_cols: list[np.ndarray] = []
            d_vals: list[np.ndarray] = []
            r_idx: list[np.ndarray] = []
            r_vx: list[np.ndarray] = []
            r_vy: list[np.ndarray] = []

            def _eval_and_add(g_src, g_dst, i_src, i_dst, o_dst_f, f_fwd, f_bwd, src_is_a: bool):
                fx_d = f_fwd[..., 0].astype(np.float32)
                fy_d = f_fwd[..., 1].astype(np.float32)
                mag_d = np.hypot(fx_d, fy_d)
                tx, ty = xx_r + fx_d, yy_r + fy_d
                in_end = cv2.remap(o_dst_f, tx, ty, cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_CONSTANT, borderValue=0.0) > 0.9
                bwx = cv2.remap(f_bwd[..., 0], tx, ty, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                bwy = cv2.remap(f_bwd[..., 1], tx, ty, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                fb_d = np.hypot(fx_d + bwx, fy_d + bwy)
                gw_d = cv2.remap(g_dst, tx, ty, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                iw_d = cv2.remap(i_dst, tx, ty, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                ea_p = cv2.GaussianBlur(np.abs(g_src.astype(np.float32) - gw_d.astype(np.float32)), (5, 5), 1.0)
                ra_p = cv2.GaussianBlur(np.abs(i_src - iw_d).mean(axis=2), (5, 5), 1.0)
                fx_med = cv2.resize(
                    cv2.GaussianBlur(cv2.resize(fx_d, (rw2, rh2), interpolation=cv2.INTER_AREA), (0, 0), 5.5),
                    (rw, rh), interpolation=cv2.INTER_LINEAR)
                fy_med = cv2.resize(
                    cv2.GaussianBlur(cv2.resize(fy_d, (rw2, rh2), interpolation=cv2.INTER_AREA), (0, 0), 5.5),
                    (rw, rh), interpolation=cv2.INTER_LINEAR)
                spike_ok = np.hypot(fx_d - fx_med, fy_d - fy_med) <= np.maximum(2.5, 0.35 * np.hypot(fx_med, fy_med))
                raw_ok = (ra_p <= 24.0) & (
                    (mag_d < 1.0)
                    | ((ra_p <= raw_bef + 2.0) & ((ra_p <= raw_bef * 0.90 + 1.5) | (raw_bef <= 12.0)))
                )
                good = (
                    ov & in_end & (~is_cloud_or_sky) & spike_ok
                    & (mag_d <= p_max_shift)
                    & (fb_d <= np.maximum(3.0, 0.22 * mag_d))
                    & (ea_p <= 26.0) & raw_ok
                    & ((mag_d < 0.35)
                       | ((mag_d < 1.5) & (err_bef >= 3.5) & (err_bef - ea_p >= 1.2) & (ea_p <= err_bef * 0.80))
                       | ((err_bef >= 4.5) & (err_bef - ea_p >= 2.0) & (ea_p <= err_bef * 0.78)))
                )
                conf = (good.astype(np.float32)
                        * np.exp(-0.5 * (fb_d / 3.2) ** 2)
                        * np.exp(-0.5 * (ea_p / 16.0) ** 2)
                        * np.exp(-0.5 * (ra_p / 14.0) ** 2)
                        * strip_w)
                if pw_roi is not None:
                    conf *= pw_roi
                ys_c, xs_c = np.where(conf > 0.04)
                if len(xs_c) > 0:
                    step = max(1, len(xs_c) // max_data_pts)
                    ys_c, xs_c = ys_c[::step], xs_c[::step]
                    fxs = fx_d[ys_c, xs_c].astype(np.float64)
                    fys = fy_d[ys_c, xs_c].astype(np.float64)
                    ws = conf[ys_c, xs_c].astype(np.float64) * 3.5
                    mx = rx0 + xs_c + 0.5 * fxs
                    my = ry0 + ys_c + 0.5 * fys
                    va_idx, va_w = _mesh_bilinear_weights(mx - ax, my - ay, aw, ah, gx_a, gy_a, off_a)
                    vb_idx, vb_w = _mesh_bilinear_weights(mx - bx, my - by, bw, bh, gx_b, gy_b, off_b)
                    sgn = 1.0 if src_is_a else -1.0
                    _accum_coupled_terms(d_rows, d_cols, d_vals, r_idx, r_vx, r_vy,
                                         va_idx, va_w, vb_idx, vb_w, ws, sgn * fxs, sgn * fys)
                return fx_d, fy_d, mag_d, fb_d

            fx_ab, fy_ab, mag_ab, fb_ab = _eval_and_add(ga, gb, ia, ib_eq, ob_f, f_ab, f_ba, True)
            _eval_and_add(gb, ga, ib_eq, ia, oa_f, f_ba, f_ab, False)

            p0_r_p: list[np.ndarray] = []
            p0_c_p: list[np.ndarray] = []
            p0_v_p: list[np.ndarray] = []
            p0_ri_p: list[np.ndarray] = []
            p0_vx_p: list[np.ndarray] = []
            p0_vy_p: list[np.ndarray] = []
            pin_idx_p: list[np.ndarray] = []
            pin_val_p: list[np.ndarray] = []

            if use_sift:
                aligned_rel = (
                    ov & (~is_cloud_or_sky) & (strip_w > 0.12)
                    & (tex_mag >= 4.0) & (err_bef <= 12.0) & (raw_bef <= 12.0)
                    & (mag_ab <= 0.65) & (fb_ab <= 1.8)
                )
                ya0, xa0 = np.where(aligned_rel)
                if len(xa0) > 0:
                    step0 = max(1, len(xa0) // max_pin_pts)
                    ya0, xa0 = ya0[::step0], xa0[::step0]
                    fxs0 = fx_ab[ya0, xa0].astype(np.float64)
                    fys0 = fy_ab[ya0, xa0].astype(np.float64)
                    w_rel = strip_w[ya0, xa0].astype(np.float64) * 16.0
                    mx0 = rx0 + xa0.astype(np.float64)
                    my0 = ry0 + ya0.astype(np.float64)
                    va_idx, va_w = _mesh_bilinear_weights(mx0 - ax, my0 - ay, aw, ah, gx_a, gy_a, off_a)
                    vb_idx, vb_w = _mesh_bilinear_weights(mx0 - bx, my0 - by, bw, bh, gx_b, gy_b, off_b)
                    _accum_coupled_terms(p0_r_p, p0_c_p, p0_v_p, p0_ri_p, p0_vx_p, p0_vy_p,
                                         va_idx, va_w, vb_idx, vb_w, w_rel, fxs0, fys0)
                    crisp = tex_mag[ya0, xa0] >= 10.0
                    if crisp.any():
                        w_abs = strip_w[ya0[crisp], xa0[crisp]].astype(np.float64) * 10.0
                        for v_idx, v_w in ((va_idx, va_w), (vb_idx, vb_w)):
                            pin_idx_p.append(np.concatenate([vi[crisp] for vi in v_idx]))
                            pin_val_p.append(np.concatenate([w_abs * vw[crisp] for vw in v_w]))

                sky_0 = ov & is_cloud_or_sky & (strip_w > 0.10)
                ys0, xs0 = np.where(sky_0)
                if len(xs0) > 0:
                    steps = max(1, len(xs0) // max_sky_pts)
                    ys0, xs0 = ys0[::steps], xs0[::steps]
                    ws0 = strip_w[ys0, xs0].astype(np.float64) * 6.0
                    for px, py, pw_p, ph_p, gx_p, gy_p, off_p in (
                        (ax, ay, aw, ah, gx_a, gy_a, off_a),
                        (bx, by, bw, bh, gx_b, gy_b, off_b),
                    ):
                        v_idx, v_w = _mesh_bilinear_weights(
                            rx0 + xs0 - px, ry0 + ys0 - py, pw_p, ph_p, gx_p, gy_p, off_p)
                        pin_idx_p.append(np.concatenate(v_idx))
                        pin_val_p.append(np.concatenate([ws0 * vw for vw in v_w]))

            return d_rows, d_cols, d_vals, r_idx, r_vx, r_vy, p0_r_p, p0_c_p, p0_v_p, p0_ri_p, p0_vx_p, p0_vy_p, pin_idx_p, pin_val_p

        if len(pair_items) > 1:
            with ThreadPoolExecutor(max_workers=min(len(pair_items), cpu_workers)) as pool:
                pair_results = list(pool.map(_solve_pair, pair_items))
        else:
            pair_results = [_solve_pair(pair_items[0])]

        d_rows_all: list[np.ndarray] = []
        d_cols_all: list[np.ndarray] = []
        d_vals_all: list[np.ndarray] = []
        r_idx_all: list[np.ndarray] = []
        r_vx_all: list[np.ndarray] = []
        r_vy_all: list[np.ndarray] = []
        p0_ri_all: list[np.ndarray] = []
        p0_vx_all: list[np.ndarray] = []
        p0_vy_all: list[np.ndarray] = []
        pin_i_all: list[np.ndarray] = []
        pin_v_all: list[np.ndarray] = []

        for res in pair_results:
            if res is None:
                continue
            d_r, d_c, d_v, r_i, r_x, r_y, p0_r, p0_c, p0_v, p0_ri, p0_x, p0_y, pin_i, pin_v = res
            d_rows_all.extend(d_r)
            d_cols_all.extend(d_c)
            d_vals_all.extend(d_v)
            r_idx_all.extend(r_i)
            r_vx_all.extend(r_x)
            r_vy_all.extend(r_y)
            if use_sift:
                p0_rows.extend(p0_r)
                p0_cols.extend(p0_c)
                p0_vals.extend(p0_v)
                p0_ri_all.extend(p0_ri)
                p0_vx_all.extend(p0_x)
                p0_vy_all.extend(p0_y)
                pin_i_all.extend(pin_i)
                pin_v_all.extend(pin_v)

        if use_sift:
            if p0_ri_all:
                p0_ri_c = np.concatenate(p0_ri_all)
                p0_rhs_x = np.bincount(p0_ri_c, weights=np.concatenate(p0_vx_all), minlength=total_v)
                p0_rhs_y = np.bincount(p0_ri_c, weights=np.concatenate(p0_vy_all), minlength=total_v)
            if pin_i_all:
                pin_w = np.bincount(np.concatenate(pin_i_all), weights=np.concatenate(pin_v_all), minlength=total_v)
            if p0_rows:
                H_pin_rel = sparse.coo_matrix(
                    (np.concatenate(p0_vals), (np.concatenate(p0_rows), np.concatenate(p0_cols))),
                    shape=(total_v, total_v),
                ).tocsc()
        if not d_rows_all:
            break

        r_idx_c = np.concatenate(r_idx_all)
        rhs_x = np.bincount(r_idx_c, weights=np.concatenate(r_vx_all), minlength=total_v)
        rhs_y = np.bincount(r_idx_c, weights=np.concatenate(r_vy_all), minlength=total_v)

        H_data = sparse.coo_matrix(
            (np.concatenate(d_vals_all), (np.concatenate(d_rows_all), np.concatenate(d_cols_all))),
            shape=(total_v, total_v),
        ).tocsc()
        H_tot = H_base + H_data + sparse.diags(pin_w, format="csc")
        rhs_x -= pin_w * cum_ux + H_base @ cum_ux
        rhs_y -= pin_w * cum_uy + H_base @ cum_uy
        if H_pin_rel is not None:
            H_tot = H_tot + H_pin_rel
            rhs_x += p0_rhs_x - H_pin_rel @ cum_ux
            rhs_y += p0_rhs_y - H_pin_rel @ cum_uy

        sol = spsolve(H_tot, np.column_stack([rhs_x, rhs_y]))
        if not np.all(np.isfinite(sol)):
            break
        cum_ux += sol[:, 0]
        cum_uy += sol[:, 1]

        def _finish_patch(k: int):
            _, _, nw, nh = s_boxes[k]
            gx, gy, off = mesh_dims[k]
            fx_k = cv2.resize(cum_ux[off:off + gx * gy].reshape(gy, gx).astype(np.float32),
                              (nw, nh), interpolation=cv2.INTER_LINEAR)
            fy_k = cv2.resize(cum_uy[off:off + gx * gy].reshape(gy, gx).astype(np.float32),
                              (nw, nh), interpolation=cv2.INTER_LINEAR)
            decay = seam_decays[k]
            if decay is not None:
                fx_k *= decay
                fy_k *= decay
            pw_p = polar_patches[k]
            if pw_p is not None:
                fx_k *= pw_p
                fy_k *= pw_p
            if float(np.hypot(fx_k, fy_k).max()) >= 0.2:
                fx_k, fy_k = _directional_pullback(om_fs[k], fx_k, fy_k)
                fx_k, fy_k = _enforce_smooth_warp(fx_k, fy_k)
                if pw_p is not None:
                    fx_k *= pw_p
                    fy_k *= pw_p
            return fx_k, fy_k

        if n_p >= 4:
            with ThreadPoolExecutor(max_workers=min(n_p, cpu_workers)) as pool:
                fields_k = list(pool.map(_finish_patch, range(n_p)))
        else:
            fields_k = [_finish_patch(k) for k in range(n_p)]
        for k, (fx_k, fy_k) in enumerate(fields_k):
            cum_fx[k], cum_fy[k] = fx_k, fy_k

        if use_sift:
            max_disp_ref = max(float(np.hypot(cum_fx[k], cum_fy[k]).max()) / scale for k in range(n_p))
            if max_disp_ref < 2.5:
                break

    warps: dict[int, SeamWarp] = {}
    for k, pt in enumerate(patches):
        fx_ref = (cum_fx[k] / scale).astype(np.float32)
        fy_ref = (cum_fy[k] / scale).astype(np.float32)
        if float(np.hypot(fx_ref, fy_ref).max()) < 0.25:
            continue
        ph, pw = pt.image.shape[:2]
        warps[pt.image_id] = SeamWarp(
            dx=fx_ref,
            dy=fy_ref,
            corner=pt.corner,
            ref_size=(pw, ph),
        )
    return _gate_nonregressing_warps(warps, patches, orig_masks, canvas, work_max_dim,
                                     equirect_lat_spec=equirect_lat_spec)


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
