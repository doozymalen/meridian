"""노출 보정 · 심 찾기 · 블렌딩.

세 단계가 결과물의 '티 안 나는 정도'를 결정한다.

  노출 보정 : 장마다 다른 밝기를 겹침 영역 기준으로 맞춘다.
  심 찾기   : 겹침 안에서 이음선을 물체를 피해 지나가게 놓는다.
  블렌딩    : 남은 차이를 주파수 대역별로 섞어 이음선을 지운다.

심 찾기와 블렌딩은 OpenCV 의 검증된 구현을 쓰고, 노출 보정만 직접 푼다.
이미지별 게인을 EV 로 환산해 UI 에 보여주고 사용자가 손볼 수 있어야 해서다.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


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
                       corridor: float = 0.0) -> None:
    """각 화소를 '자기 안쪽 깊숙이 있는' 사진에게 준다.

    천정이나 바닥처럼 모든 사진의 가장자리가 한데 모이는 곳에서는, 쌍끼리
    이음선을 찾는 방식이 경계를 잘게 쪼갠다. 그러면 구름처럼 장마다 모습이
    다른 대상이 여러 조각으로 맞붙어 원호 모양 경계가 그대로 드러난다.

    corridor > 0 을 주면 보로노이 경계 안팎의 넉넉한 회랑(예: 0.45)을 남겨
    후속 DP/GraphCut 이 바닥 타일·건물 경계를 피해 최적의 이음선을 고를 수
    있게 한다. corridor <= 0 이면 깨끗한 단일 소유자 분할로 마무리한다.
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

        dists.append(dist if corridor > 0.0 else None)
        win = dist > best_d
        best_d[win] = dist[win]
        best_i[win] = k

    if corridor > 0.0:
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


def find_seams(patches: list[Patch], method: str = "dp_color_grad",
               work_scale: float = 0.25,
               canvas: tuple[int, int, int, int] | None = None,
               wrap_width: int = 0) -> None:
    """겹침 안에서 이음선을 정하고 patches 의 마스크를 그에 맞게 깎는다.

    축소본에서 찾은 이음선을 전체 해상도 캔버스 기준 단일 소유자로 복원해,
    마스크 빈틈(검은 실선)과 과도한 겹침(이중 잔상)을 모두 막는다.
    """
    if len(patches) < 2 or method == "none":
        return
    if method not in SAFE_SEAM_FINDERS:
        method = "dp_color_grad"      # 옛 프로젝트에 남은 값이 들어와도 안전하게
    scale = float(np.clip(work_scale, 0.05, 1.0))

    small_imgs, small_masks, corners, shapes = [], [], [], []
    for p in patches:
        h, w = p.mask.shape[:2]
        nw, nh = max(1, round(w * scale)), max(1, round(h * scale))
        small_imgs.append(cv2.resize(p.image, (nw, nh), interpolation=cv2.INTER_AREA
                                     ).astype(np.float32))
        small_masks.append(cv2.resize(p.mask, (nw, nh), interpolation=cv2.INTER_NEAREST))
        corners.append((int(round(p.corner[0] * scale)), int(round(p.corner[1] * scale))))
        shapes.append((w, h))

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

    if canvas is None:
        min_x = min(p.corner[0] for p in patches)
        min_y = min(p.corner[1] for p in patches)
        max_x = max(p.corner[0] + p.mask.shape[1] for p in patches)
        max_y = max(p.corner[1] + p.mask.shape[0] for p in patches)
        canvas = (min_x, min_y, max_x - min_x, max_y - min_y)

    upsampled = [cv2.resize(sm, (w, h), interpolation=cv2.INTER_LINEAR)
                 for sm, (w, h) in zip(seamed, shapes)]
    _assign_clean_owners(patches, upsampled, canvas, wrap_width=wrap_width)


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


def compute_seam_warps(patches: list[Patch], orig_masks: list[np.ndarray],
                       canvas: tuple[int, int, int, int],
                       wrap_width: int = 0, work_max_dim: int = 1000,
                       max_shift_frac: float = 0.045,
                       band_frac: float = 0.12) -> dict[int, SeamWarp]:
    """이음선을 사이에 둔 두 사진의 국소 시차 어긋남을 대칭 광학 흐름으로 맞춘다.

    각 쌍의 이음선 주변에서만 양방향 일관성·광도 개선 검사를 통과한 변위를 모으고,
    매끄러운 정규화 합성곱과 야코비안 행렬식 보존(|J| >= 0.30)으로 패치 내부까지
    부드럽게 감쇠시킨 변위 필드를 만든다. 360도 감싸기는 캔버스 좌우 여백에
    동일 영상·소유자가 반영된 상태에서 자동으로 이어진다.
    """
    if len(patches) < 2 or len(orig_masks) != len(patches):
        return {}
    x0, y0, cw, ch = canvas
    if cw < 16 or ch < 16:
        return {}

    scale = min(1.0, float(work_max_dim) / max(cw, ch))
    sw, sh = max(16, round(cw * scale)), max(16, round(ch * scale))
    max_shift = float(np.clip(min(sw, sh) * max_shift_frac, 10.0, 40.0))
    band_px = float(np.clip(min(sw, sh) * band_frac, 28.0, 110.0))

    s_grays: list[np.ndarray] = []
    s_origs: list[np.ndarray] = []
    s_boxes: list[tuple[int, int, int, int]] = []
    owner = np.full((sh, sw), -1, np.int32)

    for k, (p, om) in enumerate(zip(patches, orig_masks)):
        ph, pw = p.mask.shape[:2]
        nw, nh = max(1, round(pw * scale)), max(1, round(ph * scale))
        dx = int(round((p.corner[0] - x0) * scale))
        dy = int(round((p.corner[1] - y0) * scale))
        resized = cv2.resize(p.image, (nw, nh), interpolation=cv2.INTER_AREA)
        if resized.dtype != np.uint8:
            resized = np.clip(resized, 0, 255).astype(np.uint8)
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        om_s = cv2.resize(om, (nw, nh), interpolation=cv2.INTER_NEAREST) > 0
        sm_s = cv2.resize(p.mask, (nw, nh), interpolation=cv2.INTER_NEAREST) > 0
        s_grays.append(gray)
        s_origs.append(om_s)
        s_boxes.append((dx, dy, nw, nh))
        sx0, sy0 = max(0, -dx), max(0, -dy)
        dx0, dy0 = max(0, dx), max(0, dy)
        rw = min(nw - sx0, sw - dx0)
        rh = min(nh - sy0, sh - dy0)
        if rw > 0 and rh > 0:
            owner[dy0:dy0 + rh, dx0:dx0 + rw][sm_s[sy0:sy0 + rh, sx0:sx0 + rw]] = k

    # 인접한 소유자 경계별로 이음선 픽셀 좌표를 모은다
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

    dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    try:
        dis.setFinestScale(1)
        dis.setVariationalRefinementIterations(5)
    except AttributeError:
        pass
    pad_roi = int(np.ceil(max_shift * 2.0)) + 16
    strip_kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))

    for (a_id, b_id), chunks in pairs_coords.items():
        pts = np.vstack(chunks)
        if len(pts) < 10:
            continue
        ax, ay, aw, ah = s_boxes[a_id]
        bx, by, bw, bh = s_boxes[b_id]
        rx0 = max(ax, bx, int(pts[:, 0].min()) - pad_roi)
        ry0 = max(ay, by, int(pts[:, 1].min()) - pad_roi)
        rx1 = min(ax + aw, bx + bw, int(pts[:, 0].max()) + pad_roi + 1)
        ry1 = min(ay + ah, by + bh, int(pts[:, 1].max()) + pad_roi + 1)
        rw, rh = rx1 - rx0, ry1 - ry0
        if rw < 16 or rh < 16:
            continue

        ga = s_grays[a_id][ry0 - ay:ry1 - ay, rx0 - ax:rx1 - ax]
        gb = s_grays[b_id][ry0 - by:ry1 - by, rx0 - bx:rx1 - bx]
        oa = s_origs[a_id][ry0 - ay:ry1 - ay, rx0 - ax:rx1 - ax]
        ob = s_origs[b_id][ry0 - by:ry1 - by, rx0 - bx:rx1 - bx]
        ov = oa & ob
        if int(ov.sum()) < 64:
            continue

        # 겹침 영역 내부의 평균·대비를 맞춰 노출 차이가 흐름을 끌지 않게 한다
        ma, sa_std = float(ga[ov].mean()), max(float(ga[ov].std()), 1.0)
        mb, sb_std = float(gb[ov].mean()), max(float(gb[ov].std()), 1.0)
        gb_norm = np.clip((gb.astype(np.float32) - mb) * (sa_std / sb_std) + ma, 0, 255).astype(np.uint8)
        ga_in = ga.copy()
        gb_in = gb_norm.copy()
        mean_u8 = int(np.clip(round(ma), 0, 255))
        ga_in[~ov] = mean_u8
        gb_in[~ov] = mean_u8

        f_ab = dis.calc(ga_in, gb_in, None)
        f_ba = dis.calc(gb_in, ga_in, None)

        yy_r, xx_r = np.mgrid[0:rh, 0:rw].astype(np.float32)
        fx, fy = f_ab[..., 0], f_ab[..., 1]
        mag = np.hypot(fx, fy)

        bwx = cv2.remap(f_ba[..., 0], xx_r + fx, yy_r + fy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        bwy = cv2.remap(f_ba[..., 1], xx_r + fx, yy_r + fy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        fb_err = np.hypot(fx + bwx, fy + bwy)

        ga_mid = cv2.remap(ga_in, xx_r - 0.5 * fx, yy_r - 0.5 * fy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        gb_mid = cv2.remap(gb_in, xx_r + 0.5 * fx, yy_r + 0.5 * fy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        err_before = np.abs(ga_in.astype(np.float32) - gb_in.astype(np.float32))
        err_after = np.abs(ga_mid.astype(np.float32) - gb_mid.astype(np.float32))
        in_a = cv2.remap(oa.astype(np.float32), xx_r - 0.5 * fx, yy_r - 0.5 * fy, cv2.INTER_LINEAR) > 0.9
        in_b = cv2.remap(ob.astype(np.float32), xx_r + 0.5 * fx, yy_r + 0.5 * fy, cv2.INTER_LINEAR) > 0.9

        # 매끈한 하늘 표류와 움직이는 사람(가려짐)을 함께 배제하는 4중 검증
        good = (ov & in_a & in_b
                & (mag <= max_shift)
                & (fb_err <= np.maximum(2.5, 0.25 * mag))
                & (err_after <= 28.0)
                & ((mag < 1.5) | ((err_before - err_after >= 1.0) & (err_after <= err_before * 0.75))))
        if int(good.sum()) < 20:
            continue

        conf = good.astype(np.float32) * np.exp(-0.5 * (fb_err / 2.2) ** 2) * np.exp(-0.5 * (err_after / 16.0) ** 2)
        s_mask = np.zeros((rh, rw), np.uint8)
        s_mask[np.clip(pts[:, 1] - ry0, 0, rh - 1), np.clip(pts[:, 0] - rx0, 0, rw - 1)] = 255
        s_strip = cv2.dilate(s_mask, strip_kern) > 0

        c_s = cv2.GaussianBlur(conf, (7, 7), 0)
        fx_s = cv2.GaussianBlur(fx * conf, (7, 7), 0) / np.maximum(c_s, 1e-6)
        fy_s = cv2.GaussianBlur(fy * conf, (7, 7), 0) / np.maximum(c_s, 1e-6)
        w_strip = np.where(s_strip & (c_s > 0.04), c_s, 0.0).astype(np.float32)

        acc_x[a_id][ry0 - ay:ry1 - ay, rx0 - ax:rx1 - ax] += (-0.5 * fx_s) * w_strip
        acc_y[a_id][ry0 - ay:ry1 - ay, rx0 - ax:rx1 - ax] += (-0.5 * fy_s) * w_strip
        acc_w[a_id][ry0 - ay:ry1 - ay, rx0 - ax:rx1 - ax] += w_strip
        seam_bin[a_id][ry0 - ay:ry1 - ay, rx0 - ax:rx1 - ax] |= s_mask

        acc_x[b_id][ry0 - by:ry1 - by, rx0 - bx:rx1 - bx] += (0.5 * fx_s) * w_strip
        acc_y[b_id][ry0 - by:ry1 - by, rx0 - bx:rx1 - bx] += (0.5 * fy_s) * w_strip
        acc_w[b_id][ry0 - by:ry1 - by, rx0 - bx:rx1 - bx] += w_strip
        seam_bin[b_id][ry0 - by:ry1 - by, rx0 - bx:rx1 - bx] |= s_mask

    warps: dict[int, SeamWarp] = {}
    sigma = max(4.0, band_px * 0.45)
    sigma_lo = max(2.0, sigma * 0.22)
    for k, p in enumerate(patches):
        if not seam_bin[k].any() or float(acc_w[k].max()) < 1e-4:
            continue
        wb = cv2.GaussianBlur(acc_w[k], (0, 0), sigma)
        fx = cv2.GaussianBlur(acc_x[k], (0, 0), sigma) / np.maximum(wb, 1e-5)
        fy = cv2.GaussianBlur(acc_y[k], (0, 0), sigma) / np.maximum(wb, 1e-5)

        wb_lo = cv2.GaussianBlur(acc_w[k], (0, 0), sigma_lo)
        fx_lo = cv2.GaussianBlur(acc_x[k], (0, 0), sigma_lo) / np.maximum(wb_lo, 1e-5)
        fy_lo = cv2.GaussianBlur(acc_y[k], (0, 0), sigma_lo) / np.maximum(wb_lo, 1e-5)
        alpha_lo = np.clip(wb_lo / (wb_lo + 0.02), 0.0, 1.0)
        fx = alpha_lo * fx_lo + (1.0 - alpha_lo) * fx
        fy = alpha_lo * fy_lo + (1.0 - alpha_lo) * fy

        support = np.clip(wb / 0.005, 0.0, 1.0)
        d_seam = cv2.distanceTransform((seam_bin[k] == 0).astype(np.uint8), cv2.DIST_L2, 3)
        decay = 0.5 * (1.0 + np.cos(np.pi * np.clip(d_seam / band_px, 0.0, 1.0)))

        fx *= decay * support
        fy *= decay * support
        d_edge = cv2.distanceTransform(s_origs[k].astype(np.uint8), cv2.DIST_L2, 3)
        edge_ok = np.clip((d_edge - 1.0) / np.maximum(np.hypot(fx, fy), 1.0), 0.0, 1.0)
        fx *= edge_ok
        fy *= edge_ok

        for _ in range(5):
            jxx = 1.0 + np.gradient(fx, axis=1)
            jyy = 1.0 + np.gradient(fy, axis=0)
            jxy = np.gradient(fx, axis=0)
            jyx = np.gradient(fy, axis=1)
            if float((jxx * jyy - jxy * jyx).min()) >= 0.30:
                break
            fx = cv2.GaussianBlur(fx, (0, 0), 3.0) * 0.88
            fy = cv2.GaussianBlur(fy, (0, 0), 3.0) * 0.88

        fx_ref = (fx / scale).astype(np.float32)
        fy_ref = (fy / scale).astype(np.float32)
        if float(np.hypot(fx_ref, fy_ref).max()) < 0.25:
            continue
        ph, pw = p.image.shape[:2]
        warps[p.image_id] = SeamWarp(
            dx=fx_ref,
            dy=fy_ref,
            corner=p.corner,
            ref_size=(pw, ph),
        )
    return warps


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

    if float(mag.max()) < 0.1:
        return img

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    map_x = xx + dx_t
    map_y = yy + dy_t
    if orig_mask.size == h * w and not orig_mask.all():
        alpha = cv2.remap((orig_mask > 0).astype(np.float32), map_x, map_y,
                          cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        edge = alpha < 0.99
        if edge.any():
            pull = np.clip((alpha[edge] - 0.5) * 2.0, 0.0, 1.0)
            dx_t[edge] *= pull
            dy_t[edge] *= pull
            map_x = xx + dx_t
            map_y = yy + dy_t

    return cv2.remap(img, map_x, map_y, interp, borderMode=cv2.BORDER_REPLICATE)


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

    # 속도를 위해 축소해 인페인팅한 뒤 다시 키운다. 얇은 조각도 살아남도록 AREA 를 쓴다.
    scale = 0.1
    h, w = img.shape[:2]
    sh, sw = max(2, int(h * scale)), max(2, int(w * scale))

    small_img = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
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


def blend(patches: list[Patch], canvas: tuple[int, int, int, int],
          mode: str = "multiband", num_bands: int = 5,
          feather_sharpness: float = 0.02) -> tuple[np.ndarray, np.ndarray]:
    """패치들을 하나의 캔버스로 합친다. (BGR uint8, 마스크) 를 돌려준다."""
    x0, y0, cw, ch = canvas
    usable = [p for p in patches if p.mask.size and p.mask.any()]
    if not usable or cw < 1 or ch < 1:
        return np.zeros((max(1, ch), max(1, cw), 3), np.uint8), np.zeros((max(1, ch), max(1, cw)), np.uint8)

    if mode == "none" or len(usable) == 1:
        out = np.zeros((ch, cw, 3), np.uint8)
        acc = np.zeros((ch, cw), np.uint8)
        for p in usable:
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

        blender.prepare((x0, y0, cw, ch))
        for p in usable:
            feed_img = _extrapolate_edges(p.image, p.mask) if mode == "multiband" else p.image
            blender.feed(feed_img.astype(np.int16), p.mask, p.corner)

        result, result_mask = blender.blend(None, None)
        result = np.clip(np.asarray(result), 0, 255).astype(np.uint8)
        return result, np.asarray(result_mask)
    except cv2.error:
        out = np.zeros((ch, cw, 3), np.uint8)
        acc = np.zeros((ch, cw), np.uint8)
        for p in usable:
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
