"""특징점 검출·매칭 — 자동 제어점 생성.

오매칭을 줄이려고 세 가지를 쓴다.

  1. 자기-모호 특징점 사전 제거
     같은 이미지 안에서 디스크립터가 너무 비슷한 점들을 매칭 전에 미리 버린다.
     나뭇잎·벽돌 등 반복 패턴이 만드는 오매칭의 근본 원인을 차단한다.

  2. 양방향 일관성 검증 (상호 최근접)
     A→B 최근접과 B→A 최근접이 서로를 가리킬 때만 유효 매칭으로 받아들인다.
     한쪽만 닮은 허위 매칭을 걸러내 RANSAC 의 부담을 줄인다.

  3. 제어점 서브픽셀 정밀 조정
     RANSAC 을 통과한 제어점에 대해 원본 프록시의 작은 패치를 잘라 NCC
     (정규화 교차 상관)로 ±수 픽셀 범위를 탐색해 가장 잘 맞는 위치를 찾는다.
     번들 조정의 정밀도가 올라가 이음새가 줄어든다.

이미지가 수백 장인 기가픽셀 작업에서 모든 쌍을 매칭하면 O(n^2) 로 터진다.
그래서 Brown & Lowe 의 "Recognising Panoramas" 방식을 쓴다.

  1. 모든 이미지의 디스크립터를 하나의 FLANN 인덱스에 넣는다.
  2. 각 디스크립터의 최근접 이웃 k 개를 찾아 어떤 이미지 쌍이 겹치는지 투표한다.
  3. 표를 많이 받은 쌍만 RANSAC 기하 검증을 돌린다.

이러면 매칭 비용이 쌍 수가 아니라 전체 특징점 수에 비례한다.
"""

from __future__ import annotations

import os
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, asdict
from pathlib import Path

import cv2
import numpy as np

from . import sysmem


@dataclass
class ControlPoint:
    """제어점 한 쌍. 좌표는 항상 '원본 픽셀' 기준으로 저장한다."""

    img_a: int
    img_b: int
    xa: float
    ya: float
    xb: float
    yb: float
    kind: str = "auto"          # auto | manual | vertical | horizontal
    weight: float = 1.0
    enabled: bool = True
    error: float = 0.0          # 최근 번들 조정의 잔차(픽셀)
    auto_off: bool = False      # 정렬이 이상치로 꺼 둔 점 (다시 정렬할 때 후보로 다시 평가한다)

    def to_dict(self) -> dict:
        return asdict(self)


# FLANN 랜덤 kd-트리는 분할 축을 난수로 고른다. 시드를 고정하지 않으면 같은 사진도 실행마다 다른 이웃을
# 내서 제어점이 달라지고, 그 위에서 푸는 렌즈 묶음과 이상치 제거까지 매번 다른 해로 갔다.
# OpenCV 의 난수는 스레드마다 따로라서, 색인을 만드는 바로 그 스레드에서 시드를 정해야 한다.
FLANN_SEED = 20240


def _flann_index(desc: np.ndarray):
    cv2.setRNGSeed(FLANN_SEED)
    return cv2.flann_Index(desc, dict(algorithm=1, trees=4))


@dataclass
class FeatureSet:
    image_id: int
    keypoints: np.ndarray       # (N,2) 프록시 좌표
    descriptors: np.ndarray     # (N,128) float32
    scale: float                # 프록시 -> 원본 배율
    size: tuple[int, int]       # 프록시 (w, h)


def detect(image: np.ndarray, image_id: int, scale: float,
           max_features: int = 5000, mask: np.ndarray | None = None) -> FeatureSet:
    """프록시 한 장에서 SIFT 특징점을 뽑고 공간적으로 고르게 분산시킨다.

    대비가 강한 곳(예: 죽녹원의 굵은 대나무 줄기)에만 특징점이 몰리면,
    사진의 가장자리나 하늘/땅 부분은 제어점이 없어 스티칭이 어긋난다.
    이미지를 격자로 나누어 각 구역마다 골고루 특징점을 남긴다.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    # 충분히 많이 뽑은 뒤 격자 필터링으로 솎아낸다
    sift = cv2.SIFT_create(nfeatures=int(max_features * 1.5), contrastThreshold=0.012, edgeThreshold=16)
    kps, desc = sift.detectAndCompute(gray, mask)
    if desc is None or len(kps) == 0:
        return FeatureSet(image_id, np.zeros((0, 2), np.float32),
                          np.zeros((0, 128), np.float32), scale, (gray.shape[1], gray.shape[0]))

    pts = np.array([k.pt for k in kps], dtype=np.float32)
    desc = np.asarray(desc, dtype=np.float32)
    
    # 응답(response) 값이 강한 순서대로 정렬
    responses = np.array([k.response for k in kps], dtype=np.float32)
    order = np.argsort(-responses)
    pts = pts[order]
    desc = desc[order]

    # --- 공간적 고른 분산 (Grid-based distribution) ---
    # 이미지를 8x8 격자로 나누고 각 칸마다 할당량을 두어 특징점이 한곳에 몰리는 것을 막는다.
    grid_size = 8
    h, w = gray.shape
    cell_w, cell_h = w / grid_size, h / grid_size
    per_cell = max(1, max_features // (grid_size * grid_size))
    
    counts = defaultdict(int)
    keep = []
    for i, (x, y) in enumerate(pts):
        gx, gy = int(x // cell_w), int(y // cell_h)
        if counts[(gx, gy)] < per_cell:
            counts[(gx, gy)] += 1
            keep.append(i)
        if len(keep) >= max_features:
            break
            
    # 할당량을 못 채운 칸이 있으면, 남은 특징점 중에서 강한 순서대로 추가로 채운다
    if len(keep) < max_features:
        keep_set = set(keep)
        for i in range(len(pts)):
            if len(keep) >= max_features:
                break
            if i not in keep_set:
                keep.append(i)
                keep_set.add(i)

    keep = np.array(keep, dtype=int)
    pts = pts[keep]
    desc = desc[keep]

    # RootSIFT: L1 정규화 후 제곱근. 유클리드 거리가 곧 헬링거 거리가 되어 매칭이 는다.
    desc /= np.maximum(desc.sum(axis=1, keepdims=True), 1e-7)
    desc = np.sqrt(desc)

    # 반복 패턴이 만드는 오매칭을 뿌리에서 자른다 (_remove_self_ambiguous 참고)
    if len(desc) > 10:
        pts, desc = _remove_self_ambiguous(pts, desc)

    return FeatureSet(image_id, pts, desc, scale, (gray.shape[1], gray.shape[0]))


def _remove_self_ambiguous(pts: np.ndarray, desc: np.ndarray,
                           ratio_thresh: float = 0.95,
                           min_dist: float = 30.0) -> tuple[np.ndarray, np.ndarray]:
    """같은 이미지 안에서 너무 비슷한 디스크립터를 가진 점을 제거한다.

    나뭇잎, 창문, 벽돌 등 반복 패턴의 특징점은 이미지 내부에 자기와
    거의 똑같은 디스크립터가 여러 개 존재한다. 이런 점은 다른 이미지의
    비슷한 반복 패턴과도 쉽게 매칭되어 대량 오매칭의 원인이 된다.

    1-NN (자기 자신 제외) 거리 / 2-NN 거리 비율이 ratio_thresh 이상이면서
    물리적 거리가 min_dist 이상이면 모호한 점으로 판단해 제거한다.
    (물리적으로 가까운 점은 텍스처 경계의 정상적 중복이다.)
    """
    n = len(desc)
    if n < 3:
        return pts, desc

    # 이미지 내부 KNN (자기 자신 포함 3개)
    index = _flann_index(desc)
    k = min(3, n)
    idx, dist = index.knnSearch(desc, k, params=dict(checks=32))
    dist = np.sqrt(np.maximum(dist, 0.0))

    if k < 3:
        return pts, desc
    d1 = dist[:, 1]
    d2 = dist[:, 2]
    nn_idx = idx[:, 1]
    valid_nn = (nn_idx >= 0) & (nn_idx < n)
    zero_d2 = d2 < 1e-9
    ratio = d1 / np.maximum(d2, 1e-12)
    spatial = np.zeros(n, dtype=np.float32)
    if valid_nn.any():
        spatial[valid_nn] = np.linalg.norm(pts[valid_nn] - pts[nn_idx[valid_nn]], axis=1)
    ambiguous = zero_d2 | ((ratio > ratio_thresh) & valid_nn & (spatial > min_dist))
    return pts[~ambiguous], desc[~ambiguous]


# ---------------------------------------------------------------- 후보 쌍 찾기

def _match_pair_flann(desc_a: np.ndarray, tree_b, lock_b: threading.Lock,
                      desc_b: np.ndarray, tree_a, lock_a: threading.Lock,
                      ratio: float = 0.82) -> list[tuple[int, int]]:
    """두 이미지 사이에서 직접 k=2 Lowe 비율 검증 + 상호 최근접 매칭을 수행한다."""
    if len(desc_a) < 2 or len(desc_b) < 2:
        return []
    with lock_b:
        idx_ab, d2_ab = tree_b.knnSearch(desc_a, 2, params=dict(checks=32))
    with lock_a:
        idx_ba, d2_ba = tree_a.knnSearch(desc_b, 2, params=dict(checks=32))

    d2_ab = np.maximum(d2_ab, 0.0)
    d2_ba = np.maximum(d2_ba, 0.0)
    r2 = ratio * ratio

    valid_a = (idx_ab[:, 0] >= 0) & (idx_ab[:, 1] >= 0) & (d2_ab[:, 0] <= r2 * d2_ab[:, 1])
    valid_b = (idx_ba[:, 0] >= 0) & (idx_ba[:, 1] >= 0) & (d2_ba[:, 0] <= r2 * d2_ba[:, 1])

    best_b_for_a = idx_ab[:, 0]
    best_a_for_b = idx_ba[:, 0]

    qa = np.flatnonzero(valid_a)
    tb = best_b_for_a[qa]
    mutual = valid_b[tb] & (best_a_for_b[tb] == qa)
    qa, tb = qa[mutual], tb[mutual]
    return list(zip(qa.tolist(), tb.tolist()))


def _shortlist_pairs(usable: list[FeatureSet], max_pairs_per_image: int,
                     progress=None, chunk: int = 8192) -> list[tuple[int, int]]:
    """이미지가 많을 때 전역 FLANN 으로 겹칠 가능성이 높은 쌍 인덱스 (i, j) 목록을 추린다."""
    n_img = len(usable)
    if n_img <= 12:
        return [(i, j) for i in range(n_img) for j in range(i + 1, n_img)]

    all_desc = np.ascontiguousarray(np.vstack([s.descriptors for s in usable]), np.float32)
    owner = np.concatenate([np.full(len(s.descriptors), i, np.int32) for i, s in enumerate(usable)])
    n = len(all_desc)
    k = min(32, n)
    index = _flann_index(all_desc)

    pair_votes: dict[tuple[int, int], int] = defaultdict(int)
    for start in range(0, n, chunk):
        stop = min(n, start + chunk)
        idx, dist = index.knnSearch(all_desc[start:stop], k, params=dict(checks=40))
        dist = np.sqrt(np.maximum(dist, 0.0))
        # 행마다 마지막(k번째) 거리보다 뚜렷하게 가까운 다른 이미지 이웃에만 투표한다.
        d_floor = np.maximum(dist[:, -1:] * 0.88, 1e-6)
        q_owners = owner[start:stop][:, None]
        t_owners = np.where(idx >= 0, owner[np.maximum(idx, 0)], -1)
        good = (idx >= 0) & (t_owners != q_owners) & (dist < d_floor)
        qs, cols = np.where(good)
        q_own = q_owners[qs, 0]
        t_own = t_owners[qs, cols]
        a = np.minimum(q_own, t_own)
        b = np.maximum(q_own, t_own)
        pairs_flat = a.astype(np.int64) * n_img + b.astype(np.int64)
        uniq, cnts = np.unique(pairs_flat, return_counts=True)
        for key, cnt in zip(uniq.tolist(), cnts.tolist()):
            pair_votes[(key // n_img, key % n_img)] += cnt
        if progress:
            progress(stop / n, f"겹치는 쌍 후보 추리는 중… {stop * 100 // n}%")
    del index

    per_image: dict[int, list[tuple[int, tuple[int, int]]]] = defaultdict(list)
    for pair, cnt in pair_votes.items():
        per_image[pair[0]].append((cnt, pair))
        per_image[pair[1]].append((cnt, pair))
    allowed: set[tuple[int, int]] = set()
    limit = max(max_pairs_per_image, 14)
    for _, lst in per_image.items():
        lst.sort(reverse=True)
        for _, pair in lst[:limit]:
            allowed.add(pair)
    return sorted(allowed)


def candidate_pairs(sets: list[FeatureSet], neighbors: int = 12,
                    min_votes: int = 8,
                    max_pairs_per_image: int = 12,
                    progress=None,
                    chunk: int = 8192) -> dict[tuple[int, int], list[tuple[int, int]]]:
    """겹칠 법한 쌍과 깨끗한 쌍별 상호 최근접 매칭을 찾는다.

    예전 전역 방식은 한 이미지에 이웃이 1개만 걸리면 Lowe 비율 검증을 건너뛰어
    관련 없는 쌍까지 오매칭 수백 개로 넘치게 만들었고, 렌즈 왜곡이 있는 실제
    인접 쌍이 RANSAC 을 통과하지 못해 파노라마가 조각으로 끊겼다. 이제 후보 쌍을
    추린 뒤 쌍마다 직접 k=2 비율 검증과 상호 일관성을 수행한다.
    """
    usable = [s for s in sets if len(s.descriptors) >= 8]
    if len(usable) < 2:
        return {}

    shortlist = _shortlist_pairs(usable, max(neighbors, max_pairs_per_image), progress, chunk)
    if not shortlist:
        return {}

    descs = [np.ascontiguousarray(s.descriptors, np.float32) for s in usable]
    trees = [_flann_index(d) for d in descs]
    locks = [threading.Lock() for _ in usable]
    img_ids = [s.image_id for s in usable]

    def _run(pair_ij):
        i, j = pair_ij
        m = _match_pair_flann(descs[i], trees[j], locks[j], descs[j], trees[i], locks[i])
        return i, j, m

    votes: dict[tuple[int, int], list[tuple[int, int]]] = {}
    n_workers = max(1, min(len(shortlist), os.cpu_count() or 4))
    done = 0
    with ThreadPoolExecutor(max_workers=n_workers) as pool:
        futs = [pool.submit(_run, p) for p in shortlist]
        for fut in as_completed(futs):
            i, j, m = fut.result()
            done += 1
            if len(m) >= min_votes:
                a_gi, b_gi = img_ids[i], img_ids[j]
                if a_gi < b_gi:
                    votes[(a_gi, b_gi)] = m
                else:
                    votes[(b_gi, a_gi)] = [(b_idx, a_idx) for a_idx, b_idx in m]
            if progress:
                progress(0.5 + 0.5 * done / len(shortlist), f"쌍 매칭 {done}/{len(shortlist)}")

    if len(usable) <= 12:
        return votes

    per_image: dict[int, list[tuple[int, tuple[int, int]]]] = defaultdict(list)
    for pair, m in votes.items():
        per_image[pair[0]].append((len(m), pair))
        per_image[pair[1]].append((len(m), pair))
    allowed: set[tuple[int, int]] = set()
    for _, lst in per_image.items():
        lst.sort(reverse=True)
        for _, pair in lst[:max_pairs_per_image]:
            allowed.add(pair)
    return {pair: votes[pair] for pair in allowed}


# ---------------------------------------------------------------- 기하 검증

def verify_pair(fa: FeatureSet, fb: FeatureSet, matches: list[tuple[int, int]],
                reproj_thresh: float = 8.0, min_inliers: int = 12,
                max_points: int = 40) -> list[ControlPoint]:
    """RANSAC 호모그래피로 매칭을 검증하고 제어점으로 만든다.

    렌즈 방사 왜곡이 있는 광각 사진은 평면 호모그래피에서 가장자리가 수 픽셀씩
    휘므로, 임계값을 넉넉히 두어야 번들 조정이 왜곡 계수를 풀 수 있는
    모서리 제어점까지 살아남는다. 소수 인라이어(min_inliers < 12)를 허용할 때는
    기하 분포·야코비안 조건수로 허위 매칭을 엄격히 걸러낸다.
    """
    if len(matches) < min_inliers:
        return []
    ia = np.array([m[0] for m in matches], np.int32)
    ib = np.array([m[1] for m in matches], np.int32)
    pa, pb = fa.keypoints[ia], fb.keypoints[ib]

    cv2.setRNGSeed(FLANN_SEED + 7919 * fa.image_id + fb.image_id)   # 쌍마다 고정 (스레드 순서와 무관)
    H, mask = cv2.findHomography(pa, pb, cv2.USAC_MAGSAC, reproj_thresh,
                                 maxIters=8000, confidence=0.9995)
    if H is None or mask is None:
        return []
    inl = mask.ravel().astype(bool)
    w_out = H[2, 0] * pa[:, 0] + H[2, 1] * pa[:, 1] + H[2, 2]
    if inl.any() and float(np.median(w_out[inl])) < 0:
        H = -H
        w_out = -w_out
    if float(np.linalg.det(H)) <= 1e-8:
        return []
    inl = inl & (w_out > 1e-6)
    n_in, n_f = int(inl.sum()), len(matches)
    if n_in < min_inliers or (n_in < 20 and n_in < 0.08 * n_f):
        return []

    pa_in, pb_in = pa[inl], pb[inl]
    if n_in < 12:
        if (min(float(np.ptp(pa_in[:, 0])), float(np.ptp(pa_in[:, 1]))) < 20.0
                or min(float(np.ptp(pb_in[:, 0])), float(np.ptp(pb_in[:, 1]))) < 20.0):
            return []
        c = pa_in.mean(axis=0).astype(np.float64)
        probes = np.array([c, c + [1.0, 0.0], c + [0.0, 1.0]], np.float64)
        hom = H @ np.vstack([probes.T, np.ones(3, np.float64)])
        if np.any(np.abs(hom[2]) < 1e-6):
            return []
        proj = (hom[:2] / hom[2:3]).T
        J = np.column_stack([proj[1] - proj[0], proj[2] - proj[0]])
        sv = np.linalg.svd(J, compute_uv=False)
        if (not np.isfinite(sv).all()
                or sv[1] < 0.25 or sv[1] > 4.0
                or sv[0] < 0.25 or sv[0] > 4.0
                or sv[0] / max(sv[1], 1e-9) > 4.5):
            return []

    pa, pb = pa_in, pb_in
    if len(pa) > max_points:
        pa, pb = _spatial_thin(pa, pb, fa.size, max_points)

    return [ControlPoint(fa.image_id, fb.image_id,
                         float(x1 * fa.scale), float(y1 * fa.scale),
                         float(x2 * fb.scale), float(y2 * fb.scale))
            for (x1, y1), (x2, y2) in zip(pa, pb)]


def _spatial_thin(pa: np.ndarray, pb: np.ndarray, size: tuple[int, int],
                  target: int) -> tuple[np.ndarray, np.ndarray]:
    """제어점이 한쪽에 뭉치면 번들 조정이 그 구역만 맞춘다. 격자로 고르게 남긴다."""
    w, h = size
    g = max(1, int(np.ceil(np.sqrt(target))))
    cell = defaultdict(list)
    for i, (x, y) in enumerate(pa):
        cell[(min(g - 1, int(x / w * g)), min(g - 1, int(y / h * g)))].append(i)
    picked: list[int] = []
    per = max(1, target // max(1, len(cell)))
    for _, ids in cell.items():
        picked.extend(ids[:per])
    if len(picked) < target:
        rest = [i for i in range(len(pa)) if i not in set(picked)]
        picked.extend(rest[:target - len(picked)])
    picked = picked[:target]
    return pa[picked], pb[picked]


# ---------------------------------------------------------------- 서브픽셀 정밀 조정

def fine_tune_points(cps: list[ControlPoint],
                     proxies: dict[int, np.ndarray],
                     scales: dict[int, float],
                     patch_radius: int = 16,
                     search_radius: int = 4) -> list[ControlPoint]:
    """NCC 패치 매칭으로 제어점의 서브픽셀 정밀도를 보정한다 (수동 미세조정/테스트용)."""
    grays = {i: (cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) if im.ndim == 3 else im)
             for i, im in proxies.items()}

    def _tune_one(cp: ControlPoint) -> ControlPoint:
        if cp.img_a not in grays or cp.img_b not in grays:
            return cp
        sa = scales.get(cp.img_a, 1.0)
        sb = scales.get(cp.img_b, 1.0)
        if sa <= 0 or sb <= 0:
            return cp

        xa_p, ya_p = cp.xa / sa, cp.ya / sa
        xb_p, yb_p = cp.xb / sb, cp.yb / sb

        dx, dy, score = _ncc_refine(grays[cp.img_a], grays[cp.img_b],
                                     xa_p, ya_p, xb_p, yb_p,
                                     patch_radius, search_radius)
        if score > 0.7:
            return ControlPoint(
                cp.img_a, cp.img_b,
                cp.xa, cp.ya,
                float((xb_p + dx) * sb), float((yb_p + dy) * sb),
                cp.kind, cp.weight, cp.enabled, cp.error,
            )
        return cp

    with ThreadPoolExecutor(max_workers=os.cpu_count() or 4) as pool:
        refined = list(pool.map(_tune_one, cps))
    return refined


def _ncc_refine(img_a: np.ndarray, img_b: np.ndarray,
                xa: float, ya: float, xb: float, yb: float,
                patch_r: int, search_r: int) -> tuple[float, float, float]:
    """img_a 의 (xa, ya) 주변 패치를 img_b 에서 포물선 서브픽셀 NCC 탐색해 오프셋을 반환한다."""
    ha, wa = img_a.shape[:2]
    hb, wb = img_b.shape[:2]

    ga = cv2.cvtColor(img_a, cv2.COLOR_BGR2GRAY) if img_a.ndim == 3 else img_a
    gb = cv2.cvtColor(img_b, cv2.COLOR_BGR2GRAY) if img_b.ndim == 3 else img_b

    ax, ay = int(round(xa)), int(round(ya))
    r = patch_r
    if ax - r < 0 or ay - r < 0 or ax + r >= wa or ay + r >= ha:
        return 0.0, 0.0, 0.0
    template = ga[ay - r:ay + r + 1, ax - r:ax + r + 1].astype(np.float32)

    bx, by = int(round(xb)), int(round(yb))
    s = search_r
    x0 = max(0, bx - r - s)
    y0 = max(0, by - r - s)
    x1 = min(wb, bx + r + s + 1)
    y1 = min(hb, by + r + s + 1)
    if x1 - x0 < template.shape[1] or y1 - y0 < template.shape[0]:
        return 0.0, 0.0, 0.0
    search_area = gb[y0:y1, x0:x1].astype(np.float32)

    result = cv2.matchTemplate(search_area, template, cv2.TM_CCOEFF_NORMED)
    _, max_val, _, max_loc = cv2.minMaxLoc(result)

    mx, my = float(max_loc[0]), float(max_loc[1])
    rh, rw = result.shape[:2]
    ix, iy = max_loc
    if 0 < ix < rw - 1:
        denom = result[iy, ix - 1] - 2.0 * result[iy, ix] + result[iy, ix + 1]
        if denom < -1e-6:
            mx += float(np.clip(0.5 * (result[iy, ix - 1] - result[iy, ix + 1]) / denom, -0.5, 0.5))
    if 0 < iy < rh - 1:
        denom = result[iy - 1, ix] - 2.0 * result[iy, ix] + result[iy + 1, ix]
        if denom < -1e-6:
            my += float(np.clip(0.5 * (result[iy - 1, ix] - result[iy + 1, ix]) / denom, -0.5, 0.5))

    # 템플릿 중심이 (ax, ay)로 반올림됐으므로 목표 중심에서의 분수 오차를 함께 보정한다.
    best_x = x0 + mx + r + (xa - ax)
    best_y = y0 + my + r + (ya - ay)
    return float(best_x - xb), float(best_y - yb), float(max_val)


def _detect_low_contrast(image: np.ndarray, image_id: int, scale: float) -> FeatureSet:
    """천정 구름·연한 하늘처럼 대비가 약해 일반 SIFT 로 끊긴 이미지를 위해 CLAHE 후 재검출한다."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    enh = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(gray)
    sift = cv2.SIFT_create(nfeatures=4000, contrastThreshold=0.004, edgeThreshold=24)
    kps, desc = sift.detectAndCompute(enh, None)
    if desc is None or len(kps) == 0:
        return FeatureSet(image_id, np.zeros((0, 2), np.float32),
                          np.zeros((0, 128), np.float32), scale, (gray.shape[1], gray.shape[0]))
    pts = np.array([k.pt for k in kps], dtype=np.float32)
    desc = np.asarray(desc, dtype=np.float32)
    desc /= np.maximum(desc.sum(axis=1, keepdims=True), 1e-7)
    desc = np.sqrt(desc)
    return FeatureSet(image_id, pts, desc, scale, (gray.shape[1], gray.shape[0]))


def _match_pair_bf(da: np.ndarray, db: np.ndarray, ratio: float = 0.86) -> list[tuple[int, int]]:
    """정확한 상호 최근접 k=2 Lowe 비율 검증(BFMatcher)으로 약한 천정 다리 쌍을 놓치지 않는다."""
    if len(da) < 2 or len(db) < 2:
        return []
    bf = cv2.BFMatcher(cv2.NORM_L2)
    ab = bf.knnMatch(da, db, k=2)
    ba = bf.knnMatch(db, da, k=2)
    best_b: dict[int, int] = {}
    for pair in ab:
        if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance:
            best_b[pair[0].queryIdx] = pair[0].trainIdx
    best_a: dict[int, int] = {}
    for pair in ba:
        if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance:
            best_a[pair[0].queryIdx] = pair[0].trainIdx
    return [(qi, ti) for qi, ti in best_b.items() if best_a.get(ti) == qi]


def _bridge_disconnected(sets: list[FeatureSet], tested: set[tuple[int, int]],
                         cps: list[ControlPoint],
                         proxies: dict[int, np.ndarray] | None = None,
                         scales: dict[int, float] | None = None) -> tuple[list[ControlPoint], int]:
    """끊어진 그룹이나 고립된 사진이 있으면 그룹 간 다리 쌍을 직접 매칭해 잇는다."""
    usable = [s for s in sets if len(s.descriptors) >= 8]
    all_ids = [s.image_id for s in sets]
    if len(all_ids) < 2:
        return [], 0
    by_id = {s.image_id: s for s in usable}
    adj: dict[int, set[int]] = {i: set() for i in all_ids}
    for c in cps:
        if c.img_a in adj and c.img_b in adj and c.img_a != c.img_b:
            adj[c.img_a].add(c.img_b)
            adj[c.img_b].add(c.img_a)

    def components() -> list[list[int]]:
        seen: set[int] = set()
        comps: list[list[int]] = []
        for i in adj:
            if i in seen:
                continue
            st, comp = [i], []
            seen.add(i)
            while st:
                cur = st.pop()
                comp.append(cur)
                for nb in adj[cur]:
                    if nb not in seen:
                        seen.add(nb)
                        st.append(nb)
            comps.append(comp)
        comps.sort(key=len, reverse=True)
        return comps

    comps = components()
    if len(comps) <= 1:
        return [], 0

    extra: list[ControlPoint] = []
    extra_pairs = 0

    def try_bridge_with(feat_map: dict[int, FeatureSet], cur_comps: list[list[int]]) -> None:
        nonlocal extra_pairs
        main = cur_comps[0]
        others = [i for comp in cur_comps[1:] for i in comp]
        candidates: list[tuple[int, int]] = []
        for a in others:
            if a not in feat_map:
                continue
            for b in main:
                if b in feat_map:
                    candidates.append((a, b))
        for a, b in candidates[:120]:
            fa, fb = feat_map[a], feat_map[b]
            m = _match_pair_bf(fa.descriptors, fb.descriptors, ratio=0.86)
            found = verify_pair(fa, fb, m, reproj_thresh=12.0, min_inliers=6)
            if found:
                extra.extend(found)
                extra_pairs += 1
                adj[a].add(b)
                adj[b].add(a)

    # 1차: 기존 디스크립터로도 기시험 여부와 무관하게 정확한 BFMatcher + min_inliers=6 으로 재시도
    try_bridge_with(by_id, comps)
    comps = components()
    if len(comps) <= 1 or not proxies:
        return extra, extra_pairs

    # 2차: 여전히 고립된 사진(구름 많은 천정 하늘 등)이 있으면 CLAHE + 고감도 SIFT 로 다시 검출해 연결
    main_ids = [i for i in comps[0] if i in proxies]
    other_ids = [i for comp in comps[1:] for i in comp if i in proxies]
    need_lc = sorted(set(main_ids + other_ids))
    if not need_lc:
        return extra, extra_pairs
    sc_map = scales or {}
    lc_workers = max(1, min(len(need_lc), os.cpu_count() or 4))
    with ThreadPoolExecutor(max_workers=lc_workers) as pool:
        lc_sets = list(pool.map(
            lambda img_id: _detect_low_contrast(proxies[img_id], img_id, sc_map.get(img_id, 1.0)),
            need_lc,
        ))
    lc_map = {s.image_id: s for s in lc_sets if len(s.descriptors) >= 6}
    try_bridge_with(lc_map, comps)
    return extra, extra_pairs


# ---------------------------------------------------------------- 전체 파이프라인

def find_control_points(proxies: dict[int, np.ndarray], scales: dict[int, float],
                        progress=None, max_features: int = 5000) -> tuple[list[ControlPoint], dict]:
    """프록시 묶음 -> 제어점 전체. progress(단계, 진행률, 메시지) 로 상황을 알린다.

    3단계 파이프라인:
      1. SIFT 검출 + 자기-모호 특징점 제거
      2. 쌍별 FLANN 매칭 (Lowe 비율 검증 + 양방향 일관성)
      3. 왜곡 허용 RANSAC 기하 검증 (+ 끊어진 그룹 다리 잇기)

    RootSIFT 는 이미 3차원 DoG 극값 보간으로 서브픽셀 위치를 찾으므로, 회전·왜곡에
    취약한 축 정렬 NCC 재탐색으로 좌표를 밀어내지 않고 SIFT 정밀도를 그대로 쓴다.
    """
    def note(stage, frac, msg):
        if progress:
            progress(stage, frac, msg)

    # 1단계: 특징점 검출 + 자기-모호 제거
    sets: list[FeatureSet] = []
    ids = sorted(proxies)
    largest = max((im.shape[0] * im.shape[1] for im in proxies.values()), default=1)
    n_detect_workers = sysmem.workers(largest * 250 / 1e6)
    with ThreadPoolExecutor(max_workers=n_detect_workers) as pool:
        futures = {pool.submit(detect, proxies[img_id], img_id, scales.get(img_id, 1.0), max_features): img_id for img_id in ids}
        completed = 0
        for fut in as_completed(futures):
            sets.append(fut.result())
            completed += 1
            note("detect", completed / max(1, len(ids)), f"특징점 검출 {completed}/{len(ids)}장")
    sets.sort(key=lambda fs: fs.image_id)

    # 2단계: 후보 쌍 찾기 (쌍별 비율 검증 + 양방향 일관성)
    note("match", 0.0, "겹치는 쌍 찾는 중…")
    pairs = candidate_pairs(sets, progress=lambda f, m: note("match", f, m))
    by_id = {s.image_id: s for s in sets}

    # 3단계: 기하 검증 — 쌍별로 병렬 실행
    cps: list[ControlPoint] = []
    stats = {"pairs_tested": len(pairs), "pairs_kept": 0,
             "features": {s.image_id: len(s.keypoints) for s in sets}}
    n_workers = max(1, min(len(pairs), (os.cpu_count() or 4)))

    def _verify(pair_matches):
        pair, matches = pair_matches
        a, b = pair
        return pair, verify_pair(by_id[a], by_id[b], matches)

    verified_count = 0
    if pairs:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            futures = [pool.submit(_verify, (pair, matches))
                       for pair, matches in sorted(pairs.items())]
            # 제어점 순서가 스레드 끝나는 순서에 따라 바뀌면 번들 조정의 시작점도 바뀐다.
            # 진행률은 끝나는 대로 알리되 결과는 쌍 순서대로 모은다.
            n_found = 0
            for fut in as_completed(futures):
                verified_count += 1
                n_found += len(fut.result()[1])
                note("verify", verified_count / len(pairs),
                     f"쌍 검증 {verified_count}/{len(pairs)} — 제어점 {n_found}개")
            for fut in futures:
                pair, found = fut.result()
                if found:
                    cps.extend(found)
                    stats["pairs_kept"] += 1

    # 끊어진 그룹이 남아 있으면 그룹 간 다리 쌍(저대비 천정 포함)을 추가로 시험해 잇는다
    extra_cps, extra_kept = _bridge_disconnected(sets, set(pairs), cps,
                                                 proxies=proxies, scales=scales)
    if extra_cps:
        cps.extend(extra_cps)
        stats["pairs_kept"] += extra_kept

    return cps, stats
