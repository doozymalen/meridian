"""번들 조정 — 제어점으로부터 모든 카메라의 자세와 렌즈를 동시에 푼다.

제어점의 어긋남을 최소로 만드는 번들 조정. 잔차는 파노라마 구면 위에서 잰다.

    이미지 i 의 제어점 -> 월드 단위광선 v_i
    이미지 j 의 짝점   -> 월드 단위광선 v_j
    잔차 = (v_i - v_j) * f_ref

두 광선이 같은 방향을 봐야 한다는 조건이다. 이미지 평면으로 되쏘는 방식보다
이쪽이 나은 이유는 왜곡 역변환(LUT 보간)을 타지 않아 잔차가 매끄럽고,
화각이 큰 어안에서도 발산하지 않기 때문이다. f_ref 를 곱해 단위를 픽셀에
맞춰 두면 사람이 읽을 때도 편하다.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field, replace

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

from .camera import (
    GROUND_T_MAX,
    ImageParams,
    Lens,
    Rig,
    _poly_d,
    distort_forward,
    matrix_to_ypr,
    pixels_to_rays,
    rotation_matrix,
)

# 무엇까지 함께 풀지 고르는 단계. 뒤로 갈수록 미지수가 늘어난다.
MODE_POSITION = "position"            # yaw/pitch/roll 만
MODE_POSITION_FOV = "position_fov"    # + 화각
MODE_FULL = "full"                    # + 방사 왜곡
MODE_EVERYTHING = "everything"        # + 주점 이동


@dataclass
class OptimizeResult:
    images: dict[int, ImageParams]
    lenses: dict[int, Lens]
    rms: float                        # 픽셀 단위 RMS 잔차
    max_error: float
    per_point: np.ndarray             # 제어점별 잔차(픽셀)
    iterations: int
    message: str
    converged: bool
    points: list = field(default_factory=list)
    rig: Rig | None = None            # 시차 모델을 풀었으면 그 결과
    lens_ties: dict[int, int] = field(default_factory=dict)   # 렌즈 id -> 왜곡을 같이 쓰는 렌즈 id
    budget_hit: bool = False          # 반복 한도(max_nfev)에 닿아 멈췄다. 닿았어도 converged 일 수 있다


# ---------------------------------------------------------------- 초기값

def focal_from_homography(H: np.ndarray) -> tuple[float | None, float | None]:
    """순수 회전 호모그래피에서 두 이미지의 초점거리를 추정한다.

    Szeliski 의 표준 해법. H 는 주점이 원점인 좌표계여야 한다.
    """
    if abs(float(H[2, 2])) < 1e-12:
        return None, None
    h = H.ravel() / H[2, 2]
    out: list[float | None] = []

    d1, d2 = h[6] * h[7], (h[7] - h[6]) * (h[7] + h[6])
    v1 = -(h[0] * h[1] + h[3] * h[4]) / d1 if abs(d1) > 1e-12 else None
    v2 = (h[0] ** 2 + h[3] ** 2 - h[1] ** 2 - h[4] ** 2) / d2 if abs(d2) > 1e-12 else None
    out.append(_pick_focal(v1, v2, d1, d2))

    d1, d2 = h[0] * h[3] + h[1] * h[4], h[0] ** 2 + h[1] ** 2 - h[3] ** 2 - h[4] ** 2
    v1 = -h[2] * h[5] / d1 if abs(d1) > 1e-12 else None
    v2 = (h[5] ** 2 - h[2] ** 2) / d2 if abs(d2) > 1e-12 else None
    out.append(_pick_focal(v1, v2, d1, d2))
    return out[1], out[0]             # (이미지 A 의 f, 이미지 B 의 f)


def _pick_focal(v1, v2, d1, d2) -> float | None:
    cands = [(v, d) for v, d in ((v1, d1), (v2, d2)) if v is not None and v > 0]
    if not cands:
        return None
    if len(cands) == 2:
        # 분모가 큰 쪽이 수치적으로 안정적이다
        v = max(cands, key=lambda t: abs(t[1]))[0]
        return float(np.sqrt(v))
    return float(np.sqrt(cands[0][0]))


# EXIF 화각과 기하 추정 화각이 이 배수보다 더 벌어지면 EXIF 를 믿지 않는다.
# 기종 센서 표(images._SENSOR_MM)로 구한 화각은 오차가 몇 % 안이라서 35%면 넉넉하다.
FOV_HINT_TOLERANCE = 1.35


def initial_guess(cps, sizes: dict[int, tuple[int, int]],
                  fov_hints: dict[int, float], anchor: int | None = None,
                  trusted_fov: bool = False,
                  ) -> tuple[dict[int, ImageParams], float, list[list[int]]]:
    """제어점만으로 초기 자세를 잡는다.

    쌍별 호모그래피로 초점거리를 모으고, 상대 회전은 초점거리를 안 뒤 3자유도 회전으로
    다시 구해(2점 RANSAC) 최대 신장 트리로 전파한다. 연결이 끊긴 묶음이 있으면 각각 따로
    세우고 그룹 목록을 함께 돌려준다.
    """
    if not sizes:
        return {}, 1000.0, []
    # 쌍 키는 (작은 id, 큰 id) 로 맞춘다. 방향 그대로 키를 쓰면 같은 쌍이 두 키로 쪼개져
    # 4점 미만인 쪽이 통째로 버려지고, 그 사진은 단위 회전(정면)에서 출발하게 된다.
    by_pair: dict[tuple[int, int], list[tuple[float, float, float, float]]] = defaultdict(list)
    for cp in cps:
        if (cp.enabled and cp.kind in ("auto", "manual") and cp.img_a != cp.img_b
                and cp.img_a in sizes and cp.img_b in sizes):
            if cp.img_a < cp.img_b:
                by_pair[(cp.img_a, cp.img_b)].append((cp.xa, cp.ya, cp.xb, cp.yb))
            else:
                by_pair[(cp.img_b, cp.img_a)].append((cp.xb, cp.yb, cp.xa, cp.ya))

    # 1) 쌍별 호모그래피로 초점거리 후보를 모은다 (회전 전파에는 쓰지 않는다)
    focal_votes: dict[int, list[float]] = defaultdict(list)
    pair_pts: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
    for (a, b), pts in by_pair.items():
        if len(pts) < 4:
            continue
        wa, ha = sizes[a]
        wb, hb = sizes[b]
        arr = np.asarray(pts, np.float64)
        pa = np.column_stack([arr[:, 0] - wa / 2, arr[:, 1] - ha / 2])
        pb = np.column_stack([arr[:, 2] - wb / 2, arr[:, 3] - hb / 2])
        pair_pts[(a, b)] = (pa, pb)
        # 광각 렌즈는 왜곡 때문에 호모그래피가 가장자리에서 크게 휜다. 초점거리 표를 모으는
        # 용도이므로 임계값은 넉넉히 두고(원본 폭의 0.8%), 중앙값으로 이상치를 눌러 준다.
        thresh = max(3.0, 0.008 * max(wa, wb, 1))
        H, mask = _fit_homography(pa, pb, thresh=thresh)
        if H is None or mask is None:
            continue
        inl = mask.ravel().astype(bool)
        w_out = H[2, 0] * pa[:, 0] + H[2, 1] * pa[:, 1] + H[2, 2]
        if inl.any() and float(np.median(w_out[inl])) < 0:
            H = -H
        if float(np.linalg.det(H)) <= 1e-8:
            continue
        fa, fb = focal_from_homography(H)
        for img, f, (w, h) in ((a, fa, (wa, ha)), (b, fb, (wb, hb))):
            # 터무니없는 값은 버린다 (화각 3도 ~ 200도 범위)
            if f and 0.25 * w < f < 20.0 * w:
                focal_votes[img].append(f)

    # 2) 초점거리 합의 — EXIF 힌트가 있으면 함께 고려한다
    all_f: list[float] = []
    for img, votes in focal_votes.items():
        all_f.append(float(np.median(votes)))

    hint_f = None
    if fov_hints:
        hs = []
        for img, fov in fov_hints.items():
            if img in sizes:
                w0 = sizes[img][0]
                hs.append(w0 / 2 / np.tan(np.radians(np.clip(fov, 5, 170)) / 2))
        if hs:
            hint_f = float(np.median(hs))

    # EXIF 가 믿을 만하면 우선 쓰되, 리사이즈된 JPEG 에 옛 센서 태그가 남아 기하 추정과
    # 크게 어긋나면 호모그래피 중앙값을 따른다.
    if trusted_fov and hint_f:
        if len(all_f) >= 3:
            med_h = float(np.median(all_f))
            if med_h > 0 and (hint_f / med_h > FOV_HINT_TOLERANCE or med_h / hint_f > FOV_HINT_TOLERANCE):
                f_ref = med_h
            else:
                f_ref = hint_f
        else:
            f_ref = hint_f
    elif all_f:
        f_ref = float(np.median(all_f))
    elif hint_f:
        f_ref = hint_f
    else:
        w0, h0 = next(iter(sizes.values()))
        f_ref = w0 / 2 / np.tan(np.radians(50.0) / 2)

    # 3) 최대 신장 트리로 회전 전파. 상대 회전은 초점거리를 안 뒤 광선 위에서 다시 구한다.
    # 평면 호모그래피 인라이어로 구한 회전은 왜곡이 큰 광각 쌍에서 수 도씩 틀어지고, 그 오차가
    # 트리를 따라 쌓여 위·아래 줄이 엉뚱한 곳에서 출발했다.
    node_ids = sorted(sizes)
    adj: dict[int, list[tuple[int, int, np.ndarray]]] = defaultdict(list)
    for (a, b), (pa, pb) in pair_pts.items():
        got = _robust_pair_rotation(pa, pb, f_ref)
        if got is None:
            continue
        r_ab, n = got                       # rot[b] = rot[a] @ r_ab
        adj[a].append((n, b, r_ab))
        adj[b].append((n, a, r_ab.T))

    params = {i: ImageParams() for i in node_ids}
    seen: set[int] = set()
    groups: list[list[int]] = []
    order = sorted(node_ids, key=lambda i: -sum(e[0] for e in adj[i]))
    if anchor is not None and anchor in node_ids:
        order = [anchor] + [i for i in order if i != anchor]

    for root in order:
        if root in seen:
            continue
        seen.add(root)
        group = [root]
        rot = {root: np.eye(3)}
        frontier = [(-sum(e[0] for e in adj[root]), root)]
        while frontier:
            frontier.sort()
            _, cur = frontier.pop(0)
            for n, nxt, r_rel in sorted(adj[cur], key=lambda e: -e[0]):
                if nxt in seen:
                    continue
                rot[nxt] = rot[cur] @ r_rel
                seen.add(nxt)
                group.append(nxt)
                frontier.append((-n, nxt))
        for img, R in rot.items():
            y, p, r = matrix_to_ypr(R)
            params[img] = ImageParams(yaw=y, pitch=p, roll=r)
        groups.append(sorted(group))

    return params, f_ref, groups


def _robust_pair_rotation(pa: np.ndarray, pb: np.ndarray, f: float,
                          iters: int = 600, thresh_deg: float = 1.0,
                          ) -> tuple[np.ndarray, int] | None:
    """중심 기준 픽셀 쌍에서 두 사진 사이의 3자유도 회전을 이상치에 강하게 구한다.

    점 두 개면 회전이 정해지므로(Kabsch) 호모그래피 8자유도보다 가정이 훨씬 적다. 왜곡이
    있는 광각에서도 한 회전이 모든 인라이어를 같이 설명하는지만 본다.
    돌려주는 R 은 rot[b] = rot[a] @ R 을 만족한다. 인라이어가 3개 미만이면 None.
    """
    n = len(pa)
    if n < 3:
        return None
    fa = max(f, 1e-6)
    ca = np.column_stack([pa[:, 0], pa[:, 1], np.full(n, fa)])
    cb = np.column_stack([pb[:, 0], pb[:, 1], np.full(n, fa)])
    ca /= np.maximum(np.linalg.norm(ca, axis=1, keepdims=True), 1e-12)
    cb /= np.maximum(np.linalg.norm(cb, axis=1, keepdims=True), 1e-12)

    def kabsch(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        u, _, vt = np.linalg.svd(y.T @ x)
        d = 1.0 if np.linalg.det(u @ vt) >= 0 else -1.0
        return u @ np.diag([1.0, 1.0, d]) @ vt

    def ang_err(m: np.ndarray) -> np.ndarray:
        c = np.clip(np.sum((ca @ m.T) * cb, axis=1), -1.0, 1.0)
        return np.degrees(np.arccos(c))

    rng = np.random.default_rng(0)          # 같은 입력이면 같은 초기값이 나오게 한다
    best_inl, best_m = None, None
    for _ in range(iters):
        i, j = rng.choice(n, 2, replace=False)
        # 두 광선이 거의 같은 방향이면 회전이 정해지지 않는다
        if float(np.dot(ca[i], ca[j])) > 0.9995:
            continue
        m = kabsch(ca[[i, j]], cb[[i, j]])
        inl = ang_err(m) < thresh_deg
        if best_inl is None or inl.sum() > best_inl.sum():
            best_inl, best_m = inl, m
    if best_inl is None or best_inl.sum() < 3:
        return None
    inl = best_inl
    m = kabsch(ca[inl], cb[inl])
    for _ in range(3):
        err = ang_err(m)
        keep = err <= max(3.0 * float(np.median(err[inl])), 0.4)
        if keep.sum() < 3:
            break
        inl = keep
        m = kabsch(ca[inl], cb[inl])
    return m.T, int(inl.sum())


def _fit_homography(pa: np.ndarray, pb: np.ndarray, thresh: float = 3.0):
    import cv2
    if len(pa) < 4:
        return None, None
    H, mask = cv2.findHomography(pa, pb, cv2.RANSAC, thresh, maxIters=4000, confidence=0.999)
    return (H.astype(np.float64) if H is not None else None), mask


def _rotation_from_rays(pa: np.ndarray, pb: np.ndarray, fa: float, fb: float) -> np.ndarray:
    """중심 기준 2D 인라이어 픽셀 쌍으로부터 3D 단위광선 SO(3) 상대 회전 R (R_b = R_a @ R)을 구한다."""
    ca = np.column_stack([pa[:, 0], pa[:, 1], np.full(len(pa), max(fa, 1e-6), np.float64)])
    cb = np.column_stack([pb[:, 0], pb[:, 1], np.full(len(pb), max(fb, 1e-6), np.float64)])
    ca /= np.maximum(np.linalg.norm(ca, axis=1, keepdims=True), 1e-12)
    cb /= np.maximum(np.linalg.norm(cb, axis=1, keepdims=True), 1e-12)
    u, _, vt = np.linalg.svd(cb.T @ ca)
    d = 1.0 if np.linalg.det(u @ vt) >= 0 else -1.0
    return (u @ np.diag([1.0, 1.0, d]) @ vt).T


def _rotation_from_homography(H: np.ndarray, fa: float, fb: float) -> np.ndarray | None:
    """H (A -> B) 와 초점거리로부터 상대 회전 R (B -> A 방향 카메라 자세)."""
    Ka = np.diag([fa, fa, 1.0])
    Kb = np.diag([fb, fb, 1.0])
    M = np.linalg.inv(Kb) @ H @ Ka
    if float(np.linalg.det(M)) < 0:
        M = -M
    # 가장 가까운 회전 행렬로 사영 (직교 프로크루스테스)
    u, s, vt = np.linalg.svd(M)
    if s[2] < 1e-9:
        return None
    R = u @ vt
    if np.linalg.det(R) < 0:
        u[:, 2] *= -1
        R = u @ vt
    return R.T                        # A 기준에서 본 B 의 자세


# ---------------------------------------------------------------- 최적화

class _Problem:
    """파라미터 벡터 <-> 카메라 객체 변환과 잔차 계산을 담는다."""

    def __init__(self, cps, images: dict[int, ImageParams], lenses: dict[int, Lens],
                 sizes: dict[int, tuple[int, int]], mode: str, anchor: int,
                 f_ref: float, rig: Rig | None = None, solve_rig: bool = False,
                 lens_ties: dict[int, int] | None = None):
        if mode not in (MODE_POSITION, MODE_POSITION_FOV, MODE_FULL, MODE_EVERYTHING):
            raise ValueError(f"알 수 없는 최적화 모드: {mode}")
        self.sizes = sizes
        self.mode = mode
        self.anchor = anchor
        self.f_ref = f_ref
        self.img_ids = sorted(images)
        self.lens_ids = sorted(lenses)
        self.images = {i: ImageParams(**vars(p)) for i, p in images.items()}
        self.lenses = {i: Lens(**vars(l)) for i, l in lenses.items()}
        self._anchor_pose = (
            self.images[anchor].yaw,
            self.images[anchor].pitch,
            self.images[anchor].roll,
        )

        # 비활성화된 이미지를 가리키는 제어점은 제외해 KeyError 를 막는다.
        self.pair_cps = [c for c in cps if c.enabled and c.kind in ("auto", "manual")
                         and c.img_a in self.images and c.img_b in self.images]
        self.line_cps = [c for c in cps if c.enabled and c.kind in ("vertical", "horizontal")
                         and c.img_a in self.images]

        # 잔차 함수는 야코비안 한 번에 파라미터 수만큼 호출된다. 제어점 배열을
        # 매번 다시 만들면 그 파이썬 루프가 전체 시간을 잡아먹으므로 여기서
        # 이미지별로 한 번만 정리해 둔다.
        self._side_a = self._group_points(True)
        self._side_b = self._group_points(False)
        self._weights = np.array([c.weight for c in self.pair_cps], np.float64)[:, None] \
            if self.pair_cps else np.zeros((0, 1))

        self.n_lens_params = {MODE_POSITION: 0, MODE_POSITION_FOV: 1,
                              MODE_FULL: 4, MODE_EVERYTHING: 6}[mode]
        # 화각만 따로 풀고 왜곡·주점은 주인 렌즈와 함께 쓰는 렌즈. 같은 렌즈로 찍어도 사진마다 화각이 조금 다를 때
        # (줌 링이 미끄러짐, 초점 호흡) 왜곡까지 따로 풀면 그 차이를 왜곡이 메우려 들어 해가 흔들린다.
        # 주인은 다른 렌즈에 묶이지 않은 렌즈여야 한다.
        ties = {a: b for a, b in (lens_ties or {}).items()
                if a != b and a in self.lenses and b in self.lenses}
        self.dist_owner = {a: b for a, b in ties.items() if b not in ties}
        # 시차 모델. rig 가 있으면 잔차를 노달점 어긋남까지 넣어 계산하고, solve_rig 면 그 값도
        # 미지수로 푼다(노달점 위치 3개 + 지면 기울기 2개). 없으면 순수 회전 모델이다.
        self.has_rig = rig is not None and (rig.active() or solve_rig)
        self.solve_rig = bool(solve_rig and self.has_rig)
        self.n_rig_params = 5 if self.solve_rig else 0
        self.rig = Rig(**vars(rig)) if rig is not None else Rig()
        n0 = self.rig.down()
        helper = np.array([1.0, 0.0, 0.0]) if abs(n0[0]) < 0.9 else np.array([0.0, 0.0, 1.0])
        e1 = np.cross(n0, helper)
        e1 /= np.linalg.norm(e1)
        self._rig_n0, self._rig_e1, self._rig_e2 = n0, e1, np.cross(n0, e1)
        self._rig_o = self.rig.offset()
        self._rig_n = n0
        self._rot = None
        self.img_slots = {i: k for k, i in enumerate(self.img_ids)}
        self.lens_slots = {i: k for k, i in enumerate(self.lens_ids)}
        self._pair_a_slot = np.array([self.img_slots[c.img_a] for c in self.pair_cps], np.int64) \
            if self.pair_cps else np.zeros(0, np.int64)
        self._pair_b_slot = np.array([self.img_slots[c.img_b] for c in self.pair_cps], np.int64) \
            if self.pair_cps else np.zeros(0, np.int64)
        self._f_init = np.array(
            [self.lenses[self.images[i].lens_id].focal_px(*self.sizes[i]) for i in self.img_ids],
            np.float64,
        )
        self._r_grid = np.linspace(0.0, 1.6, 17)
        self._dr_grid = np.diff(self._r_grid)
        if self.has_rig:
            self._rot = np.array([rotation_matrix(self.images[i].yaw, self.images[i].pitch,
                                                  self.images[i].roll) for i in self.img_ids])

    def _group_points(self, first: bool) -> list[tuple[int, np.ndarray, np.ndarray]]:
        """(이미지 id, 해당 제어점 인덱스, 픽셀 좌표) 목록으로 미리 묶는다."""
        buckets: dict[int, list[int]] = defaultdict(list)
        for n, c in enumerate(self.pair_cps):
            buckets[c.img_a if first else c.img_b].append(n)
        out = []
        for img, idxs in buckets.items():
            arr = np.array(idxs, np.int64)
            pts = np.array([[self.pair_cps[n].xa, self.pair_cps[n].ya] if first
                            else [self.pair_cps[n].xb, self.pair_cps[n].yb]
                            for n in idxs], np.float64)
            out.append((img, arr, pts))
        return out

    # -- 벡터 변환 ------------------------------------------------
    def pack(self) -> np.ndarray:
        x = []
        for i in self.img_ids:
            p = self.images[i]
            x.extend([p.yaw, p.pitch, p.roll])
        for li in self.lens_ids:
            l = self.lenses[li]
            if self.n_lens_params >= 1:
                x.append(np.radians(l.fov))
            if self.n_lens_params >= 4:
                x.extend([l.a, l.b, l.c])
            if self.n_lens_params >= 6:
                x.extend([l.cx / 1000.0, l.cy / 1000.0])
        if self.solve_rig:
            x.extend([self.rig.ox, self.rig.oy, self.rig.oz, 0.0, 0.0])
        return np.array(x, np.float64)

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        lb, ub = [], []
        for _ in self.img_ids:
            lb.extend([-np.inf, -np.inf, -np.inf])
            ub.extend([np.inf, np.inf, np.inf])
        for li in self.lens_ids:
            l = self.lenses[li]
            if self.n_lens_params >= 1:
                fov_max = 165.0 if l.projection == "rectilinear" else 359.0
                lb.append(np.radians(3.0))
                ub.append(np.radians(fov_max))
            if self.n_lens_params >= 4:
                lb.extend([-0.20, -0.35, -0.20])
                ub.extend([0.20, 0.35, 0.20])
            if self.n_lens_params >= 6:
                lb.extend([-0.5, -0.5])
                ub.extend([0.5, 0.5])
        if self.solve_rig:
            # 노달점은 회전축에서 지면 높이의 30% 안(카메라 높이 1.5m 면 45cm), 지면 기울기는 ±11도
            lb.extend([-0.3, -0.3, -0.3, -0.2, -0.2])
            ub.extend([0.3, 0.3, 0.3, 0.2, 0.2])
        return np.array(lb, np.float64), np.array(ub, np.float64)

    def unpack(self, x: np.ndarray) -> None:
        k = 0
        for i in self.img_ids:
            p = self.images[i]
            if i == self.anchor:
                if self.line_cps:
                    # 수직/수평선 제약이 있으면 기준 사진도 상하·기울기를 따라 움직여야 수평이 잡힌다.
                    p.yaw = self._anchor_pose[0]
                    p.pitch, p.roll = x[k + 1], x[k + 2]
                else:
                    p.yaw, p.pitch, p.roll = self._anchor_pose
            else:
                p.yaw, p.pitch, p.roll = x[k], x[k + 1], x[k + 2]
            k += 3
        for li in self.lens_ids:
            l = self.lenses[li]
            if self.n_lens_params >= 1:
                fov_max = 165.0 if l.projection == "rectilinear" else 359.0
                l.fov = float(np.clip(np.degrees(x[k]), 3.0, fov_max)); k += 1
            if self.n_lens_params >= 4:
                l.a, l.b, l.c = float(x[k]), float(x[k + 1]), float(x[k + 2]); k += 3
            if self.n_lens_params >= 6:
                l.cx, l.cy = float(x[k]) * 1000.0, float(x[k + 1]) * 1000.0; k += 2
        if self.n_lens_params >= 4:
            for li, owner in self.dist_owner.items():
                l, o = self.lenses[li], self.lenses[owner]
                l.a, l.b, l.c = o.a, o.b, o.c
                if self.n_lens_params >= 6:
                    l.cx, l.cy = o.cx, o.cy
        if self.solve_rig:
            self._rig_o = np.array([x[k], x[k + 1], x[k + 2]], np.float64)
            n = self._rig_n0 + float(x[k + 3]) * self._rig_e1 + float(x[k + 4]) * self._rig_e2
            self._rig_n = n / np.linalg.norm(n)
            self.rig = Rig(float(x[k]), float(x[k + 1]), float(x[k + 2]),
                           float(self._rig_n[0]), float(self._rig_n[1]), float(self._rig_n[2]))
        if self.has_rig:
            self._rot = np.array([rotation_matrix(self.images[i].yaw, self.images[i].pitch,
                                                  self.images[i].roll) for i in self.img_ids])

    # -- 잔차 ------------------------------------------------------
    def rays_for(self, img_id: int, pts: np.ndarray) -> np.ndarray:
        p = self.images[img_id]
        lens = self.lenses[p.lens_id]
        w, h = self.sizes[img_id]
        return pixels_to_rays(pts, lens, w, h, rotation_matrix(p.yaw, p.pitch, p.roll))

    def rays_and_metric(self, img_id: int, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """월드 단위광선 (N,3) 과 해당 실측 화소의 각도당 픽셀 밀도(px/rad)를 돌려준다.

        직선 투영은 중심에서 멀수록 cos(theta) 만큼 배율이 커지므로, 단순 focal_px 를
        곱하면 광각에서 화각을 176도까지 벌려 잔차를 0으로 만드는 퇴화 해가 생긴다.
        국소 야코비안(방사·접선 배율 기하평균)으로 재면 양쪽 극단(3도, 176도) 모두 막힌다.
        """
        p = self.images[img_id]
        lens = self.lenses[p.lens_id]
        width, height = self.sizes[img_id]
        norm = max(min(width, height) / 2.0, 1e-6)
        f = lens.focal_px(width, height)

        xm = pts[:, 0] - width / 2.0 + 0.5 - lens.cx
        ym = pts[:, 1] - height / 2.0 + 0.5 - lens.cy
        xm = xm + lens.shear_x * ym
        ym = ym + lens.shear_y * xm

        r_m = np.hypot(xm, ym) / norm
        scale = distort_forward(r_m, lens.a, lens.b, lens.c)
        d_poly = _poly_d(lens.a, lens.b, lens.c)
        d_scale = ((4.0 * lens.a * r_m + 3.0 * lens.b) * r_m + 2.0 * lens.c) * r_m + d_poly
        xi, yi = xm * scale, ym * scale

        r = np.hypot(xi, yi)
        with np.errstate(invalid="ignore", divide="ignore"):
            ux = np.where(r > 1e-12, xi / r, 0.0)
            uy = np.where(r > 1e-12, yi / r, 0.0)

        if lens.projection == "rectilinear":
            rays = np.stack([xi, yi, np.full_like(xi, f)], axis=1)
            rn = np.maximum(np.linalg.norm(rays, axis=1), 1e-12)
            rays = rays / rn[:, None]
            ideal_pp_rad = (rn ** 1.5) / np.sqrt(max(f, 1e-6))
        elif lens.projection == "fisheye":
            theta = r / f
            rays = np.stack([ux * np.sin(theta), uy * np.sin(theta), np.cos(theta)], axis=1)
            rays /= np.maximum(np.linalg.norm(rays, axis=1, keepdims=True), 1e-12)
            ideal_pp_rad = np.full(len(pts), f, dtype=np.float64)
        elif lens.projection == "stereographic":
            theta = 2.0 * np.arctan2(r, 2.0 * f)
            rays = np.stack([ux * np.sin(theta), uy * np.sin(theta), np.cos(theta)], axis=1)
            rays /= np.maximum(np.linalg.norm(rays, axis=1, keepdims=True), 1e-12)
            ideal_pp_rad = (r * r + 4.0 * f * f) / max(4.0 * f, 1e-6)
        elif lens.projection == "orthographic":
            s = np.clip(r / f, 0.0, 1.0)
            cz = np.sqrt(np.maximum(1.0 - s * s, 1e-4))
            rays = np.stack([ux * s, uy * s, cz], axis=1)
            ideal_pp_rad = f / np.sqrt(cz)
        else:
            lon, lat = xi / f, yi / f
            rays = np.stack([np.cos(lat) * np.sin(lon), np.sin(lat),
                             np.cos(lat) * np.cos(lon)], axis=1)
            rays /= np.maximum(np.linalg.norm(rays, axis=1, keepdims=True), 1e-12)
            ideal_pp_rad = np.full(len(pts), f, dtype=np.float64)

        dist_jac = np.sqrt(np.maximum(np.abs(scale), 0.25) * np.maximum(np.abs(d_scale), 0.25))
        meas_pp_rad = ideal_pp_rad / dist_jac
        rot = rotation_matrix(p.yaw, p.pitch, p.roll)
        return rays @ rot.T, meas_pp_rad

    def _reproject(self, w: np.ndarray, src_slot: np.ndarray, dst_slot: np.ndarray) -> np.ndarray:
        """src 카메라가 본 월드 광선 w 가 가리키는 지면(또는 먼 점)을 dst 카메라에서 본 방향."""
        n, o = self._rig_n, self._rig_o
        c_src = np.einsum("nij,j->ni", self._rot[src_slot], o)
        c_dst = np.einsum("nij,j->ni", self._rot[dst_slot], o)
        down = np.maximum(w @ n, 1.0 / GROUND_T_MAX)
        s = (1.0 - c_src @ n) / down
        d = c_src + s[:, None] * w - c_dst
        return d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)

    def _pair_diff(self, va: np.ndarray, vb: np.ndarray) -> np.ndarray:
        """제어점마다 두 광선의 어긋남. 순수 회전이면 (n,3), 시차 모델이면 양쪽에서 본 (n,6)."""
        if not self.has_rig:
            return va - vb
        sa, sb = self._pair_a_slot, self._pair_b_slot
        return np.concatenate([self._reproject(va, sa, sb) - vb,
                               self._reproject(vb, sb, sa) - va], axis=1)

    def residuals(self, x: np.ndarray) -> np.ndarray:
        self.unpack(x)
        out: list[np.ndarray] = []

        if self.pair_cps:
            n = len(self.pair_cps)
            va = np.empty((n, 3))
            vb = np.empty((n, 3))
            sa = np.empty(n)
            sb = np.empty(n)
            for img, idxs, pts in self._side_a:
                va[idxs], sa[idxs] = self.rays_and_metric(img, pts)
            for img, idxs, pts in self._side_b:
                vb[idxs], sb[idxs] = self.rays_and_metric(img, pts)
            s_pair = np.sqrt(sa * sb)[:, None]
            out.append((self._pair_diff(va, vb) * s_pair * self._weights).ravel())

        for c in self.line_cps:
            # 같은 이미지 안의 두 점이 수직(또는 수평)선 위에 있어야 한다는 조건
            v = self.rays_for(c.img_a, np.array([[c.xa, c.ya], [c.xb, c.yb]]))
            lon = np.arctan2(v[:, 0], v[:, 2])
            lat = np.arcsin(np.clip(v[:, 1], -1, 1))
            if c.kind == "vertical":
                d = np.arctan2(np.sin(lon[0] - lon[1]), np.cos(lon[0] - lon[1]))
            else:
                d = lat[0] - lat[1]
            fa = self._f_init[self.img_slots[c.img_a]]
            out.append(np.array([d * fa * c.weight]))

        if self.n_lens_params >= 4:
            sc_pen = float(np.sqrt(max(1.0, len(self.pair_cps) / 60.0)))
            for li in self.lens_ids:
                if li in self.dist_owner:
                    continue
                l = self.lenses[li]
                r_id = self._r_grid * distort_forward(self._r_grid, l.a, l.b, l.c)
                slope = np.diff(r_id) / self._dr_grid
                # 반지름 매핑이 되접히지 않도록 단조성을 지키고, 고차항 (a, c) 폭주를 억제한다.
                out.append(np.maximum(0.35 - slope, 0.0) * 500.0)
                out.append(np.array([l.a * 40.0 * sc_pen, l.b * 4.0 * sc_pen, l.c * 40.0 * sc_pen]))

        if not out:
            return np.zeros(1)
        return np.concatenate(out)

    def sparsity(self, n_res: int, n_par: int) -> lil_matrix:
        """야코비안 희소 구조. 이게 없으면 이미지 100장에서 수치미분이 못 끝난다."""
        S = lil_matrix((n_res, n_par), dtype=int)
        n_img = len(self.img_ids)
        lens_base = n_img * 3

        def lens_cols(lens_id: int) -> list[int]:
            if self.n_lens_params == 0:
                return []
            s = lens_base + self.lens_slots[lens_id] * self.n_lens_params
            cols = list(range(s, s + self.n_lens_params))
            owner = self.dist_owner.get(lens_id)
            if owner is not None and self.n_lens_params >= 4:
                so = lens_base + self.lens_slots[owner] * self.n_lens_params
                cols += list(range(so, so + self.n_lens_params))
            return cols

        row = 0
        rig_base = lens_base + len(self.lens_ids) * self.n_lens_params
        rig_cols = list(range(rig_base, rig_base + self.n_rig_params))
        rows_per = 6 if self.has_rig else 3
        for c in self.pair_cps:
            ca = self.img_slots[c.img_a] * 3
            cb = self.img_slots[c.img_b] * 3
            cols = [ca, ca + 1, ca + 2, cb, cb + 1, cb + 2]
            cols += lens_cols(self.images[c.img_a].lens_id)
            cols += lens_cols(self.images[c.img_b].lens_id)
            cols += rig_cols
            for r in range(row, row + rows_per):
                for col in set(cols):
                    S[r, col] = 1
            row += rows_per
        for c in self.line_cps:
            ca = self.img_slots[c.img_a] * 3
            cols = [ca, ca + 1, ca + 2] + lens_cols(self.images[c.img_a].lens_id)
            for col in set(cols):
                S[row, col] = 1
            row += 1
        if self.n_lens_params >= 4:
            n_pen = len(self._dr_grid) + 3
            for li in self.lens_ids:
                if li in self.dist_owner:
                    continue
                cols = lens_cols(li)
                for r in range(row, row + n_pen):
                    for col in cols:
                        S[r, col] = 1
                row += n_pen
        return S


# 반복 한도에 닿아 멈춰도 그 호출이 비용을 이 비율보다 덜 줄였으면 꼬리 구간만 남은 것으로 보고 수렴이라 한다.
# 마무리 번들 조정(PRUNE_FINAL_NFEV)은 소프트 L1 꼬리 때문에 tol 에 닿기 전에 항상 한도에 닿는다.
# 광주비엔날레 20장에서 마무리 60회가 줄인 비용은 0.9% 였고, 이상치를 걸러 내는 중간 회차의 첫 번째가 22% 였다.
# 다만 비용이 안 줄었다는 것만으로는 '이미 맞아 있다'와 '맞지 않은 곳에 걸려 움직이지 못한다'를 가를 수 없다.
# 그래서 마지막 잔차도 받아들일 만해야(final_residual_tol 이하) 수렴으로 친다.
SETTLED_REL_COST = 2e-2


def final_residual_tol(max_dim: float) -> float:
    """이 정도 잔차면 맞았다고 보는 화소 오차. 이상치 제거의 마지막 문턱이기도 하다.

    2048px 사진이면 4.5px 로, SIFT 위치 오차와 렌즈 모델 잔차를 합친 값보다 조금 넉넉하다.
    """
    return max(4.0, 0.0022 * max_dim)


def _robust_cost(f: np.ndarray, loss: str, f_scale: float) -> float:
    """least_squares 가 보고하는 cost(0.5 * sum(rho(f^2)))를 출발점에서 직접 재는 식. 개선량 비교용이다."""
    z = (f / f_scale) ** 2
    if loss == "soft_l1":
        rho = 2.0 * (np.sqrt(1.0 + z) - 1.0)
    elif loss == "cauchy":
        rho = np.log1p(z)
    else:
        return 0.5 * float(np.sum(f * f))
    return 0.5 * f_scale ** 2 * float(np.sum(rho))


def optimize(cps, images: dict[int, ImageParams], lenses: dict[int, Lens],
             sizes: dict[int, tuple[int, int]], mode: str = MODE_POSITION_FOV,
             anchor: int | None = None, max_iter: int = 60,
             robust: bool = True, loss: str = "soft_l1", f_scale: float = 8.0,
             tol: float = 1e-5, rig: Rig | None = None,
             solve_rig: bool = False, max_nfev: int | None = None,
             lens_ties: dict[int, int] | None = None) -> OptimizeResult:
    """번들 조정 본체.

    max_nfev 를 주면 본 최적화의 반복 횟수 한도를 그 값으로 쓴다(주지 않으면 max_iter 에 미지수 개수를
    곱한 값이라 사실상 한도가 없다).
    loss/f_scale/tol 은 본 최적화에만 쓴다. 기본값이 예전 동작 그대로이고, 이상치를 걸러 낸
    뒤 마무리로 더 조일 때(prune_and_reoptimize) 바꿔 부른다.
    rig 를 주면 시차 모델(camera.Rig)로 잔차를 재고, solve_rig 면 노달점 위치와 지면 기울기도
    함께 푼다. rig 가 없으면 예전처럼 순수 회전 모델이다.
    lens_ties 는 {렌즈 id: 주인 렌즈 id}. 묶인 렌즈는 화각만 따로 풀고 왜곡·주점은 주인의 값을 쓴다.
    """
    if not images:
        raise ValueError("활성화된 이미지가 없습니다")
    if anchor is None or anchor not in images:
        anchor = sorted(images)[0]
    lens0 = lenses[images[anchor].lens_id]
    w0, h0 = sizes[anchor]
    f_ref = lens0.focal_px(w0, h0)

    prob = _Problem(cps, images, lenses, sizes, mode, anchor, f_ref, rig, solve_rig, lens_ties)
    active_cps = prob.pair_cps + prob.line_cps
    if not active_cps:
        return OptimizeResult(
            images=prob.images, lenses=prob.lenses, rms=0.0,
            max_error=0.0, per_point=np.zeros(0), iterations=0,
            message="유효한 제어점이 없습니다", converged=True, points=[],
            lens_ties=dict(prob.dist_owner),
        )

    x0 = prob.pack()
    lb, ub = prob.bounds()
    finite = np.isfinite(lb) | np.isfinite(ub)
    if finite.any():
        x0[finite] = np.clip(x0[finite], lb[finite] + 1e-9, ub[finite] - 1e-9)

    n_res = len(prob.residuals(x0))
    S = prob.sparsity(n_res, len(x0))

    total_nfev = 0
    if robust:
        init_errs = point_errors(prob)
        init_rms = float(np.sqrt(np.mean(init_errs ** 2))) if init_errs.size else 0.0
        # 360도 고리 닫힘이나 수동 제어점 추가로 초기 오차가 클 때는 1단계에서 넓은
        # 척도로 먼저 끌어당겨 붙인 뒤 2단계에서 8px 로 정밀하게 다듬는다.
        if init_rms > 20.0:
            coarse_scale = float(np.clip(np.median(init_errs), 32.0, 200.0))
            warm = least_squares(
                prob.residuals, x0,
                bounds=(lb, ub),
                jac_sparsity=S,
                method="trf",
                loss="soft_l1",
                f_scale=coarse_scale,
                x_scale="jac",
                max_nfev=min(25, max_iter) * (len(x0) + 1),
                ftol=1e-4, xtol=1e-4, gtol=1e-4,
            )
            x0 = warm.x
            total_nfev += int(warm.nfev)
            if finite.any():
                x0[finite] = np.clip(x0[finite], lb[finite] + 1e-9, ub[finite] - 1e-9)

    main_loss = loss if robust else "linear"
    start_cost = _robust_cost(prob.residuals(x0), main_loss, f_scale)
    res = least_squares(
        prob.residuals, x0,
        bounds=(lb, ub),
        jac_sparsity=S,
        method="trf",
        loss=main_loss,
        f_scale=f_scale,               # 기본 8px 를 넘어가면 아웃라이어로 눌러준다
        x_scale="jac",
        max_nfev=max_nfev if max_nfev else max_iter * (len(x0) + 1),
        ftol=tol, xtol=tol, gtol=tol,
    )
    prob.unpack(res.x)
    total_nfev += int(res.nfev)
    per_point = point_errors(prob)

    if robust and mode != MODE_POSITION_FOV and len(prob.pair_cps) >= 16 and per_point.size >= 16:
        p35 = float(np.percentile(per_point, 35))
        med = float(np.median(per_point))
        p90 = float(np.percentile(per_point, 90))
        if p90 > 5.0 and p35 < p90 * 0.55:
            x_prev = res.x.copy()
            if finite.any():
                x_prev[finite] = np.clip(x_prev[finite], lb[finite] + 1e-9, ub[finite] - 1e-9)
            polish_scale = float(np.clip(p35 * 1.8, 1.8, 4.5))
            polish_start_cost = _robust_cost(prob.residuals(x_prev), "cauchy", polish_scale)
            res2 = least_squares(
                prob.residuals, x_prev,
                bounds=(lb, ub),
                jac_sparsity=S,
                method="trf",
                loss="cauchy",
                f_scale=polish_scale,
                x_scale="jac",
                max_nfev=min(24, max_iter) * (len(x0) + 1),
                ftol=1e-5, xtol=1e-5, gtol=1e-5,
            )
            total_nfev += int(res2.nfev)
            prob.unpack(res2.x)
            errs2 = point_errors(prob)
            p35_2 = float(np.percentile(errs2, 35)) if errs2.size else p35
            med2 = float(np.median(errs2)) if errs2.size else med

            n_pairs = len(prob.pair_cps)
            e_before_p = per_point[:n_pairs]
            e_after_p = errs2[:n_pairs] if errs2.size >= n_pairs else e_before_p
            img_ok = True
            for slot in range(len(prob.img_ids)):
                sel = (prob._pair_a_slot == slot) | (prob._pair_b_slot == slot)
                if int(sel.sum()) >= 4:
                    m_bef = float(np.median(e_before_p[sel]))
                    m_aft = float(np.median(e_after_p[sel]))
                    if m_aft > max(m_bef * 1.5, m_bef + 3.0):
                        img_ok = False
                        break

            if p35_2 <= p35 * 1.02 and med2 <= med * 1.08 and img_ok:
                per_point = errs2
                res = res2
                start_cost = polish_start_cost
            else:
                prob.unpack(x_prev)

    rms = float(np.sqrt(np.mean(per_point ** 2))) if per_point.size else 0.0
    # scipy 는 한도에 닿으면(status 0) 개선이 얼마였든 success=False 를 준다. 한도에 닿았어도 이번 호출이
    # 출발점에서 거의 줄이지 못했다면 이미 수렴해 있던 것이므로 수렴으로 보고하고, 닿았다는 사실은 따로 남긴다.
    budget_hit = res.status == 0
    # 비용이 안 줄어든 것이 꼬리 구간이라서가 아니라 맞지 않은 지점에 갇혀서일 수도 있으므로, 최종 RMS 가 마지막
    # 문턱 안일 때만 수렴으로 본다. 이 값은 보고에만 쓰이고 풀이 결과에는 영향을 주지 않는다.
    max_dim = max((max(sizes[i]) for i in images if i in sizes), default=2000)
    settled = (budget_hit and (start_cost - float(res.cost)) <= SETTLED_REL_COST * max(start_cost, 1e-12)
               and rms <= final_residual_tol(max_dim))
    return OptimizeResult(
        images=prob.images, lenses=prob.lenses, rms=rms,
        max_error=float(per_point.max()) if per_point.size else 0.0,
        per_point=per_point, iterations=total_nfev,
        message=str(res.message), converged=bool(res.success) or settled,
        points=active_cps, rig=(prob.rig if prob.has_rig else None),
        lens_ties=dict(prob.dist_owner), budget_hit=budget_hit,
    )


def point_errors(prob: _Problem) -> np.ndarray:
    """제어점별 잔차 크기(픽셀). UI 에서 나쁜 점을 골라낼 때 쓴다."""
    parts: list[np.ndarray] = []
    if prob.pair_cps:
        n = len(prob.pair_cps)
        va = np.empty((n, 3))
        vb = np.empty((n, 3))
        sa = np.empty(n)
        sb = np.empty(n)
        for img, idxs, pts in prob._side_a:
            va[idxs], sa[idxs] = prob.rays_and_metric(img, pts)
        for img, idxs, pts in prob._side_b:
            vb[idxs], sb[idxs] = prob.rays_and_metric(img, pts)
        s_pair = np.sqrt(sa * sb)[:, None]
        diff = prob._pair_diff(va, vb) * s_pair
        # 시차 모델은 양쪽에서 본 어긋남을 이어 붙여 (n,6) 이다. 순수 회전과 같은 눈금이 되게 나눈다.
        parts.append(np.linalg.norm(diff, axis=1) / np.sqrt(diff.shape[1] / 3.0))
    if prob.line_cps:
        line_errs: list[float] = []
        for c in prob.line_cps:
            v = prob.rays_for(c.img_a, np.array([[c.xa, c.ya], [c.xb, c.yb]]))
            lon = np.arctan2(v[:, 0], v[:, 2])
            lat = np.arcsin(np.clip(v[:, 1], -1, 1))
            d = (np.arctan2(np.sin(lon[0] - lon[1]), np.cos(lon[0] - lon[1]))
                 if c.kind == "vertical" else lat[0] - lat[1])
            fa = float(prob._f_init[prob.img_slots[c.img_a]])
            line_errs.append(float(abs(d) * fa))
        parts.append(np.array(line_errs))
    return np.concatenate(parts) if parts else np.zeros(0)


def evaluate_errors(cps, images: dict[int, ImageParams], lenses: dict[int, Lens],
                    sizes: dict[int, tuple[int, int]], rig: Rig | None = None) -> np.ndarray:
    """주어진 쌍 제어점의 잔차(픽셀)를 활성 여부와 상관없이 잰다.

    cps 는 kind 가 auto/manual 이고 두 이미지가 모두 images 에 있는 점만 넣는다. 돌려주는
    배열은 같은 순서다. 꺼 둔 점이 지금 자세에서는 맞는지 볼 때와, 초기 자세의 품질을 잴 때 쓴다.
    """
    pts = [replace(c, enabled=True) for c in cps]
    if not pts or not images:
        return np.zeros(0)
    anchor = sorted(images)[0]
    lens0 = lenses[images[anchor].lens_id]
    w0, h0 = sizes[anchor]
    prob = _Problem(pts, images, lenses, sizes, MODE_POSITION, anchor, lens0.focal_px(w0, h0), rig)
    return point_errors(prob)


def prefer_rig(plain: OptimizeResult, par: OptimizeResult | None,
               sizes: dict[int, tuple[int, int]]) -> bool:
    """시차 모델 해(par)가 순수 회전 해(plain)보다 낫다고 볼지 정한다.

    RMS 로 비교하면 안 된다. 잘못 짝지어진 쌍이 몇 개만 있어도 RMS 가 그 값에 끌려 올라가서,
    시차 모델이 점 절반 가까이를 맞춰 놓고도 RMS 가 비슷하다는 이유로 버려졌다. 문턱 안에 드는
    점의 비율로 비교하고, 노달점이 맞는 촬영이라 어긋남이 0 에 가까우면(active 아님) 쓰지 않는다.
    """
    if par is None or par.rig is None or not par.rig.active():
        return False
    max_dim = max((max(v) for v in sizes.values()), default=2000)
    thr = max(4.0, 0.0022 * max_dim)

    def inlier_frac(r: OptimizeResult) -> float:
        e = np.asarray(r.per_point, float)
        return float((e < thr).mean()) if e.size else 0.0

    return inlier_frac(par) > 1.15 * inlier_frac(plain)


# 같은 렌즈로 찍어도 줌 링이 미끄러지거나(중력 때문에 위·아래를 볼 때 화각이 변한다) 초점 호흡 때문에
# 사진마다 화각이 조금씩 다를 수 있다. 이 세트는 가운데 줄이 74.1도, 위·아래 줄이 75.4~75.7도로 초점거리가
# 1.7% 달랐다. 한 렌즈로 묶어 풀면 그 차이가 가장자리에서 7px 어긋남이 되고, 렌즈 왜곡 계수가 그걸
# 메우느라 터무니없는 값으로 가서(b=0.1, c=-0.1) 그 뒤 모든 단계가 틀어진 자세에서 출발한다.
#
# 해법은 사진 묶음마다 화각만 따로 풀고 왜곡·주점은 모두가 함께 쓰는 것이다. 묶음을 어떻게 나눌지는
# 사진마다 푼 화각(왜곡을 모르는 채라 ±0.3도로 흔들린다)에서 곧바로 정하면 실행마다 달라지므로, 후보를
# 몇 개 만들어 실제로 풀어 보고 맞는 점의 비율로 고른다.
LENS_SPLIT_MIN_GROUP = 3      # 묶음 하나의 최소 사진 수 (화각 하나를 믿고 풀려면 점이 있어야 한다)
LENS_SPLIT_MAX_GROUPS = 6
LENS_SPLIT_MIN_GAIN = 0.02    # 렌즈 묶음이 하나 늘 때마다 맞는 점의 비율이 이만큼(절대값) 늘어야 쓴다
LENS_SPLIT_ROW_GAP = 15.0     # 도. 촬영 줄 사이의 최소 고도 간격 (한 줄 안의 고도는 몇 도 안에 모인다)
LENS_SPLIT_NOISE = 0.006      # 사진 한 장의 초점거리 추정이 흔들리는 폭 (ln 단위, 화각 0.4도쯤). 보조 후보용


def _inlier_fraction(per_point: np.ndarray, sizes: dict[int, tuple[int, int]]) -> float:
    """문턱 안에 드는 점의 비율. 잘못 짝지어진 점 몇 개에 RMS 가 끌려가지 않는 비교 기준이다."""
    max_dim = max((max(v) for v in sizes.values()), default=2000)
    thr = max(4.0, 0.0022 * max_dim)
    e = np.asarray(per_point, float)
    return float((e < thr).mean()) if e.size else 0.0


def _pitch_rows(images: dict[int, ImageParams], ids: list[int]) -> list[list[int]]:
    """사진을 촬영 줄(광축의 고도가 비슷한 사진끼리)로 나눈다. 줄을 못 나누면 [ids] 하나를 돌려준다.

    줌 링이 중력에 미끄러지거나 초점 호흡이 있으면 화각은 줄마다 다르고 한 줄 안에서는 같다. 고도는 자세에서
    곧바로 얻으므로 특징점이 흔들려도 같은 결과가 나온다. 사진이 모자란 줄(천정·천저 한 장 등)은 가까운
    줄에 합친다. 화각을 따로 풀 만큼 점이 많지 않기 때문이다.
    """
    ids = sorted(ids)
    axis = _vertical_axis(images)
    if axis is None or len(ids) < 2 * LENS_SPLIT_MIN_GROUP:
        return [ids]
    elev = {i: float(np.degrees(np.arcsin(np.clip(
        -float(axis @ rotation_matrix(images[i].yaw, images[i].pitch, images[i].roll)[:, 2]), -1.0, 1.0))))
        for i in ids}
    order = sorted(ids, key=lambda i: (elev[i], i))
    rows: list[list[int]] = [[order[0]]]
    for a, b in zip(order, order[1:]):
        if elev[b] - elev[a] > LENS_SPLIT_ROW_GAP:
            rows.append([b])
        else:
            rows[-1].append(b)

    def center(g: list[int]) -> float:
        return float(np.mean([elev[i] for i in g]))

    def merge(small: list[int], other: list[int]) -> None:
        other.extend(small)
        rows.remove(small)

    while len(rows) > 1:
        small = min(rows, key=len)
        if len(small) >= LENS_SPLIT_MIN_GROUP:
            break
        merge(small, min((g for g in rows if g is not small), key=lambda g: abs(center(g) - center(small))))
    while len(rows) > LENS_SPLIT_MAX_GROUPS:
        k = min(range(len(rows) - 1), key=lambda k: center(rows[k + 1]) - center(rows[k]))
        merge(rows[k], rows[k + 1])
    return [sorted(g) for g in rows]


def _focal_groups(focals: dict[int, float]) -> list[list[int]]:
    """초점거리가 비슷한 사진끼리 묶는다. 묶음 수는 흔들림 폭(LENS_SPLIT_NOISE)으로 고른다.

    정렬한 값을 이어진 구간으로 나누는 모든 방법 가운데 제곱 오차 합이 최소인 것을 동적 계획법으로
    구하고, 묶음 수는 '오차 감소가 흔들림으로 설명되는 정도를 넘는가' 로 정한다(BIC 와 같은 꼴).
    촬영 줄로 나눠지지 않는 세트(한 줄 파노라마에서 줌이 시간 따라 흘러간 경우 등)를 위한 보조 후보이고,
    결과는 그대로 쓰지 않고 풀어 본 뒤 맞는 점의 비율이 늘 때만 쓴다.
    """
    order = sorted(focals, key=lambda i: (focals[i], i))
    n = len(order)
    kmax = min(LENS_SPLIT_MAX_GROUPS, n // LENS_SPLIT_MIN_GROUP)
    if kmax < 2:
        return [order]
    x = np.log(np.array([focals[i] for i in order], float))
    c1 = np.concatenate([[0.0], np.cumsum(x)])
    c2 = np.concatenate([[0.0], np.cumsum(x * x)])

    def sse(a: int, b: int) -> float:        # order[a:b] 를 한 묶음으로 봤을 때 제곱 오차 합
        s = c1[b] - c1[a]
        return float(c2[b] - c2[a] - s * s / (b - a))

    inf = float("inf")
    cost = np.full((kmax + 1, n + 1), inf)
    cut = np.zeros((kmax + 1, n + 1), int)
    for j in range(LENS_SPLIT_MIN_GROUP, n + 1):
        cost[1][j] = sse(0, j)
    for k in range(2, kmax + 1):
        for j in range(k * LENS_SPLIT_MIN_GROUP, n + 1):
            for i in range((k - 1) * LENS_SPLIT_MIN_GROUP, j - LENS_SPLIT_MIN_GROUP + 1):
                c = cost[k - 1][i] + sse(i, j)
                if c < cost[k][j]:
                    cost[k][j], cut[k][j] = c, i
    penalty = 2.0 * float(np.log(max(n, 8)))
    scores = [cost[k][n] / LENS_SPLIT_NOISE ** 2 + penalty * k if np.isfinite(cost[k][n]) else inf
              for k in range(1, kmax + 1)]
    best_k = int(np.argmin(scores)) + 1
    groups: list[list[int]] = []
    j = n
    for k in range(best_k, 0, -1):
        i = int(cut[k][j]) if k > 1 else 0
        groups.append(sorted(order[i:j]))
        j = i
    return groups[::-1]


def infer_lens_ties(lenses: dict[int, Lens]) -> dict[int, int]:
    """정렬이 화각만 따로 풀게 묶어 둔 렌즈를 알아본다 (렌즈 id -> 왜곡을 같이 쓰는 렌즈 id).

    묶인 렌즈는 왜곡·주점이 주인과 비트까지 같다. 풀린 왜곡이 0 이 아닌데 정확히 같은 렌즈끼리만
    묶음으로 본다. 아직 풀지 않은 서로 다른 카메라의 렌즈(전부 0)를 한 묶음으로 오해하지 않기 위해서다.
    프로젝트에 묶음 정보를 따로 저장하지 않으려는 것이다. 정렬 뒤 다시 최적화해도 같은 모델이 이어진다.
    """
    owner_of: dict[tuple, int] = {}
    ties: dict[int, int] = {}
    for lid in sorted(lenses):
        l = lenses[lid]
        if not any((l.a, l.b, l.c, l.cx, l.cy)):
            continue
        key = (l.projection, l.a, l.b, l.c, l.cx, l.cy, l.shear_x, l.shear_y)
        if key in owner_of:
            ties[lid] = owner_of[key]
        else:
            owner_of[key] = lid
    return ties


def split_lens_groups(cps, r0: OptimizeResult, base: OptimizeResult, sizes: dict[int, tuple[int, int]],
                      mode: str, anchor: int | None, reserved_ids: set[int] | None = None
                      ) -> OptimizeResult | None:
    """사진마다 화각이 다르면 렌즈를 묶음으로 나눠 다시 푼다. 나눌 이유가 없거나 나아지지 않으면 None.

    r0 는 렌즈 하나로 자세와 화각만 푼 해(왜곡을 풀기 전), base 는 거기서 mode 만큼 푼 해다. 후보마다
    r0 의 자세에서 출발해 다시 풀고, 맞는 점의 비율이 base 보다 묶음당 LENS_SPLIT_MIN_GAIN 넘게 늘 때만 쓴다.
    base 가 푼 왜곡은 화각 차이를 메우느라 오염돼 있어서 출발점으로 쓰지 않는다. 왜곡이 오염된 해에서
    출발하면 지역 최소에 갇혀 묶음을 나눠도 나아지지 않는 일이 있었다.

    후보는 둘이다. 1) 촬영 줄(고도) 단위. 2) 줄로 안 갈라지거나 1)이 안 통할 때만, 사진마다 푼 화각을
    묶은 것. 묶음끼리는 왜곡과 주점을 함께 쓰고 화각만 따로 푼다(lens_ties).
    같은 렌즈 id 를 쓰던 사진들 안에서만 나눈다. 다른 카메라의 사진을 한 묶음으로 섞지 않는다.
    reserved_ids 는 새 렌즈 id 로 쓰면 안 되는 번호(이번에 풀지 않는 사진이 쓰는 렌즈)다.
    """
    if mode not in (MODE_FULL, MODE_EVERYTHING) or len(base.images) < 2 * LENS_SPLIT_MIN_GROUP:
        return None
    rig = base.rig if base.rig is not None and base.rig.active() else None
    users: dict[int, list[int]] = defaultdict(list)
    for i, p in base.images.items():
        users[p.lens_id].append(i)
    big = {lid: ids for lid, ids in users.items() if len(ids) >= 2 * LENS_SPLIT_MIN_GROUP}
    if not big:
        return None
    taken_ids = set(reserved_ids or ()) | set(base.lenses)

    def n_lenses(r: OptimizeResult) -> int:
        return len({p.lens_id for p in r.images.values()})

    base_frac, base_k = _inlier_fraction(base.per_point, sizes), n_lenses(base)

    def score(r: OptimizeResult) -> float:
        return _inlier_fraction(r.per_point, sizes) - LENS_SPLIT_MIN_GAIN * (n_lenses(r) - base_k)

    def solve(parts: dict[int, list[list[int]]]) -> OptimizeResult:
        images = {i: replace(p) for i, p in r0.images.items()}
        # 화각은 r0 가 푼 값에서, 왜곡은 0 에서 시작한다 (base 의 값은 화각 차이로 오염돼 있다)
        lenses = {lid: Lens(**{**vars(lens), "a": 0.0, "b": 0.0, "c": 0.0})
                  for lid, lens in r0.lenses.items()}
        ties: dict[int, int] = {}
        taken = set(taken_ids)
        for lid in sorted(parts):
            groups = sorted(parts[lid], key=lambda g: (-len(g), g[0]))
            for k, g in enumerate(groups):
                use = lid
                if k > 0:
                    use = min(set(range(len(taken) + 1)) - taken)     # 비어 있는 가장 작은 번호
                    taken.add(use)
                    lenses[use] = Lens(**vars(lenses[lid]))
                    ties[use] = lid
                for i in g:
                    images[i].lens_id = use
        # 자세와 묶음별 화각을 먼저 푼다(왜곡은 0). 이 해가 번들 조정의 출발점이다
        r_g = optimize(cps, images, lenses, sizes, MODE_POSITION_FOV, anchor, rig=rig)
        return optimize(cps, r_g.images, r_g.lenses, sizes, mode, anchor,
                        rig=rig, solve_rig=rig is not None, lens_ties=ties)

    best: OptimizeResult | None = None
    best_score = base_frac
    tried: list[dict[int, list[list[int]]]] = []

    def attempt(parts: dict[int, list[list[int]]]) -> None:
        nonlocal best, best_score
        key = {lid: sorted(sorted(g) for g in gs) for lid, gs in parts.items()}
        if all(len(gs) < 2 for gs in key.values()) or key in tried:
            return
        tried.append(key)
        r = solve(parts)
        s = score(r)
        if s > best_score:
            best, best_score = r, s

    attempt({lid: _pitch_rows(r0.images, ids) for lid, ids in big.items()})
    if best is None:
        # 줄로는 나눠지지 않았다. 사진마다 화각을 풀어 보고 비슷한 것끼리 묶는다
        per_img = {i: replace(p, lens_id=i) for i, p in r0.images.items()}
        per_lens = {i: Lens(**vars(r0.lenses[p.lens_id])) for i, p in r0.images.items()}
        r1 = optimize(cps, per_img, per_lens, sizes, MODE_POSITION_FOV, anchor, rig=rig)
        attempt({lid: _focal_groups({i: r1.lenses[i].focal_px(*sizes[i]) for i in ids})
                 for lid, ids in big.items()})
    return best


def _components(ids: list[int], pairs) -> list[list[int]]:
    """쌍 목록으로 이미지 연결 요소를 구한다."""
    adj: dict[int, set[int]] = {i: set() for i in ids}
    for a, b in pairs:
        if a in adj and b in adj and a != b:
            adj[a].add(b)
            adj[b].add(a)
    seen: set[int] = set()
    comps: list[list[int]] = []
    for i in ids:
        if i in seen:
            continue
        stack, comp = [i], []
        seen.add(i)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nb in adj[cur]:
                if nb not in seen:
                    seen.add(nb)
                    stack.append(nb)
        comps.append(comp)
    return comps


PRUNE_ROUND_NFEV = 12         # 이상치 제거 중간 회차의 번들 조정 반복 한도
PRUNE_FINAL_NFEV = 60         # 마무리 번들 조정의 반복 한도. 소프트 L1 은 꼬리가 길어 무한정 조여도 얻는 게 없다


def prune_and_reoptimize(cps, result: OptimizeResult, sizes: dict[int, tuple[int, int]],
                         mode: str, anchor: int | None, max_rounds: int = 12,
                         min_pair_points: int = 6, on_round=None) -> tuple[OptimizeResult, dict]:
    """번들 조정 뒤 자세와 안 맞는 제어점을 끄고 다시 푼다. 끈 점 수 등을 info 로 알려 준다.

    번들 조정은 모든 점을 한 번에 맞추려 들기 때문에, 가까운 바닥처럼 삼각대 회전축과 렌즈
    노달점이 어긋나 시차가 생기는 점들이 자세를 계속 끌어당긴다. 소프트 L1 은 그런 점을
    눌러 줄 뿐 없애지 못해서, 위·아래 줄이 서로 타협한 자세가 되고 건물과 하늘 같은 먼
    경치까지 어긋났다(점 오차 중앙값 10px, 상위 10% 는 40px 이상).
    그래서 문턱을 점점 조이며 맞는 점만 남기고 다시 푼다(절단 최소제곱). 한 번에 확 자르면
    잘못된 합의에 갇히므로 매 회차 문턱을 0.7배씩 줄인다.

    - 수동으로 찍은 점(manual)은 끄지 않는다. 사용자가 고른 점이다.
    - 남은 점이 몇 개 안 되는 쌍은 자세를 비틀기 쉬워서 쌍째로 끈다.
    - 끄고 나면 이미지 그래프가 끊기는 쌍은 가장 맞는 점 몇 개를 살려 연결을 지킨다.

    cps 의 enabled/auto_off/error 를 제자리에서 바꾼다. 서버는 복사본을 넘기고 끝난 뒤 한 번에
    반영해야 한다. 꺼진 점에는 auto_off 를 남겨, 다시 정렬할 때 후보로 다시 평가하게 한다.
    on_round(회차, 최대 회차) 는 회차마다 불린다. 진행률을 알리고, 취소는 여기서 예외로 받는다.
    """
    info: dict = {"rounds": 0, "disabled": 0, "readmitted": 0, "warnings": []}
    r = result
    pair_all = [c for c in cps if c.kind in ("auto", "manual")
                and c.img_a in r.images and c.img_b in r.images and c.img_a != c.img_b]
    start_active = [c for c in pair_all if c.enabled]
    info["start_active"] = len(start_active)
    if len(start_active) < 24:
        info.update(_error_stats(r, start_active))
        return r, info

    ids = sorted(r.images)
    comps0 = len(_components(ids, [(c.img_a, c.img_b) for c in start_active]))
    max_dim = max((max(sizes[i]) for i in ids), default=2000)
    # 마지막 문턱은 화소 크기에 비례한다 (final_residual_tol 참고)
    t_final = final_residual_tol(max_dim)

    pruned: set[int] = set()                # 이번 호출에서 끈 점의 id()
    last_err: dict[int, float] = {}         # 점별로 마지막에 잰 오차
    kept_pairs: dict[tuple[int, int], float] = {}   # 연결 때문에 살린 쌍 -> 중앙 오차

    def active_points() -> list:
        return [c for c in pair_all if c.enabled]

    def turn_off(c) -> None:
        c.enabled, c.auto_off = False, True
        pruned.add(id(c))

    def turn_on(c) -> None:
        c.enabled, c.auto_off = True, False
        pruned.discard(id(c))

    def measure(res: OptimizeResult):
        pts = [c for c in res.points if c.kind in ("auto", "manual")]
        errs = res.per_point[:len(pts)]
        for c, e in zip(pts, errs):
            last_err[id(c)] = float(e)
        return pts, np.asarray(errs, float)

    def restore_connectivity() -> None:
        """끄는 바람에 그래프가 끊겼으면 끊긴 곳을 잇는 쌍에서 가장 맞는 점을 살린다."""
        for _ in range(len(ids)):
            act = active_points()
            comps = _components(ids, [(c.img_a, c.img_b) for c in act])
            if len(comps) <= comps0:
                return
            comp_of = {i: k for k, comp in enumerate(comps) for i in comp}
            groups: dict[tuple[int, int], list] = defaultdict(list)
            for c in pair_all:
                if id(c) in pruned and not c.enabled and comp_of[c.img_a] != comp_of[c.img_b]:
                    groups[(min(c.img_a, c.img_b), max(c.img_a, c.img_b))].append(c)
            best_key, best_med, best_pts = None, None, None
            for key, lst in groups.items():
                good = sorted((c for c in lst if last_err.get(id(c), 1e9) <= 30.0),
                              key=lambda c: last_err[id(c)])[:min_pair_points]
                if len(good) < 3:
                    continue
                med = float(np.median([last_err[id(c)] for c in good]))
                if best_med is None or med < best_med:
                    best_key, best_med, best_pts = key, med, good
            if best_pts is None:
                break
            for c in best_pts:
                turn_on(c)
            # 매 회차 같은 쌍을 다시 살리므로 쌍마다 마지막 값 하나만 남긴다
            kept_pairs[best_key] = best_med
        left = _components(ids, [(c.img_a, c.img_b) for c in active_points()])
        if len(left) > comps0:
            info["warnings"].append("연결 끊김: " + ", ".join(
                str(i) for comp in left[1:] for i in comp))

    pts, err = measure(r)
    thr = None
    for rd in range(max_rounds):
        if on_round is not None:
            on_round(rd, max_rounds)
        if err.size < 24:
            break
        med = float(np.median(err))
        sig = 1.4826 * float(np.median(np.abs(err - med)))
        if thr is None:
            thr = float(min(30.0, max(t_final, med + 4.0 * sig)))
        else:
            thr = float(max(t_final, min(0.7 * thr, med + 3.0 * sig)))
        drop = [c for c, e in zip(pts, err) if c.kind == "auto" and c.enabled and e > thr]
        if not drop and thr <= t_final * 1.0001:
            break
        if drop:
            n_before = len(active_points())
            for c in drop:
                turn_off(c)
            # 남은 점이 몇 개 안 되는 쌍은 쌍째로 끈다
            per_pair: dict[tuple[int, int], list] = defaultdict(list)
            for c in active_points():
                per_pair[(min(c.img_a, c.img_b), max(c.img_a, c.img_b))].append(c)
            for lst in per_pair.values():
                if len(lst) < min_pair_points and all(c.kind == "auto" for c in lst):
                    for c in lst:
                        turn_off(c)
            restore_connectivity()
            if len(active_points()) < max(24, int(0.15 * len(start_active))):
                # 너무 많이 끄면 데이터가 아니라 모델이 틀린 것이다. 되돌리고 알린다.
                for c in pair_all:
                    if id(c) in pruned:
                        turn_on(c)
                info["warnings"].append(
                    f"이상치 제거 중단: 남는 점이 너무 적음 ({len(active_points())}/{len(start_active)})")
                pruned.clear()
                break
            if len(active_points()) == n_before:
                continue
            info["rounds"] += 1
            # 중간 회차는 점 몇 개를 뺀 자리에서 다시 푸는 것뿐이라 조금만 움직인다. 반복 횟수와
            # 허용 오차를 느슨하게 둬도 되고, 마지막 마무리가 촘촘히 조인다.
            r = optimize(cps, r.images, r.lenses, sizes, mode, anchor,
                         loss="soft_l1", f_scale=3.0, rig=r.rig, solve_rig=r.rig is not None,
                         max_nfev=PRUNE_ROUND_NFEV, tol=1e-4, lens_ties=r.lens_ties)
            pts, err = measure(r)

    # 꺼 둔 점 중 최종 자세에서 맞는 것은 다시 켠다 (처음 자세가 틀렸을 때 잘못 꺼진 점)
    cand = [c for c in pair_all if id(c) in pruned and not c.enabled]
    if cand:
        e_c = evaluate_errors(cand, r.images, r.lenses, sizes, r.rig)
        back = [c for c, e in zip(cand, e_c) if e <= 0.9 * t_final]
        for c, e in zip(cand, e_c):
            last_err[id(c)] = float(e)
        if back:
            for c in back:
                turn_on(c)
            info["readmitted"] = len(back)

    # 마무리: 남은 점들로 더 촘촘히 조인다
    r = optimize(cps, r.images, r.lenses, sizes, mode, anchor,
                 loss="soft_l1", f_scale=3.0, tol=1e-6, max_nfev=PRUNE_FINAL_NFEV,
                 rig=r.rig, solve_rig=r.rig is not None, lens_ties=r.lens_ties)
    pts, err = measure(r)
    for c in pair_all:
        if not c.enabled:
            c.error = last_err.get(id(c), c.error)
    info["disabled"] = len(start_active) - len(active_points())
    # 점 대부분이 꺼진 쌍은 점이 틀렸다기보다 그 두 사진을 잇는 모델이 틀렸을 가능성이 크다. 이름을 알린다.
    per_pair: dict[tuple[int, int], list[int]] = defaultdict(lambda: [0, 0])
    for c in start_active:
        st = per_pair[(min(c.img_a, c.img_b), max(c.img_a, c.img_b))]
        st[1] += 1
        st[0] += 0 if c.enabled else 1
    info["pair_off"] = sorted(
        ((a, b, off, tot) for (a, b), (off, tot) in per_pair.items()
         if tot >= min_pair_points and off >= 0.8 * tot),
        key=lambda t: (-t[2], t[0], t[1]))
    for (a, b), med in sorted(kept_pairs.items()):
        info["warnings"].append(f"연결 유지 위해 약한 쌍 유지: {a}-{b} (중앙 {med:.1f}px)")
    info["threshold"] = t_final
    info.update(_error_stats(r, active_points()))
    return r, info


def _error_stats(r: OptimizeResult, active: list) -> dict:
    pts = [c for c in r.points if c.kind in ("auto", "manual")]
    e = np.asarray(r.per_point[:len(pts)], float)
    if not e.size:
        return {"rms_enabled": r.rms, "n_enabled": len(active)}
    return {"rms_enabled": float(np.sqrt(np.mean(e ** 2))), "n_enabled": int(e.size),
            "p50": float(np.percentile(e, 50)), "p90": float(np.percentile(e, 90)),
            "p95": float(np.percentile(e, 95)), "p99": float(np.percentile(e, 99)),
            "max": float(e.max())}


def _vertical_axis(images: dict[int, ImageParams]) -> np.ndarray | None:
    """카메라 위쪽 벡터들의 주성분으로 구한 '아래' 방향(월드 좌표). 구할 수 없으면 None."""
    rights, downs = [], []
    for p in images.values():
        R = rotation_matrix(p.yaw, p.pitch, p.roll)
        rights.append(R[:, 0])        # 카메라의 '오른쪽' 방향 (월드)
        downs.append(R[:, 1])         # 카메라의 '아래' 방향 (월드)
    if len(rights) < 2:
        return None

    M = np.array(rights)
    _, sv, vt = np.linalg.svd(M)
    mean_down = np.mean(downs, axis=0)

    # 세로 파노라마(같은 yaw, 위아래로만 촬영)처럼 right 벡터들이 모두 같은 방향(계수 1)이면
    # SVD 의 최소 특이벡터가 불확정하므로 평균 down 에서 right 성분을 뺀 축을 쓴다.
    if sv[1] < 1e-3 * max(float(sv[0]), 1e-12):
        r0 = np.mean(rights, axis=0)
        nr0 = float(np.linalg.norm(r0))
        if nr0 < 1e-9:
            return None
        r0 /= nr0
        proj = mean_down - float(np.dot(mean_down, r0)) * r0
        np_ = float(np.linalg.norm(proj))
        if np_ < 1e-9:
            return None
        return proj / np_
    axis = vt[2] / max(float(np.linalg.norm(vt[2])), 1e-12)
    if float(np.dot(axis, mean_down)) < 0:
        axis = -axis
    return axis


def default_rig(images: dict[int, ImageParams]) -> Rig:
    """시차 모델의 시작값. 노달점은 렌즈가 회전축보다 약간 앞에 있다고 두고, 지면은 수평선 축에서 잡는다."""
    axis = _vertical_axis(images)
    if axis is None:
        axis = np.array([0.0, 1.0, 0.0])
    return Rig(0.0, 0.0, 0.05, float(axis[0]), float(axis[1]), float(axis[2]))


def straighten_matrix(images: dict[int, ImageParams]) -> np.ndarray | None:
    """수평 맞추기에 쓸 회전 행렬 R_fix. 이미 수평이거나 구할 수 없으면 None."""
    axis = _vertical_axis(images)
    if axis is None:
        return None
    target = np.array([0.0, 1.0, 0.0])
    v = np.cross(axis, target)
    s, c = float(np.linalg.norm(v)), float(np.dot(axis, target))
    if c < -1.0 + 1e-9:
        # 정반대로 뒤집힌 경우 Z축 기준 180도 회전
        return np.diag([-1.0, -1.0, 1.0])
    if s < 1e-9:
        return None
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * (1.0 / max(1.0 + c, 1e-9))


def straighten(images: dict[int, ImageParams]) -> dict[int, ImageParams]:
    """수평 맞추기 — 카메라 위쪽 벡터들의 주성분으로 파노라마를 세운다.

    지평선을 수평으로 되돌린다. 삼각대가 수평이 아니었을 때
    지평선이 물결치는 것을 잡아준다.
    """
    R_fix = straighten_matrix(images)
    if R_fix is None:
        return images

    out = {}
    for i, p in images.items():
        y, pi, r = matrix_to_ypr(R_fix @ rotation_matrix(p.yaw, p.pitch, p.roll))
        q = ImageParams(**vars(p))
        q.yaw, q.pitch, q.roll = y, pi, r
        out[i] = q
    return out
