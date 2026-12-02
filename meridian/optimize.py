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
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix

from .camera import (
    ImageParams,
    Lens,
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


def initial_guess(cps, sizes: dict[int, tuple[int, int]],
                  fov_hints: dict[int, float], anchor: int | None = None,
                  trusted_fov: bool = False,
                  ) -> tuple[dict[int, ImageParams], float, list[list[int]]]:
    """제어점만으로 초기 자세를 잡는다.

    쌍별 호모그래피 -> 초점거리 추정 -> 상대 회전 분해 -> 최대 신장 트리로 전파.
    연결이 끊긴 묶음이 있으면 각각 따로 세우고 그룹 목록을 함께 돌려준다.
    """
    if not sizes:
        return {}, 1000.0, []
    by_pair: dict[tuple[int, int], list] = defaultdict(list)
    for cp in cps:
        if cp.enabled and cp.kind in ("auto", "manual") and cp.img_a in sizes and cp.img_b in sizes:
            by_pair[(cp.img_a, cp.img_b)].append(cp)

    # 1) 쌍별 호모그래피와 초점거리 후보 + 카이랄리티(앞면) 통과 인라이어 수집
    homographies: dict[tuple[int, int], np.ndarray] = {}
    pair_inliers: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
    focal_votes: dict[int, list[float]] = defaultdict(list)
    for (a, b), pts in by_pair.items():
        if len(pts) < 4:
            continue
        wa, ha = sizes[a]
        wb, hb = sizes[b]
        pa = np.array([[p.xa - wa / 2, p.ya - ha / 2] for p in pts], np.float64)
        pb = np.array([[p.xb - wb / 2, p.yb - hb / 2] for p in pts], np.float64)
        # 원본 해상도에 비례한 임계값(약 6px @ 1500px)으로 왜곡이 있는 광각 쌍도 보존한다.
        thresh = max(3.0, 0.004 * max(wa, wb, 1))
        H, mask = _fit_homography(pa, pb, thresh=thresh)
        if H is None or mask is None:
            continue
        inl = mask.ravel().astype(bool)
        w_out = H[2, 0] * pa[:, 0] + H[2, 1] * pa[:, 1] + H[2, 2]
        if inl.any() and float(np.median(w_out[inl])) < 0:
            H = -H
            w_out = -w_out
        if float(np.linalg.det(H)) <= 1e-8:
            continue
        good = inl & (w_out > 1e-6)
        if int(good.sum()) < 4:
            continue
        homographies[(a, b)] = H
        pair_inliers[(a, b)] = (pa[good], pb[good])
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
    # 크게(>2.2배) 어긋나면 호모그래피 중앙값을 따른다.
    if trusted_fov and hint_f:
        if len(all_f) >= 3:
            med_h = float(np.median(all_f))
            if med_h > 0 and (hint_f / med_h > 2.2 or med_h / hint_f > 2.2):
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

    # 3) 최대 신장 트리로 회전 전파 (3D 광선 Kabsch 정렬)
    node_ids = sorted(sizes)
    adj: dict[int, list[tuple[int, int, np.ndarray, np.ndarray]]] = defaultdict(list)
    for (a, b), (pa, pb) in pair_inliers.items():
        n = len(pa)
        adj[a].append((n, b, pa, pb))
        adj[b].append((n, a, pb, pa))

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
            for n, nxt, pa, pb in sorted(adj[cur], key=lambda e: -e[0]):
                if nxt in seen:
                    continue
                R_rel = _rotation_from_rays(pa, pb, f_ref, f_ref)
                rot[nxt] = rot[cur] @ R_rel
                seen.add(nxt)
                group.append(nxt)
                frontier.append((-n, nxt))
        for img, R in rot.items():
            y, p, r = matrix_to_ypr(R)
            params[img] = ImageParams(yaw=y, pitch=p, roll=r)
        groups.append(sorted(group))

    return params, f_ref, groups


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
                 f_ref: float):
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
            out.append(((va - vb) * s_pair * self._weights).ravel())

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
            return list(range(s, s + self.n_lens_params))

        row = 0
        for c in self.pair_cps:
            ca = self.img_slots[c.img_a] * 3
            cb = self.img_slots[c.img_b] * 3
            cols = [ca, ca + 1, ca + 2, cb, cb + 1, cb + 2]
            cols += lens_cols(self.images[c.img_a].lens_id)
            cols += lens_cols(self.images[c.img_b].lens_id)
            for r in range(row, row + 3):
                for col in set(cols):
                    S[r, col] = 1
            row += 3
        for c in self.line_cps:
            ca = self.img_slots[c.img_a] * 3
            cols = [ca, ca + 1, ca + 2] + lens_cols(self.images[c.img_a].lens_id)
            for col in set(cols):
                S[row, col] = 1
            row += 1
        if self.n_lens_params >= 4:
            n_pen = len(self._dr_grid) + 3
            for li in self.lens_ids:
                cols = lens_cols(li)
                for r in range(row, row + n_pen):
                    for col in cols:
                        S[r, col] = 1
                row += n_pen
        return S


def _horizon_first_ba(
    prob: "_Problem",
    cps,
    initial_lenses: dict[int, Lens],
    sizes: dict[int, tuple[int, int]],
    mode: str,
    max_iter: int,
    per_point: np.ndarray,
):
    """다중 행 파노라마에서 지평선 고리와 렌즈를 먼저 고정한 뒤 위/아래 행을 붙인다.

    위/아래 근경 시차 제어점이 지평선 원경보다 훨씬 많을 때 전체를 한꺼번에
    번들 조정하면 지평선 건물 정렬과 렌즈 왜곡 계수가 망가진다. 지평선(|pitch|<22도)만으로
    깨끗한 왜곡·화각·자세를 구하고, 지평선 자세를 ±0.0003 rad 안으로 묶은 상태에서
    위/아래 사진을 부착한다. 조건이 맞지 않거나 개선되지 않으면 None 을 돌려준다.
    """
    if len(prob.img_ids) < 6 or len(prob.pair_cps) < 40:
        return None
    st_imgs = straighten(prob.images)
    h_ids = [i for i in prob.img_ids if abs(np.degrees(st_imgs[i].pitch)) < 22.0]
    h_set = set(h_ids)
    other_ids = [i for i in prob.img_ids if i not in h_set]
    if len(h_ids) < 3 or len(other_ids) < 3:
        return None

    cps_hh = [c for c in prob.pair_cps if c.img_a in h_set and c.img_b in h_set]
    if len(cps_hh) < 20:
        return None
    covered_h = {c.img_a for c in cps_hh} | {c.img_b for c in cps_hh}
    if len(covered_h) < max(3, int(0.8 * len(h_ids))):
        return None

    n_pairs = len(prob.pair_cps)
    pair_errs = per_point[:n_pairs]
    hh_mask = np.array([(c.img_a in h_set and c.img_b in h_set) for c in prob.pair_cps], bool)
    if not hh_mask.any():
        return None
    p90_all = float(np.percentile(pair_errs, 90))
    hh_med = float(np.median(pair_errs[hh_mask]))
    if not (p90_all > 8.0 and hh_med > 2.2):
        return None

    # 1단계: 지평선 고리만으로 왜곡/화각/자세를 푼다.
    h_params = {i: ImageParams(**vars(st_imgs[i])) for i in h_ids}
    h_lenses = {li: Lens(**vars(l)) for li, l in initial_lenses.items()}
    h_lens_ids = {h_params[i].lens_id for i in h_ids}
    for li in h_lens_ids:
        if li in h_lenses:
            h_lenses[li].a = 0.0
            h_lenses[li].b = 0.0
            h_lenses[li].c = 0.0
    h_cps = cps_hh + [c for c in prob.line_cps if c.img_a in h_set]
    h_sizes = {i: sizes[i] for i in h_ids}
    anchor_h = prob.anchor if prob.anchor in h_set else h_ids[0]
    resA = optimize(
        h_cps, h_params, h_lenses, h_sizes,
        mode=mode, anchor=anchor_h, max_iter=max_iter, robust=True,
    )
    if len(resA.per_point) < len(cps_hh):
        return None
    hh_med_A = float(np.median(resA.per_point[:len(cps_hh)]))
    if not np.isfinite(hh_med_A) or hh_med_A >= hh_med * 0.82:
        return None

    if len(cps_hh) >= 20:
        f_ref_A = resA.lenses[resA.images[anchor_h].lens_id].focal_px(*h_sizes[anchor_h])
        probA = _Problem(h_cps, resA.images, resA.lenses, h_sizes, mode, anchor_h, f_ref_A)
        xA = probA.pack()
        lbA, ubA = probA.bounds()
        finA = np.isfinite(lbA) | np.isfinite(ubA)
        if finA.any():
            xA[finA] = np.clip(xA[finA], lbA[finA] + 1e-9, ubA[finA] - 1e-9)
        SA = probA.sparsity(len(probA.residuals(xA)), len(xA))
        rA2 = least_squares(
            probA.residuals, xA,
            bounds=(lbA, ubA),
            jac_sparsity=SA,
            method="trf",
            loss="cauchy",
            f_scale=1.5,
            x_scale="jac",
            max_nfev=min(30, max_iter) * (len(xA) + 1),
            ftol=1e-5, xtol=1e-5, gtol=1e-5,
        )
        probA.unpack(rA2.x)
        eA2 = point_errors(probA)
        if eA2.size >= len(cps_hh) and np.all(np.isfinite(eA2)):
            medA2 = float(np.median(eA2[:len(cps_hh)]))
            if medA2 <= hh_med_A * 1.02:
                resA.images = probA.images
                resA.lenses = probA.lenses
                resA.iterations += int(rA2.nfev)
                hh_med_A = medA2

    h_straight = straighten(resA.images)

    # 2단계: 지평선 기준 강체 회전 차이를 나머지 행에도 반영한 뒤 렌즈를 고정하고 부착한다.
    h0 = h_ids[0]
    R_delta = (
        rotation_matrix(h_straight[h0].yaw, h_straight[h0].pitch, h_straight[h0].roll)
        @ rotation_matrix(st_imgs[h0].yaw, st_imgs[h0].pitch, st_imgs[h0].roll).T
    )
    b_images: dict[int, ImageParams] = {}
    for i in h_ids:
        b_images[i] = ImageParams(**vars(h_straight[i]))
    for i in other_ids:
        p_o = ImageParams(**vars(st_imgs[i]))
        y, pi, r = matrix_to_ypr(R_delta @ rotation_matrix(p_o.yaw, p_o.pitch, p_o.roll))
        p_o.yaw, p_o.pitch, p_o.roll = y, pi, r
        b_images[i] = p_o

    b_lenses = {li: Lens(**vars(l)) for li, l in prob.lenses.items()}
    for li in h_lens_ids:
        if li in resA.lenses:
            b_lenses[li] = Lens(**vars(resA.lenses[li]))

    f_ref_B = b_lenses[b_images[h0].lens_id].focal_px(*sizes[h0])
    probB = _Problem(cps, b_images, b_lenses, sizes, MODE_POSITION, anchor=h0, f_ref=f_ref_B)
    xB0 = probB.pack()
    lbB, ubB = probB.bounds()
    for i in h_ids:
        slot = probB.img_slots[i] * 3
        for k in range(3):
            lbB[slot + k] = xB0[slot + k] - 0.0003
            ubB[slot + k] = xB0[slot + k] + 0.0003

    n_resB = len(probB.residuals(xB0))
    SB = probB.sparsity(n_resB, len(xB0))
    rB1 = least_squares(
        probB.residuals, xB0,
        bounds=(lbB, ubB),
        jac_sparsity=SB,
        method="trf",
        loss="soft_l1",
        f_scale=6.0,
        x_scale="jac",
        max_nfev=min(60, max_iter) * (len(xB0) + 1),
        ftol=1e-5, xtol=1e-5, gtol=1e-5,
    )
    rB2 = least_squares(
        probB.residuals, rB1.x,
        bounds=(lbB, ubB),
        jac_sparsity=SB,
        method="trf",
        loss="cauchy",
        f_scale=2.5,
        x_scale="jac",
        max_nfev=min(30, max_iter) * (len(xB0) + 1),
        ftol=1e-5, xtol=1e-5, gtol=1e-5,
    )
    probB.unpack(rB2.x)
    errsB = point_errors(probB)
    if errsB.size < n_pairs or not np.all(np.isfinite(errsB)):
        return None
    hh_med_B = float(np.median(errsB[:n_pairs][hh_mask]))
    if not np.isfinite(hh_med_B) or hh_med_B >= hh_med * 0.85:
        return None
    errsB_p = errsB[:n_pairs]
    for slot in range(len(probB.img_ids)):
        sel = (probB._pair_a_slot == slot) | (probB._pair_b_slot == slot)
        if int(sel.sum()) >= 4 and float(np.median(errsB_p[sel])) > 80.0:
            return None

    extra_nfev = int(resA.iterations) + int(rB1.nfev) + int(rB2.nfev)
    return probB, rB2, errsB, extra_nfev


def optimize(cps, images: dict[int, ImageParams], lenses: dict[int, Lens],
             sizes: dict[int, tuple[int, int]], mode: str = MODE_POSITION_FOV,
             anchor: int | None = None, max_iter: int = 60,
             robust: bool = True) -> OptimizeResult:
    """번들 조정 본체."""
    if not images:
        raise ValueError("활성화된 이미지가 없습니다")
    if anchor is None or anchor not in images:
        anchor = sorted(images)[0]
    initial_lenses = {li: Lens(**vars(l)) for li, l in lenses.items()}
    lens0 = lenses[images[anchor].lens_id]
    w0, h0 = sizes[anchor]
    f_ref = lens0.focal_px(w0, h0)

    prob = _Problem(cps, images, lenses, sizes, mode, anchor, f_ref)
    active_cps = prob.pair_cps + prob.line_cps
    if not active_cps:
        return OptimizeResult(
            images=prob.images, lenses=prob.lenses, rms=0.0,
            max_error=0.0, per_point=np.zeros(0), iterations=0,
            message="유효한 제어점이 없습니다", converged=True, points=[],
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

    res = least_squares(
        prob.residuals, x0,
        bounds=(lb, ub),
        jac_sparsity=S,
        method="trf",
        loss="soft_l1" if robust else "linear",
        f_scale=8.0,                   # 8px 를 넘어가면 아웃라이어로 눌러준다
        x_scale="jac",
        max_nfev=max_iter * (len(x0) + 1),
        ftol=1e-5, xtol=1e-5, gtol=1e-5,
    )
    prob.unpack(res.x)
    total_nfev += int(res.nfev)
    per_point = point_errors(prob)

    used_hf_ba = False
    if robust and mode in (MODE_FULL, MODE_EVERYTHING):
        hf = _horizon_first_ba(prob, cps, initial_lenses, sizes, mode, max_iter, per_point)
        if hf is not None:
            probB, rB2, errsB, extra_nfev = hf
            prob.images = {i: ImageParams(**vars(p)) for i, p in probB.images.items()}
            prob.lenses = {li: Lens(**vars(l)) for li, l in probB.lenses.items()}
            res = rB2
            per_point = errsB
            total_nfev += extra_nfev
            used_hf_ba = True

    if not used_hf_ba and robust and mode != MODE_POSITION_FOV and len(prob.pair_cps) >= 16 and per_point.size >= 16:
        p35 = float(np.percentile(per_point, 35))
        med = float(np.median(per_point))
        p90 = float(np.percentile(per_point, 90))
        if p90 > 5.0 and p35 < p90 * 0.55:
            x_prev = res.x.copy()
            if finite.any():
                x_prev[finite] = np.clip(x_prev[finite], lb[finite] + 1e-9, ub[finite] - 1e-9)
            polish_scale = float(np.clip(p35 * 1.8, 1.8, 4.5))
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
            else:
                prob.unpack(x_prev)

    rms = float(np.sqrt(np.mean(per_point ** 2))) if per_point.size else 0.0
    return OptimizeResult(
        images=prob.images, lenses=prob.lenses, rms=rms,
        max_error=float(per_point.max()) if per_point.size else 0.0,
        per_point=per_point, iterations=total_nfev,
        message=str(res.message), converged=bool(res.success),
        points=active_cps,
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
        parts.append(np.linalg.norm((va - vb) * s_pair, axis=1))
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


def straighten(images: dict[int, ImageParams]) -> dict[int, ImageParams]:
    """수평 맞추기 — 카메라 위쪽 벡터들의 주성분으로 파노라마를 세운다.

    지평선을 수평으로 되돌린다. 삼각대가 수평이 아니었을 때
    지평선이 물결치는 것을 잡아준다.
    """
    rights, downs = [], []
    for p in images.values():
        R = rotation_matrix(p.yaw, p.pitch, p.roll)
        rights.append(R[:, 0])        # 카메라의 '오른쪽' 방향 (월드)
        downs.append(R[:, 1])         # 카메라의 '아래' 방향 (월드)
    if len(rights) < 2:
        return images

    M = np.array(rights)
    _, sv, vt = np.linalg.svd(M)
    mean_down = np.mean(downs, axis=0)

    # 세로 파노라마(같은 yaw, 위아래로만 촬영)처럼 right 벡터들이 모두 같은 방향(계수 1)이면
    # SVD 의 최소 특이벡터가 불확정하므로 평균 down 에서 right 성분을 뺀 축을 쓴다.
    if sv[1] < 1e-3 * max(float(sv[0]), 1e-12):
        r0 = np.mean(rights, axis=0)
        nr0 = float(np.linalg.norm(r0))
        if nr0 < 1e-9:
            return images
        r0 /= nr0
        proj = mean_down - float(np.dot(mean_down, r0)) * r0
        np_ = float(np.linalg.norm(proj))
        if np_ < 1e-9:
            return images
        axis = proj / np_
    else:
        axis = vt[2] / max(float(np.linalg.norm(vt[2])), 1e-12)
        if float(np.dot(axis, mean_down)) < 0:
            axis = -axis

    target = np.array([0.0, 1.0, 0.0])
    v = np.cross(axis, target)
    s, c = float(np.linalg.norm(v)), float(np.dot(axis, target))
    if c < -1.0 + 1e-9:
        # 정반대로 뒤집힌 경우 Z축 기준 180도 회전
        R_fix = np.diag([-1.0, -1.0, 1.0])
    elif s < 1e-9:
        return images
    else:
        vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        R_fix = np.eye(3) + vx + vx @ vx * (1.0 / max(1.0 + c, 1e-9))

    out = {}
    for i, p in images.items():
        y, pi, r = matrix_to_ypr(R_fix @ rotation_matrix(p.yaw, p.pitch, p.roll))
        q = ImageParams(**vars(p))
        q.yaw, q.pitch, q.roll = y, pi, r
        out[i] = q
    return out
