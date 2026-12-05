"""끌어서 방향을 돌리는 동안 보여 줄 빠른 미리보기.

정식 미리보기는 사진 29장을 전부 워핑하고 이음선을 찾아 합성하므로 십수 초가
걸린다. 마우스를 끄는 동안 그걸 매번 돌릴 수는 없다.

그런데 방향을 바꾸는 일은 구(球)를 돌리는 것뿐이라, 합성 결과 자체는 달라지지
않는다. 그래서 전방위를 담은 정방형도법 '원판' 을 한 번만 합성해 두고, 끄는
동안에는 그 원판을 새 방향·새 투영으로 다시 펼치기만 한다. 재투영은 화소마다
좌표를 한 번 옮기는 일이라 수십 밀리초면 끝난다.

원판은 정렬·렌즈·보정 설정이 바뀌면 낡는다. 투영 방식이나 출력 크기처럼
합성에 영향이 없는 설정은 원판을 그대로 쓴다.
"""

from __future__ import annotations

import hashlib
import json
import threading
import traceback
from dataclasses import asdict, is_dataclass, replace

import cv2
import numpy as np

from . import render, sysmem
from .camera import pano_grid_to_rays, rays_to_pano, rotation_matrix
from .warp import PanoLayout, clamp_fov, compute_layout

MASTER_DIM = 2800      # 원판의 긴 변
LIVE_DIM = 900         # 끄는 동안 보여 줄 한 장의 긴 변
_WRAP_PAD = 4          # 감기는 원판의 좌우에 덧대는 폭

# 정방형 원판은 극(천정·천저)에서 한 점이 가로 한 줄로 늘어난다. 거기를 리틀 플래닛처럼
# 극을 가운데로 보면 방사형으로 뭉개지고, 최종 출력과 다른 모양이 된다. 그래서 극 둘레는
# 극을 중심으로 직접 합성한 작은 입체투영 원판을 따로 두고, 그 안에서는 그 원판에서 가져온다.
POLAR_DIM = 1500                # 극 원판의 변
POLAR_HFOV = 130.0              # 극 원판의 화각 (극에서 65도까지)
POLAR_FULL_DEG = 50.0           # 극에서 이 각도 안쪽은 극 원판만 쓴다
POLAR_NONE_DEG = 60.0           # 이 각도 바깥은 정방형 원판만 쓰고, 사이는 섞는다
POLAR_NEED_DEG = 75.0           # 사진 광축이 극에서 이 각도 안에 하나도 없으면 극 원판을 안 만든다

# 합성 결과를 바꾸지 않는 설정 — 이것만 바뀌었으면 원판을 다시 만들 필요가 없다
_LAYOUT_ONLY = {"projection", "out_width", "scale_percent", "max_dim",
                "hfov", "vfov", "format", "quality", "gpano", "interpolation"}

_lock = threading.Lock()
_master: dict = {"key": None, "img": None, "layout": None, "polar": {}, "polar_key": None}
_state: dict = {"running": False, "wanted": None, "pending": None}


def invalidate() -> None:
    """프로젝트가 바뀌거나 재정렬될 때 원판 캐시를 비운다."""
    with _lock:
        _master.update(key=None, img=None, layout=None, polar={}, polar_key=None)
        _state["wanted"] = None
        _state["pending"] = None


def _snapshot(p):
    """백그라운드 원판 빌드가 실시간 UI 변경과 부딪히지 않도록 읽기 전용 사본을 만든다."""
    from .project import Project
    return Project(
        name=p.name,
        images={i: replace(im) for i, im in p.images.items()},
        params={i: replace(q) for i, q in p.params.items()},
        lenses={i: replace(l) for i, l in p.lenses.items()},
        rig=replace(p.rig),
        control_points=list(p.control_points),
        layout=p.layout,
        settings=replace(p.settings),
        anchor=p.anchor,
        exposure_ev=dict(p.exposure_ev),
        vignetting={i: replace(v) for i, v in p.vignetting.items()},
        photo_exposure=dict(p.photo_exposure),
        photo_flare=dict(p.photo_flare),
        optimized=p.optimized,
    )


def _master_layout(p) -> PanoLayout:
    # 원판은 자르지 않고 구 전체(360x180)로 만든다. 사진이 덮는 범위에 맞춰
    # 자르면, 그 범위를 사진 테두리의 표본점으로만 재기 때문에 표본 사이로 삐져나온
    # 천정·천저 끝이 잘려 나간다. 끄는 중에만 하늘에 검은 점이 보였던 이유다.
    return compute_layout(p.aligned_params(), p.lenses, p.sizes(), "equirect",
                          center=(0.0, 0.0, 0.0), max_dim=MASTER_DIM, fov=(360.0, 180.0))


def _polar_layout(p, sign: int) -> PanoLayout:
    center = (0.0, float(sign) * np.pi / 2.0, 0.0)
    return compute_layout(p.aligned_params(), p.lenses, p.sizes(), "stereographic", center=center,
                          max_dim=POLAR_DIM, fov=(POLAR_HFOV, POLAR_HFOV))


def _bands_signature(p) -> list[int]:
    """정방형 원판과 극 원판이 쓸 멀티밴드 대역 수.

    대역 수는 현재 출력 설정(투영, 출력 폭, 화각)과 원판의 화소 밀도 비율로 정해진다. 이 설정들은
    합성 결과를 직접 바꾸지 않는다고 보고 _LAYOUT_ONLY 로 지문에서 뺐지만, 대역 수를 거쳐
    섞이는 폭을 바꾼다. 지문에 넣지 않으면 equirect 6000 으로 만든 원판을 stereographic 3000 에서
    그대로 써서 극 둘레에 대역 한 개 차이만큼의 고리가 남는다. 대역 수가 실제로 바뀔 때만 원판을
    다시 만들도록, 값 자체를 지문에 넣는다.
    """
    out = render._layout_for(p, store_fov=False)      # 지문 계산이 설정을 바꾸지 않게 한다
    return [render._preview_bands(p, _master_layout(p), out),
            render._preview_bands(p, _polar_layout(p, -1), out)]


def _plain(o):
    if is_dataclass(o):
        return asdict(o)
    if isinstance(o, dict):
        return {str(k): _plain(v) for k, v in o.items()}
    return o


def master_key(p) -> str:
    """합성 결과를 좌우하는 것들만 모아 지문을 낸다."""
    data = {
        "ids": sorted(p.aligned_ids()),
        "paths": {str(i): str(im.path) for i, im in p.images.items()},
        "params": _plain(p.params),
        "lenses": _plain(p.lenses),
        "rig": _plain(p.rig),
        "settings": {k: v for k, v in asdict(p.settings).items() if k not in _LAYOUT_ONLY},
        "ev": _plain(p.exposure_ev),
        "vig": _plain(p.vignetting),
        "pe": _plain(p.photo_exposure),
        "pf": _plain(p.photo_flare),
        "bands": _bands_signature(p),
    }
    blob = json.dumps(data, sort_keys=True, default=str).encode()
    return hashlib.sha1(blob).hexdigest()


def _build_polar(p, cache_dir, sign: int):
    """극(sign=-1 천저, +1 천정)을 가운데에 둔 입체투영 원판. 사진이 극을 덮지 않으면 None."""
    pole = np.array([0.0, -float(sign), 0.0])          # 월드 Y 는 아래다
    ap = p.aligned_params()
    axes = [rotation_matrix(q.yaw, q.pitch, q.roll) @ np.array([0.0, 0.0, 1.0]) for q in ap.values()]
    if not axes or max(float(a @ pole) for a in axes) < np.cos(np.radians(POLAR_NEED_DEG)):
        return None
    img, lay, _ = render.render_preview(p, cache_dir, max_dim=POLAR_DIM, layout=_polar_layout(p, sign))
    return img, lay


def _build_polars(p, cache_dir) -> dict:
    """사진이 덮는 극마다 극 원판을 만든다. {-1: 천저, 1: 천정}."""
    polar = {}
    for sign in (-1, 1):
        got = _build_polar(p, cache_dir, sign)
        if got is not None:
            polar[sign] = got
    return polar


def _build(p, cache_dir) -> tuple[np.ndarray, PanoLayout]:
    img, lay, _ = render.render_preview(p, cache_dir, max_dim=MASTER_DIM, layout=_master_layout(p))
    if lay.wraps:
        # 좌우 끝에 반대편 열을 몇 줄 덧대 둔다. 경계 바로 옆 화소를 보간할 때
        # 바깥(검정)을 섞으면 이음매 자리에 가는 검은 세로줄이 생긴다.
        img = np.hstack([img[:, -_WRAP_PAD:], img, img[:, :_WRAP_PAD]])
    return img, lay


def prepare(p, cache_dir) -> dict:
    """원판이 최신이면 바로 알리고, 아니면 직렬화된 단일 워커로 뒤에서 만든다."""
    key = master_key(p)
    snap = _snapshot(p)
    with _lock:
        if _master["key"] == key and _master["img"] is not None:
            # 정방형 원판이 준비되면 바로 끌 수 있다. 극 원판은 뒤이어 만들어지고, 그 전에는
            # 극 둘레가 정방형 원판에서 나온다 (polar_ready 로 알려 준다).
            return {"ready": True, "polar_ready": _master["polar_key"] == key}
        _state["wanted"] = key
        _state["pending"] = (key, snap, cache_dir)
        if _state["running"]:
            return {"ready": False, "building": True}
        _state["running"] = True

    def work():
        while True:
            with _lock:
                job = _state["pending"]
                _state["pending"] = None
                if job is None:
                    _state["running"] = False
                    return
            jkey, jsnap, jcache = job
            try:
                img, lay = _build(jsnap, jcache)
                with _lock:
                    if _state["wanted"] == jkey:
                        _master.update(key=jkey, img=img, layout=lay, polar={}, polar_key=None)
                    superseded = _state["pending"] is not None
                if superseded:
                    continue                  # 더 새 요청이 있으면 극 원판은 건너뛴다
                polar = _build_polars(jsnap, jcache)
                with _lock:
                    if _state["wanted"] == jkey and _master["key"] == jkey:
                        _master.update(polar=polar, polar_key=jkey)
            except Exception:
                traceback.print_exc()

    sysmem.start_heavy_thread(work)
    return {"ready": False, "building": True}


def deg_per_px(lay: PanoLayout) -> float:
    """캔버스 가운데에서 화소 하나가 몇 도인지. 끈 거리를 각도로 바꾸는 데 쓴다."""
    if lay.hfov <= 0:
        return 0.2
    if lay.projection == "rectilinear":
        half = min(np.radians(lay.hfov) / 2.0, np.radians(89.0))
        f = lay.full_w / max(2.0 * np.tan(half), 1e-6)
        return float(np.degrees(1.0 / max(f, 1e-6)))
    return float(lay.hfov / max(1, lay.full_w))


def frame(p, yaw: float, pitch: float, roll: float,
          max_dim: int = LIVE_DIM,
          fov: tuple[float, float] | None = None) -> np.ndarray | None:
    """원판을 주어진 방향(도)과 현재 투영으로 펼친다. 원판이 없거나 낡았으면 None."""
    with _lock:
        img, ml, key = _master["img"], _master["layout"], _master["key"]
        polar = dict(_master.get("polar") or {})
    if img is None or key != master_key(p):
        return None

    center = (float(np.radians(yaw)), float(np.radians(pitch)), float(np.radians(roll)))
    if not (fov and fov[0] > 0 and fov[1] > 0):
        fov = render.ensure_fov(p, center)
    # 정식 미리보기와 같은 틀을 쓴다 — 끄는 동안 크기가 출렁이지 않는다
    out = compute_layout(p.aligned_params(), p.lenses, p.sizes(), p.settings.projection,
                         center=center, max_dim=max_dim,
                         fov=clamp_fov(p.settings.projection, fov[0], fov[1]))
    if out.w < 2 or out.h < 2:
        return None

    rays, ok = pano_grid_to_rays(out.projection, out.full_w, out.full_h, out.hfov,
                                 out.center, out.roi)
    pts = rays_to_pano("equirect", rays.reshape(-1, 3), ml.full_w, ml.full_h,
                       ml.hfov, ml.center)
    mx = pts[:, 0] - ml.x0
    my = pts[:, 1] - ml.y0
    if ml.wraps:
        # 원판은 좌우가 이어진 캔버스다. 경계 너머는 반대편에서 가져오고,
        # 덧댄 폭만큼 밀어 준다.
        mx = np.mod(mx, ml.full_w) + _WRAP_PAD
    mx = mx.reshape(out.h, out.w).astype(np.float32)
    my = my.reshape(out.h, out.w).astype(np.float32)
    bad = ~ok | ~np.isfinite(mx) | ~np.isfinite(my)
    mx[bad] = -1
    my[bad] = -1
    res = cv2.remap(img, mx, my, cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    # 경위도 격자를 쓰는 출력(정방형·원통·메르카토르)은 정방형 원판이 최종 출력과 같은 격자라서
    # 그대로가 맞다. 극 원판을 섞으면 오히려 최종 출력과 멀어진다.
    if not polar or out.projection in ("equirect", "cylindrical", "mercator"):
        return res

    # 극 둘레는 극 원판에서 가져와 섞는다 (정방형 원판은 극에서 뭉개진다)
    flat = rays.reshape(-1, 3)
    res = res.astype(np.float32)
    for sign, (pimg, pl) in polar.items():
        pole = np.array([0.0, -float(sign), 0.0])
        ang = np.degrees(np.arccos(np.clip(flat @ pole, -1.0, 1.0)))
        w = np.clip((POLAR_NONE_DEG - ang) / (POLAR_NONE_DEG - POLAR_FULL_DEG), 0.0, 1.0)
        w = (w * w * (3.0 - 2.0 * w)).reshape(out.h, out.w)        # 부드러운 전환
        if not (w > 0).any():
            continue
        ppts = rays_to_pano("stereographic", flat, pl.full_w, pl.full_h, pl.hfov, pl.center)
        px = (ppts[:, 0] - pl.x0).reshape(out.h, out.w).astype(np.float32)
        py = (ppts[:, 1] - pl.y0).reshape(out.h, out.w).astype(np.float32)
        pbad = ~np.isfinite(px) | ~np.isfinite(py) | (w <= 0)
        px[pbad] = -1
        py[pbad] = -1
        psamp = cv2.remap(pimg, px, py, cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=0).astype(np.float32)
        # 극 원판이 덮지 못한 곳(검정)은 정방형 원판 값을 그대로 둔다
        has = (psamp.max(axis=2) > 0) & (~pbad)
        ww = (w * has)[..., None]
        res = res * (1.0 - ww) + psamp * ww
    return np.clip(res + 0.5, 0, 255).astype(np.uint8)
