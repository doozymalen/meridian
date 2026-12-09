"""로컬 웹 서버 — 엔진과 브라우저 UI 를 잇는다.

수 GB 짜리 RAW 를 브라우저로 업로드시킬 수는 없으므로, 파일 선택은 macOS
네이티브 다이얼로그(osascript)를 서버가 직접 띄워 경로만 받아온다. 원본은
항상 있던 자리에서 읽고 프로젝트에는 경로만 담긴다.

오래 걸리는 작업(정렬·렌더)은 작업 스레드로 돌리고 진행률은 폴링으로 준다.
"""

from __future__ import annotations

import faulthandler
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, fields, replace
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import features, live, optimize as opt, photometric, render, sysmem
from .camera import ImageParams, Lens, Rig, pixels_to_rays, rays_to_pixels, rotation_matrix, lens_inverse_lut
from .features import ControlPoint
from .images import SUPPORTED_EXT, build_proxy, build_thumb, cache_key, imwrite, register
from .project import Project, RenderSettings
from .warp import clamp_fov, compute_layout

IS_MAC = sys.platform == "darwin"
IS_WIN = sys.platform == "win32"

# 네이티브 크래시(세그폴트 등)는 파이썬 예외로 잡히지 않는다. 최소한 어느 줄에서 죽었는지는
# 로그에 남게 한다. stderr 가 없으면(콘솔 없는 창 모드) 켤 곳이 없다.
if sys.stderr is not None and not faulthandler.is_enabled():
    try:
        faulthandler.enable(all_threads=True)
    except (RuntimeError, ValueError, OSError):
        pass

# 윈도우에서 출력이 파이프나 파일로 가면 파이썬은 cp1252 같은 지역 코드페이지로 쓴다.
# 그러면 한글 로그 한 줄(print)이 UnicodeEncodeError 로 내보내기 작업 전체를 실패시킨다.
# UTF-8 로 바꾸고, 그래도 못 쓰는 글자는 바꿔 써서 로그가 작업을 깨지 않게 한다.
for _stream in (sys.stdout, sys.stderr):
    try:
        if _stream is not None and (getattr(_stream, "encoding", "") or "").lower().replace("-", "") != "utf8":
            _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError, OSError):
        pass

ROOT = Path(__file__).resolve().parent.parent


def _data_root() -> Path:
    """캐시와 프로젝트를 둘 곳.

    윈도우에서는 프로그램 폴더가 Program Files 일 수 있어 쓰기가 막힌다.
    사용자별 %LOCALAPPDATA%\\Meridian 에 둔다. 맥 앱은 ~/Library/Application Support/Meridian,
    소스에서 바로 돌릴 때는 저장소 폴더 그대로다.
    MERIDIAN_DATA 로 어디든 바꿀 수 있다.
    """
    env = os.environ.get("MERIDIAN_DATA")
    if env:
        return Path(env)
    if IS_WIN:
        base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
        return Path(base) / "Meridian"
    if ".app/Contents/" in str(ROOT):
        # 맥 앱 번들 안에는 쓰지 않는다. dmg 에서 바로 열면 읽기 전용이라 캐시를
        # 못 만들어 엔진이 죽고, /Applications 에 둬도 번들을 고치면 서명이 깨진다.
        return Path.home() / "Library" / "Application Support" / "Meridian"
    return ROOT


def _sweep_previews(cache_dir: Path, keep: int = 5) -> None:
    """옛 미리보기 캐시 파일(preview_*.jpg)을 정리해 디스크가 무한정 쌓이지 않게 한다."""
    try:
        files = sorted(cache_dir.glob("preview_*.jpg"),
                       key=lambda f: f.stat().st_mtime, reverse=True)
    except OSError:
        return
    for old in files[keep:]:
        try:
            old.unlink()
        except OSError:
            pass


def _pid_alive(pid: int) -> bool:
    """그 pid 의 프로세스가 아직 살아 있는지만 확인한다.

    윈도우에서 os.kill(pid, 0) 을 쓰면 안 된다. 그쪽 구현은 신호를 보내는
    대신 TerminateProcess 를 불러서, 확인하려던 프로세스를 정말로 죽여 버린다.
    """
    if IS_WIN:
        import ctypes
        from ctypes import wintypes
        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        k32.OpenProcess.restype = wintypes.HANDLE
        k32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        k32.GetExitCodeProcess.restype = wintypes.BOOL
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        k32.CloseHandle.restype = wintypes.BOOL

        handle = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return False
        try:
            code = wintypes.DWORD()
            ok = k32.GetExitCodeProcess(handle, ctypes.byref(code))
            return bool(ok) and code.value == STILL_ACTIVE
        finally:
            k32.CloseHandle(handle)
    try:
        os.kill(pid, 0)                     # POSIX: 신호 0 은 존재 확인만 한다
        return True
    except OSError:
        return False


def _drop_recovery() -> None:
    for name in ("recovery.meridian", "recovery.json"):
        try:
            (CACHE / name).unlink(missing_ok=True)
        except OSError:
            pass


def _startup_recovery_cleanup() -> None:
    """엔진을 새로 켤 때 지난 내보내기가 남긴 것을 치운다.

    복구 스냅숏은 '방금 죽은 엔진' 의 것일 때만 쓸모가 있다. 앱을 끄거나 강제 종료하면
    스냅숏이 남는데(렌더 스레드는 daemon 이라 finally 가 안 돈다), 다음 세션에서 엔진이 죽었을 때
    그것을 되살리면 엉뚱한 프로젝트가 열린다. 그래서 앱이 MERIDIAN_RECOVER=1 로 '죽은 엔진을
    되살리는 재시작' 이라고 알려 준 경우가 아니면 버린다.
    """
    try:
        meta = json.loads((CACHE / "recovery.json").read_text(encoding="utf-8"))
    except Exception:
        meta = {}
    pid = meta.get("pid")
    if isinstance(pid, int) and pid != os.getpid() and _pid_alive(pid):
        return                              # 다른 엔진이 지금 내보내는 중이다. 건드리면 그쪽이 깨진다
    out = meta.get("out")
    if isinstance(out, str) and out:
        render.sweep_output_tmp(Path(out))
    if os.environ.get("MERIDIAN_RECOVER") != "1":
        _drop_recovery()


DATA = _data_root()
CACHE = DATA / "cache"
PROJECTS = DATA / "projects"
CACHE.mkdir(parents=True, exist_ok=True)
PROJECTS.mkdir(parents=True, exist_ok=True)
render.sweep_scratch(CACHE)
_startup_recovery_cleanup()
_sweep_previews(CACHE, keep=0)
try:
    print(f"[meridian] 엔진 시작 pid={os.getpid()} 데이터={DATA} "
          f"메모리 전체 {sysmem.total_mb()}MB 가용 {sysmem.available_mb()}MB", flush=True)
except (OSError, ValueError):
    pass

app = FastAPI(title="Meridian")

STATE: dict = {"project": Project(), "path": None}
JOBS: dict[str, dict] = {}
JOBS_LOCK = threading.Lock()
LOCK = threading.Lock()


def P() -> Project:
    return STATE["project"]


# ---------------------------------------------------------------- 작업 스레드

class Cancelled(Exception):
    """사용자가 작업을 중단시켰다. 실패가 아니므로 따로 다룬다."""


def _prune_jobs_locked() -> None:
    now = time.time()
    stale = [k for k, v in JOBS.items() if v.get("done") and now - v.get("finished", now) > 600]
    for k in stale:
        JOBS.pop(k, None)
    if len(JOBS) > 64:
        done_ids = sorted(
            (v.get("finished", v.get("started", 0)), k)
            for k, v in JOBS.items() if v.get("done")
        )
        for _, k in done_ids[:max(0, len(JOBS) - 64)]:
            JOBS.pop(k, None)


def run_job(fn, label: str, cancellable: bool = False) -> str:
    """오래 걸리는 작업을 스레드로 돌리고 job id 를 준다.

    중단은 progress 를 통해 전한다. 오래 걸리는 작업은 어차피 진행률을 계속
    알리고 있으므로, 그 자리에서 예외를 던지면 어디서 멈추든 안전하게 풀린다.
    스레드를 밖에서 죽이는 방법은 파이썬에 없고, 있어도 반쯤 쓰다 만 파일을
    남기게 된다.
    """
    jid = uuid.uuid4().hex[:12]
    with JOBS_LOCK:
        _prune_jobs_locked()
        JOBS[jid] = {"stage": "start", "frac": 0.0, "message": label,
                     "done": False, "error": None, "result": None,
                     "cancellable": cancellable, "cancelled": False,
                     "started": time.time()}

    def progress(stage: str, frac: float, message: str):
        with JOBS_LOCK:
            j = JOBS.get(jid)
            if not j:
                return
            if j.get("cancel"):
                raise Cancelled()
            j.update(stage=stage, frac=float(np.clip(frac, 0, 1)), message=message)

    def worker():
        try:
            res = fn(progress)
            with JOBS_LOCK:
                if jid in JOBS:
                    now = time.time()
                    JOBS[jid].update(done=True, frac=1.0, result=res, stage="done",
                                     message="완료", elapsed=now - JOBS[jid]["started"],
                                     finished=now)
        except Cancelled:
            with JOBS_LOCK:
                if jid in JOBS:
                    JOBS[jid].update(done=True, cancelled=True, stage="cancelled",
                                     message="취소했습니다", finished=time.time())
        except Exception as e:
            traceback.print_exc()
            with JOBS_LOCK:
                if jid in JOBS:
                    if isinstance(e, render.ExportError):
                        # 사용자에게 그대로 보일 문장이다. 형식 이름을 앞에 붙이지 않고 종류를 따로 준다.
                        JOBS[jid].update(done=True, error=str(e), error_kind=e.kind, stage="error",
                                         message="실패", finished=time.time())
                    else:
                        JOBS[jid].update(done=True, error=f"{type(e).__name__}: {e}", stage="error",
                                         message="실패", finished=time.time())

    sysmem.start_heavy_thread(worker)
    return jid


@app.get("/api/job/{jid}")
def job_status(jid: str):
    with JOBS_LOCK:
        j = JOBS.get(jid)
        if not j:
            raise HTTPException(404, "그런 작업이 없습니다")
        return {k: v for k, v in j.items() if k not in ("started", "finished", "cancel")}


@app.post("/api/job/{jid}/cancel")
def job_cancel(jid: str):
    with JOBS_LOCK:
        j = JOBS.get(jid)
        if not j:
            raise HTTPException(404, "그런 작업이 없습니다")
        if j["done"]:
            return {"ok": False, "reason": "이미 끝났습니다"}
        j["cancel"] = True
        j["message"] = "중단하는 중…"
    return {"ok": True}


# ---------------------------------------------------------------- 프로젝트

def project_payload() -> dict:
    p = P()
    d = p.to_dict()
    d["cp_stats"] = p.cp_stats()
    d["lens_users"] = {str(lid): [i for i, q in p.params.items() if q.lens_id == lid]
                       for lid in p.lenses}
    d["path"] = STATE["path"]
    return d


@app.get("/api/project")
def get_project():
    return project_payload()


class NewProject(BaseModel):
    name: str = "제목 없는 파노라마"


@app.post("/api/project/new")
def new_project(req: NewProject):
    with LOCK:
        STATE["project"] = Project(name=req.name)
        STATE["path"] = None
    live.invalidate()
    return project_payload()


class SavePath(BaseModel):
    path: str | None = None


def _safe_filename(name: str) -> str:
    cleaned = re.sub(r'[\\/:*?"<>|\x00-\x1f]+', "_", name or "").strip(" .")
    return cleaned or "panorama"


@app.post("/api/project/save")
def save_project(req: SavePath):
    with LOCK:
        path = req.path or STATE["path"]
        if not path:
            path = str(PROJECTS / f"{_safe_filename(P().name)}.meridian")
        P().save(Path(path))
        STATE["path"] = str(path)
        out_path = STATE["path"]
    return {"path": out_path}


@app.post("/api/project/open")
def open_project(req: SavePath):
    if not req.path:
        picked = pick_files(kind="project")
        if not picked:
            return {"cancelled": True}
        req.path = picked[0]
    try:
        loaded = Project.load(Path(req.path))
    except Exception as e:
        raise HTTPException(400, f"프로젝트를 열 수 없습니다: {e}")
    with LOCK:
        STATE["project"] = loaded
        STATE["path"] = req.path
        P().refresh_exif()
    live.invalidate()
    return project_payload()


@app.post("/api/project/recover")
def recover_project():
    """내보내기 도중 엔진이 죽었다면, 직전에 남겨 둔 스냅숏으로 작업 상태를 되살린다."""
    snap, meta = CACHE / "recovery.meridian", CACHE / "recovery.json"
    if not snap.exists():
        return {"recovered": False}
    try:
        loaded = Project.load(snap)
        try:
            path = json.loads(meta.read_text(encoding="utf-8")).get("path")
        except Exception:
            path = None
    except Exception:
        _drop_recovery()
        return {"recovered": False}
    with LOCK:
        STATE["project"] = loaded
        STATE["path"] = path
        P().refresh_exif()
    live.invalidate()
    _drop_recovery()
    d = project_payload()
    d["recovered"] = True
    return d


@app.post("/api/images/refresh-exif")
def refresh_exif():
    """EXIF 를 못 읽은 채 들어간 사진을 다시 읽는다."""
    return {"fixed": P().refresh_exif(), "project": project_payload()}


# ---------------------------------------------------------------- 이미지

def pick_files(kind: str = "image") -> list[str]:
    """파일 선택창을 띄워 경로만 받아온다.

    수 GB 짜리 RAW 를 브라우저로 올리게 할 수는 없으므로, 창은 서버가 직접
    띄우고 원본은 있던 자리에서 읽는다. macOS 는 osascript 가 가장 자연스럽고,
    그 밖의 플랫폼에서는 표준 라이브러리의 tkinter 를 쓴다.
    """
    if IS_MAC:
        return _pick_files_mac(kind)
    return _pick_files_tk(kind)


def _pick_files_mac(kind: str) -> list[str]:
    if kind == "project":
        script = ('choose file with prompt "프로젝트 열기" of type {"meridian"}')
    elif kind == "folder":
        script = 'choose folder with prompt "사진이 든 폴더 선택"'
    else:
        script = ('choose file with prompt "사진 선택" with multiple selections allowed')
    try:
        r = subprocess.run(["osascript", "-e", f'set t to ({script})',
                            "-e", 'set o to ""',
                            "-e", 'repeat with x in (t as list)',
                            "-e", 'set o to o & POSIX path of x & linefeed',
                            "-e", 'end repeat', "-e", "return o"],
                           capture_output=True, text=True, timeout=600)
    except subprocess.TimeoutExpired:
        return []
    if r.returncode != 0:
        return []                     # 사용자가 취소
    return [ln for ln in r.stdout.strip().splitlines() if ln]


_TK_LOCK = threading.Lock()
_TK_EXECUTOR: ThreadPoolExecutor | None = None


def _pick_files_tk_on_thread(kind: str) -> list[str]:
    try:
        import tkinter as tk
        from tkinter import filedialog
    except Exception:
        return []

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    try:
        if kind == "project":
            picked = filedialog.askopenfilename(
                title="프로젝트 열기", filetypes=[("Meridian 프로젝트", "*.meridian")])
            return [picked] if picked else []
        if kind == "folder":
            picked = filedialog.askdirectory(title="사진이 든 폴더 선택")
            return [picked] if picked else []
        types = [("사진", " ".join(f"*{e}" for e in sorted(SUPPORTED_EXT))), ("모든 파일", "*.*")]
        picked = filedialog.askopenfilenames(title="사진 선택", filetypes=types)
        return list(picked)
    finally:
        root.destroy()


def _pick_files_tk(kind: str) -> list[str]:
    """tkinter 파일 선택창. 윈도우 Tcl 스레드 친화성 오류를 피하려고 전용 단일 스레드에서 연다."""
    global _TK_EXECUTOR
    with _TK_LOCK:
        if _TK_EXECUTOR is None:
            _TK_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tk-dialog")
        fut = _TK_EXECUTOR.submit(_pick_files_tk_on_thread, kind)
    return fut.result()


class AddImages(BaseModel):
    paths: list[str] | None = None
    browse: str | None = None         # "files" | "folder"


@app.post("/api/images/add")
def add_images(req: AddImages):
    paths: list[str] = list(req.paths or [])
    if req.browse == "files":
        paths = pick_files("image")
    elif req.browse == "folder":
        folders = pick_files("folder")
        for f in folders:
            paths.extend(sorted(str(x) for x in Path(f).iterdir()
                                if x.suffix.lower() in SUPPORTED_EXT))
    paths = [p for p in paths if Path(p).suffix.lower() in SUPPORTED_EXT and Path(p).exists()]
    if not paths:
        return {"added": [], "cancelled": True}

    def work(progress):
        added = []
        with LOCK:
            known = {im.path for im in P().images.values()}
        pending = [path for path in paths if path not in known]
        for k, path in enumerate(pending):
            progress("add", (k + 1) / max(1, len(pending)), f"불러오는 중 {k + 1}/{len(pending)} — {Path(path).name}")
            try:
                # 무거운 RAW/프록시 디코딩은 잠금 밖에서 수행해 다른 요청을 막지 않는다.
                img = register(path, 0, CACHE)
                with LOCK:
                    if any(im.path == path for im in P().images.values()):
                        continue
                    added.append(P().attach_image(img).to_dict())
            except Exception as e:
                progress("add", (k + 1) / max(1, len(pending)), f"건너뜀: {Path(path).name} ({e})")
        return {"added": added}

    return {"job": run_job(work, "사진 불러오는 중")}


@app.post("/api/images/upload")
async def upload_images(files: list[UploadFile] = File(...)):
    """브라우저 드래그&드롭 경로. 받은 파일을 캐시에 두고 등록한다."""
    drop = CACHE / "dropped"
    drop.mkdir(exist_ok=True)
    saved: list[str] = []
    for f in files:
        if Path(f.filename or "").suffix.lower() not in SUPPORTED_EXT:
            continue
        dst = drop / Path(f.filename).name
        dst.write_bytes(await f.read())
        saved.append(str(dst))
    if not saved:
        return {"added": []}
    added = []
    with LOCK:
        known = {im.path for im in P().images.values()}
        for path in saved:
            if path not in known:
                added.append(P().add_image(path, CACHE).to_dict())
    return {"added": added}


@app.delete("/api/images/{image_id}")
def delete_image(image_id: int):
    with LOCK:
        P().remove_image(image_id)
    return project_payload()


class ImageFlag(BaseModel):
    enabled: bool | None = None
    exposure_ev: float | None = None
    anchor: bool | None = None


@app.patch("/api/images/{image_id}")
def patch_image(image_id: int, req: ImageFlag):
    p = P()
    if image_id not in p.images:
        raise HTTPException(404, "없는 이미지")
    if req.enabled is not None:
        p.images[image_id].enabled = req.enabled
    if req.exposure_ev is not None:
        p.exposure_ev[image_id] = req.exposure_ev
    if req.anchor:
        p.anchor = image_id
    return project_payload()


@app.get("/api/thumb/{image_id}")
def get_thumb(image_id: int):
    p = P()
    if image_id not in p.images:
        raise HTTPException(404, "없는 이미지")
    try:
        return FileResponse(build_thumb(p.images[image_id].path, CACHE), media_type="image/jpeg")
    except OSError as e:
        raise HTTPException(404, f"원본 파일을 읽을 수 없습니다: {e}")


@app.get("/api/proxy/{image_id}")
def get_proxy(image_id: int):
    p = P()
    if image_id not in p.images:
        raise HTTPException(404, "없는 이미지")
    try:
        _, path = build_proxy(p.images[image_id].path, CACHE)
        return FileResponse(path, media_type="image/jpeg")
    except OSError as e:
        raise HTTPException(404, f"원본 파일을 읽을 수 없습니다: {e}")


# ---------------------------------------------------------------- 정렬

class AlignReq(BaseModel):
    detect: bool = True               # 제어점을 새로 찾을지
    mode: str = opt.MODE_FULL
    straighten: bool = True
    max_features: int = 10000
    parallax: bool = True             # 노달점 어긋남(시차)을 모델에 넣어 바닥을 맞출지


def _apply_straighten(p: Project, images: dict[int, ImageParams]) -> None:
    """수평을 맞추고, 월드 좌표계가 돈 만큼 시차 모델의 지면 법선도 같이 돌린다."""
    r_fix = opt.straighten_matrix(images)
    p.params.update(opt.straighten(images))
    if r_fix is not None and p.rig.active():
        n = r_fix @ p.rig.down()
        p.rig = Rig(p.rig.ox, p.rig.oy, p.rig.oz, float(n[0]), float(n[1]), float(n[2]))


def _merged_lens_ids(p: Project, ids: list[int]) -> dict[int, int]:
    """이전 정렬이 화각 차이로 나눈 렌즈 묶음을, 같은 렌즈로 찍은 사진끼리 다시 하나로 합친 대응표(사진 id -> 렌즈 id).

    다시 정렬할 때 이전에 나뉜 묶음에서 출발하면 그 묶음이 굳어 버린다. 사진을 처음 등록할 때와 같은
    기준(크기, EXIF 렌즈·초점거리, 화각 힌트)으로 되돌린 뒤 정렬이 필요하면 다시 나눈다.
    프로젝트는 건드리지 않는다. 풀다가 취소되거나 실패해도 이전 자세와 렌즈가 그대로 남아야 하므로,
    합친 렌즈는 정렬이 끝나 결과를 한 번에 반영할 때 함께 들어간다.
    """
    def key(i: int):
        im = p.images[i]
        return (im.width, im.height, im.exif.get("lens"),
                round(im.exif.get("focal_length") or 0, 1), round(float(im.fov_hint), 1))

    lens_of = {i: p.params[i].lens_id for i in ids}
    by_key: dict[tuple, list[int]] = {}
    for i in ids:
        by_key.setdefault(key(i), []).append(i)
    for users in by_key.values():
        keep = min(lens_of[i] for i in users)
        for i in users:
            lens_of[i] = keep
    return lens_of


def _cp_state(c) -> tuple:
    """정렬 중에 사용자가 제어점을 바꿨는지 알아보는 지문 (PATCH 가 건드릴 수 있는 값들)."""
    return (c.enabled, c.auto_off, c.weight, c.xa, c.ya, c.xb, c.yb)


@app.post("/api/align")
def align(req: AlignReq):
    def work(progress):
        p = P()
        ids = [i for i in p.active_ids if i in p.params]
        if len(ids) < 2:
            raise ValueError("사진이 두 장 이상 필요합니다")

        if req.detect:
            proxies, scales = {}, {}
            stop_proxy = threading.Event()

            def load_proxy(img_id, path):
                if stop_proxy.is_set():
                    return img_id, None
                img, _ = build_proxy(path, CACHE)
                return img_id, img

            with ThreadPoolExecutor(max_workers=sysmem.workers(120)) as ex:
                futures = {ex.submit(load_proxy, i, p.images[i].path): i for i in ids}
                completed = 0
                try:
                    for fut in as_completed(futures):
                        i, img = fut.result()
                        if img is not None:
                            proxies[i] = img
                            scales[i] = p.images[i].proxy_scale
                        completed += 1
                        progress("proxy", 0.15 * completed / len(ids), f"프록시 준비 {completed}/{len(ids)}")
                except BaseException:
                    stop_proxy.set()
                    for f in futures:
                        f.cancel()
                    raise

            def sub(stage, frac, msg):
                base = {"detect": 0.15, "match": 0.45, "verify": 0.5}.get(stage, 0.5)
                span = {"detect": 0.3, "match": 0.05, "verify": 0.25}.get(stage, 0.2)
                progress(stage, base + span * frac, msg)

            cps, stats = features.find_control_points(proxies, scales, sub, req.max_features)
            with LOCK:
                manual = [c for c in p.control_points if c.kind != "auto"]
                p.control_points = manual + cps

        lens_of = _merged_lens_ids(p, ids)
        progress("solve", 0.8, "초기 자세 추정 중…")
        # 정렬 도중에는 복사본으로 풀고, 끝나면 한 번에 반영한다. 이상치 제거가 점을 하나씩 껐다 켰다 하는
        # 중간 상태를 GET 이 읽지 않게 하기 위해서다. 지난번 정렬이 꺼 둔 점은 이번에 다시 평가한다.
        # 목록과 그 시점의 상태를 한 번에 잡는다. 잠금 밖에서 따로 읽으면 그 사이에 추가·삭제·PATCH 가
        # 끼어들 수 있고, 끝에서 반영할 때 정렬 중 사용자가 바꾼 켜짐 상태를 옛 값으로 덮어쓴다.
        with LOCK:
            originals = list(p.control_points)
            seen = [_cp_state(c) for c in originals]
        if not originals:
            raise ValueError("제어점을 찾지 못했습니다. 사진이 실제로 겹치는지 확인해 주세요")
        cps = [replace(c) for c in originals]
        for c in cps:
            if c.auto_off:
                c.enabled, c.auto_off = True, False
        trusted = all(str(p.images[i].fov_source).startswith("EXIF") for i in ids)
        init, f_ref, groups = opt.initial_guess(
            cps, p.sizes(), {i: p.images[i].fov_hint for i in ids}, anchor=p.anchor,
            trusted_fov=trusted)
        for i, q in init.items():
            if i in lens_of:
                q.lens_id = lens_of[i]

        work_lenses = {lid: Lens(**vars(p.lenses[lid])) for lid in sorted(set(lens_of.values()))}
        for lid, lens in work_lenses.items():
            users = [i for i in ids if lens_of[i] == lid]
            w_u = p.images[users[0]].width
            fov_ref = (
                float(np.clip(
                    np.degrees(2.0 * np.arctan(w_u / (2.0 * f_ref))),
                    10.0, 165.0,
                ))
                if f_ref > 0 and w_u > 0
                else float(lens.fov)
            )
            hint = p.images[users[0]].fov_hint
            hint_f = (w_u / (2.0 * float(np.tan(np.radians(np.clip(hint, 5.0, 170.0)) / 2.0)))
                      if w_u > 0 else 0.0)
            if (trusted and f_ref > 0 and hint_f > 0
                    and max(hint_f / f_ref, f_ref / hint_f) <= opt.FOV_HINT_TOLERANCE):
                lens.fov = hint
            else:
                # EXIF 화각이 없거나 리사이즈로 어긋났으면 초기 추정 초점거리와 맞춘다.
                lens.fov = fov_ref

        # 초기 자세가 제어점을 얼마나 설명하는지 재 둔다. 이 값이 크면 번들 조정이 지역
        # 최소에 갇힐 수 있다. 제어점으로는 이어진 사진이 초기 단계에서 떨어져 나갔다면
        # (init 그룹이 제어점 그룹보다 많다) 단위 회전에서 출발하게 되므로 따로 알린다.
        warnings: list[str] = []
        init_pts = [c for c in cps if c.enabled and c.kind in ("auto", "manual")
                    and c.img_a in init and c.img_b in init and c.img_a != c.img_b]
        init_err = opt.evaluate_errors(init_pts, init, work_lenses, p.sizes())
        init_rms = float(np.sqrt(np.mean(init_err ** 2))) if init_err.size else 0.0
        cp_groups = opt._components(ids, [(c.img_a, c.img_b) for c in cps
                                          if c.enabled and c.img_a != c.img_b])
        cp_groups = sorted(cp_groups, key=len, reverse=True)
        if len(groups) > len(cp_groups) and cp_groups:
            main_cp = set(cp_groups[0])
            lost = sorted(i for g in groups[1:] for i in g if i in main_cp)
            if lost:
                names = ", ".join(Path(p.images[i].path).name for i in lost)
                warnings.append(f"초기 자세 미연결: {names}")
                progress("solve", 0.85, f"초기 자세 미연결: {names}")

        progress("solve", 0.86, "번들 조정 — 자세 + 화각")
        anchor_use = p.anchor
        if groups and len(groups[0]) >= 2 and (anchor_use is None or anchor_use not in groups[0]):
            anchor_use = groups[0][0]
        r = opt.optimize(cps, init, work_lenses, p.sizes(), opt.MODE_POSITION_FOV, anchor_use)
        r0 = r                       # 렌즈 묶음을 나눌 때 왜곡이 오염되기 전 자세에서 다시 출발한다
        rms_all = r.rms
        prune_info: dict = {}
        if req.mode in (opt.MODE_FULL, opt.MODE_EVERYTHING):
            r_par = None
            if req.parallax:
                # 순수 회전으로는 바닥 제어점이 끝내 안 맞는다 (삼각대 회전축과 노달점이 어긋남).
                # 어긋남 3개와 지면 기울기 2개를 더해 푼다. 아래 순수 회전 해에서 출발하면 바닥
                # 시차를 메우느라 렌즈 왜곡이 뒤틀려 있어 좋은 해로 못 넘어오는 일이 있으므로,
                # 자세와 화각만 푼 해에서 곧바로 시작하고 순수 회전 해는 비교와 대체용으로 둔다.
                progress("solve", 0.90, "삼각대 시차 모델 풀기…")
                r_par = opt.optimize(cps, r.images, r.lenses, p.sizes(), req.mode, anchor_use,
                                     rig=opt.default_rig(r.images), solve_rig=True)
            progress("solve", 0.94, "번들 조정 — 렌즈 왜곡 포함")
            r_plain = opt.optimize(cps, r.images, r.lenses, p.sizes(), req.mode, anchor_use)
            r = r_plain
            rms_all = r.rms
            # 시차 모델은 맞는 점이 눈에 띄게 늘 때만 쓴다 (노달점이 맞는 촬영이면 어긋남이 0 에 가깝다)
            if opt.prefer_rig(r_plain, r_par, p.sizes()):
                r = r_par
                rms_all = r.rms
            # 사진마다 화각이 다르면(줌 링이 미끄러지거나 초점 거리가 달라서) 렌즈를 묶음으로 나눠
            # 푼다. 한 렌즈로 풀면 그 차이가 가장자리 어긋남으로 남아 점의 절반이 이상치가 된다.
            progress("solve", 0.95, "사진별 화각 차이 확인 중…")
            # 이번에 안 푸는(비활성) 사진이 쓰는 렌즈 번호는 새 묶음이 가져가면 안 된다
            r_split = opt.split_lens_groups(
                cps, r0, r, p.sizes(), req.mode, anchor_use,
                reserved_ids={q.lens_id for i, q in p.params.items() if i not in lens_of})
            if r_split is not None:
                r = r_split
                rms_all = r.rms
                fovs = sorted({round(l.fov, 2) for l in r.lenses.values()})
                warnings.append("사진마다 화각이 달라 렌즈를 %d묶음으로 나눠 풀었습니다 (화각 %s도)"
                                % (len(fovs), ", ".join(f"{v:.2f}" for v in fovs)))
            progress("solve", 0.96, "이상치 제어점 정리 중…")
            r, prune_info = opt.prune_and_reoptimize(
                cps, r, p.sizes(), req.mode, anchor_use,
                on_round=lambda k, n: progress("solve", 0.96 + 0.012 * k / n,
                                               f"이상치 제어점 정리 중… ({k + 1}/{n})"))
            warnings.extend(prune_info.get("warnings", []))
            n0, n_off = prune_info.get("start_active", 0), prune_info.get("disabled", 0)
            if n0 and n_off > 0.30 * n0:
                # 점이 너무 많이 꺼지면 진짜 오류가 가려질 수 있다. 사용자가 알아야 한다.
                msg = f"제어점 {n0}개 중 {n_off}개({100 * n_off / n0:.0f}%)를 이상치로 껐습니다."
                worst = prune_info.get("pair_off", [])[:6]
                if worst:
                    names = ", ".join(
                        f"{Path(p.images[a].path).stem}-{Path(p.images[b].path).stem} ({off}/{tot})"
                        for a, b, off, tot in worst)
                    msg += f" 점 대부분이 꺼진 사진 쌍: {names}."
                warnings.append(msg + " 렌즈 모델이 사진과 맞지 않거나, 촬영 중 움직인 것·가까운 물체의 "
                                "시차가 많을 수 있습니다")

        with LOCK:
            if anchor_use is not None:
                p.anchor = anchor_use
            p.params.update(r.images)
            p.lenses.update(r.lenses)
            # 합쳐지거나 나뉘면서 더는 쓰이지 않는 렌즈를 정리한다 (이전 정렬이 나눠 둔 묶음 포함)
            used = {q.lens_id for q in p.params.values()}
            for lid in [k for k in p.lenses if k not in used]:
                p.lenses.pop(lid, None)
                p.vignetting.pop(lid, None)
            p.rig = r.rig if r.rig is not None else Rig()
            for c, e in zip(r.points, r.per_point):
                c.error = float(e)
            for orig, c, st in zip(originals, cps, seen):
                if _cp_state(orig) != st:
                    continue        # 정렬 중 사용자가 손댄 점은 사용자의 값을 지킨다
                orig.enabled, orig.auto_off, orig.error = c.enabled, c.auto_off, c.error
            p.optimized = True
            p.last_rms = r.rms
            if req.straighten:
                _apply_straighten(p, p.aligned_params())
            p.layout = compute_layout(p.aligned_params(), p.lenses, p.sizes(),
                                      p.settings.projection)
            # 다시 정렬하면 사진이 덮는 범위가 달라진다. 화각은 처음 그릴 때 새로 맞춘다.
            p.settings.hfov = p.settings.vfov = 0.0
        live.invalidate()

        # 정렬이 끝나야 겹침 대응점을 알 수 있으므로 비네팅은 여기서 추정한다
        progress("photo", 0.97, "렌즈 비네팅 재는 중…")
        try:
            _estimate_photometric(p, progress)
        except Cancelled:
            raise
        except Exception as e:
            progress("photo", 0.99, f"비네팅 추정 건너뜀 ({e})")
        return {"rms": prune_info.get("rms_enabled", r.rms), "rms_all": rms_all,
                "max_error": r.max_error, "control_points": len(cps),
                "p95": prune_info.get("p95"),
                "pruned": prune_info.get("disabled", 0),
                "init_groups": len(groups), "init_rms": init_rms,
                "warnings": warnings,
                "rig": vars(p.rig) if p.rig.active() else None,
                "groups": [len(g) for g in p.cp_stats()["groups"]],
                "fov": {str(i): l.fov for i, l in p.lenses.items()},
                "converged": r.converged, "budget_hit": r.budget_hit}

    return {"job": run_job(work, "자동 정렬 중")}


def _estimate_photometric(p: Project, progress=None) -> dict:
    """겹침에서 비네팅 계수와 이미지별 노출을 함께 추정해 프로젝트에 넣는다."""
    ids = [i for i in p.active_ids if i in p.params]
    if len(ids) < 2:
        return {}
    proxies = {i: build_proxy(p.images[i].path, CACHE)[0] for i in ids}
    pairs = sorted({(min(c.img_a, c.img_b), max(c.img_a, c.img_b))
                    for c in p.control_points
                    if c.enabled and c.img_a != c.img_b
                    and c.img_a in proxies and c.img_b in proxies})
    samples = photometric.collect_samples(proxies, p.params, p.lenses, p.sizes(), pairs)
    n_samples = int(len(samples.get("Ii", [])))

    def solve_progress(frac):
        if progress:
            progress("photo", 0.97 + 0.02 * frac, f"렌즈 비네팅 재는 중… (표본 {n_samples:,}개)")

    # 화각만 따로 푼 렌즈 묶음(정렬이 한 렌즈를 줄별로 나눈 것)은 물리적으로 같은 렌즈다. 비네팅을 렌즈
    # id 마다 따로 풀면 줄마다 곡선이 달라져 줄 경계에 밝기 띠가 생기므로, 주인 렌즈로 모아 한 번만
    # 풀고 묶인 id 마다 같은 값을 복사해 둔다.
    ties = opt.infer_lens_ties(p.lenses)
    lens_of = {i: p.params[i].lens_id for i in ids}
    vig, expo, flare, rms = photometric.solve(
        samples, ids, {i: ties.get(lid, lid) for i, lid in lens_of.items()}, progress=solve_progress)
    for lid in set(lens_of.values()):
        owner = ties.get(lid, lid)
        if lid != owner and owner in vig:
            vig[lid] = replace(vig[owner])
    with LOCK:
        p.vignetting = vig
        p.photo_exposure = expo
        p.photo_flare = flare
    corner = {}
    for lid, v in vig.items():
        corner[str(lid)] = round(float(v.falloff(np.array([1.0]))[0]), 4)
    fl = list(flare.values())
    return {"rms": rms, "corner_falloff": corner,
            "flare_max": round(float(max(fl)) if fl else 0.0, 5),
            "samples": int(len(samples.get("Ii", [])))}


@app.post("/api/photometric")
def redo_photometric():
    """비네팅·노출을 다시 잰다."""
    def work(progress):
        progress("photo", 0.3, "겹침에서 밝기 재는 중…")
        return _estimate_photometric(P(), progress)
    return {"job": run_job(work, "밝기 보정 다시 계산")}


class OptimizeReq(BaseModel):
    mode: str = opt.MODE_POSITION_FOV
    straighten: bool = False


@app.post("/api/optimize")
def reoptimize(req: OptimizeReq):
    def work(progress):
        p = P()
        active = p.active_params()
        if not active:
            raise ValueError("활성화된 이미지가 없습니다")
        progress("solve", 0.3, "번들 조정 중…")
        # 정렬이 푼 시차 모델은 고정한 채로 자세와 렌즈만 다시 푼다 (손으로 고친 점을 존중)
        r = opt.optimize(p.control_points, active, p.lenses, p.sizes(),
                         req.mode, p.anchor, rig=p.rig if p.rig.active() else None,
                         lens_ties=opt.infer_lens_ties(p.lenses))
        with LOCK:
            p.params.update(r.images)
            p.lenses.update(r.lenses)
            if req.straighten:
                _apply_straighten(p, p.active_params())
            for c, e in zip(r.points, r.per_point):
                c.error = float(e)
            p.optimized = True
            p.last_rms = r.rms
            p.layout = compute_layout(p.active_params(), p.lenses, p.sizes(),
                                      p.settings.projection)
        live.invalidate()
        return {"rms": r.rms, "max_error": r.max_error, "converged": r.converged,
                "budget_hit": r.budget_hit,
                "fov": {str(i): l.fov for i, l in p.lenses.items()}}
    return {"job": run_job(work, "최적화 중")}


@app.post("/api/straighten")
def do_straighten():
    with LOCK:
        _apply_straighten(P(), P().active_params())
        P().layout = None
    live.invalidate()
    return project_payload()


# ---------------------------------------------------------------- 제어점

@app.get("/api/control-points")
def list_cps(pair: str | None = None, include_lines: bool = False):
    pair_ids: tuple[int, int] | None = None
    if pair is not None:
        parts = pair.split(",")
        if len(parts) != 2:
            raise HTTPException(400, "pair 형식이 올바르지 않습니다")
        try:
            pair_ids = (int(parts[0]), int(parts[1]))
        except ValueError:
            raise HTTPException(400, "pair 번호가 올바르지 않습니다")

    cps = P().control_points
    out = []
    for n, c in enumerate(cps):
        if pair_ids is not None:
            a, b = pair_ids
            same_pair = {c.img_a, c.img_b} == {a, b}
            single_line = (include_lines and c.img_a == c.img_b
                           and c.img_a in (a, b) and c.kind in ("vertical", "horizontal"))
            if not (same_pair or single_line):
                continue
        d = c.to_dict()
        d["index"] = n
        out.append(d)
    return {"points": out}


class CPCreate(BaseModel):
    img_a: int
    img_b: int
    xa: float
    ya: float
    xb: float
    yb: float
    kind: str = "manual"


@app.post("/api/control-points")
def add_cp(req: CPCreate):
    with LOCK:
        P().control_points.append(ControlPoint(req.img_a, req.img_b, req.xa, req.ya,
                                               req.xb, req.yb, kind=req.kind))
    return {"count": len(P().control_points)}


class CPPatch(BaseModel):
    enabled: bool | None = None
    weight: float | None = None
    xa: float | None = None
    ya: float | None = None
    xb: float | None = None
    yb: float | None = None


@app.patch("/api/control-points/{index}")
def patch_cp(index: int, req: CPPatch):
    for k in ("weight", "xa", "ya", "xb", "yb"):
        v = getattr(req, k)
        if v is not None and not math.isfinite(v):
            raise HTTPException(400, f"유효하지 않은 값: {k}")
    with LOCK:
        cps = P().control_points
        if not 0 <= index < len(cps):
            raise HTTPException(404, "없는 제어점")
        if req.enabled is not None:
            cps[index].enabled = req.enabled
            cps[index].auto_off = False       # 사용자가 정한 상태는 다시 정렬해도 뒤집지 않는다
        if req.weight is not None:
            cps[index].weight = req.weight
        if req.xa is not None:
            cps[index].xa = req.xa
        if req.ya is not None:
            cps[index].ya = req.ya
        if req.xb is not None:
            cps[index].xb = req.xb
        if req.yb is not None:
            cps[index].yb = req.yb

        # Swift's ControlPoint model requires 'index'
        d = cps[index].to_dict()
        d["index"] = index
        return d


@app.delete("/api/control-points/{index}")
def delete_cp(index: int):
    with LOCK:
        cps = P().control_points
        if not 0 <= index < len(cps):
            raise HTTPException(404, "없는 제어점")
        cps.pop(index)
    return {"count": len(P().control_points)}


class CPPrune(BaseModel):
    threshold: float = 0.0            # 0 이면 RMS 의 3배를 자동 기준으로


@app.post("/api/control-points/prune")
def prune_cps(req: CPPrune):
    """잔차가 큰 제어점을 꺼서 최적화 품질을 끌어올린다."""
    p = P()
    errs = [c.error for c in p.control_points if c.enabled and c.error > 0]
    if not errs:
        return {"disabled": 0}
    thr = req.threshold or max(3.0, float(np.sqrt(np.mean(np.square(errs)))) * 3.0)
    n = 0
    with LOCK:
        for c in p.control_points:
            if c.enabled and c.error > thr:
                c.enabled = False
                n += 1
    return {"disabled": n, "threshold": thr}


class CPSuggest(BaseModel):
    img_a: int
    img_b: int
    xa: float
    ya: float
    search: int = 220                 # 탐색 반경(원본 픽셀)
    patch: int = 56                   # 비교할 패치 크기


@app.post("/api/control-points/suggest")
def suggest_cp(req: CPSuggest):
    """한쪽 점을 찍으면 반대쪽 짝을 찾아준다.

    현재 카메라 파라미터로 대략 위치를 예측하고, 그 주변에서 정규화 상호상관
    으로 다듬는다. 아직 정렬 전이면 예측이 없으므로 이미지 전역에서 찾는다.
    """
    p = P()
    if req.img_a not in p.images or req.img_b not in p.images:
        raise HTTPException(404, "없는 이미지")
    sa, sb = p.images[req.img_a], p.images[req.img_b]
    pa, pb = p.params.get(req.img_a), p.params.get(req.img_b)
    proxy_a, _ = build_proxy(sa.path, CACHE)
    proxy_b, _ = build_proxy(sb.path, CACHE)

    guess = None
    if p.optimized and pa and pb:
        la, lb = p.lenses[pa.lens_id], p.lenses[pb.lens_id]
        v = pixels_to_rays(np.array([[req.xa, req.ya]]), la, sa.width, sa.height,
                           rotation_matrix(pa.yaw, pa.pitch, pa.roll))
        px, ok = rays_to_pixels(v, lb, sb.width, sb.height,
                                rotation_matrix(pb.yaw, pb.pitch, pb.roll),
                                lens_inverse_lut(lb.a, lb.b, lb.c))
        if bool(np.all(ok)):
            guess = (float(px[0, 0]), float(px[0, 1]))

    ka = 1.0 / max(sa.proxy_scale, 1e-6)                   # 원본 -> 프록시
    kb = 1.0 / max(sb.proxy_scale, 1e-6)
    ha, wa = proxy_a.shape[:2]
    hb, wb = proxy_b.shape[:2]
    half = max(8, min(int(req.patch * ka / 2), (min(wa, ha, wb, hb) - 2) // 2))
    if half < 4:
        raise HTTPException(400, "이미지가 너무 작아 견본을 뜰 수 없습니다")
    # 가장자리 근처를 눌러도 400 오류로 끊기지 않고 안쪽으로 클램프해 견본을 뜬다.
    cx = int(np.clip(round(req.xa * ka), half, wa - half - 1))
    cy = int(np.clip(round(req.ya * ka), half, ha - half - 1))
    tmpl = proxy_a[cy - half:cy + half, cx - half:cx + half]

    def _search_region(x0: int, y0: int, x1: int, y1: int):
        region = proxy_b[y0:y1, x0:x1]
        if region.shape[0] < tmpl.shape[0] or region.shape[1] < tmpl.shape[1]:
            return None
        res = cv2.matchTemplate(region, tmpl, cv2.TM_CCOEFF_NORMED)
        _, sc, _, loc = cv2.minMaxLoc(res)
        return float(sc), (x0 + loc[0] + half) / kb, (y0 + loc[1] + half) / kb

    score = -1.0
    bx = wb * 0.5 / kb
    by = hb * 0.5 / kb
    if guess and 0.0 <= guess[0] < sb.width and 0.0 <= guess[1] < sb.height:
        gx, gy = guess[0] * kb, guess[1] * kb
        rad = max(24, int(req.search * kb))
        x0 = int(np.clip(gx - rad, 0, max(0, wb - tmpl.shape[1])))
        x1 = int(np.clip(gx + rad, min(wb, x0 + tmpl.shape[1]), wb))
        y0 = int(np.clip(gy - rad, 0, max(0, hb - tmpl.shape[0])))
        y1 = int(np.clip(gy + rad, min(hb, y0 + tmpl.shape[0]), hb))
        hit = _search_region(x0, y0, x1, y1)
        if hit is not None:
            score, bx, by = hit

    # 정렬 전이거나 예측 위치에서 못 찾았으면 B 전체에서 다시 찾는다
    if score < 0.45:
        hit_full = _search_region(0, 0, wb, hb)
        if hit_full is not None and hit_full[0] > score:
            score, bx, by = hit_full

    return {"xb": float(bx), "yb": float(by), "score": float(max(0.0, score)),
            "guessed": guess is not None,
            "guess": {"xb": guess[0], "yb": guess[1]} if guess else None}


# ---------------------------------------------------------------- 카메라·렌즈 수동 조정

class ParamPatch(BaseModel):
    yaw: float | None = None
    pitch: float | None = None
    roll: float | None = None


@app.patch("/api/params/{image_id}")
def patch_params(image_id: int, req: ParamPatch):
    with LOCK:
        p = P()
        if image_id not in p.params:
            raise HTTPException(404, "없는 이미지")
        q = p.params[image_id]
        for k in ("yaw", "pitch", "roll"):
            v = getattr(req, k)
            if v is not None:
                if not math.isfinite(v):
                    raise HTTPException(400, f"유효하지 않은 각도: {k}")
                setattr(q, k, float(np.radians(v)))
        return {"image_id": image_id, "params": asdict(q)}


class LensPatch(BaseModel):
    fov: float | None = None
    projection: str | None = None
    a: float | None = None
    b: float | None = None
    c: float | None = None


@app.patch("/api/lenses/{lens_id}")
def patch_lens(lens_id: int, req: LensPatch):
    with LOCK:
        p = P()
        if lens_id not in p.lenses:
            raise HTTPException(404, "없는 렌즈")
        l = p.lenses[lens_id]
        for k in ("fov", "a", "b", "c"):
            v = getattr(req, k)
            if v is not None:
                if not math.isfinite(v):
                    raise HTTPException(400, f"유효하지 않은 렌즈 값: {k}")
                if k == "fov":
                    v = float(np.clip(v, 3.0, 359.0))
                else:
                    v = float(np.clip(v, -0.5, 0.5))
                setattr(l, k, v)
        if req.projection is not None:
            l.projection = req.projection
        return asdict(l)


# ---------------------------------------------------------------- 설정·렌더

_SETTING_FIELDS = {f.name for f in fields(RenderSettings)}


@app.patch("/api/settings")
def patch_settings(req: dict):
    with LOCK:
        s = P().settings
        changed_layout = False
        for k, v in req.items():
            if k not in _SETTING_FIELDS:
                continue
            if isinstance(v, float) and not math.isfinite(v):
                raise HTTPException(400, f"유효하지 않은 설정 값: {k}")
            if k == "quality":
                v = int(np.clip(int(v), 1, 100))
            elif k == "scale_percent":
                v = float(np.clip(float(v), 1.0, 1000.0))
            elif k in ("out_width", "max_dim"):
                v = int(np.clip(int(v), 0, 200_000))
            elif k == "low_freq":
                v = float(np.clip(float(v), 0.0, 2.0))
            elif k == "num_bands":
                v = int(np.clip(int(v), 0, 12))
            elif k in ("hfov", "vfov"):
                v = float(np.clip(float(v), 0.0, 360.0))
            if k == "projection" and getattr(s, k) != v:
                changed_layout = True
            setattr(s, k, v)
        if changed_layout:
            P().layout = None
            # 화각의 뜻이 투영마다 다르다 (직선 투영에 360도는 없다). 새로 맞춘다.
            if "hfov" not in req and "vfov" not in req:
                s.hfov = s.vfov = 0.0
        if "hfov" in req or "vfov" in req:
            if s.hfov > 0 and s.vfov > 0:
                s.hfov, s.vfov = clamp_fov(s.projection, s.hfov, s.vfov)
        return s.to_dict()


@app.get("/api/layout")
def layout_info():
    """설정만 바꿔 놓고 아직 안 그렸을 때 '나올 크기' 를 바로 알려 준다.

    compute_layout 은 이미지 화소를 건드리지 않아 순식간에 끝난다. 크기를
    보여 주자고 렌더를 다시 돌릴 이유가 없다.
    """
    p = P()
    limits = {"jpeg_max_side": render.JPEG_MAX_SIDE}
    if not p.active_ids or not p.params:
        return {"full_size": [0, 0], "native_size": [0, 0], "megapixels": 0.0,
                "limits": limits, "export_issues": []}
    full = render._layout_for(p)
    native = compute_layout(p.aligned_params(), p.lenses, p.sizes(),
                            p.settings.projection, center=full.center,
                            fov=(p.settings.hfov, p.settings.vfov))
    # 출력 경로를 모르니 디스크는 캐시 볼륨의 임시 캔버스만 본다. 실패해도 크기 표시는 막지 않는다.
    try:
        issues = render.export_issues(p, CACHE, lay=full)
    except Exception:
        issues = []
    return {"full_size": [full.w, full.h], "native_size": [native.w, native.h],
            "megapixels": round(full.w * full.h / 1e6, 1),
            "limits": limits, "export_issues": issues}


class PreviewReq(BaseModel):
    max_dim: int = 1400
    show_seams: bool = False
    center_yaw: float | None = None   # 도 단위
    center_pitch: float | None = None
    center_roll: float | None = None


@app.post("/api/preview")
def preview(req: PreviewReq):
    def work(progress):
        p = P()
        if (req.center_yaw is not None or req.center_pitch is not None
                or req.center_roll is not None):
            base = p.layout or compute_layout(p.aligned_params(), p.lenses, p.sizes(),
                                              p.settings.projection)
            cy = np.radians(req.center_yaw) if req.center_yaw is not None else base.center_yaw
            cp = np.radians(req.center_pitch) if req.center_pitch is not None else base.center_pitch
            cr = np.radians(req.center_roll) if req.center_roll is not None else base.center_roll
            p.layout = compute_layout(p.aligned_params(), p.lenses, p.sizes(),
                                      p.settings.projection, center=(cy, cp, cr))
        render.ensure_fov(p)
        img, lay, evs = render.render_preview(p, CACHE, req.max_dim,
                                              show_seams=req.show_seams, progress=progress)
        name = f"preview_{uuid.uuid4().hex[:10]}.jpg"
        imwrite(CACHE / name, img, [cv2.IMWRITE_JPEG_QUALITY, 88])
        _sweep_previews(CACHE, keep=5)
        full = render._layout_for(p, center=lay.center)
        native = compute_layout(p.aligned_params(), p.lenses, p.sizes(),
                                p.settings.projection, center=lay.center,
                                fov=(p.settings.hfov, p.settings.vfov))
        return {"url": f"/api/cache/{name}", "width": img.shape[1], "height": img.shape[0],
                "layout": lay.to_dict(), "full_size": [full.w, full.h],
                "native_size": [native.w, native.h],
                "megapixels": round(full.w * full.h / 1e6, 1),
                "deg_per_px": live.deg_per_px(lay),
                "exposure_ev": evs}
    return {"job": run_job(work, "미리보기 만드는 중")}


@app.post("/api/live/prepare")
def live_prepare():
    """끌기를 시작할 때 부른다. 원판이 없으면 뒤에서 만든다."""
    p = P()
    if not p.optimized:
        return {"ready": False}
    return live.prepare(p, CACHE)


class LiveReq(BaseModel):
    yaw: float = 0.0          # 도 단위
    pitch: float = 0.0
    roll: float = 0.0
    hfov: float = 0.0         # 0 이면 프로젝트 설정 그대로
    vfov: float = 0.0
    max_dim: int = live.LIVE_DIM


@app.post("/api/live/frame")
def live_frame(req: LiveReq):
    """끄는 동안의 한 장. 작업(job)으로 돌리지 않고 바로 그림을 돌려준다."""
    img = live.frame(P(), req.yaw, req.pitch, req.roll, req.max_dim,
                     fov=(req.hfov, req.vfov))
    if img is None:
        raise HTTPException(409, "원판을 준비하는 중입니다")
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 82])
    if not ok:
        raise HTTPException(500, "프레임 인코딩 실패")
    return Response(content=buf.tobytes(), media_type="image/jpeg")


@app.get("/api/cache/{name}")
def get_cached(name: str):
    path = CACHE / Path(name).name
    if not path.exists():
        raise HTTPException(404, "없는 파일")
    return FileResponse(path, media_type="image/jpeg")


class RenderReq(BaseModel):
    path: str | None = None


@app.post("/api/render")
def do_render(req: RenderReq):
    p = P()
    out = req.path
    if not out:
        base = (Path(STATE["path"]).stem if STATE["path"] else p.name) or "panorama"
        out = str(Path.home() / "Desktop" / f"{base}.{p.settings.format}")

    # 엔진이 강제로 죽으면 열려 있던 작업 상태가 사라진다. 시작 전에 스냅숏을 남겨 두고, 끝나면
    # (성공·실패·취소 모두) 지운다. 죽었을 때만 남고, 앱이 /api/project/recover 로 되살린다.
    try:
        p.save(CACHE / "recovery.meridian")
        # out 은 엔진이 죽었을 때 남는 임시 파일을 다음 시작에 찾아 지우려는 것, pid 는 그 엔진이
        # 아직 살아 있는지 가리려는 것이다
        (CACHE / "recovery.json").write_text(
            json.dumps({"path": STATE["path"], "out": out, "pid": os.getpid()},
                       ensure_ascii=False), encoding="utf-8")
    except Exception:
        pass                          # 부가 기능이다. 내보내기를 막지 않는다

    def work(progress):
        try:
            rep = render.render_final(p, Path(out), CACHE, progress)
            return asdict(rep)
        finally:
            _drop_recovery()
    return {"job": run_job(work, "최종 렌더링 중", cancellable=True), "path": out}


@app.post("/api/reveal")
def reveal(req: SavePath):
    """파일 탐색기에서 결과물을 보여 준다."""
    if not (req.path and Path(req.path).exists()):
        return {"ok": False}
    try:
        if IS_MAC:
            subprocess.run(["open", "-R", req.path])
        elif IS_WIN:
            # explorer 는 선택 인자를 한 덩어리로 받아야 한다
            subprocess.run(["explorer", f"/select,{os.path.normpath(req.path)}"])
        else:
            subprocess.run(["xdg-open", str(Path(req.path).parent)])
    except Exception:
        return {"ok": False}
    return {"ok": True}


# ---------------------------------------------------------------- 정적 파일

WEB = ROOT / "web"
if WEB.exists():
    app.mount("/", StaticFiles(directory=str(WEB), html=True), name="web")


@app.on_event("startup")
def _watch_parent():
    """앱이 사라지면 엔진도 따라 끝낸다.

    네이티브 앱은 이 서버를 자식으로 띄우는데, 앱이 강제 종료되거나 죽으면
    종료 절차가 돌지 않아 서버만 고아로 남는다. 그런 게 쌓이면 포트와 메모리를
    계속 붙들고 있으므로, 부모가 살아 있는지 직접 지켜보다가 정리한다.
    """
    raw = os.environ.get("MERIDIAN_PARENT_PID")
    if not raw or not raw.isdigit():
        return
    parent = int(raw)

    def watch():
        while True:
            time.sleep(2.0)
            if not _pid_alive(parent):
                os._exit(0)

    threading.Thread(target=watch, daemon=True).start()


@app.on_event("startup")
def _autoload():
    """MERIDIAN_PROJECT 가 가리키는 프로젝트가 있으면 열어 둔다 (개발·테스트용)."""
    import os
    path = os.environ.get("MERIDIAN_PROJECT")
    if path and Path(path).exists():
        try:
            STATE["project"] = Project.load(Path(path))
            STATE["path"] = path
            n = STATE["project"].refresh_exif()
            print(f"[meridian] 프로젝트 자동 로드: {path} (EXIF 다시 읽음 {n}장)")
        except Exception as e:
            print(f"[meridian] 자동 로드 실패: {e}")
