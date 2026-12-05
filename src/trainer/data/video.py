# Copyright (c) 2026 Electronic Arts Inc. All rights reserved.

"""Video probing, physical blur/motion analysis, and trajectory-optimal keyframe extraction.

Sharpness is estimated via the minimum generalized eigenvalue of multi-scale Scharr
structure tensors over structural edges — measuring worst-direction frequency attenuation
(motion smear or defocus) invariant to scene texture density, contrast, and orientation.
Keyframes are chosen globally along cumulative optical-flow camera arc length via dynamic
programming so stationary pauses produce no duplicates and blurred bursts are skipped.
"""
from __future__ import annotations

import json
import shutil
from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from scipy.ndimage import percentile_filter

from trainer.data.parallel import default_workers_numbers

ProgressCallback = Callable[[int, int], None]

VIDEO_EXTENSIONS: frozenset[str] = frozenset({
    ".mp4", ".mov", ".m4v", ".mkv", ".avi", ".webm",
    ".mts", ".m2ts", ".ts", ".mpg", ".mpeg", ".wmv",
    ".asf", ".flv", ".f4v", ".ogv", ".3gp", ".3g2",
    ".mxf", ".vob", ".dv",
})

_NON_VIDEO_EXTENSIONS: frozenset[str] = frozenset({
    ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp", ".gif",
    ".ply", ".splat", ".json", ".jsonl", ".txt", ".bin", ".db", ".ini",
    ".py", ".slang", ".md", ".html", ".xml", ".csv", ".npz", ".npy", ".zip",
})

# Comma-separated pattern expected by slangpy.platform.FileDialogFilter.
VIDEO_DIALOG_GLOB: str = ",".join(f"*{ext}" for ext in sorted(VIDEO_EXTENSIONS))

ANALYSIS_LONG_EDGE = 640
FLOW_LONG_EDGE = 320
FINE_SIGMA_PX = 1.0
COARSE_SIGMA_PX = 3.5
EDGE_PEAK_QUANTILE = 0.99
EDGE_CREST_FRACTION = 0.15
MAX_BLUR_SIGMA_PX = 20.0
MANIFEST_FILENAME = "frame_selection.json"


@dataclass(frozen=True)
class VideoProbe:
    path: Path
    width: int
    height: int
    frame_count: int
    fps: float
    duration_s: float


@dataclass(frozen=True)
class SelectionConfig:
    """Physical parameters governing trajectory spacing and blur rejection."""

    # Desired inter-keyframe camera displacement in image-diagonal units (~96.8% overlap).
    target_step_diag: float = 0.032
    # Upper keyframe budget; long videos widen the target step proportionally.
    max_frames: int = 150
    # Minimum allowed motion step as a fraction of the effective target step.
    min_step_fraction: float = 0.45
    # Hard excess-blur rejection ceiling (640p pixels above local sharp baseline; ~1 px at 1080p).
    max_excess_blur_px: float = 0.36
    # Characteristic excess-blur scale where blur cost equals unit spacing elasticity.
    blur_scale_px: float = 0.18
    # Absolute cap on the sharp reference envelope so sustained whip-pans stay penalized.
    sharp_ceiling_px: float = 2.50
    # Temporal window (seconds) for the 10th-percentile trajectory sharp envelope.
    envelope_window_s: float = 4.0
    # Minimum candidates before relaxing the hard ceiling on uniformly soft clips.
    min_candidates: int = 8
    jpeg_quality: int = 95


@dataclass(frozen=True)
class VideoAnalysis:
    path: Path
    width: int
    height: int
    fps: float
    blur_sigma_px: np.ndarray      # (N,) float64 directional blur radius at 640p
    motion_step_diag: np.ndarray   # (N,) float64 frame-to-frame visual displacement

    @property
    def frame_count(self) -> int:
        return int(self.blur_sigma_px.shape[0])

    @property
    def cumulative_arc_diag(self) -> np.ndarray:
        return np.cumsum(self.motion_step_diag, dtype=np.float64)


@dataclass(frozen=True)
class SelectionResult:
    total_frames: int
    fps: float
    width: int
    height: int
    selected_indices: tuple[int, ...]
    discarded_blurry_indices: tuple[int, ...]
    discarded_redundant_indices: tuple[int, ...]
    blur_sigma_px: np.ndarray
    sharp_envelope_px: np.ndarray
    excess_blur_px: np.ndarray
    motion_step_diag: np.ndarray
    cumulative_arc_diag: np.ndarray
    effective_target_step_diag: float
    blur_relaxed: bool = False

    @property
    def total_arc_diag(self) -> float:
        return float(self.cumulative_arc_diag[-1]) if self.total_frames else 0.0

    def to_manifest(self, *, source_path: Path | None = None,
                    config: SelectionConfig | None = None) -> dict:
        sel = list(self.selected_indices)
        sel_excess = self.excess_blur_px[sel] if sel else np.zeros(0)
        all_excess = self.excess_blur_px
        steps = np.diff(self.cumulative_arc_diag[sel]) if len(sel) >= 2 else np.zeros(0)
        fps = self.fps if self.fps > 0 else 30.0

        source_meta: dict[str, object] = {}
        if source_path is not None:
            resolved = Path(source_path).resolve()
            source_meta["path"] = str(resolved)
            if resolved.is_file():
                stat = resolved.stat()
                source_meta["size_bytes"] = int(stat.st_size)
                source_meta["mtime_ns"] = int(stat.st_mtime_ns)

        return {
            "source": source_meta,
            "config": asdict(config) if config is not None else None,
            "video": {
                "width": self.width,
                "height": self.height,
                "fps": round(float(self.fps), 4),
                "total_frames": self.total_frames,
                "duration_s": round(self.total_frames / fps, 3),
                "total_arc_diag": round(self.total_arc_diag, 4),
            },
            "summary": {
                "selected_count": len(sel),
                "discarded_blurry_count": len(self.discarded_blurry_indices),
                "discarded_redundant_count": len(self.discarded_redundant_indices),
                "effective_target_step_diag": round(self.effective_target_step_diag, 5),
                "blur_relaxed": self.blur_relaxed,
                "selected_excess_blur_px": _quantiles(sel_excess),
                "all_frames_excess_blur_px": _quantiles(all_excess),
                "inter_keyframe_arc_diag": _quantiles(steps),
            },
            "selected_indices": sel,
            "discarded_blurry_indices": list(self.discarded_blurry_indices),
            "selected_frames": [
                {
                    "frame_index": idx,
                    "file": frame_filename(idx),
                    "timestamp_s": round(idx / fps, 3),
                    "arc_diag": round(float(self.cumulative_arc_diag[idx]), 4),
                    "blur_sigma_px": round(float(self.blur_sigma_px[idx]), 4),
                    "sharp_envelope_px": round(float(self.sharp_envelope_px[idx]), 4),
                    "excess_blur_px": round(float(self.excess_blur_px[idx]), 4),
                }
                for idx in sel
            ],
        }


@dataclass(frozen=True)
class ExtractionResult:
    frames_dir: Path
    manifest_path: Path
    frame_paths: tuple[Path, ...]
    selection: SelectionResult | None
    reused_cached: bool = False


# ---------------------------------------------------------------------------
# Format detection and metadata probing
# ---------------------------------------------------------------------------

def frame_filename(index: int) -> str:
    return f"frame_{int(index):06d}.jpg"


def is_video_file(path: str | Path) -> bool:
    """True when ``path`` is a readable video file (known container or decodable stream)."""
    p = Path(path)
    if not p.is_file():
        return False
    suffix = p.suffix.lower()
    if suffix in VIDEO_EXTENSIONS:
        return True
    if suffix in _NON_VIDEO_EXTENSIONS:
        return False
    try:
        return probe_video(p).frame_count >= 2
    except ValueError:
        return False


def find_single_video(folder: str | Path) -> Path | None:
    """If ``folder`` contains a single video file and no image dataset, return that video."""
    p = Path(folder)
    if not p.is_dir():
        return None
    videos = sorted(
        child for child in p.iterdir()
        if child.is_file() and child.suffix.lower() in VIDEO_EXTENSIONS
    )
    return videos[0] if len(videos) == 1 else None


def resolve_video_path(path: str | Path) -> Path | None:
    """Return the video file for either a direct file path or a single-video directory."""
    p = Path(path)
    if is_video_file(p):
        return p
    return find_single_video(p)


def probe_video(path: str | Path) -> VideoProbe:
    """Inspect decoded dimensions (honoring rotation metadata), FPS, and frame count."""
    p = Path(path)
    if not p.is_file():
        raise ValueError(f"Video file does not exist: {p}")
    cap = _open_capture(p)
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if not np.isfinite(fps) or fps <= 0.0:
            fps = 30.0
        reported_count = max(0, int(round(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)))
        ok, first = cap.read()
        if not ok or first is None or first.size == 0:
            raise ValueError(f"Could not decode any video frames from {p}")
        height, width = int(first.shape[0]), int(first.shape[1])
        if reported_count < 1:
            count = 1
            while cap.grab():
                count += 1
            reported_count = count
        return VideoProbe(
            path=p,
            width=width,
            height=height,
            frame_count=reported_count,
            fps=fps,
            duration_s=reported_count / fps,
        )
    finally:
        cap.release()


# ---------------------------------------------------------------------------
# Per-frame directional sharpness and inter-frame camera motion
# ---------------------------------------------------------------------------

def _open_capture(path: Path) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise ValueError(f"Could not open video stream: {path}")
    if hasattr(cv2, "CAP_PROP_ORIENTATION_AUTO"):
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    return cap


def _resize_long_edge(img: np.ndarray, long_edge: int) -> np.ndarray:
    h, w = img.shape[:2]
    longest = max(h, w)
    if longest <= long_edge:
        return img
    scale = long_edge / float(longest)
    target = (max(16, int(round(w * scale))), max(16, int(round(h * scale))))
    return cv2.resize(img, target, interpolation=cv2.INTER_AREA)


def _frame_blur_and_flow_pyramid(frame_bgr: np.ndarray) -> tuple[float, np.ndarray]:
    """Compute directional blur radius sigma_b (px at 640p) and 320p grayscale image."""
    small = _resize_long_edge(frame_bgr, ANALYSIS_LONG_EDGE)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY) if small.ndim == 3 else small
    sigma_b = directional_blur_sigma(gray)
    flow_gray = _resize_long_edge(gray, FLOW_LONG_EDGE)
    return sigma_b, flow_gray


def directional_blur_sigma(gray_u8: np.ndarray) -> float:
    """Estimate worst-direction blur standard deviation (in pixels) on a grayscale image.

    Uses the minimum generalized eigenvalue of fine vs. coarse Scharr structure tensors
    over the top structural edges, normalized per pixel by inverse coarse gradient magnitude
    so isolated specular highlights cannot mask foreground or motion blur.
    """
    gf = gray_u8.astype(np.float32) * (1.0 / 255.0)
    g1 = cv2.GaussianBlur(gf, (0, 0), FINE_SIGMA_PX)
    g2 = cv2.GaussianBlur(gf, (0, 0), COARSE_SIGMA_PX)

    gx1 = cv2.Scharr(g1, cv2.CV_32F, 1, 0)
    gy1 = cv2.Scharr(g1, cv2.CV_32F, 0, 1)
    gx2 = cv2.Scharr(g2, cv2.CV_32F, 1, 0)
    gy2 = cv2.Scharr(g2, cv2.CV_32F, 0, 1)

    e2 = gx2 * gx2 + gy2 * gy2
    stride = max(1, min(e2.shape) // 90)
    peak = float(np.quantile(e2[::stride, ::stride], EDGE_PEAK_QUANTILE))
    thresh = max(EDGE_CREST_FRACTION * peak, 1e-6)
    ys, xs = np.nonzero(e2 >= thresh)
    if len(ys) < 16:
        return MAX_BLUR_SIGMA_PX

    m_gx1, m_gy1 = gx1[ys, xs], gy1[ys, xs]
    m_gx2, m_gy2 = gx2[ys, xs], gy2[ys, xs]
    weights = 1.0 / (np.sqrt(e2[ys, xs]) + 1e-4)

    j1_xx = float(np.dot(weights * m_gx1, m_gx1))
    j1_xy = float(np.dot(weights * m_gx1, m_gy1))
    j1_yy = float(np.dot(weights * m_gy1, m_gy1))

    j2_xx = float(np.dot(weights * m_gx2, m_gx2)) + 1e-9
    j2_xy = float(np.dot(weights * m_gx2, m_gy2))
    j2_yy = float(np.dot(weights * m_gy2, m_gy2)) + 1e-9

    det2 = max(j2_xx * j2_yy - j2_xy * j2_xy, 1e-18)
    det1 = max(j1_xx * j1_yy - j1_xy * j1_xy, 0.0)
    trace_term = (j1_xx * j2_yy + j1_yy * j2_xx - 2.0 * j1_xy * j2_xy) / det2
    det_ratio = det1 / det2
    disc = max(0.0, trace_term * trace_term - 4.0 * det_ratio)
    lam_min = max(0.0, 0.5 * (trace_term - float(np.sqrt(disc))))

    if lam_min <= 1.0001:
        return MAX_BLUR_SIGMA_PX
    numer = COARSE_SIGMA_PX * COARSE_SIGMA_PX - lam_min * FINE_SIGMA_PX * FINE_SIGMA_PX
    sigma_sq = max(0.0, numer / (lam_min - 1.0))
    return float(min(MAX_BLUR_SIGMA_PX, np.sqrt(sigma_sq)))


def _interframe_motion_diag(prev_gray: np.ndarray, curr_gray: np.ndarray) -> float:
    """Measure camera motion between adjacent frames in units of image diagonal."""
    diag = float(np.hypot(curr_gray.shape[1], curr_gray.shape[0]))
    if diag <= 0.0:
        return 0.0

    pts0 = cv2.goodFeaturesToTrack(
        prev_gray, maxCorners=160, qualityLevel=0.01, minDistance=8
    )
    if pts0 is not None and len(pts0) >= 8:
        pts1, st1, _ = cv2.calcOpticalFlowPyrLK(
            prev_gray, curr_gray, pts0, None, winSize=(15, 15), maxLevel=2
        )
        pts0_back, st0, _ = cv2.calcOpticalFlowPyrLK(
            curr_gray, prev_gray, pts1, None, winSize=(15, 15), maxLevel=2
        )
        if pts1 is not None and pts0_back is not None:
            fb_err = np.linalg.norm(pts0 - pts0_back, axis=2).reshape(-1)
            good = (st1.reshape(-1) == 1) & (st0.reshape(-1) == 1) & (fb_err < 1.5)
            if np.count_nonzero(good) >= 8:
                disp = np.linalg.norm(pts1[good] - pts0[good], axis=2).reshape(-1)
                return float(np.quantile(disp, 0.70)) / diag

    shift, _ = cv2.phaseCorrelate(
        prev_gray.astype(np.float32), curr_gray.astype(np.float32)
    )
    return float(np.hypot(shift[0], shift[1])) / diag


def analyze_video(
    video_path: str | Path,
    *,
    workers: int | None = None,
    progress: ProgressCallback | None = None,
) -> VideoAnalysis:
    """Stream ``video_path`` once to measure directional blur and camera trajectory."""
    path = Path(video_path)
    probe = probe_video(path)
    total_expected = max(1, probe.frame_count)
    n_workers = default_workers_numbers(workers)
    limit = max(2, n_workers * 2)

    sigmas: list[float] = []
    disps: list[float] = [0.0]
    prev_flow: np.ndarray | None = None
    processed = 0

    def consume(item: tuple[float, np.ndarray]) -> None:
        nonlocal prev_flow, processed
        sigma_b, flow_gray = item
        sigmas.append(sigma_b)
        if prev_flow is not None:
            disps.append(_interframe_motion_diag(prev_flow, flow_gray))
        prev_flow = flow_gray
        processed += 1
        if progress is not None and (processed == 1 or processed % 15 == 0
                                     or processed == total_expected):
            progress(processed, max(processed, total_expected))

    cap = _open_capture(path)
    try:
        with ThreadPoolExecutor(max_workers=n_workers,
                                thread_name_prefix="vidsharp") as pool:
            pending: deque[Future[tuple[float, np.ndarray]]] = deque()
            while True:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                pending.append(pool.submit(_frame_blur_and_flow_pyramid, frame))
                if len(pending) >= limit:
                    consume(pending.popleft().result())
            while pending:
                consume(pending.popleft().result())
    finally:
        cap.release()

    if not sigmas:
        raise ValueError(f"Video stream yielded zero decodable frames: {path}")
    if progress is not None:
        progress(processed, processed)

    return VideoAnalysis(
        path=path,
        width=probe.width,
        height=probe.height,
        fps=probe.fps,
        blur_sigma_px=np.asarray(sigmas, dtype=np.float64),
        motion_step_diag=np.asarray(disps, dtype=np.float64),
    )


# ---------------------------------------------------------------------------
# Trajectory-aware dynamic programming keyframe selection
# ---------------------------------------------------------------------------

def select_keyframes(
    analysis: VideoAnalysis,
    config: SelectionConfig = SelectionConfig(),
) -> SelectionResult:
    """Solve globally for the sharpest, evenly-spaced keyframe chain along camera motion."""
    n_frames = analysis.frame_count
    if n_frames == 0:
        raise ValueError("Cannot select keyframes from an empty VideoAnalysis")

    fps = analysis.fps if analysis.fps > 0 else 30.0
    sigmas = analysis.blur_sigma_px
    steps = analysis.motion_step_diag
    arc = analysis.cumulative_arc_diag
    total_arc = float(arc[-1])

    max_frames = max(1, int(config.max_frames))
    win = max(5, int(round(config.envelope_window_s * fps)) | 1)
    win = min(win, n_frames if n_frames % 2 == 1 else max(1, n_frames - 1))
    envelope = (percentile_filter(sigmas, percentile=10, size=win, mode="nearest")
                if win >= 3 else sigmas.copy())
    sharp_ref = np.minimum(envelope, float(config.sharp_ceiling_px))
    excess = np.maximum(0.0, sigmas - sharp_ref)

    dt = max(float(config.target_step_diag),
             total_arc / max(1, max_frames - 1))
    d_min = float(config.min_step_fraction) * dt

    sharp_mask = excess <= float(config.max_excess_blur_px)
    candidates = np.flatnonzero(sharp_mask)
    blur_relaxed = False
    need = min(n_frames, max(1, int(config.min_candidates)))
    if len(candidates) < need:
        blur_relaxed = True
        candidates = np.sort(np.argsort(excess)[:max(need, min(n_frames, max_frames))])
        sharp_mask = np.zeros(n_frames, dtype=bool)
        sharp_mask[candidates] = True

    if max_frames == 1 or total_arc < d_min or len(candidates) == 1:
        best = int(candidates[int(np.argmin(excess[candidates]))])
        selected = (best,)
    else:
        selected = _solve_trajectory_dp(arc, excess, candidates, dt=dt, d_min=d_min,
                                        blur_scale=max(1e-4, float(config.blur_scale_px)),
                                        max_frames=max_frames)

    sel_set = set(selected)
    discarded_blurry = tuple(int(i) for i in range(n_frames)
                             if i not in sel_set and not sharp_mask[i])
    discarded_redundant = tuple(int(i) for i in range(n_frames)
                                if i not in sel_set and sharp_mask[i])

    return SelectionResult(
        total_frames=n_frames,
        fps=fps,
        width=analysis.width,
        height=analysis.height,
        selected_indices=selected,
        discarded_blurry_indices=discarded_blurry,
        discarded_redundant_indices=discarded_redundant,
        blur_sigma_px=sigmas,
        sharp_envelope_px=sharp_ref,
        excess_blur_px=excess,
        motion_step_diag=steps,
        cumulative_arc_diag=arc,
        effective_target_step_diag=dt,
        blur_relaxed=blur_relaxed,
    )


def _solve_trajectory_dp(
    arc: np.ndarray,
    excess: np.ndarray,
    candidates: np.ndarray,
    *,
    dt: float,
    d_min: float,
    blur_scale: float,
    max_frames: int,
) -> tuple[int, ...]:
    """Shortest path over candidate frames balancing baseline spacing and path-integrated blur."""
    total_arc = float(arc[-1])
    k_count = len(candidates)
    c_arc = arc[candidates]
    phi = (excess[candidates] / blur_scale) ** 2

    dp = np.full(k_count, np.inf, dtype=np.float64)
    parent = np.full(k_count, -1, dtype=np.int32)

    start_ds = c_arc - float(arc[0])
    start_limit = max(3.0 * dt, float(c_arc[0] - arc[0]) + dt)
    start_mask = start_ds <= start_limit
    start_norm = start_ds[start_mask] / dt
    dp[start_mask] = start_norm ** 2 + np.minimum(start_norm + 0.5, 2.5) * phi[start_mask]

    for j in range(1, k_count):
        ds = c_arc[j] - c_arc[:j]
        valid = ds >= d_min
        if not np.any(valid):
            continue
        idx_v = np.flatnonzero(valid)
        ds_norm = ds[idx_v] / dt
        w_arc = np.minimum(ds_norm, 2.5)
        edge_cost = (ds_norm - 1.0) ** 2 + w_arc * 0.5 * (phi[idx_v] + phi[j])
        totals = dp[idx_v] + edge_cost
        best_rel = int(np.argmin(totals))
        if totals[best_rel] < dp[j]:
            dp[j] = totals[best_rel]
            parent[j] = int(idx_v[best_rel])

    end_norm = (total_arc - c_arc) / dt
    end_costs = dp + end_norm ** 2 + np.minimum(end_norm + 0.5, 2.5) * phi
    cur = int(np.argmin(end_costs))
    if not np.isfinite(end_costs[cur]):
        best = int(candidates[int(np.argmin(excess[candidates]))])
        return (best,)

    chain: list[int] = []
    while cur >= 0:
        chain.append(int(candidates[cur]))
        cur = int(parent[cur])
    chain.reverse()

    if len(chain) > max_frames:
        # Retry once with tightened step if soft regions caused denser steps than budget.
        tighter_dt = dt * (len(chain) / float(max_frames))
        return _solve_trajectory_dp(arc, excess, candidates, dt=tighter_dt,
                                    d_min=0.45 * tighter_dt, blur_scale=blur_scale,
                                    max_frames=max_frames)
    return tuple(chain)


# ---------------------------------------------------------------------------
# Frame extraction and manifest persistence
# ---------------------------------------------------------------------------

def _encode_jpeg(args: tuple[Path, np.ndarray, int]) -> Path:
    dest, frame_bgr, quality = args
    ok, encoded = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise RuntimeError(f"Failed to encode JPEG frame: {dest}")
    dest.write_bytes(encoded.tobytes())
    return dest


def _cached_extraction(video_path: Path, output_dir: Path,
                       config: SelectionConfig) -> ExtractionResult | None:
    manifest_path = output_dir / MANIFEST_FILENAME
    if not manifest_path.is_file():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        stat = video_path.resolve().stat()
        src = manifest.get("source") or {}
        if (src.get("size_bytes") != int(stat.st_size)
                or src.get("mtime_ns") != int(stat.st_mtime_ns)):
            return None
        if manifest.get("config") != asdict(config):
            return None
        indices = [int(i) for i in manifest.get("selected_indices") or ()]
        if not indices:
            return None
        paths = tuple(output_dir / frame_filename(i) for i in indices)
        if not all(p.is_file() for p in paths):
            return None
        return ExtractionResult(
            frames_dir=output_dir,
            manifest_path=manifest_path,
            frame_paths=paths,
            selection=None,
            reused_cached=True,
        )
    except (OSError, ValueError, KeyError, TypeError):
        return None


def extract_keyframes(
    video_path: str | Path,
    output_dir: str | Path,
    config: SelectionConfig = SelectionConfig(),
    *,
    force: bool = False,
    workers: int | None = None,
    progress: ProgressCallback | None = None,
) -> ExtractionResult:
    """Analyze ``video_path``, select sharp keyframes, and write ``frame_XXXXXX.jpg`` + manifest."""
    src = Path(video_path)
    out = Path(output_dir)
    if not force:
        cached = _cached_extraction(src, out, config)
        if cached is not None:
            if progress is not None:
                progress(len(cached.frame_paths), len(cached.frame_paths))
            return cached

    def analysis_progress(done: int, total: int) -> None:
        if progress is not None:
            progress(int(round(0.75 * done)), total)

    analysis = analyze_video(src, workers=workers, progress=analysis_progress)
    selection = select_keyframes(analysis, config)
    wanted = set(selection.selected_indices)
    last_wanted = selection.selected_indices[-1]
    total_units = analysis.frame_count
    n_workers = default_workers_numbers(workers)
    limit = max(2, n_workers * 2)

    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".frames_tmp_") as tmp_str:
        staging = Path(tmp_str)
        cap = _open_capture(src)
        written = 0
        total_sel = max(1, len(selection.selected_indices))
        try:
            with ThreadPoolExecutor(max_workers=n_workers,
                                    thread_name_prefix="vidwrite") as pool:
                pending: deque[Future[Path]] = deque()
                idx = 0
                while idx <= last_wanted:
                    if not cap.grab():
                        break
                    if idx in wanted:
                        ok, frame = cap.retrieve()
                        if not ok or frame is None:
                            raise RuntimeError(f"Failed to decode selected frame {idx} from {src}")
                        dest = staging / frame_filename(idx)
                        pending.append(pool.submit(_encode_jpeg,
                                                   (dest, frame, config.jpeg_quality)))
                        if len(pending) >= limit:
                            pending.popleft().result()
                            written += 1
                            if progress is not None:
                                frac = 0.75 + 0.25 * (written / total_sel)
                                progress(int(round(frac * total_units)), total_units)
                    idx += 1
                while pending:
                    pending.popleft().result()
                    written += 1
                    if progress is not None:
                        frac = 0.75 + 0.25 * (written / total_sel)
                        progress(int(round(frac * total_units)), total_units)
        finally:
            cap.release()

        manifest_path = staging / MANIFEST_FILENAME
        manifest = selection.to_manifest(source_path=src, config=config)
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

        shutil.rmtree(out, ignore_errors=True)
        shutil.move(str(staging), str(out))

    frame_paths = tuple(out / frame_filename(i) for i in selection.selected_indices)
    if progress is not None:
        progress(total_units, total_units)
    return ExtractionResult(
        frames_dir=out,
        manifest_path=out / MANIFEST_FILENAME,
        frame_paths=frame_paths,
        selection=selection,
        reused_cached=False,
    )


def _quantiles(values: np.ndarray) -> dict[str, float]:
    if values.size == 0:
        return {"min": 0.0, "p50": 0.0, "p90": 0.0, "p95": 0.0, "max": 0.0}
    q = np.quantile(values, [0.0, 0.50, 0.90, 0.95, 1.0])
    return {
        "min": round(float(q[0]), 4),
        "p50": round(float(q[1]), 4),
        "p90": round(float(q[2]), 4),
        "p95": round(float(q[3]), 4),
        "max": round(float(q[4]), 4),
    }
