"""Local automatic streamer facecam detection using FFmpeg fast sampling,
multi-cascade face clustering, and temporal static-border box snapping."""

import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from statistics import median
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .config import FFMPEG_BIN

try:
    import cv2
except Exception as exc:  # pragma: no cover - depends on host environment
    cv2 = None
    _CV2_IMPORT_ERROR = exc
else:
    _CV2_IMPORT_ERROR = None


def _probe_video_info(video_path: str) -> Tuple[int, int, float]:
    ffprobe = FFMPEG_BIN.replace("ffmpeg", "ffprobe") if "ffmpeg" in FFMPEG_BIN else "ffprobe"
    try:
        out = subprocess.check_output(
            [
                ffprobe, "-v", "error",
                "-select_streams", "v:0",
                "-show_entries", "stream=width,height:format=duration",
                "-of", "json",
                str(video_path),
            ],
            stderr=subprocess.DEVNULL,
            timeout=10,
        )
        data = json.loads(out.decode("utf-8", errors="ignore"))
        stream = (data.get("streams") or [{}])[0]
        w = int(stream.get("width", 0) or 0)
        h = int(stream.get("height", 0) or 0)
        dur = float((data.get("format") or {}).get("duration", 0.0) or 0.0)
        if w > 0 and h > 0:
            return w, h, dur
    except Exception:
        pass

    if cv2 is not None:
        cap = cv2.VideoCapture(str(video_path))
        if cap.isOpened():
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0)
            frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            dur = frames / fps if fps > 0 and frames > 0 else 0.0
            cap.release()
            return w, h, dur
    return 0, 0, 0.0


def _fetch_single_frame(video_path: str, t: float) -> Optional[np.ndarray]:
    try:
        raw = subprocess.check_output(
            [
                FFMPEG_BIN, "-v", "error",
                "-ss", f"{t:.2f}",
                "-i", str(video_path),
                "-vframes", "1",
                "-f", "image2pipe",
                "-vcodec", "mjpeg",
                "-",
            ],
            stderr=subprocess.DEVNULL,
            timeout=8,
        )
        arr = np.frombuffer(raw, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is not None and img.size > 0:
            return img
    except Exception:
        pass
    return None


def _sample_frames_fast(
    video_path: str,
    duration: float,
    sample_count: int,
    start_time: Optional[float] = None,
    end_time: Optional[float] = None,
) -> List[np.ndarray]:
    """Extract evenly spaced frames via parallel input-side FFmpeg seeking."""
    if start_time is not None and end_time is not None and end_time > start_time + 1.0:
        span = end_time - start_time
        lo = start_time + span * 0.10
        hi = max(lo + 0.5, end_time - span * 0.10)
        timestamps = np.linspace(lo, hi, max(2, sample_count)).tolist()
    elif duration > 4.0:
        lo = min(duration * 0.08, 30.0)
        hi = max(lo + 1.0, duration * 0.90)
        timestamps = np.linspace(lo, hi, max(2, sample_count)).tolist()
    else:
        timestamps = [0.0]

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda ts: _fetch_single_frame(video_path, ts), timestamps))
    frames = [f for f in results if f is not None]

    if frames:
        return frames

    # Fallback to OpenCV reader for short or unusual containers.
    cap = cv2.VideoCapture(str(video_path))
    if cap.isOpened():
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        for i in range(max(1, sample_count)):
            if total > 1:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int((total - 1) * i / max(1, sample_count - 1)))
            ok, frame = cap.read()
            if ok and frame is not None:
                frames.append(frame)
        cap.release()
    return frames


def _load_cascades() -> List[Tuple[str, Any, bool]]:
    loaded = []
    specs = [
        ("frontal_default", "haarcascade_frontalface_default.xml", False),
        ("frontal_alt2", "haarcascade_frontalface_alt2.xml", False),
        ("profile", "haarcascade_profileface.xml", True),
    ]
    for name, filename, check_flip in specs:
        c = cv2.CascadeClassifier(cv2.data.haarcascades + filename)
        if not c.empty():
            loaded.append((name, c, check_flip))
    return loaded


def _iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    if inter == 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return inter / max(1, union)


def _detect_faces_in_frame(
    gray: np.ndarray,
    cascades: List[Tuple[str, Any, bool]],
    scale_back: float,
    src_w: int,
    src_h: int
) -> List[Tuple[int, int, int, int, float]]:
    h, w = gray.shape[:2]
    min_sz = max(24, int(min(w, h) * 0.032))
    raw_boxes: List[Tuple[int, int, int, int, float]] = []

    for name, cascade, check_flip in cascades:
        weight = 1.2 if "frontal" in name else 0.85
        neighbors = 4 if "default" in name else 3
        faces = cascade.detectMultiScale(gray, scaleFactor=1.08, minNeighbors=neighbors, minSize=(min_sz, min_sz))
        for (x, y, fw, fh) in faces:
            raw_boxes.append((int(x * scale_back), int(y * scale_back), int(fw * scale_back), int(fh * scale_back), weight))

        if check_flip:
            flipped = cv2.flip(gray, 1)
            p_faces = cascade.detectMultiScale(flipped, scaleFactor=1.1, minNeighbors=4, minSize=(min_sz, min_sz))
            for (x, y, fw, fh) in p_faces:
                orig_x = w - (x + fw)
                raw_boxes.append((int(orig_x * scale_back), int(y * scale_back), int(fw * scale_back), int(fh * scale_back), 0.8))

    # Keep plausible webcam face sizes (2.5% .. 36% of source width) and deduplicate per frame.
    filtered = [
        b for b in raw_boxes
        if 0.025 * src_w <= b[2] <= 0.36 * src_w and 0.035 * src_h <= b[3] <= 0.50 * src_h
    ]
    filtered.sort(key=lambda b: b[4] * b[2] * b[3], reverse=True)

    deduped: List[Tuple[int, int, int, int, float]] = []
    for box in filtered:
        if all(_iou(box[:4], kept[:4]) < 0.35 for kept in deduped):
            deduped.append(box)
    return deduped


def _edge_bonus(cx: float, cy: float, src_w: int, src_h: int) -> float:
    """Streamer webcams usually sit along an edge/corner rather than dead center."""
    nx, ny = cx / max(1, src_w), cy / max(1, src_h)
    horiz_edge = (nx <= 0.34) or (nx >= 0.66)
    vert_edge = (ny <= 0.34) or (ny >= 0.66)
    if horiz_edge and vert_edge:
        return 1.35
    if horiz_edge or vert_edge:
        return 1.20
    # Center screen faces in gameplay are very often NPCs/cutscenes.
    if 0.38 <= nx <= 0.62 and 0.30 <= ny <= 0.72:
        return 0.60
    return 0.95


def _detect_static_webcam_box(
    frames: List[np.ndarray],
    face_box: Tuple[int, int, int, int],
    src_w: int,
    src_h: int
) -> Optional[Tuple[int, int, int, int]]:
    """
    Detect a persistent rectangular webcam frame around the face using
    temporal median edge maps (gameplay moves across frames; webcam borders stay fixed).
    """
    if len(frames) < 3:
        return None

    fx, fy, fw, fh = face_box
    fcx, fcy = fx + fw / 2.0, fy + fh / 2.0

    work_w = min(960, src_w)
    scale = work_w / float(src_w)
    work_h = int(round(src_h * scale))

    # 30th percentile across frames isolates edges present in >=70% of frames.
    grays = []
    gx_list = []
    gy_list = []
    for img in frames:
        resized = cv2.resize(img, (work_w, work_h), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY).astype(np.float32)
        grays.append(gray)
        gx_list.append(np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)))
        gy_list.append(np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)))

    stack = np.stack(grays, axis=0)
    t_mad = np.median(np.abs(stack - np.median(stack, axis=0)), axis=0)
    persist_gx = np.percentile(np.stack(gx_list, axis=0), 30, axis=0)
    persist_gy = np.percentile(np.stack(gy_list, axis=0), 30, axis=0)

    sx = int(round(fx * scale))
    sy = int(round(fy * scale))
    sw = max(8, int(round(fw * scale)))
    sh = max(8, int(round(fh * scale)))
    scx, scy = sx + sw // 2, sy + sh // 2

    # Expected webcam box bounds around face
    min_bx = max(0, scx - int(work_w * 0.28))
    max_bx = min(work_w - 1, scx + int(work_w * 0.28))
    min_by = max(0, scy - int(work_h * 0.28))
    max_by = min(work_h - 1, scy + int(work_h * 0.32))

    # Measure static webcam region vs changing gameplay around the face center
    y_band_lo = max(0, sy - int(sh * 0.30))
    y_band_hi = min(work_h, sy + int(sh * 1.25))
    x_band_lo = max(0, sx - int(sw * 0.65))
    x_band_hi = min(work_w, sx + int(sw * 1.65))

    if y_band_hi <= y_band_lo or x_band_hi <= x_band_lo:
        return None

    v_profile = np.percentile(persist_gx[y_band_lo:y_band_hi, :], 60, axis=0)
    h_profile = np.percentile(persist_gy[:, x_band_lo:x_band_hi], 60, axis=1)
    # Temporal activity profile: low inside static room, jumps sharply outside webcam box.
    x_act = np.median(t_mad[y_band_lo:y_band_hi, :], axis=0)
    y_act = np.median(t_mad[:, x_band_lo:x_band_hi], axis=1)

    # Combine persistent edge + temporal activity step across boundary (gameplay <-> room)
    pad_w = max(4, int(work_w * 0.015))
    v_score = np.zeros(work_w, dtype=np.float32)
    h_score = np.zeros(work_h, dtype=np.float32)
    for x in range(pad_w, work_w - pad_w):
        left_dyn = float(np.mean(x_act[max(0, x - pad_w):x]))
        right_dyn = float(np.mean(x_act[x + 1:min(work_w, x + 1 + pad_w)]))
        # Left border wants high-left / low-right; right border wants low-left / high-right.
        v_score[x] = float(v_profile[x]) + abs(left_dyn - right_dyn) * 2.5
    for y in range(pad_w, work_h - pad_w):
        top_dyn = float(np.mean(y_act[max(0, y - pad_w):y]))
        bot_dyn = float(np.mean(y_act[y + 1:min(work_h, y + 1 + pad_w)]))
        h_score[y] = float(h_profile[y]) + abs(top_dyn - bot_dyn) * 2.5

    left_zone = range(min_bx, max(min_bx, sx - int(sw * 0.15)))
    right_zone = range(min(max_bx, sx + int(sw * 1.15)), max_bx)
    top_zone = range(min_by, max(min_by, sy - int(sh * 0.10)))
    bot_zone = range(min(max_by, sy + int(sh * 1.15)), max_by)

    v_thresh = max(14.0, float(np.percentile(v_score, 85)))
    h_thresh = max(14.0, float(np.percentile(h_score, 85)))

    # Score directional boundary transitions specifically
    left_cands = [x for x in left_zone if v_score[x] >= v_thresh and np.mean(x_act[max(0, x - pad_w):x]) >= np.mean(x_act[x:min(work_w, x + pad_w)]) * 1.05 - 0.5]
    right_cands = [x for x in right_zone if v_score[x] >= v_thresh and np.mean(x_act[x:min(work_w, x + pad_w)]) >= np.mean(x_act[max(0, x - pad_w):x]) * 1.05 - 0.5]
    top_cands = [y for y in top_zone if h_score[y] >= h_thresh and np.mean(y_act[max(0, y - pad_w):y]) >= np.mean(y_act[y:min(work_h, y + pad_w)]) * 1.05 - 0.5]
    bot_cands = [y for y in bot_zone if h_score[y] >= h_thresh and np.mean(y_act[y:min(work_h, y + pad_w)]) >= np.mean(y_act[max(0, y - pad_w):y]) * 1.05 - 0.5]

    left_x = max(left_cands, key=lambda x: v_score[x]) if left_cands else (0 if sx < work_w * 0.14 else None)
    right_x = max(right_cands, key=lambda x: v_score[x]) if right_cands else (work_w - 1 if (work_w - (sx + sw)) < work_w * 0.14 else None)
    top_y = max(top_cands, key=lambda y: h_score[y]) if top_cands else (0 if sy < work_h * 0.14 else None)
    bottom_y = max(bot_cands, key=lambda y: h_score[y]) if bot_cands else (work_h - 1 if (work_h - (sy + sh)) < work_h * 0.14 else None)

    if None in (left_x, right_x, top_y, bottom_y):
        return None

    bw = int(round((right_x - left_x) / scale))
    bh = int(round((bottom_y - top_y) / scale))
    bx = int(round(left_x / scale))
    by = int(round(top_y / scale))

    # Validate webcam box geometry relative to frame and detected face.
    if not (0.12 * src_w <= bw <= 0.48 * src_w and 0.12 * src_h <= bh <= 0.58 * src_h):
        return None
    if not (bx <= fcx <= bx + bw and by <= fcy <= by + bh):
        return None

    # Verify interior stability vs changing gameplay outside the box.
    # A static webcam overlay has noticeably lower temporal variance than surrounding gameplay.
    sbx1 = max(0, int(round(bx * scale)))
    sby1 = max(0, int(round(by * scale)))
    sbx2 = min(work_w, int(round((bx + bw) * scale)))
    sby2 = min(work_h, int(round((by + bh) * scale)))
    if sbx2 > sbx1 + 8 and sby2 > sby1 + 8:
        box_mad = t_mad[sby1:sby2, sbx1:sbx2]
        mask = np.ones((sby2 - sby1, sbx2 - sbx1), dtype=bool)
        # Exclude the moving head/face region from static-room variance check.
        fx1 = max(0, sx - sbx1)
        fy1 = max(0, sy - sby1)
        fx2 = min(sbx2 - sbx1, (sx + sw) - sbx1)
        fy2 = min(sby2 - sby1, (sy + sh) - sby1)
        if fx2 > fx1 and fy2 > fy1:
            mask[fy1:fy2, fx1:fx2] = False
        bg_vals = box_mad[mask] if np.any(mask) else box_mad.ravel()
        interior_mad = float(np.median(bg_vals))
        outer_mask = np.ones_like(t_mad, dtype=bool)
        outer_mask[sby1:sby2, sbx1:sbx2] = False
        outer_mad = float(np.median(t_mad[outer_mask])) if np.any(outer_mask) else interior_mad
        if interior_mad > 12.0 or (outer_mad > 4.0 and interior_mad > outer_mad * 0.78):
            return None

    # Shave ~2.5% border padding to cleanly exclude colored overlay outlines.
    inset_x = max(2, int(bw * 0.025))
    inset_y = max(2, int(bh * 0.025))
    bx = max(0, bx + inset_x)
    by = max(0, by + inset_y)
    bw = max(fw + 20, bw - 2 * inset_x)
    bh = max(fh + 20, bh - 2 * inset_y)
    return bx, by, min(bw, src_w - bx), min(bh, src_h - by)


def _has_skin_tone(frames: List[np.ndarray], items: List[Tuple[int, int, int, int, int, float]]) -> bool:
    """Confirm detected face ROI contains plausible human skin pixels (rejects UI badges/icons)."""
    ratios = []
    for f_idx, fx, fy, fw, fh, _ in items[:5]:
        if f_idx >= len(frames):
            continue
        img = frames[f_idx]
        H, W = img.shape[:2]
        x1, y1 = max(0, fx), max(0, fy)
        x2, y2 = min(W, fx + fw), min(H, fy + fh)
        if x2 <= x1 + 4 or y2 <= y1 + 4:
            continue
        roi = img[y1:y2, x1:x2]
        ycrcb = cv2.cvtColor(roi, cv2.COLOR_BGR2YCrCb)
        skin = cv2.inRange(ycrcb, np.array([30, 133, 77], dtype=np.uint8), np.array([255, 178, 132], dtype=np.uint8))
        ratios.append(float(np.count_nonzero(skin)) / float(skin.size))
    return bool(ratios and max(ratios) >= 0.08 and median(ratios) >= 0.04)


def _refine_box_for_face(
    bx: int,
    by: int,
    bw: int,
    bh: int,
    med_x: int,
    med_y: int,
    med_w: int,
    med_h: int,
    src_w: int,
    src_h: int,
    target_ratio: float,
) -> Tuple[int, int, int, int]:
    """
    Ensure the face is never clipped at the top/bottom/sides and that the crop
    aspect ratio aligns closely with the 1080x736 top facecam panel so FFmpeg's
    final scale+crop doesn't slice off the streamer's head or chin.
    """
    min_top_pad = max(12, int(round(med_h * 0.28)))
    min_bot_pad = max(16, int(round(med_h * 0.45)))
    min_side_pad = max(12, int(round(med_w * 0.30)))

    # Expand if the detected box clips the head, chin, or sides.
    x1 = min(bx, max(0, med_x - min_side_pad))
    y1 = min(by, max(0, med_y - min_top_pad))
    x2 = max(bx + bw, min(src_w, med_x + med_w + min_side_pad))
    y2 = max(by + bh, min(src_h, med_y + med_h + min_bot_pad))

    w = max(64, x2 - x1)
    h = max(64, y2 - y1)

    # Adjust aspect ratio gently toward target_ratio without shrinking below safe face bounds.
    cur_ratio = w / float(max(1, h))
    face_cx = med_x + med_w / 2.0
    face_cy = med_y + med_h / 2.0

    if cur_ratio > target_ratio * 1.18:
        # Box is much wider than target_ratio: trim excess background horizontally around face center,
        # or slightly expand height if needed.
        desired_w = max(int(round(h * target_ratio)), med_w + 2 * min_side_pad)
        if desired_w < w:
            w = desired_w
            x1 = int(round(face_cx - w / 2.0))
    elif cur_ratio < target_ratio * 0.82:
        desired_w = min(src_w, int(round(h * target_ratio)))
        if desired_w > w:
            w = desired_w
            x1 = int(round(face_cx - w / 2.0))

    w = min(w, src_w)
    h = min(h, src_h)
    x1 = max(0, min(x1, src_w - w))
    y1 = max(0, min(y1, src_h - h))

    # Final safety check: if clamping pushed the face out, recenter within bounds.
    if y1 > med_y - min_top_pad:
        y1 = max(0, med_y - min_top_pad)
    if y1 + h < min(src_h, med_y + med_h + min_bot_pad):
        h = min(src_h - y1, max(h, med_y + med_h + min_bot_pad - y1))

    return x1, y1, w, h


def detect_facecam_crop(
    video_path,
    sample_count: int = 8,
    padding: float = 0.35,
    start_time: Optional[float] = None,
    end_time: Optional[float] = None,
    target_aspect: float = 1080.0 / 736.0,
):
    """
    Automatically detect the streamer's webcam region across sampled frames:
      1. Fast FFmpeg frame sampling across 8%..90% of video duration (or clip window)
      2. Multi-cascade frontal + profile face detection
      3. Spatial consistency clustering (filters out moving NPC/cutscene faces)
      4. Temporal static-border snapping OR ergonomic head-and-shoulders framing
      5. Face-containment verification so head/chin are never clipped
    """
    if cv2 is None:
        print(f"[Facecam] OpenCV unavailable; skipping automatic detection: {_CV2_IMPORT_ERROR}")
        return None
    if not hasattr(cv2, "CascadeClassifier") or not getattr(getattr(cv2, "data", None), "haarcascades", None):
        print("[Facecam] OpenCV Haar cascade data is unavailable; skipping automatic detection")
        return None

    src_w, src_h, duration = _probe_video_info(str(video_path))
    if src_w <= 0 or src_h <= 0:
        print("[Facecam] Could not read video dimensions; skipping automatic detection")
        return None

    cascades = _load_cascades()
    if not cascades:
        print("[Facecam] No face Haar cascades could be loaded")
        return None

    frames = _sample_frames_fast(
        str(video_path),
        duration,
        max(6, int(sample_count)),
        start_time=start_time,
        end_time=end_time,
    )
    if not frames:
        print("[Facecam] Could not sample frames; skipping automatic detection")
        return None

    # Downscale analysis frames to max width 1280 for fast, accurate Haar detection.
    scale_w = min(1280, src_w)
    scale_back = src_w / float(scale_w)
    scale_h = int(round(src_h / scale_back))

    frame_detections: List[Tuple[int, int, int, int, int, float]] = []
    for f_idx, img in enumerate(frames):
        resized = cv2.resize(img, (scale_w, scale_h), interpolation=cv2.INTER_AREA) if src_w != scale_w else img
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        faces = _detect_faces_in_frame(gray, cascades, scale_back, src_w, src_h)
        for (fx, fy, fw, fh, weight) in faces:
            frame_detections.append((f_idx, fx, fy, fw, fh, weight))

    if not frame_detections:
        return None

    # Cluster detections across frames by normalized center proximity.
    clusters: List[Dict[str, Any]] = []
    for det in frame_detections:
        f_idx, fx, fy, fw, fh, weight = det
        cx, cy = fx + fw / 2.0, fy + fh / 2.0
        assigned = False
        for cl in clusters:
            dist = max(abs(cx - cl["cx"]) / src_w, abs(cy - cl["cy"]) / src_h)
            size_ratio = max(fw, cl["fw"]) / max(1.0, min(fw, cl["fw"]))
            if dist <= 0.085 and size_ratio <= 2.1:
                cl["items"].append(det)
                cl["frames"].add(f_idx)
                n = len(cl["items"])
                cl["cx"] = ((cl["cx"] * (n - 1)) + cx) / n
                cl["cy"] = ((cl["cy"] * (n - 1)) + cy) / n
                cl["fw"] = ((cl["fw"] * (n - 1)) + fw) / n
                assigned = True
                break
        if not assigned:
            clusters.append({
                "items": [det],
                "frames": {f_idx},
                "cx": cx,
                "cy": cy,
                "fw": float(fw),
            })

    # Rank clusters by frame consistency and edge/corner likelihood.
    min_frames_req = 3 if len(frames) >= 6 else (2 if len(frames) >= 4 else 1)
    valid_clusters = [c for c in clusters if len(c["frames"]) >= min_frames_req]
    if not valid_clusters:
        return None

    def _cluster_score(cl: Dict[str, Any]) -> float:
        consistency = len(cl["frames"])
        avg_weight = sum(x[5] for x in cl["items"]) / len(cl["items"])
        return consistency * avg_weight * _edge_bonus(cl["cx"], cl["cy"], src_w, src_h)

    best_cluster = max(valid_clusters, key=_cluster_score)
    if not _has_skin_tone(frames, best_cluster["items"]):
        return None
    med_x = int(round(median(x[1] for x in best_cluster["items"])))
    med_y = int(round(median(x[2] for x in best_cluster["items"])))
    med_w = int(round(median(x[3] for x in best_cluster["items"])))
    med_h = int(round(median(x[4] for x in best_cluster["items"])))

    # Try static webcam border snapping FIRST on the primary streamer cluster.
    snapped = _detect_static_webcam_box(frames, (med_x, med_y, med_w, med_h), src_w, src_h)

    # Reject low-confidence clusters (< 35% of frames) unless a static webcam box confirmed it.
    if snapped is None and len(best_cluster["frames"]) < max(3, int(round(len(frames) * 0.35))):
        return None

    # Only check for a co-streamer if no single-box webcam border was found.
    co_cluster = None
    if snapped is None:
        min_co_frames = max(3, int(round(len(best_cluster["frames"]) * 0.55)))
        for cl in valid_clusters:
            if cl is best_cluster or len(cl["frames"]) < min_co_frames:
                continue
            if (
                abs(cl["cy"] - best_cluster["cy"]) <= 0.12 * src_h
                and abs(cl["cx"] - best_cluster["cx"]) <= 0.28 * src_w
                and _has_skin_tone(frames, cl["items"])
            ):
                co_cluster = cl
                break

    if snapped is not None:
        x, y, w, h = _refine_box_for_face(
            snapped[0], snapped[1], snapped[2], snapped[3],
            med_x, med_y, med_w, med_h,
            src_w, src_h, target_aspect,
        )
        method = "static_webcam_box"
    else:
        # Build clean head-and-shoulders framing box matching target_aspect (default 1080:736 = ~1.467).
        target_ratio = float(target_aspect)
        if co_cluster is not None:
            cx2 = int(round(median(x[1] for x in co_cluster["items"])))
            cy2 = int(round(median(x[2] for x in co_cluster["items"])))
            cw2 = int(round(median(x[3] for x in co_cluster["items"])))
            ch2 = int(round(median(x[4] for x in co_cluster["items"])))
            u_x1 = min(med_x, cx2)
            u_y1 = min(med_y, cy2)
            u_x2 = max(med_x + med_w, cx2 + cw2)
            u_y2 = max(med_y + med_h, cy2 + ch2)
            uw, uh = u_x2 - u_x1, u_y2 - u_y1
            face_cx = (u_x1 + u_x2) / 2.0
            pad_top = int(round(uh * 0.45))
            pad_bot = int(round(uh * 1.05))
            h = max(int(round(uh + pad_top + pad_bot)), int(round(src_h * 0.26)))
            w = max(int(round(uw * 1.45)), int(round(h * target_ratio)))
            h = max(h, int(round(w / target_ratio)))
            x = int(round(face_cx - w / 2.0))
            y = max(0, u_y1 - pad_top)
            method = "dual_streamer_framing"
        else:
            pad_top = int(round(med_h * 0.45))
            pad_bot = int(round(med_h * (1.15 + padding * 0.25)))
            h = max(int(round(med_h + pad_top + pad_bot)), int(round(src_h * 0.24)))
            w = int(round(h * target_ratio))
            face_cx = med_x + med_w / 2.0
            x = int(round(face_cx - w / 2.0))
            y = med_y - pad_top
            method = "head_shoulders_framing"

        # Clamp strictly within source dimensions.
        w = min(w, src_w)
        h = min(h, src_h)
        x = max(0, min(x, src_w - w))
        y = max(0, min(y, src_h - h))

    # Even dimensions for clean YUV420p H.264 cropping.
    x = max(0, x & ~1)
    y = max(0, y & ~1)
    w = max(64, (min(w, src_w - x)) & ~1)
    h = max(64, (min(h, src_h - y)) & ~1)

    confidence = round(len(best_cluster["frames"]) / max(1, len(frames)), 2)
    return {
        "x": int(x),
        "y": int(y),
        "w": int(w),
        "h": int(h),
        "detections": len(best_cluster["frames"]),
        "total_samples": len(frames),
        "confidence": confidence,
        "method": method,
        "status": "detected" if confidence >= 0.45 else "low_confidence",
        "source_w": src_w,
        "source_h": src_h,
        "duration": duration,
    }
