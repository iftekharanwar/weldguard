"""Thermal video post-processing pipeline.

Treats welding videos as thermal imaging data:
- Extracts grayscale thermal channel
- Segments weld pool per frame
- Computes thermal features (pool area, symmetry, gradient, spatter)
- Tracks features across time for anomaly detection
- Applies thermal colormaps for visualization
"""
import cv2
import numpy as np
import os
from pathlib import Path
from typing import Optional


def extract_thermal_channel(frame: np.ndarray) -> np.ndarray:
    """Extract single grayscale channel from BGR frame (all channels identical)."""
    if len(frame.shape) == 3:
        return frame[:, :, 0]
    return frame


def apply_thermal_colormap(gray: np.ndarray, colormap: int = cv2.COLORMAP_INFERNO) -> np.ndarray:
    """Convert grayscale thermal to pseudo-color thermal visualization."""
    return cv2.applyColorMap(gray, colormap)


def segment_weld_pool(gray: np.ndarray, hot_thresh: int = 200, warm_thresh: int = 100):
    """Segment the molten weld pool and heat-affected zone.

    Returns:
        hot_mask: binary mask of hottest zone (molten pool)
        warm_mask: binary mask of heat-affected zone
        pool_contour: largest contour in hot zone (or None)
    """
    _, hot_mask = cv2.threshold(gray, hot_thresh, 255, cv2.THRESH_BINARY)
    _, warm_mask = cv2.threshold(gray, warm_thresh, 255, cv2.THRESH_BINARY)

    contours, _ = cv2.findContours(hot_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    pool_contour = max(contours, key=cv2.contourArea) if contours else None

    return hot_mask, warm_mask, pool_contour


def compute_frame_features(gray: np.ndarray, hot_thresh: int = 200, warm_thresh: int = 100) -> dict:
    """Compute thermal features for a single frame."""
    h, w = gray.shape
    total_pixels = h * w

    hot_mask, warm_mask, pool_contour = segment_weld_pool(gray, hot_thresh, warm_thresh)

    features = {
        "mean_intensity": float(gray.mean()),
        "max_intensity": int(gray.max()),
        "hot_pixel_ratio": float(np.sum(gray > hot_thresh) / total_pixels),
        "warm_pixel_ratio": float(np.sum((gray > warm_thresh) & (gray <= hot_thresh)) / total_pixels),
    }

    if pool_contour is not None and cv2.contourArea(pool_contour) > 10:
        area = cv2.contourArea(pool_contour)
        moments = cv2.moments(pool_contour)

        if moments["m00"] > 0:
            cx = moments["m10"] / moments["m00"]
            cy = moments["m01"] / moments["m00"]
        else:
            cx, cy = w / 2, h / 2

        x, y, bw, bh = cv2.boundingRect(pool_contour)

        # Symmetry: compare hot pixels left vs right of centroid
        left_hot = np.sum(gray[:, :int(cx)] > hot_thresh)
        right_hot = np.sum(gray[:, int(cx):] > hot_thresh)
        symmetry = min(left_hot, right_hot) / max(left_hot, right_hot) if max(left_hot, right_hot) > 0 else 1.0

        # Thermal gradient at pool edge (mean gradient magnitude around contour)
        sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        gradient_mag = np.sqrt(sobel_x**2 + sobel_y**2)

        # Create a band around the pool contour
        edge_mask = np.zeros_like(gray)
        cv2.drawContours(edge_mask, [pool_contour], -1, 255, thickness=5)
        edge_gradient = gradient_mag[edge_mask > 0]
        mean_gradient = float(edge_gradient.mean()) if len(edge_gradient) > 0 else 0.0

        # Spatter detection: small bright blobs disconnected from main pool
        all_contours, _ = cv2.findContours(hot_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        spatter_count = sum(1 for c in all_contours if 5 < cv2.contourArea(c) < area * 0.1)

        features.update({
            "pool_area": float(area),
            "pool_centroid_x": float(cx),
            "pool_centroid_y": float(cy),
            "pool_bbox_width": float(bw),
            "pool_bbox_height": float(bh),
            "pool_aspect_ratio": float(bw / bh) if bh > 0 else 0.0,
            "pool_symmetry": float(symmetry),
            "thermal_gradient": mean_gradient,
            "spatter_count": int(spatter_count),
        })
    else:
        features.update({
            "pool_area": 0.0,
            "pool_centroid_x": float(w / 2),
            "pool_centroid_y": float(h / 2),
            "pool_bbox_width": 0.0,
            "pool_bbox_height": 0.0,
            "pool_aspect_ratio": 0.0,
            "pool_symmetry": 1.0,
            "thermal_gradient": 0.0,
            "spatter_count": 0,
        })

    return features


def process_video(avi_path: str, sample_every: int = 3, max_frames: Optional[int] = None) -> list[dict]:
    """Process entire thermal video and extract per-frame features.

    Args:
        avi_path: path to AVI file
        sample_every: process every Nth frame (default 3 = ~10fps from 31fps)
        max_frames: cap on total frames to process

    Returns:
        List of feature dicts, one per sampled frame
    """
    cap = cv2.VideoCapture(str(avi_path))
    if not cap.isOpened():
        print(f"ERROR: Cannot open {avi_path}")
        return []

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 31

    all_features = []
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % sample_every == 0:
            gray = extract_thermal_channel(frame)
            feats = compute_frame_features(gray)
            feats["frame_idx"] = frame_idx
            feats["timestamp"] = frame_idx / fps
            all_features.append(feats)

            if max_frames and len(all_features) >= max_frames:
                break

        frame_idx += 1

    cap.release()
    return all_features


def detect_anomaly_frames(frame_features: list[dict], z_thresh: float = 2.0) -> list[dict]:
    """Flag frames where thermal features deviate significantly from the run's baseline.

    Returns list of anomaly events with frame index, timestamp, and reason.
    """
    if not frame_features:
        return []

    # Extract key signals
    areas = np.array([f["pool_area"] for f in frame_features])
    symmetries = np.array([f["pool_symmetry"] for f in frame_features])
    spatters = np.array([f["spatter_count"] for f in frame_features])
    hot_ratios = np.array([f["hot_pixel_ratio"] for f in frame_features])

    # Only look at frames where welding is active (pool_area > 0)
    active_mask = areas > 0
    if active_mask.sum() < 10:
        return []

    anomalies = []

    for i, f in enumerate(frame_features):
        if not active_mask[i]:
            continue

        reasons = []
        active_areas = areas[active_mask]

        # Pool area suddenly drops (possible lack of fusion)
        if f["pool_area"] < active_areas.mean() - z_thresh * active_areas.std() and active_areas.std() > 0:
            reasons.append("pool_area_drop")

        # Pool area explodes (possible burn-through / excessive penetration)
        if f["pool_area"] > active_areas.mean() + z_thresh * active_areas.std() and active_areas.std() > 0:
            reasons.append("pool_area_spike")

        # High spatter (possible burn-through, crater cracks)
        active_spatters = spatters[active_mask]
        if f["spatter_count"] > active_spatters.mean() + z_thresh * active_spatters.std() and active_spatters.std() > 0:
            reasons.append("high_spatter")

        # Asymmetric pool (possible overlap)
        if f["pool_symmetry"] < 0.5:
            reasons.append("asymmetric_pool")

        if reasons:
            anomalies.append({
                "frame_idx": f["frame_idx"],
                "timestamp": f["timestamp"],
                "reasons": reasons,
                "pool_area": f["pool_area"],
                "symmetry": f["pool_symmetry"],
                "spatter": f["spatter_count"],
            })

    return anomalies


def _draw_frame_tape(canvas, y_start, tape_w, tape_h, frame_idx, total_frames,
                     anomaly_set, margin_left=20):
    """Draw a timeline tape strip showing progress and anomaly positions."""
    x0 = margin_left
    x1 = x0 + tape_w
    y0 = y_start
    y1 = y0 + tape_h

    # Background
    cv2.rectangle(canvas, (x0, y0), (x1, y1), (40, 40, 40), -1)
    cv2.rectangle(canvas, (x0, y0), (x1, y1), (80, 80, 80), 1)

    # Draw anomaly markers as red ticks
    for af in anomaly_set:
        ax = x0 + int(af / max(total_frames, 1) * tape_w)
        cv2.line(canvas, (ax, y0), (ax, y1), (0, 0, 255), 2)

    # Progress fill (played portion in dim green)
    progress_x = x0 + int(frame_idx / max(total_frames, 1) * tape_w)
    cv2.rectangle(canvas, (x0, y0), (progress_x, y1), (30, 60, 30), -1)

    # Re-draw anomaly markers on top of progress so they're always visible
    for af in anomaly_set:
        if af <= frame_idx:
            ax = x0 + int(af / max(total_frames, 1) * tape_w)
            cv2.line(canvas, (ax, y0), (ax, y1), (0, 0, 200), 2)

    # Playhead (white triangle)
    cv2.line(canvas, (progress_x, y0 - 2), (progress_x, y1 + 2), (255, 255, 255), 2)

    # Time labels
    duration = total_frames / 31.0
    cv2.putText(canvas, "0s", (x0, y1 + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (150, 150, 150), 1)
    mid_label = f"{duration/2:.0f}s"
    cv2.putText(canvas, mid_label, (x0 + tape_w // 2 - 10, y1 + 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (150, 150, 150), 1)
    end_label = f"{duration:.0f}s"
    cv2.putText(canvas, end_label, (x1 - 25, y1 + 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (150, 150, 150), 1)

    # Legend
    cv2.rectangle(canvas, (x1 + 10, y0 + 2), (x1 + 20, y0 + 10), (0, 0, 255), -1)
    cv2.putText(canvas, "Anomaly", (x1 + 24, y0 + 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (180, 180, 180), 1)


def _draw_metrics_bar(canvas, y_start, bar_w, frame_feats, ts, is_anomaly):
    """Draw real-time metrics bar."""
    y = y_start
    bg_color = (30, 10, 10) if is_anomaly else (20, 20, 20)
    cv2.rectangle(canvas, (0, y), (bar_w, y + 30), bg_color, -1)

    pool = frame_feats.get("pool_area", 0)
    hot = frame_feats.get("hot_pixel_ratio", 0) * 100
    sym = frame_feats.get("pool_symmetry", 0)
    spt = frame_feats.get("spatter_count", 0)
    grad = frame_feats.get("thermal_gradient", 0)

    # Color-code metrics
    pool_color = (0, 255, 0) if pool > 0 else (100, 100, 100)
    spt_color = (0, 100, 255) if spt > 2 else (200, 200, 200)
    sym_color = (0, 200, 255) if sym < 0.7 else (200, 200, 200)

    metrics_text = f"t={ts:.1f}s"
    cv2.putText(canvas, metrics_text, (10, y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    cv2.putText(canvas, f"Pool: {pool:.0f}px", (120, y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, pool_color, 1)
    cv2.putText(canvas, f"Hot: {hot:.1f}%", (300, y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    cv2.putText(canvas, f"Sym: {sym:.2f}", (450, y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, sym_color, 1)
    cv2.putText(canvas, f"Spatter: {spt}", (600, y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, spt_color, 1)
    cv2.putText(canvas, f"Grad: {grad:.0f}", (760, y + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

    if is_anomaly:
        cv2.putText(canvas, "ANOMALY", (bar_w - 130, y + 20),
                     cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)


def generate_annotated_video(
    avi_path: str,
    output_path: str,
    anomaly_set: Optional[set] = None,
    prediction_label: Optional[str] = None,
    flac_path: Optional[str] = None,
) -> str:
    """Generate an annotated thermal video with overlays, metrics bar, frame tape, and optional audio.

    Layout (top to bottom):
    - Prediction label bar (35px)
    - Thermal video frame (original height)
    - Metrics bar (30px) — real-time per-frame stats
    - Frame tape (25px + 18px labels) — timeline with anomaly markers and playhead
    """
    import subprocess, shutil, tempfile

    cap = cv2.VideoCapture(str(avi_path))
    if not cap.isOpened():
        return ""

    fps = cap.get(cv2.CAP_PROP_FPS) or 31
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if anomaly_set is None:
        anomaly_set = set()

    # Extended canvas dimensions
    top_bar_h = 35
    metrics_bar_h = 30
    tape_h = 22
    tape_label_h = 18
    bottom_pad = 5
    canvas_w = orig_w
    canvas_h = orig_h + top_bar_h + metrics_bar_h + tape_h + tape_label_h + bottom_pad
    # Ensure even dimensions for H.264
    canvas_w = canvas_w if canvas_w % 2 == 0 else canvas_w + 1
    canvas_h = canvas_h if canvas_h % 2 == 0 else canvas_h + 1

    tape_margin = 20
    tape_w = canvas_w - 2 * tape_margin - 100  # leave room for legend

    tmp_video = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False).name
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(tmp_video, fourcc, fps, (canvas_w, canvas_h))

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        gray = extract_thermal_channel(frame)
        colored = apply_thermal_colormap(gray)
        hot_mask, warm_mask, pool_contour = segment_weld_pool(gray)

        # Pool contour
        if pool_contour is not None:
            cv2.drawContours(colored, [pool_contour], -1, (0, 255, 0), 2)
            bx, by, bw, bh = cv2.boundingRect(pool_contour)
            cv2.rectangle(colored, (bx, by), (bx + bw, by + bh), (0, 255, 0), 1)

        # Spatter circles
        contours, _ = cv2.findContours(hot_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        main_area = cv2.contourArea(pool_contour) if pool_contour is not None else 0
        spatter_count = 0
        for c in contours:
            a = cv2.contourArea(c)
            if 5 < a < main_area * 0.1:
                M = cv2.moments(c)
                if M["m00"] > 0:
                    ccx = int(M["m10"] / M["m00"])
                    ccy = int(M["m01"] / M["m00"])
                    cv2.circle(colored, (ccx, ccy), 8, (0, 0, 255), 2)
                    spatter_count += 1

        # Anomaly flash — red border on the thermal frame
        is_anomaly = frame_idx in anomaly_set
        if is_anomaly:
            cv2.rectangle(colored, (0, 0), (orig_w - 1, orig_h - 1), (0, 0, 255), 4)

        # Build frame features for metrics
        pool_area = cv2.contourArea(pool_contour) if pool_contour is not None else 0
        hot_ratio = float(np.sum(gray > 200) / (orig_h * orig_w))
        if pool_contour is not None and cv2.contourArea(pool_contour) > 10:
            moments = cv2.moments(pool_contour)
            pcx = moments["m10"] / max(moments["m00"], 1)
            left_hot = np.sum(gray[:, :int(pcx)] > 200)
            right_hot = np.sum(gray[:, int(pcx):] > 200)
            symmetry = min(left_hot, right_hot) / max(left_hot, right_hot) if max(left_hot, right_hot) > 0 else 1.0
        else:
            symmetry = 1.0

        frame_feats = {
            "pool_area": pool_area,
            "hot_pixel_ratio": hot_ratio,
            "pool_symmetry": symmetry,
            "spatter_count": spatter_count,
            "thermal_gradient": 0,  # skip expensive computation for video
        }

        ts = frame_idx / fps

        # ── Assemble canvas ──
        canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)

        # Top prediction bar
        bar_color = (30, 10, 50) if is_anomaly else (30, 30, 30)
        cv2.rectangle(canvas, (0, 0), (canvas_w, top_bar_h), bar_color, -1)
        if prediction_label:
            cv2.putText(canvas, f"Prediction: {prediction_label}", (10, top_bar_h - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        if is_anomaly:
            cv2.putText(canvas, "ANOMALY DETECTED", (canvas_w - 280, top_bar_h - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 80, 255), 2)

        # Place thermal frame
        canvas[top_bar_h:top_bar_h + orig_h, 0:orig_w] = colored

        # Metrics bar
        metrics_y = top_bar_h + orig_h
        _draw_metrics_bar(canvas, metrics_y, canvas_w, frame_feats, ts, is_anomaly)

        # Frame tape
        tape_y = metrics_y + metrics_bar_h + 3
        _draw_frame_tape(canvas, tape_y, tape_w, tape_h, frame_idx, total,
                         anomaly_set, margin_left=tape_margin)

        writer.write(canvas)
        frame_idx += 1

    writer.release()
    cap.release()

    # Use ffmpeg to re-encode to H.264 and optionally mux audio
    if shutil.which("ffmpeg"):
        try:
            cmd = ["ffmpeg", "-y", "-i", tmp_video]
            if flac_path and os.path.exists(str(flac_path)):
                cmd += ["-i", str(flac_path)]
            cmd += ["-c:v", "libx264", "-preset", "fast", "-crf", "23",
                    "-pix_fmt", "yuv420p"]
            if flac_path and os.path.exists(str(flac_path)):
                cmd += ["-c:a", "aac", "-b:a", "128k", "-shortest"]
            else:
                cmd += ["-an"]
            cmd.append(str(output_path))
            subprocess.run(cmd, capture_output=True, timeout=120)
            os.unlink(tmp_video)
            return str(output_path)
        except Exception:
            pass

    # ffmpeg not available — use raw mp4v
    import shutil as sh
    sh.move(tmp_video, str(output_path))
    return str(output_path)


# ══════════════════════════════════════════════════════
# TRAIL ANALYSIS — solidified weld bead behind the arc
# ══════════════════════════════════════════════════════

def segment_arc_region(gray: np.ndarray, arc_thresh: int = 200, dilate_px: int = 25):
    """Identify the welding arc/molten pool and create an exclusion mask.

    Returns:
        arc_exclusion: dilated binary mask (255 = excluded arc zone)
        arc_contour: largest hot contour (the arc/pool)
        arc_centroid: (cx, cy) of the arc or None
        arc_bbox: (x, y, w, h) of the arc or None
    """
    _, arc_mask_raw = cv2.threshold(gray, arc_thresh, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(arc_mask_raw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    arc_contour = max(contours, key=cv2.contourArea) if contours else None

    arc_centroid = None
    arc_bbox = None
    if arc_contour is not None and cv2.contourArea(arc_contour) > 10:
        M = cv2.moments(arc_contour)
        if M["m00"] > 0:
            arc_centroid = (M["m10"] / M["m00"], M["m01"] / M["m00"])
        arc_bbox = cv2.boundingRect(arc_contour)

    # Dilate to create a generous exclusion buffer
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_px * 2 + 1, dilate_px * 2 + 1))
    arc_exclusion = cv2.dilate(arc_mask_raw, kernel, iterations=1)

    return arc_exclusion, arc_contour, arc_centroid, arc_bbox


def segment_trail(gray: np.ndarray, arc_exclusion: np.ndarray,
                  trail_low: int = 80, trail_high: int = 180,
                  min_trail_area: int = 50, arc_centroid=None):
    """Detect the fresh solidified trail behind the arc.

    Looks for warm regions (trail_low < intensity <= trail_high) outside the
    arc exclusion zone, then picks the one closest to the arc.

    Returns:
        trail_mask: binary mask of the detected trail region
        trail_contour: the selected trail contour (or None)
        all_candidates: all valid warm contours found
    """
    # Warm band excluding the arc
    warm_band = ((gray > trail_low) & (gray <= trail_high)).astype(np.uint8) * 255
    trail_candidates = cv2.bitwise_and(warm_band, cv2.bitwise_not(arc_exclusion))

    # Morphological close to merge nearby trail fragments
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    trail_candidates = cv2.morphologyEx(trail_candidates, cv2.MORPH_CLOSE, close_kernel)

    contours, _ = cv2.findContours(trail_candidates, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid = [c for c in contours if cv2.contourArea(c) > min_trail_area]

    if not valid:
        return np.zeros_like(gray), None, []

    # Pick the contour closest to the arc (that's the fresh trail)
    if arc_centroid is not None:
        def min_dist_to_arc(contour):
            pts = contour.reshape(-1, 2).astype(float)
            dists = np.sqrt((pts[:, 0] - arc_centroid[0])**2 + (pts[:, 1] - arc_centroid[1])**2)
            return dists.min()
        trail_contour = min(valid, key=min_dist_to_arc)
    else:
        trail_contour = max(valid, key=cv2.contourArea)

    trail_mask = np.zeros_like(gray)
    cv2.drawContours(trail_mask, [trail_contour], -1, 255, -1)

    return trail_mask, trail_contour, valid


def compute_trail_features(gray: np.ndarray, trail_mask: np.ndarray,
                           trail_contour, arc_centroid=None) -> dict:
    """Compute quality metrics for the detected trail region."""
    zero_feats = {k: 0.0 for k in [
        "trail_area", "trail_width_mean", "trail_width_std", "trail_length",
        "trail_aspect_ratio", "trail_temp_mean", "trail_temp_std",
        "trail_temp_max", "trail_temp_min", "trail_temp_gradient",
        "trail_uniformity", "trail_cooling_rate",
        "trail_centroid_x", "trail_centroid_y", "trail_distance_from_arc",
    ]}

    if trail_contour is None or cv2.contourArea(trail_contour) < 10:
        return zero_feats

    features = {}
    features["trail_area"] = float(cv2.contourArea(trail_contour))

    # Oriented bounding box for width/length
    rect = cv2.minAreaRect(trail_contour)
    box_w, box_h = rect[1]
    trail_width = min(box_w, box_h) if min(box_w, box_h) > 0 else 1.0
    trail_length = max(box_w, box_h)
    features["trail_length"] = float(trail_length)
    features["trail_aspect_ratio"] = float(trail_length / trail_width) if trail_width > 0 else 0.0

    # Temperature stats within trail
    trail_pixels = gray[trail_mask > 0]
    if len(trail_pixels) == 0:
        return zero_feats

    features["trail_temp_mean"] = float(trail_pixels.mean())
    features["trail_temp_std"] = float(trail_pixels.std())
    features["trail_temp_max"] = float(trail_pixels.max())
    features["trail_temp_min"] = float(trail_pixels.min())
    features["trail_uniformity"] = float(
        1.0 - trail_pixels.std() / trail_pixels.mean()
    ) if trail_pixels.mean() > 0 else 0.0

    # Gradient magnitude within trail (cooling uniformity)
    sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    grad_mag = np.sqrt(sobel_x**2 + sobel_y**2)
    trail_grad = grad_mag[trail_mask > 0]
    features["trail_temp_gradient"] = float(trail_grad.mean()) if len(trail_grad) > 0 else 0.0

    # Centroid
    M = cv2.moments(trail_contour)
    tcx = M["m10"] / M["m00"] if M["m00"] > 0 else 0
    tcy = M["m01"] / M["m00"] if M["m00"] > 0 else 0
    features["trail_centroid_x"] = float(tcx)
    features["trail_centroid_y"] = float(tcy)

    # Width uniformity via cross-section scanning
    x, y, bw, bh = cv2.boundingRect(trail_contour)
    widths = []
    for row in range(y, min(y + bh, gray.shape[0])):
        row_mask = trail_mask[row, x:min(x + bw, gray.shape[1])]
        nonzero = np.where(row_mask > 0)[0]
        if len(nonzero) > 0:
            widths.append(nonzero[-1] - nonzero[0] + 1)
    if widths:
        features["trail_width_mean"] = float(np.mean(widths))
        features["trail_width_std"] = float(np.std(widths))
    else:
        features["trail_width_mean"] = float(trail_width)
        features["trail_width_std"] = 0.0

    # Cooling rate: intensity vs distance from arc
    if arc_centroid is not None:
        ys, xs = np.where(trail_mask > 0)
        dists = np.sqrt((xs - arc_centroid[0])**2 + (ys - arc_centroid[1])**2)
        intensities = gray[ys, xs].astype(float)
        if len(dists) > 10 and dists.std() > 0:
            slope = np.polyfit(dists, intensities, 1)[0]
            features["trail_cooling_rate"] = float(slope)
        else:
            features["trail_cooling_rate"] = 0.0
        features["trail_distance_from_arc"] = float(
            np.sqrt((tcx - arc_centroid[0])**2 + (tcy - arc_centroid[1])**2))
    else:
        features["trail_cooling_rate"] = 0.0
        features["trail_distance_from_arc"] = 0.0

    return features


def render_trail_frame(gray: np.ndarray, arc_exclusion: np.ndarray,
                       trail_mask: np.ndarray, trail_contour,
                       trail_feats: dict, label_text: str = None) -> np.ndarray:
    """Render a frame with arc exclusion overlay and trail highlight."""
    colored = apply_thermal_colormap(gray)

    # Arc exclusion overlay — dim with red tint
    arc_zone = arc_exclusion > 0
    if arc_zone.any():
        overlay = colored.copy()
        overlay[arc_zone] = (overlay[arc_zone].astype(float) * 0.3 +
                             np.array([0, 0, 180], dtype=float) * 0.7).astype(np.uint8)
        colored = overlay
        # Draw X hatching over the arc bounding rect
        arc_cnts, _ = cv2.findContours(arc_exclusion, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in arc_cnts:
            bx, by, bw, bh = cv2.boundingRect(c)
            cv2.line(colored, (bx, by), (bx + bw, by + bh), (0, 0, 255), 2)
            cv2.line(colored, (bx + bw, by), (bx, by + bh), (0, 0, 255), 2)
        cv2.putText(colored, "ARC EXCLUDED", (bx, by - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1)

    # Trail highlight — cyan semi-transparent fill + border
    if trail_contour is not None:
        trail_overlay = colored.copy()
        cv2.drawContours(trail_overlay, [trail_contour], -1, (255, 255, 0), -1)  # cyan fill
        cv2.addWeighted(trail_overlay, 0.3, colored, 0.7, 0, colored)
        cv2.drawContours(colored, [trail_contour], -1, (255, 255, 0), 2)  # cyan border

        # Trail label
        M = cv2.moments(trail_contour)
        if M["m00"] > 0:
            tx = int(M["m10"] / M["m00"])
            ty = int(M["m01"] / M["m00"])
            cv2.putText(colored, "TRAIL", (tx - 20, ty - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2)

    # Top label
    if label_text:
        cv2.putText(colored, label_text, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

    # Bottom metrics
    h_frame = gray.shape[0]
    tw = trail_feats.get("trail_width_mean", 0)
    tu = trail_feats.get("trail_uniformity", 0)
    tc = trail_feats.get("trail_cooling_rate", 0)
    ta = trail_feats.get("trail_area", 0)
    cv2.putText(colored, f"Width: {tw:.1f}px", (10, h_frame - 70),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(colored, f"Uniformity: {tu:.2f}", (10, h_frame - 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(colored, f"Cooling: {tc:.2f}/px", (10, h_frame - 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(colored, f"Trail: {ta:.0f}px", (10, h_frame - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    return colored


def process_video_trail(avi_path: str, sample_every: int = 3,
                        arc_thresh: int = 200, trail_low: int = 80,
                        trail_high: int = 180, dilate_px: int = 25,
                        max_frames: Optional[int] = None) -> list[dict]:
    """Process video extracting per-frame trail features.

    Analogous to process_video() but focused on the solidified trail
    behind the welding arc.
    """
    cap = cv2.VideoCapture(str(avi_path))
    if not cap.isOpened():
        return []

    fps = cap.get(cv2.CAP_PROP_FPS) or 31
    all_features = []
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % sample_every == 0:
            gray = extract_thermal_channel(frame)
            arc_exclusion, _, arc_centroid, _ = segment_arc_region(
                gray, arc_thresh=arc_thresh, dilate_px=dilate_px)
            trail_mask, trail_contour, _ = segment_trail(
                gray, arc_exclusion, trail_low=trail_low, trail_high=trail_high,
                arc_centroid=arc_centroid)
            feats = compute_trail_features(gray, trail_mask, trail_contour, arc_centroid)
            feats["frame_idx"] = frame_idx
            feats["timestamp"] = frame_idx / fps
            all_features.append(feats)

            if max_frames and len(all_features) >= max_frames:
                break

        frame_idx += 1

    cap.release()
    return all_features


if __name__ == "__main__":
    import sys
    test_path = sys.argv[1] if len(sys.argv) > 1 else "/Users/iftekharanwar/Desktop/hackathondata/hackathon data/good_weld/good_weld_08_17_22_plane_plate/08-17-22-0011-00/08-17-22-0011-00.avi"

    print(f"Processing: {test_path}")
    features = process_video(test_path, sample_every=5)
    print(f"Extracted features for {len(features)} frames")

    anomalies = detect_anomaly_frames(features)
    print(f"Detected {len(anomalies)} anomaly frames")
    for a in anomalies[:5]:
        print(f"  t={a['timestamp']:.1f}s: {a['reasons']}")
