from __future__ import annotations

from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
import pandas as pd

try:
    import torch
    import torch.nn as nn
    from torchvision import models
except Exception:  # pragma: no cover
    torch = None
    nn = None
    models = None

try:
    import librosa
except Exception:  # pragma: no cover
    librosa = None

try:
    from PIL import Image
except Exception:  # pragma: no cover
    Image = None


def _require_deps() -> None:
    missing = []
    if torch is None or models is None:
        missing.append("torch/torchvision")
    if librosa is None:
        missing.append("librosa")
    if Image is None:
        missing.append("Pillow")
    if missing:
        raise RuntimeError(
            "Missing deep feature dependencies: " + ", ".join(missing) +
            ". Use the project venv with torch installed."
        )


class ResNet18Embedder:
    def __init__(self, device: str | None = None) -> None:
        _require_deps()
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        weights = models.ResNet18_Weights.IMAGENET1K_V1
        model = models.resnet18(weights=weights)
        self.preprocess = weights.transforms()
        self.backbone = nn.Sequential(*list(model.children())[:-1]).to(self.device).eval()

    @torch.no_grad()
    def embed_images(self, images_rgb: list[np.ndarray], batch_size: int = 16) -> np.ndarray:
        if not images_rgb:
            return np.zeros((0, 512), dtype=np.float32)

        chunks: list[np.ndarray] = []
        for i in range(0, len(images_rgb), batch_size):
            batch_imgs = images_rgb[i : i + batch_size]
            tensors = []
            for img in batch_imgs:
                pil = Image.fromarray(img)
                t = self.preprocess(pil)
                tensors.append(t)
            x = torch.stack(tensors).to(self.device)
            z = self.backbone(x).squeeze(-1).squeeze(-1)
            chunks.append(z.cpu().numpy().astype(np.float32))

        return np.vstack(chunks)


def _linspace_indices(n: int, k: int) -> np.ndarray:
    if n <= 0:
        return np.array([], dtype=int)
    if n <= k:
        return np.arange(n, dtype=int)
    return np.unique(np.linspace(0, n - 1, k).astype(int))


def _aggregate(prefix: str, mat: np.ndarray) -> dict[str, float]:
    out: dict[str, float] = {}
    if mat.size == 0:
        for i in range(512):
            out[f"{prefix}_m{i}"] = 0.0
            out[f"{prefix}_s{i}"] = 0.0
        return out

    mean = mat.mean(axis=0)
    std = mat.std(axis=0)
    for i in range(mat.shape[1]):
        out[f"{prefix}_m{i}"] = float(mean[i])
        out[f"{prefix}_s{i}"] = float(std[i])
    return out


def _read_video_frames(avi_path: str | Path, max_frames: int = 12) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(avi_path))
    if not cap.isOpened():
        return []

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    picks = set(_linspace_indices(total, max_frames).tolist())
    frames: list[np.ndarray] = []
    idx = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx in picks:
            # Convert BGR to RGB for torchvision preprocessing.
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(rgb)
        idx += 1

    cap.release()
    return frames


def _spec_to_rgb(spec: np.ndarray) -> np.ndarray:
    # spec expected in [0, 1]
    spec_u8 = np.clip(spec * 255.0, 0, 255).astype(np.uint8)
    colored = cv2.applyColorMap(spec_u8, cv2.COLORMAP_VIRIDIS)
    rgb = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
    return rgb


def _audio_segments(y: np.ndarray, n_segments: int = 3) -> list[np.ndarray]:
    if y.size == 0:
        return []
    segments = np.array_split(y, n_segments)
    out: list[np.ndarray] = []
    for s in segments:
        if s.size == 0:
            continue
        out.append(s)
    return out


def _audio_segment_to_spec_rgb(seg: np.ndarray, sr: int = 16000, n_mels: int = 128) -> np.ndarray | None:
    if librosa is None or seg.size == 0:
        return None
    m = librosa.feature.melspectrogram(y=seg, sr=sr, n_mels=n_mels)
    db = librosa.power_to_db(m + 1e-10, ref=np.max)
    # Normalize to [0,1]
    db = (db - db.min()) / (db.max() - db.min() + 1e-8)
    return _spec_to_rgb(db)


def extract_deep_features_for_sample(
    embedder: ResNet18Embedder,
    avi_path: str | Path,
    flac_path: str | Path,
    video_frames: int = 12,
    audio_segments: int = 3,
    sr: int = 16000,
) -> dict[str, float]:
    out: dict[str, float] = {}

    # Video embeddings
    frames = _read_video_frames(avi_path, max_frames=video_frames) if avi_path else []
    v_emb = embedder.embed_images(frames) if frames else np.zeros((0, 512), dtype=np.float32)
    out.update(_aggregate("dv", v_emb))

    # Audio spectrogram embeddings
    a_imgs: list[np.ndarray] = []
    if flac_path and librosa is not None:
        try:
            y, _ = librosa.load(str(flac_path), sr=sr, mono=True)
            y, _ = librosa.effects.trim(y, top_db=30)
            if y.size > 0:
                for seg in _audio_segments(y, n_segments=audio_segments):
                    img = _audio_segment_to_spec_rgb(seg, sr=sr)
                    if img is not None:
                        a_imgs.append(img)
        except Exception:
            pass

    a_emb = embedder.embed_images(a_imgs) if a_imgs else np.zeros((0, 512), dtype=np.float32)
    out.update(_aggregate("da", a_emb))

    # Compact interaction terms to couple modalities.
    for i in range(64):
        out[f"dx_prod_{i}"] = float(out[f"dv_m{i}"] * out[f"da_m{i}"])
        out[f"dx_absdiff_{i}"] = float(abs(out[f"dv_m{i}"] - out[f"da_m{i}"]))

    return out


def extract_deep_feature_table(
    manifest: pd.DataFrame,
    id_col: str,
    avi_col: str,
    flac_col: str,
    cache_path: Path | None = None,
    force: bool = False,
    log_every: int = 20,
    device: str | None = None,
) -> pd.DataFrame:
    cache_path = Path(cache_path) if cache_path is not None else None
    if cache_path is not None and cache_path.exists() and not force:
        df = pd.read_pickle(cache_path)
        if id_col in df.columns:
            return df

    embedder = ResNet18Embedder(device=device)

    rows: list[dict] = []
    n = len(manifest)
    for i, row in manifest.iterrows():
        rid = row[id_col]
        if i == 0 or (i + 1) % log_every == 0 or i + 1 == n:
            print(f"  [deep {i+1:04d}/{n:04d}] {rid}")

        feats = extract_deep_features_for_sample(
            embedder=embedder,
            avi_path=row.get(avi_col, ""),
            flac_path=row.get(flac_col, ""),
        )
        feats[id_col] = rid
        rows.append(feats)

    df = pd.DataFrame(rows).fillna(0.0)
    feat_cols = sorted([c for c in df.columns if c != id_col])
    df = df[[id_col] + feat_cols]

    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_pickle(cache_path)

    return df
