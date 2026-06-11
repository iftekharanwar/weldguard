from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd

from .config import DEFECT_LABELS, GOOD_CODE


@dataclass(frozen=True)
class DatasetRoots:
    data_root: Path
    good_dir: Path
    defect_dir: Path


def resolve_dataset_roots(data_root: Path) -> DatasetRoots:
    data_root = Path(data_root)
    good_dir = data_root / "good_weld"
    if not good_dir.exists():
        raise FileNotFoundError(f"Missing good_weld directory: {good_dir}")

    defect_candidates = [
        data_root / "defect_data_weld",
        data_root / "defect-weld",
        data_root / "defect_data-weld",
    ]
    defect_dir = next((p for p in defect_candidates if p.exists()), None)
    if defect_dir is None:
        raise FileNotFoundError(
            f"Could not find defect folder under {data_root}. "
            "Expected one of defect_data_weld or defect-weld."
        )

    return DatasetRoots(data_root=data_root, good_dir=good_dir, defect_dir=defect_dir)


def _iter_run_dirs(config_dir: Path) -> Iterable[Path]:
    for child in sorted(config_dir.iterdir()):
        if child.is_dir() and child.name != "images" and not child.name.startswith("."):
            yield child


def _parse_code_from_run_id(run_id: str) -> str | None:
    parts = run_id.split("-")
    if len(parts) < 5:
        return None
    code = parts[-1]
    if not code.isdigit():
        return None
    return code.zfill(2)


def _find_first(path: Path, patterns: list[str]) -> Path | None:
    for pat in patterns:
        files = sorted(path.glob(pat))
        if files:
            return files[0]
    return None


def build_training_manifest(data_root: Path, save_path: Path | None = None) -> pd.DataFrame:
    roots = resolve_dataset_roots(Path(data_root))
    rows: list[dict] = []
    issues: list[str] = []

    for root_name, root_path in (("good_weld", roots.good_dir), ("defect_weld", roots.defect_dir)):
        for config_dir in sorted(root_path.iterdir()):
            if not config_dir.is_dir() or config_dir.name in {"wave_files", ".DS_Store"}:
                continue

            for run_dir in _iter_run_dirs(config_dir):
                run_id = run_dir.name
                raw_code = _parse_code_from_run_id(run_id)
                if raw_code is None:
                    issues.append(f"bad_run_id_format::{run_dir}")
                    continue
                if raw_code not in DEFECT_LABELS:
                    issues.append(f"unknown_label_code::{run_dir}")
                    continue

                if root_name == "good_weld" and raw_code != GOOD_CODE:
                    issues.append(f"good_folder_has_defect_code::{run_id}")
                if root_name == "defect_weld" and raw_code == GOOD_CODE:
                    issues.append(f"defect_folder_has_good_code::{run_id}")

                avi = _find_first(run_dir, [f"{run_id}.avi", "*.avi", "*.mp4"])
                flac = _find_first(run_dir, [f"{run_id}.flac", "*.flac", "*.wav"])
                csv = _find_first(run_dir, [f"{run_id}.csv", "*.csv"])
                image_dir = run_dir / "images"
                num_images = len(list(image_dir.glob("*.jpg"))) if image_dir.exists() else 0

                rows.append(
                    {
                        "run_id": run_id,
                        "config": config_dir.name,
                        "root": root_name,
                        "raw_code": raw_code,
                        "label_name": DEFECT_LABELS[raw_code],
                        "is_defect": int(raw_code != GOOD_CODE),
                        "avi_path": str(avi) if avi else "",
                        "flac_path": str(flac) if flac else "",
                        "csv_path": str(csv) if csv else "",
                        "num_images": num_images,
                        "avi_exists": int(bool(avi and avi.exists())),
                        "flac_exists": int(bool(flac and flac.exists())),
                        "csv_exists": int(bool(csv and csv.exists())),
                        "group_id": config_dir.name,
                    }
                )

    manifest = pd.DataFrame(rows)
    if manifest.empty:
        raise RuntimeError("No runs found while building manifest.")

    manifest = manifest.sort_values(["config", "run_id"]).reset_index(drop=True)

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        manifest.to_csv(save_path, index=False)

    if issues:
        issues_path = (Path(save_path).with_suffix(".issues.txt") if save_path else Path("manifest.issues.txt"))
        issues_path.parent.mkdir(parents=True, exist_ok=True)
        issues_path.write_text("\n".join(issues), encoding="utf-8")

    return manifest


def build_inference_manifest(test_dir: Path, save_path: Path | None = None) -> pd.DataFrame:
    test_dir = Path(test_dir)
    if not test_dir.exists():
        raise FileNotFoundError(f"Test directory not found: {test_dir}")

    rows: list[dict] = []
    for sample_dir in sorted([d for d in test_dir.iterdir() if d.is_dir()]):
        sample_id = sample_dir.name
        avi = _find_first(sample_dir, ["weld.avi", "*.avi", "*.mp4"])
        flac = _find_first(sample_dir, ["weld.flac", "*.flac", "*.wav"])
        csv = _find_first(sample_dir, ["sensor.csv", "*.csv"])

        rows.append(
            {
                "sample_id": sample_id,
                "avi_path": str(avi) if avi else "",
                "flac_path": str(flac) if flac else "",
                "csv_path": str(csv) if csv else "",
                "avi_exists": int(bool(avi and avi.exists())),
                "flac_exists": int(bool(flac and flac.exists())),
                "csv_exists": int(bool(csv and csv.exists())),
            }
        )

    manifest = pd.DataFrame(rows)
    if manifest.empty:
        raise RuntimeError(f"No sample folders found under {test_dir}")

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        manifest.to_csv(save_path, index=False)

    return manifest


def summarize_manifest(manifest: pd.DataFrame) -> dict:
    out = {
        "num_runs": int(len(manifest)),
        "num_configs": int(manifest["config"].nunique()) if "config" in manifest.columns else None,
        "avi_exists": float(manifest["avi_exists"].mean()) if "avi_exists" in manifest.columns else None,
        "flac_exists": float(manifest["flac_exists"].mean()) if "flac_exists" in manifest.columns else None,
    }
    if "raw_code" in manifest.columns:
        out["class_distribution"] = (
            manifest["raw_code"].astype(str).str.zfill(2).value_counts().sort_index().to_dict()
        )
    return out
