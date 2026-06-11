# WeldGuard

Multimodal defect detection for robotic welding — 1st place, Therness Hackathon 2026. Classifies welds from video, audio, and sensor streams: binary good/defect plus 7-class defect typing (excessive penetration, burn-through, overlap, lack of fusion, convexity, crater cracks) with calibrated confidence. Trained on 2,330 welds.

## Structure

- `weldguard/` — main package: per-modality feature extractors (`audio/`, `thermal/`, `sensor/`), training, inference, and a Streamlit dashboard with an LLM assistant
- `pipeline_v3/` — consolidated feature → model → inference pipeline
- `deep/` — leakage-safe video+audio pipeline: group-aware cross-validation (`StratifiedGroupKFold` by weld configuration), strict out-of-fold threshold selection

## Run

```
pip install -r weldguard/requirements.txt
python -m weldguard.train      # train
python -m weldguard.inference  # predict
```

The competition dataset is not included.
