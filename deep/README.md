# Industry AV Model (No Sensor CSV)

This folder contains a **separate, leakage-safe** training and inference pipeline for weld defect prediction using **video + audio only**.

## Why this exists

The previous pipeline mixed training and validation during fitting. This folder fixes that and follows stronger practices:

- group-aware CV (`StratifiedGroupKFold`) by weld configuration
- strict out-of-fold (OOF) threshold selection
- OOF probability calibration (isotonic)
- no tuning on anonymized test labels
- no sensor CSV features

## Folder outputs

Training writes artifacts under `industry_av_model/artifacts/`:

- `train_manifest.csv`
- `train_features_av.pkl`
- `industry_av_model.pkl`
- `oof_predictions.csv`
- `cv_metrics.json`
- `runbook.json`

## Train

```bash
python3 -m industry_av_model.train \
  --data-root "/Users/iftekharanwar/Desktop/hackathondata/hackathon data" \
  --artifacts-dir industry_av_model/artifacts \
  --sample-every 8 \
  --n-splits 5
```

## Inference (submission CSV)

```bash
python3 -m industry_av_model.inference \
  --test-dir "/path/to/test_data" \
  --model-path industry_av_model/artifacts/industry_av_model.pkl \
  --output submission_industry_av.csv
```

Output schema:

```csv
sample_id,pred_label_code,p_defect
```

## Optional evaluation (if truth is available)

```bash
python3 -m industry_av_model.evaluate \
  --pred submission_industry_av.csv \
  --truth /path/to/test_data_ground_truth.csv \
  --truth-col true_label_code
```

## Deep-learning extension (pretrained embeddings)

This project also includes an optional deep-feature pipeline:

- `train_deep.py`: trains on handcrafted AV features + pretrained ResNet embeddings
- `inference_deep.py`: runs inference with the deep model and can force a full ID range output

### Setup (isolated venv)

```bash
cd /Users/iftekharanwar/Desktop/hack
python3 -m venv .venv-dl
. .venv-dl/bin/activate
python -m pip install --upgrade pip
python -m pip install torch torchvision numpy pandas scikit-learn xgboost opencv-python-headless librosa
```

### Train deep model

```bash
cd /Users/iftekharanwar/Desktop/hack
. .venv-dl/bin/activate
python -m industry_av_model.train_deep \
  --data-root "/Users/iftekharanwar/Desktop/hackathondata/hackathon data" \
  --artifacts-dir /Users/iftekharanwar/Desktop/hack/industry_av_model/artifacts_deep \
  --n-splits 5 \
  --device cpu
```

### Inference deep model (full 115 IDs)

```bash
cd /Users/iftekharanwar/Desktop/hack
. .venv-dl/bin/activate
python -m industry_av_model.inference_deep \
  --test-dir "/Users/iftekharanwar/Desktop/hackathondata/test_data/test_data" \
  --model-path /Users/iftekharanwar/Desktop/hack/industry_av_model/artifacts_deep/industry_av_deep_model.pkl \
  --artifacts-dir /Users/iftekharanwar/Desktop/hack/industry_av_model/artifacts_deep \
  --output /Users/iftekharanwar/Desktop/hack/submission_industry_av_deep_115.csv \
  --expected-max-id 115 \
  --device cpu
```

## Strict no-test-tuning hierarchical model (recommended)

This variant keeps a **frozen threshold** selected only from grouped OOF training data:

- binary model: defect vs good
- type model: defect type among defect samples only
- crater-crack specialist: one-vs-rest booster blended into type probabilities
- threshold optimization objective: OOF `FinalScore = 0.6*BinaryF1 + 0.4*TypeMacroF1`

### Train hierarchical deep model

```bash
cd /Users/iftekharanwar/Desktop/hack
. .venv-dl/bin/activate
python -m industry_av_model.train_deep_hier \
  --data-root "/Users/iftekharanwar/Desktop/hackathondata/hackathon data" \
  --artifacts-dir /Users/iftekharanwar/Desktop/hack/industry_av_model/artifacts_deep_hier \
  --n-splits 5 \
  --device cpu
```

### Inference hierarchical deep model (full 115 IDs)

```bash
cd /Users/iftekharanwar/Desktop/hack
. .venv-dl/bin/activate
python -m industry_av_model.inference_deep_hier \
  --test-dir "/Users/iftekharanwar/Desktop/hackathondata/test_data/test_data" \
  --model-path /Users/iftekharanwar/Desktop/hack/industry_av_model/artifacts_deep_hier/industry_av_deep_hier_model.pkl \
  --artifacts-dir /Users/iftekharanwar/Desktop/hack/industry_av_model/artifacts_deep_hier \
  --output /Users/iftekharanwar/Desktop/hack/submission_industry_av_deep_hier_115.csv \
  --expected-max-id 115 \
  --device cpu
```

## Feature set summary

- Video thermal dynamics: robust stats + temporal segments + change-rate + anomaly counts.
- Audio descriptors: MFCCs, spectral bands, contrast, chroma, onset/tempo, harmonic-percussive energy, segment trends.
- Cross-modal interactions: thermal/audio ratios and products.

Total features are well above 80 and generated deterministically.
