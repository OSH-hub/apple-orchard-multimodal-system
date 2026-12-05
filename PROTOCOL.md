# Evaluation protocol

These rules were fixed before the corresponding experiments were run.

## Splits

- Splits are made by group and stored in `splits/` before training: capture bursts (detection datasets),
  leaf identifiers (PlantVillage), observation days (flower microclimate), trees (ECOPOM) and orchards (AI Hub Jangsu).
- `splits/split_lock.json` records the rule, the seed and the counts of each split.
- ERWIAM has two splits: capture bursts within the same visits, and whole visits held out.

## Selection

- Model configurations, hyperparameters, fusion sets, the fusion IoU threshold and alert thresholds are chosen on the validation split only.
- The alert threshold of a detector is the confidence that maximises F1 on the validation split. It is stored with the model and not changed afterwards.

## Locked test

- Each test split is evaluated once with the frozen configuration.
- The evaluation scripts refuse to run when the result file already exists
  (`training/eval_ensemble.py ... test`, `training/al_detection_test.py`, `training/al_classification.py --test`).
  The flower-temperature test (`training/train_lstm_flower.py --test`) is run once from `training/run_locked_test_other.sh`,
  which first keeps a copy of the weights selected on validation.
- No configuration or threshold is changed after the test results are seen.

## Detector-family comparison

Written before training. YOLOv5m (`yolov5mu.pt`), YOLO11m (`yolo11m.pt`) and RT-DETR-L (`rtdetr-l.pt`) are trained on OPTIMA and on
four-class and two-class ERWIAM with the baseline settings (input size 1280, 100 epochs, early stopping after 30 epochs, batch size 8;
batch size 4 for RT-DETR-L), three seeds each. Only the pretrained weights change. The confidence threshold is fixed on validation and
each model is evaluated once on the test split with the same metric code and the same burst-level resampling as the system
configuration. The system configuration is not changed by the outcome. Scripts: `training/run_comparison.sh`,
`training/eval_comparison.py`, `training/run_comparison_eval.sh`. `service/check_family.py` checks that the registry serves an
RT-DETR model with the same outputs as a direct call.

## Metrics and statistics

- Detection: mAP@0.5 (mean of class-wise AP, 101-point interpolation); precision, recall and F1 at the confidence fixed on validation.
- Classification: macro-F1. Temperature: MAE. Diameter: MAE and MAPE.
- Detectors are trained with seeds 0, 1 and 2; means and standard deviations are reported.
- Confidence intervals: 95% percentile intervals from 2,000 bootstrap resamples of the independent units
  (capture bursts, observation days, fruits or orchards). Differences between models are computed on the same resamples.
- Classification active learning: paired t intervals over ten seeds.

## Active learning

- The training split is the candidate pool. Initial labels: 20% of the pool; two rounds of 15% each (low budget: 5% and two rounds of 5%).
- Uncertainty selection and random selection are compared at the same number of labels and the same training settings.
- Detection uncertainty: mean of (1 - confidence) over boxes with confidence of at least 0.1, or 1.0 without boxes.
  Classification uncertainty: entropy of the predicted probabilities.

## System scenarios

Validation-split data are replayed in time order. Pass criteria are fixed beforehand.

| No. | Scenario |
|---|---|
| S1 | Normal input |
| S2 | Missing sensors |
| S3 | Late arrival |
| S4 | Out-of-order input |
| S5 | Duplicate requests |
| S6 | Corrupt images |
| S7 | Model switching |
| S8 | Reproducibility of two replays |
| S9 | Two field-adaptation cycles; the batches must overlap the experiment's selection by at least 95% |
| S10 | Load at 1, 4 and 16 concurrent connections per endpoint, followed by a mixed load (240 requests, 8 concurrent); pass criterion is a 100% success rate |

## Amendment of 3 December 2026 (revision experiments)

Written on 3 December 2026, before the experiments below were run.
The locked test results and the deployed configuration are not changed.

Common rules: settings, hyperparameters and thresholds are chosen on the validation split only; the existing training settings are
reused without new tuning; each test split is evaluated once per experiment (once per round for active learning), and no setting is
changed after a test result is seen.

| No. | Experiment | Scripts |
|---|---|---|
| R1 | Leaf-disease backbones: ResNet-50, EfficientNetV2-S, MobileNetV3-Large, ConvNeXt-Tiny, ViT-B/16 (timm, ImageNet weights), trained on the full PlantVillage training split with the existing classification settings, seeds 0–2; test macro-F1, confusion matrices, one-vs-rest ROC | `training/rev1/leaf_backbones.py` |
| R2 | Sugar-grade image backbones: image features from the five R1 backbones, evaluated with the existing image model (PCA 256 + logistic regression, orchard-held-out five folds); confusion matrices | `training/rev1/jangsu_backbones_extract.py`, `jangsu_backbones_eval.py` |
| R3 | Detection: (a) YOLOv8n/s and YOLO11n/s with the baseline settings, seeds 0–2, on OPTIMA and four- and two-class ERWIAM; (b) fusion controls: comparison with the YOLOv8m baseline and with the single configuration that is best on validation, seed ensembles (seeds 0–2 of one configuration merged with the same weighted box fusion), GFLOPs; (c) test precision, recall and F1 at the alert threshold fixed on validation; test precision–recall curves | `training/rev1/run_sizes.sh`, `fusion_controls.py`, `run_fusion_controls.sh` |
| R4 | Adaptation to a new field visit: initial detector trained on the training visits of the visit-held-out split; the bursts of the new visit are split in hash order into a candidate pool and an adaptation test set (burst level, fixed); 10% of the pool per round, three rounds; uncertainty (service rule), random and core-set (k-center on image features); seeds 0–2; existing detection active-learning settings (YOLOv8m, 1280, 60 epochs, last weights) | `training/rev1/al_detection_newvisit.py`, `run_newvisit.sh` |
| R5 | Leaf active learning with margin, core-set (k-center on features) and BADGE (k-means++ on gradient embeddings) added to uncertainty and random, same splits, budgets and seeds (0–9, main and low budget) | `training/rev1/al_classification_strategies.py` |
| R6 | Flower temperature and fruit diameter: paired differences between models with day-level bootstrap 95% CIs, day and night MAE (solar radiation > 0), gradient-boosting baseline on summary features of the same 24-h input; paired CI between RGB-depth fusion and the geometric diameter model | `training/rev1/flower_stats.py` |
| R7 | Edge deployment: CPU-only latency with four threads | `training/rev1/run_edge.sh` |
| R8 | Domain shift to orchard leaves (added on 3 December 2026 before execution): single-label images (healthy, rust, scab) of Plant Pathology 2020 split per class in hash order into test 40%, validation 10% and candidate pool 50%; start model: ResNet-50 on the PlantVillage training split; 40 images per round, four rounds; uncertainty, random, margin, core-set and BADGE; retraining from scratch on the PlantVillage training split plus the selected target images; seeds 0–9; references: whole pool added, target pool only | `training/rev1/al_domain_shift.py`, `run_domain.sh` |
| R9 | OPTIMA multispectral detection (added on 3 December 2026 before execution): provider split (60/19/19 scenes); one YOLOv8m detector per band group with the baseline settings, input 704, seeds 0–2; weighted box fusion of the three band groups (IoU 0.55, the rule of the deployed fusion); test precision and recall at the validation F1-optimal confidence; image-level bootstrap; reported alongside, not compared with, the RGB results | `training/rev1/ms_detection.py`, `run_ms.sh` |

Deviation: R7 was planned with ONNX-converted models (and INT8 quantization if possible). It was carried out by running the complete
service without a GPU on four CPU cores (processor affinity and four threads) and measuring each function with 20 sequential requests,
so that the measured latency includes the service itself. No ONNX or INT8 results are reported. In the first run (3 December 2026), the CPU path used automatic bfloat16 conversion, and the leaf models did not pass the service self-test (largest probability difference 0.047, tolerance 0.03). The service was changed to compute in float32 on the CPU (the GPU path is unchanged), and the measurement was repeated on 5 December 2026 from an empty data store; all self-tests passed. The reported values are from this run.

Results: `results/rev1_20261203/`.
