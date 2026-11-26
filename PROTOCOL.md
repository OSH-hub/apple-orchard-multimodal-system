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
  (`training/eval_ensemble.py ... test`, `training/al_detection_test.py`, `training/al_classification.py --test`,
  `training/train_lstm_flower.py --test`).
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
| S10 | Load at 1, 4 and 16 concurrent connections; pass criterion is a 100% success rate |
