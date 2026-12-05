# A Prototype AI Service for Open-Field Apple Production

Code, split specifications, result files and replay records for the paper
"A Prototype Artificial Intelligence Service Integrating Disease Detection and Orchard Monitoring for Open-Field Apple Production" (S. Oh).

The service runs five functions behind one HTTP API and one dashboard: disease-symptom detection,
leaf-disease classification, flower-temperature nowcasting and forecasting, fruit-diameter estimation and
sugar-grade estimation. It also implements a field-adaptation procedure (selection of labelling batches,
registration and activation of retrained models without a restart).

## Contents

| Folder | Contents |
|---|---|
| `training/` | Training and evaluation scripts: YOLO detection and model fusion, ridge-residual LSTM, RGB-depth diameter fusion, image-sensor grade fusion and fine-tuning, active-learning experiments, locked test evaluation |
| `training/rev1/` | Experiments added in the revision (protocol amendment of 3 December 2026): selection rules, domain shift, new-visit adaptation, multispectral detection, fusion controls, backbones, smaller YOLO models, flower-temperature and diameter statistics, CPU-only latency |
| `service/` | The API server (`app.py`), model export, replay scenarios (`replay.py`), load test (`loadtest.py`), serving-versus-evaluation consistency check, dashboard (`static/index.html`) |
| `tools/` | Split construction, aggregation of the locked test results, figure scripts |
| `splits/` | Group-wise split files and the split lock (`split_lock.json`) |
| `results/` | Result files behind the tables and figures of the paper |
| `PROTOCOL.md` | Evaluation rules fixed before execution, with the amendment of 3 December 2026 |

Some result files refer to the internal design documents (`docs/*.md`, "평가프로토콜" with section numbers) that fixed each analysis before it was run; the rules they contain are summarised in `PROTOCOL.md`.

## Results

| Paper item | File |
|---|---|
| Detection, active learning and flower temperature on the locked test splits | `results/locked_test_20261125/locked_test_summary.json` |
| Detector families (Table 3): YOLOv5m, YOLOv8m, YOLO11m, RT-DETR-L | `results/comparison_20261126/` |
| Smaller YOLO models (Table 3): YOLOv8n/s, YOLO11n/s | `results/rev1_20261203/sizes/` |
| Fusion versus best single configuration and seed ensembles (Table 4, Figures 6E–G) | `results/rev1_20261203/rev1_fusion_controls/` |
| Multispectral detection (Table 4) | `results/rev1_20261203/ms_detection.json` |
| Detection on the validation split, three seeds | `results/replicates_20261125/replicate_summary.json` |
| Flower temperature: paired differences, gradient boosting, day and night (Table 5) | `results/rev1_20261203/rev1_flower/` |
| Fruit diameter (Table 6) | `results/fusion_20261123/ecopom_summary.json`, `results/rev1_20261203/ecopom_paired.json` |
| Sugar grade, including fine-tuning | `results/fusion_20261123/fusion_jangsu_summary.json`, `fusion_jangsu_ft_summary.json` |
| Leaf and sugar-grade backbones (Figure 9) | `results/rev1_20261203/rev1_leaf_backbones/`, `rev1_jangsu_backbones/` |
| Selection rules, domain shift and new-visit adaptation (Table 7, Figures 8F, G) | `results/rev1_20261203/al_classification/`, `al_domain/`, `al_newvisit/` |
| System scenarios (Section 3.6) | `results/service_20261125/replay_1.json`, `replay_s8.json`, `consistency.json` |
| Latency and throughput with a GPU and on four CPU cores (Table 1) | `results/service_20261125/loadtest.json`, `results/rev1_20261203/rev1_edge/loadtest_cpu4.json` |
| Software versions and training settings | `results/environment_20261124/` |

## Data

The datasets are not redistributed here. They are available from their providers:

- OPTIMA: doi:10.5281/zenodo.8339572
- ERWIAM: doi:10.17632/fpmnncmg84.1
- PlantVillage: https://github.com/spMohanty/PlantVillage-Dataset
- Plant Pathology 2020: https://www.kaggle.com/c/plant-pathology-2020-fgvc7 (subject to the competition rules)
- Flower microclimate: doi:10.17632/4dg2c9vzft.4
- ECOPOM: doi:10.5281/zenodo.10687504
- AI Hub Jangsu apple dataset (dataset 490): https://www.aihub.or.kr (subject to the provider's access conditions)

Paths written as `RAW_DATA_ROOT` and `PROJECT_ROOT` are placeholders for the local data and project folders.
The training and service scripts expect a working folder `~/apple_p3` (a copy of this repository plus the data and model folders
named by the path constants of each script, such as `yolo/`, `data/`, `service_models/` and `runs/`), and all commands below are run from that folder. The sugar-grade scripts read
fruit crops cut from the AI Hub Jangsu dataset from `~/apple_smartfarm/data/crops`; these crops are not redistributed.

Two Python environments were used: `detection` (PyTorch, Ultralytics, timm) and `ts` (PyTorch, scikit-learn); the scripts that import scikit-learn
(`training/train_lstm_flower*.py`, `training/fusion_jangsu*.py`, `training/ecopom_fusion.py`, `training/rev1/flower_stats.py`,
`training/rev1/jangsu_backbones_eval.py`, `service/export_grade.py`, `service/export_sensor_size.py`) were run in `ts` and all other
scripts in `detection`. Package versions are listed in `results/environment_20261124/`.

## Running the service

```
python service/export_detectors.py 0
python service/export_grade.py
python service/export_sensor_size.py
python service/export_extra.py 0
python service/app.py --port 8765 --db service_data/run.sqlite --device 0
bash service/run_replay.sh 0
```

The server uses the Python standard library for HTTP and SQLite; inference uses PyTorch, Ultralytics and timm
(versions in `results/environment_20261124/`).

## License

Code is released under the MIT License. The datasets keep the licenses of their providers.
