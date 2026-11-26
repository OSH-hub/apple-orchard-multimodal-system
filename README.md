# A Multimodal AI System for Open-Field Apple Orchards

Code, split specifications, result files and replay records for the paper
"A Multimodal AI System for Open-Field Apple Orchards: Development and Validation" (S. Oh).

The system serves five functions behind one HTTP API and one dashboard: disease-symptom detection,
leaf-disease classification, flower-temperature nowcasting and forecasting, fruit-diameter estimation and
sugar-grade estimation. It also implements a field-adaptation procedure (uncertainty-based labelling batches,
registration and activation of retrained models without a restart).

## Contents

| Folder | Contents |
|---|---|
| `training/` | Training and evaluation scripts: YOLOv8 detection and model fusion, ridge-residual LSTM, RGB-depth diameter fusion, image-sensor grade fusion, active-learning experiments, locked test evaluation |
| `service/` | The API server (`app.py`), model export, replay scenarios (`replay.py`), load test (`loadtest.py`), serving-versus-evaluation consistency check, dashboard (`static/index.html`) |
| `tools/` | Split construction, aggregation of the locked test results, figure scripts |
| `splits/` | Group-wise split files and the split lock (`split_lock.json`) |
| `results/` | Result files behind every table and figure of the paper |
| `PROTOCOL.md` | Evaluation rules fixed before execution |

Code comments are written in Korean.

## Results

| Paper item | File |
|---|---|
| Detection (Tables III and IV), active learning, flower temperature (Table V) | `results/locked_test_20261125/locked_test_summary.json` |
| Detector families: YOLOv5m, YOLOv8m, YOLO11m, RT-DETR-L (Table III) | `results/comparison_20261126/` |
| Detection on the validation split, three seeds | `results/replicates_20261125/replicate_summary.json` |
| Fruit diameter (Table VI) | `results/fusion_20261123/ecopom_summary.json` |
| Sugar grade | `results/fusion_20261123/fusion_jangsu_summary.json` |
| System scenarios (Table VII) | `results/service_20261125/replay_1.json`, `replay_s8.json`, `consistency.json` |
| Latency and throughput (Table VIII) | `results/service_20261125/loadtest.json` |
| Software versions and training settings | `results/environment_20261124/` |

## Data

The datasets are not redistributed here. They are available from their providers:

- OPTIMA: doi:10.5281/zenodo.8339572
- ERWIAM: doi:10.17632/fpmnncmg84.1
- PlantVillage: https://github.com/spMohanty/PlantVillage-Dataset
- Flower microclimate: doi:10.17632/4dg2c9vzft.3
- ECOPOM: doi:10.5281/zenodo.10687504
- AI Hub Jangsu apple dataset (dataset 490): https://www.aihub.or.kr (subject to the provider's access conditions)

Paths written as `RAW_DATA_ROOT` and `PROJECT_ROOT` are placeholders for the local data and project folders.
The training and service scripts expect a working folder `~/apple_p3` with the layout described at the top of each script.

## Running the service

```
python service/export_detectors.py 0
python service/export_grade.py
python service/export_extra.py 0
python service/app.py --port 8765 --db service_data/run.sqlite --device 0
bash service/run_replay.sh 0
```

The server uses the Python standard library for HTTP and SQLite; inference uses PyTorch, Ultralytics and timm
(versions in `results/environment_20261124/`).

## License

Code is released under the MIT License. The datasets keep the licenses of their providers.
