# Groupe 10 · Team GOATS · Leaf wetness duration

IMT Mines Alès × INRAE AgroClim, Hackathon 2026

This V8 package estimates daily leaf wetness duration (`dh`) in hours, from 0 to 24. The team reported a Kaggle public MAE of **2.31245 h** for the selected CSV. The public score covers a subset of the test stations. The private ranking and local cross-validation use different evaluation sets.

## Reproduce the run

Extract the archive into a working directory containing the competition's `data/` folder. Run the following commands from that working directory. The code kit expects `model.py` immediately inside the directory passed to `--team`.

Use Python 3.10 with the pinned dependencies. For the scored configuration, place the twelve raw Météo-France SYNOP archives in `external_data/synop/` using the URLs and commands in [external_data.md](external_data.md).

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r groupe_10/requirements.txt
.venv/bin/python data/code_kit/run.py \
  --team groupe_10 --train data/train --test data/test \
  --external external_data --out predictions_all.csv
```

The full run on an RTX 4070 Laptop took 868.4 seconds for training and 75.3 seconds for prediction. The code kit checks all 37,468 station-days across 53 stations. Its sample data trigger a smaller configuration for quick interface tests.

### Build the Kaggle CSV

Use the template to select the 9,898 required rows in the original order. The following writes a new file to keep any existing submission intact.

```bash
.venv/bin/python - <<'PY'
import pandas as pd

template = pd.read_csv("data/sample_submission.csv", dtype={"id": str})
pred = pd.read_csv("predictions_all.csv", dtype={"station_id": str}, float_precision="round_trip")
pred["id"] = pred["station_id"] + "_" + pred["date"]
sub = template[["id"]].merge(pred[["id", "dh"]], how="left", on="id", validate="one_to_one")
assert len(sub) == 9898 and sub["id"].equals(template["id"])
assert sub["dh"].between(0, 24).all()
sub["dh"] = sub["dh"].round(4)
sub.to_csv("submission_reproduced.csv", index=False)
PY
```

The original scored CSV has SHA-256 `6a0bd22e601445bcff7e927453513557f164386cffd7b1ff530f6491d9c8bd1f`. This identifies the original file. GPU training may produce small numerical differences on a fresh run.

## Model design

Each neural network reads yesterday and today as a 48-hour sequence and receives daily context. ConvBiGRU tracks how wetness evolves. A dilated temporal convolutional network with attention links events at different times. LightGBM uses daily summaries. V8 trains each family under two configurations and averages predictions across random seeds within each configuration.

| Full run with SYNOP | A | B |
|---|---:|---:|
| Hourly channels | 49 | 53 |
| Daily context values per neural network | 58 | 47 |
| LightGBM input features | 472 | 491 |
| Seeds per duration model family | 2 | 3 |
| Neural training epochs | 11 | 7 |

Configuration B adds weather indicators for snow, cooling, light precipitation and freezing fog. It uses stronger regularization, a smaller daily context vector and zero training weight for 2019. Both configurations distinguish historical and modern wetness measurements, with a transition in 2018.

Each configuration receives half of the total weight. Within each, ConvBiGRU receives 45%, TCN receives 30% and LightGBM receives 25%. The final duration combines the weighted mean (70%) and weighted median (30%) across the six predictions. A separate rule uses neural and tree classification probabilities to set the estimate to 0 or 24 hours when the corresponding probability reaches 50%.

The method uses recorded weather, including some next-day weather summaries. At prediction time it calculates humidity corrections and SYNOP differences by station and year using weather inputs only. The wetness targets are used only during training.

## Contribution switches

All three constructor arguments default to `True`. Add one option below to the code-kit command and choose a different output filename for each experiment.

| Contribution | Code-kit argument |
|---|---|
| Humidity correction, frost, coast and input selection | `--params '{"use_sensor_physics_and_coast": false}'` |
| Sensor quality filtering, era-specific outputs, configuration B and boundary correction | `--params '{"use_dual_era_and_hygiene": false}'` |
| Météo-France SYNOP observations | `--params '{"use_synop_obs": false}'` |

For a quick check, replace `data/train` and `data/test` with `data/code_kit/sample/train` and `data/code_kit/sample/test`. Omitting `--external external_data` exercises the fallback without SYNOP.

## Source files

- [model.py](model.py) implements the code-kit interface and coordinates training and inference.
- [features.py](features.py) and [coast.py](coast.py) compute meteorological features, sensor quality weights and coastal indicators.
- [synop_loader.py](synop_loader.py) reads and interpolates Météo-France observations.
- [nn_models.py](nn_models.py) defines both neural networks and their training loop.
- [pipeline.py](pipeline.py) selects inputs, fits the ensemble and combines predictions.
