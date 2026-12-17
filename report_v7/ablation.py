"""Re-fit the submitted V7 on a fixed, station- and year-disjoint subset of data/train.

From the project root run .venv/bin/python -u report_v7/ablation.py
Raw labels and predictions stay in ignored artifacts/. No test data are read.
"""
import gc
import json
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'team_model'))
from model import Model
from features import MAINLAND_CLIMATE_MAP, SPATIAL_FOLD_MAP

YEARS = {2021, 2025}
HELD = {sid for sid, fold in SPATIAL_FOLD_MAP.items() if fold in (0, 1)}
FLAGS = ['use_sensor_physics_and_coast', 'use_dual_era_and_hygiene', 'use_synop_obs']


def split(tmp):
    source = ROOT / 'data/train'
    stations = pd.read_csv(source / 'stations.csv', dtype={'station_id': str})
    labels = []
    for val, name in enumerate(['fit', 'valid']):
        out = tmp / name
        for kind in ['daily', 'hourly']:
            (out / kind).mkdir(parents=True)
        meta = stations[stations.station_id.isin(HELD) == bool(val)]
        meta.to_csv(out / 'stations.csv', index=False)
        for sid in meta.station_id:
            for kind, target in [('daily', 'dh'), ('hourly', 'h')]:
                path = Path(kind) / f'{sid}.csv'
                df = pd.read_csv(source / path, dtype={'station_id': str})
                assert df.station_id.eq(sid).all()
                years = df.date_j.str[:4].astype(int)
                assert not years.isin([2024, 2026]).any()
                df = df.loc[years.isin(YEARS) == bool(val)].copy()
                if val:
                    if kind == 'daily':
                        labels.append(df[['station_id', 'date_j', 'dh']])
                    df[target] = np.nan
                if len(df):
                    df.to_csv(out / path, index=False)
    return pd.concat(labels).rename(columns={'date_j': 'date', 'dh': 'truth'})


def main():
    directory = ROOT / 'artifacts/v7_ablation'
    directory.mkdir(exist_ok=True, parents=True)
    results = {}
    print('GPU:', torch.cuda.is_available(), 'held out:', sorted(HELD), sorted(YEARS))
    with tempfile.TemporaryDirectory() as work:
        tmp = Path(work)
        labels = split(tmp)
        labels['climate'] = labels.station_id.map(MAINLAND_CLIMATE_MAP)
        assert labels.climate.nunique() == 7
        print('Validation days', len(labels), 'with dh', labels.truth.count())
        for key in ['full', *FLAGS]:
            start = time.monotonic()
            model = Model(**({} if key == 'full' else {key: False}))
            model.fit(str(tmp / 'fit'), str(ROOT / 'external_data'))
            assert model.has_synop_ == (key != FLAGS[2])
            assert len(model.seq_models_) == 2 and model.lgb_model_ is not None
            cols = [len(model.seq_channels_), len(model.static_cols_), len(model.daily_cols_)]
            print(key, cols, 'fit seconds', round(time.monotonic()-start))
            pred = model.predict(str(tmp / 'valid'), str(ROOT / 'external_data'))
            df = labels.merge(pred, on=['station_id', 'date'], validate='1:1', how='left')
            assert len(pred) == len(df) and df.dh.between(0, 24).all()
            df = df.dropna(subset=['truth']).copy()
            df['error'] = (df.truth - df.dh).abs()
            df['year'] = df.date.str[:4]
            df.to_csv(directory / f'{key}.csv', index=False)
            result = {
                'n': len(df), 'stations': df.station_id.nunique(), 'columns': cols,
                'mae': df.error.mean(),
                'by_year': df.groupby('year').error.mean().to_dict(),
                'by_climate': df.groupby('climate').error.mean().to_dict(),
                'macro': df.groupby(['year', 'climate']).error.mean().mean(),
                'seconds': round(time.monotonic()-start, 1),
            }
            print(key, result, flush=True)
            results[key] = result
            (directory / 'results.json').write_text(json.dumps(results, indent=2)+'\n')
            del model
            gc.collect()
            torch.cuda.empty_cache()


if __name__ == '__main__':
    main()
