"""Refit the standalone model, run the official check and export a separate submission."""

from pathlib import Path

import pandas as pd

from data.code_kit.run import check
from simple_svr.model import Model


def main():
    model = Model().fit("data/train")
    predictions = check(model.predict("data/test"), "data/test")
    predictions.index = predictions.station_id + "_" + predictions.date
    submission = pd.read_csv("data/sample_submission.csv", usecols=["id"])
    submission["dh"] = predictions.loc[submission.id, "dh"].to_numpy().round(4)
    if not submission.id.is_unique or not submission.dh.between(0, 24).all():
        raise ValueError("Invalid submission")
    out = Path("artifacts")
    out.mkdir(exist_ok=True)
    predictions.to_csv(out / "predictions_simple_svr.csv", index=False)
    submission.to_csv(out / "submission_simple_svr.csv", index=False)
    print(f"Checked {len(predictions)} rows, exported {len(submission)} rows")
    print("Physical parameters", model.params_.round(4))


if __name__ == "__main__":
    main()
