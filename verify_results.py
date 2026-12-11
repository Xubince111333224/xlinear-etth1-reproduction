"""Recompute ETTh1 test metrics from pred.npy and the original oil temperatures."""
import argparse
import csv
import re
from pathlib import Path

import numpy as np
import pandas as pd


PAPER = {96: (0.055, 0.178), 192: (0.071, 0.202),
         336: (0.084, 0.226), 720: (0.083, 0.227)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    oil = pd.read_csv(args.data, usecols=["OT"])["OT"].to_numpy()
    train = oil[:8640]
    test = ((oil[11520:14400] - train.mean()) / train.std()).astype("float32")
    records = {}
    for run in args.runs:
        for path in (run / "results").glob("*/pred.npy"):
            pred = np.load(path, allow_pickle=False)
            n, horizon, channels = pred.shape
            log = (run / f"train_{horizon}.log").read_text(encoding="utf-8")
            batch = int(re.search(r"batch_size=(\d+)", log)[1])
            windows = np.lib.stride_tricks.sliding_window_view(test, horizon)
            if channels != 1 or n != len(windows) // batch * batch or horizon in records:
                raise ValueError(f"Unexpected or duplicate prediction array: {path}")
            error = pred[:, :, 0].astype("float64") - windows[:n]
            mse, mae = np.mean(error ** 2), np.mean(np.abs(error))
            reported = re.search(r"^mse:([^,]+), mae:([^,]+)", log, re.MULTILINE)
            np.testing.assert_allclose([mse, mae], list(map(float, reported.groups())), atol=1e-6, rtol=0)
            epochs = re.findall(r"Epoch: (\d+), Steps: \d+ .*?Vali Loss: ([\d.]+)", log)
            best = min(epochs, key=lambda pair: float(pair[1]))[0]
            pmse, pmae = PAPER[horizon]
            records[horizon] = [horizon, pmse, mse, mse-pmse, pmae, mae, mae-pmae,
                                n, len(windows)-n, best, len(epochs)]
    if not records:
        raise ValueError("No completed predictions found in the input directories")
    with args.output.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["预测步数", "论文MSE", "本地MSE", "MSE差值", "论文MAE", "本地MAE",
                         "MAE差值", "测试窗口数", "末批舍弃窗口数", "最佳验证轮次", "实际训练轮数"])
        writer.writerows(records[h] for h in sorted(records))


if __name__ == "__main__":
    main()
