"""Rebuild Table 3 and Figure 1 from experiment.py outputs."""
import argparse
from pathlib import Path

import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from experiment import ROOT, LOADS, build_model, loader


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = pd.read_csv(args.run / "test_results.csv")
    table = rows.groupby(["horizon", "group"])[["test_mae", "test_mse"]].agg(["mean", "std"])
    table.columns = ["_".join(pair) for pair in table.columns]
    table.to_csv(args.output / "table3.csv")
    train = pd.read_csv(ROOT / "dataset/ETTh1.csv", usecols=["OT"]).OT.iloc[:8640]
    mu, sd = train.mean(), train.std(ddof=0)
    fig, ax = plt.subplots(figsize=(7.4, 2.55))
    for group, color, label in [("B", "#9b522c", "Six loads"), ("C", "#245e83", "Two loads")]:
        record, = rows.query("horizon == 96 and seed == 2025 and group == @group").itertuples()
        loads = record.loads.split("+")
        columns = [LOADS.index(name) for name in loads] + [6]
        weights = args.run / f"{group}_96_2025_{'-'.join(loads)}.pth"
        model = build_model(96, len(columns)).eval()
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        x, y = next(iter(loader("test", 96, columns)))
        if group == "B":
            ax.plot(y[0].numpy()*sd+mu, c="0.2", label="Observed", lw=1.8)
        with torch.no_grad():
            pred = model(x)[0, :, 0].numpy()
        ax.plot(pred*sd+mu, label=label, c=color, ls="--" if group=="B" else "-", lw=1.3)
    ax.set(xlabel="Forecast lead (hours from first target)", ylabel="Oil temperature (original scale)", xlim=(0,95))
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(axis="y", alpha=.22)
    ax.legend(ncol=3, frameon=False)
    fig.tight_layout()
    fig.savefig(args.output / "figure1.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
