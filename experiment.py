"""Select two load variables on validation and evaluate locked inputs on ETTh1."""
import argparse
import csv
import itertools
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
import torch
import numpy as np
import random
from torch.utils.data import DataLoader, TensorDataset
from data_provider.data_loader import Dataset_ETT_hour
from models.XLinear import Model

ROOT = Path(__file__).resolve().parent
LOADS = ("HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL")
SEEDS = (2025, 2026, 2027)


def loader(split, horizon, columns):
    ds = Dataset_ETT_hour(str(ROOT / "dataset"), split, [96, 48, horizon], "MS",
                          "ETTh1.csv", target="OT", timeenc=1)
    x = torch.tensor(ds.data_x[:, columns], dtype=torch.float32)
    y = torch.tensor(ds.data_y[:, -1], dtype=torch.float32)
    inputs = x.unfold(0, 96, 1)[:len(ds)].transpose(1, 2)
    targets = y[96:].unfold(0, horizon, 1)
    assert len(inputs) == len(targets)
    return DataLoader(TensorDataset(inputs, targets), batch_size=32,
                      shuffle=split == "train", drop_last=split != "val")


@torch.no_grad()
def score(model, batches):
    model.eval()
    squared = absolute = 0.0
    count = 0
    for x, y in batches:
        diff = (model(x).squeeze(-1) - y).double()
        squared += diff.square().sum().item()
        absolute += diff.abs().sum().item()
        count += y.numel()
    return squared / count, absolute / count, count


def build_model(horizon, channels):
    hp = SimpleNamespace(seq_len=96, pred_len=horizon, d_model=512, enc_in=channels,
                         t_ff=128, c_ff=7, usenorm=1, embed_dropout=0, c_dropout=0,
                         head_dropout=0.2 if horizon == 96 else 0.4,
                         t_dropout=0 if horizon == 96 else 0.2, features="MS")
    return Model(hp)


def fit(job):
    group, loads, horizon, seed, folder = job
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    columns = [LOADS.index(name) for name in loads] + [6]
    model = build_model(horizon, len(columns))
    train, val = [loader(s, horizon, columns) for s in ("train", "val")]
    opt = torch.optim.Adam(model.parameters(), lr=0.0001)
    # The published type3 schedule starts at OneCycleLR's initial 1/25 rate.
    opt.param_groups[0]["lr"] = 0.0001 / 25
    best = float("inf")
    patience = 5 if horizon == 96 else 3
    label = f"{group}_{horizon}_{seed}_" + ("-".join(loads) or "OT")
    checkpoint = folder / (label + ".pth")
    history = []
    for epoch in range(1, 31):
        model.train()
        for x, y in train:
            opt.zero_grad()
            torch.nn.functional.mse_loss(model(x).squeeze(-1), y).backward()
            opt.step()
        mse, mae, _ = score(model, val)
        history.append([epoch, mse, mae])
        if mse <= best:
            best, best_epoch = mse, epoch
            torch.save(model.state_dict(), checkpoint)
        if epoch - best_epoch >= patience:
            break
        opt.param_groups[0]["lr"] = 0.0001 * 0.9 ** max(0, epoch - 3)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    row = dict(group=group, loads="+".join(loads), horizon=horizon, seed=seed,
               best_epoch=best_epoch, epochs=epoch, val_mae=history[best_epoch-1][2])
    if group != "select":
        mse, mae, count = score(model, loader("test", horizon, columns))
        row.update(test_mse=mse, test_mae=mae, test_windows=count//horizon)
    (folder / (label + ".json")).write_text(json.dumps(dict(result=row, validation=history)))
    print(label, row, flush=True)
    return row


def save_rows(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(args.workers) as pool:
        candidates = [("select", pair, 96, 2025, args.output)
                      for pair in itertools.combinations(LOADS, 2)]
        ranking = sorted(pool.map(fit, candidates), key=lambda r: (r["val_mae"], r["loads"]))
        save_rows(args.output / "ranking.csv", ranking)
        chosen = tuple(ranking[0]["loads"].split("+"))
        jobs = [(group, loads, h, seed, args.output) for h in (96, 336)
                for seed in SEEDS for group, loads in (("A", ()), ("B", LOADS), ("C", chosen))]
        save_rows(args.output / "test_results.csv", list(pool.map(fit, jobs)))
