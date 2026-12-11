"""Run the published ETTh1 MS configurations on Windows or Linux."""
import argparse
import json
import os
import shlex
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from string import Template


def published_commands(repo):
    # The upstream file contains simple assignments and four Python commands.
    script = repo / "script/forcast_exogenous/etth1_ms.sh"
    variables = {}
    commands = {}
    for line in script.read_text().replace("\\\n", " ").splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("python "):
            tokens = shlex.split(Template(line).substitute(variables))
            if tokens[:3] != ["python", "-u", "run_longExp.py"]:
                raise ValueError(f"Unexpected training command in {script}")
            tokens[:3] = [sys.executable, "-u", str(repo / "run_longExp.py")]
            tokens[tokens.index("--root_path") + 1] = str(repo / "dataset")
            horizon = int(tokens[tokens.index("--pred_len") + 1])
            commands[horizon] = tokens + ["--num_workers", "0"]
        else:
            name, value = line.split("=", 1)
            variables[name] = value
    return commands


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=here)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--horizons", nargs="+", type=int, choices=(96, 192, 336, 720),
                        default=[96, 192, 336, 720])
    args = parser.parse_args()
    repo = args.repo.resolve()
    output = args.output or here / datetime.now().strftime("run_%Y%m%d_%H%M%S")
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
               PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1",
               MPLCONFIGDIR=str(output / "matplotlib"))
    commands = published_commands(repo)
    for horizon in args.horizons:
        cmd = commands[horizon]
        (output / f"command_{horizon}.json").write_text(
            json.dumps(cmd, ensure_ascii=False, indent=2), encoding="utf-8")
        log = output / f"train_{horizon}.log"
        print(f"Starting horizon {horizon}; log at {log}", flush=True)
        with log.open("w", encoding="utf-8") as f:
            subprocess.run(cmd, env=env, cwd=output, stdout=f, stderr=subprocess.STDOUT, check=True)


if __name__ == "__main__":
    main()
