"""Fetch the pinned ETTh1 CSV and verify normalized file bytes."""
import hashlib
from pathlib import Path
from urllib.request import urlopen

path = Path(__file__).resolve().parent / "dataset/ETTh1.csv"
revision = "1d16c8f4f943005d613b5bc962e9eeb06058cf07"
url = f"https://raw.githubusercontent.com/zhouhaoyi/ETDataset/{revision}/ETT-small/ETTh1.csv"
if path.exists():
    data = path.read_bytes()
else:
    with urlopen(url, timeout=60) as response:
        data = response.read()
expected = "f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066"
if hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest() != expected:
    raise ValueError("ETTh1 checksum mismatch")
if not path.exists():
    path.parent.mkdir(exist_ok=True)
    with path.open("xb") as f:
        f.write(data)
print("Verified", path)
