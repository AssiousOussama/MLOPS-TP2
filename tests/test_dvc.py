import hashlib
import subprocess
import sys
from pathlib import Path

import yaml


def test_reproduce_dataset(tmp_path):
    root = Path(__file__).resolve().parents[1]
    pointer = root / "data/raw/churn.csv.dvc"
    output, = yaml.safe_load(pointer.read_text())["outs"]
    subprocess.run([sys.executable, root / "src/generate_data.py", "v2"],
                   cwd=tmp_path, check=True)
    data = (tmp_path / "data/raw/churn.csv").read_bytes()
    assert output["path"] == "churn.csv"
    assert len(data) == output["size"]
    assert hashlib.md5(data).hexdigest() == output["md5"]
