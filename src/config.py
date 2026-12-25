from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_config(name="base.yaml"):
    with open(ROOT / "configs" / name) as f:
        return yaml.safe_load(f)
