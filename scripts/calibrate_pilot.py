"""Calibration pilot: sets the easy-data MAE(eps) threshold on seeds the gate never uses."""
import json
import math

import numpy as np

from src.config import ROOT, load_config
from src.data.embed_cache import load_features
from src.experiment import run_easy_seed


def main():
    cfg = load_config()
    cal = cfg["calibration"]
    pool = load_features(cfg)
    rows = [{"seed": s, **run_easy_seed(pool, cfg, s)} for s in range(*cal["pilot_seeds"])]
    mae = np.array([r["eps_mae"] for r in rows])
    raw = mae.mean() + cal["mae_rule_sd"] * mae.std(ddof=1)
    eps = cfg["easy_gate"]["eps"]
    result = {
        "pool_size": len(pool), "w_norm": rows[0]["w_norm"],
        "eps_mae_mean": float(mae.mean()), "eps_mae_sd": float(mae.std(ddof=1)),
        "eps_mae_max": float(mae.max()),
        "eps_mae_threshold": math.ceil(raw / 0.005) * 0.005,
        # MAE of ignoring the data and guessing the middle of the true range.
        "uninformed_mae": (eps["high"] - eps["low"]) / 4,
        "ari_min": min(r["ari"] for r in rows), "cosine_min": min(r["min_cosine"] for r in rows),
        "runs": rows,
    }
    (ROOT / "outputs" / "calibration_pilot.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "runs"}, indent=2))


if __name__ == "__main__":
    main()
