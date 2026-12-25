"""Post-hoc diagnostics for Step 2. They explain results and change no pass/fail verdict.

1. Is the ||phi|| vs length-difference correlation produced by chunk pooling?
   Look at pairs where both responses fit in one chunk, so nothing is pooled.
2. What eps MAE does a data-free guess get at the base setting?
"""
import json

import numpy as np
from scipy.stats import spearmanr
from transformers import AutoTokenizer

from src.config import ROOT, load_config
from src.data.embed_cache import CACHE_NAME
from src.data.multipref_loader import load_multipref
from src.data.synthetic import draw_eps


def main():
    cfg = load_config()
    e = cfg["embedding"]
    df = load_multipref(cfg["data"])
    tok = AutoTokenizer.from_pretrained(e["model"], revision=e["model_revision"])
    n_a, n_b = (np.array([len(i) for i in tok([f"{p}\n\n{r}" for p, r in zip(df.text, df[s])],
                                              add_special_tokens=False, verbose=False)["input_ids"]])
                for s in ("completion_a", "completion_b"))
    z = np.load(ROOT / cfg["data"]["cache_dir"] / CACHE_NAME)
    norm = np.linalg.norm(z["emb_a"] - z["emb_b"], axis=1)
    keep = np.abs(z["emb_a"] - z["emb_b"]).max(axis=1) > 1e-6
    size = e["max_word_pieces"] - 2
    single = keep & (n_a <= size) & (n_b <= size)
    multi = keep & ~single

    def rho(sel):
        return {"pairs": int(sel.sum()),
                "rho_token_difference": float(spearmanr(norm[sel], np.abs(n_a - n_b)[sel]).statistic)}

    spec = cfg["synthetic"]["eps"]
    eps = draw_eps(np.random.default_rng(0), spec, 1_000_000)
    out = {"no_pooling_pairs": rho(single), "pooled_pairs": rho(multi), "all_pairs": rho(keep),
           "base_eps_mae_guessing_median": float(np.mean(np.abs(eps - np.median(eps))))}
    (ROOT / "outputs" / "step2_diagnosis.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
