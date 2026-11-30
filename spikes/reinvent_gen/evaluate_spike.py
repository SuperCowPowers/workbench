"""Post-run audit for the compound generation spike.

Compares seed compounds, one-shot analog enumeration, and (if present) REINVENT 4 RL outputs
on validity, uniqueness, Murcko scaffold diversity, objective lift, UQ drift, and Tanimoto AD.

Usage:
    python evaluate_spike.py --results-dir spike_out
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold


def murcko_scaffold(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
    except Exception:
        return None


def summarize_arm(name: str, df: pd.DataFrame, smiles_col: str = "smiles", score_col: str = "total_score") -> dict:
    total = len(df)
    mols = [Chem.MolFromSmiles(s) if isinstance(s, str) else None for s in df[smiles_col]]
    valid_smiles = [Chem.MolToSmiles(m, canonical=True) for m in mols if m is not None]
    unique_smiles = set(valid_smiles)
    scaffolds = {sc for s in unique_smiles if (sc := murcko_scaffold(s))}

    row = {
        "arm": name,
        "n_total": total,
        "valid_pct": round(100.0 * len(valid_smiles) / max(total, 1), 1),
        "unique_n": len(unique_smiles),
        "scaffolds_n": len(scaffolds),
        "mean_score": round(float(df[score_col].mean()), 3) if score_col in df else None,
        "top10_score": round(float(df[score_col].nlargest(10).mean()), 3) if score_col in df else None,
    }
    valid_df = df[df["valid"]] if "valid" in df.columns else df
    if "max_anchor_sim" in valid_df.columns and len(valid_df) > 0:
        row["median_anchor_sim"] = round(float(valid_df["max_anchor_sim"].median()), 3)
    uq_cols = [c for c in valid_df.columns if c.endswith("_uq")]
    if uq_cols and len(valid_df) > 0:
        row["mean_uq"] = round(float(valid_df[uq_cols].mean().mean()), 3)
    if "pk_hard_violation" in valid_df.columns and len(valid_df) > 0:
        row["pk_viol_pct"] = round(100.0 * float(valid_df["pk_hard_violation"].mean()), 1)
    if "pk_log10_auc_u" in valid_df.columns and len(valid_df) > 0:
        row["mean_log10_aucu"] = round(float(valid_df["pk_log10_auc_u"].mean()), 3)
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate compound generation spike outputs.")
    parser.add_argument("--results-dir", default="spike_out")
    args = parser.parse_args()

    rdir = Path(args.results_dir)
    rows = []

    if (rdir / "seeds_scored.csv").exists():
        rows.append(summarize_arm("seeds", pd.read_csv(rdir / "seeds_scored.csv")))
    if (rdir / "enumeration_scored.csv").exists():
        rows.append(summarize_arm("enumeration", pd.read_csv(rdir / "enumeration_scored.csv")))

    # Prefer Workbench-rescored REINVENT output for apples-to-apples UQ/AD/PK metrics;
    # fall back to raw REINVENT 4 staged_learning CSVs (reinvent_rl_1.csv with 'SMILES'/'Score').
    rl_scored_path = rdir / "reinvent_rl_scored.csv"
    if rl_scored_path.exists():
        rows.append(summarize_arm("reinvent_rl", pd.read_csv(rl_scored_path)))
    else:
        rl_csvs = sorted(p for p in rdir.glob("reinvent_rl_*.csv") if p.name != "reinvent_rl_scored.csv")
        if rl_csvs:
            rl_df = pd.concat([pd.read_csv(p) for p in rl_csvs], ignore_index=True)
            s_col = "SMILES" if "SMILES" in rl_df.columns else "smiles"
            sc_col = "Score" if "Score" in rl_df.columns else "total_score"
            rows.append(summarize_arm("reinvent_rl", rl_df, smiles_col=s_col, score_col=sc_col))

    if not rows:
        print(f"No scored CSVs found in {rdir}. Run `run_spike.py` first.")
        return

    print("\n=== Compound Generation Spike Audit ===")
    print(pd.DataFrame(rows).to_string(index=False))

    timings_path = rdir / "timings.json"
    if timings_path.exists():
        print("\n=== Timings ===")
        print(json.dumps(json.loads(timings_path.read_text()), indent=2))


if __name__ == "__main__":
    main()
