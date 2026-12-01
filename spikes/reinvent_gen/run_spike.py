"""Run the compound generation spike: one-shot analog enumeration baseline vs REINVENT 4 RL.

Usage:
    python run_spike.py \
        --seeds "CC(=O)Oc1ccccc1C(=O)O,CN1C=NC2=C1C(=O)N(C(=O)N2C)C" \
        --endpoints aqsol-reg-xgb:max:-4.0:-1.0

Pass `--run-reinvent --config config.toml` once REINVENT 4 and Mol2Mol priors are installed.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem

from workbench_scorer import (
    ObjectiveSpec,
    PKPanelSpec,
    WorkbenchScorer,
    load_smiles_args,
    parse_col_map,
    start_scoring_server,
)

# Simple bioisostere / substituent swaps for a fast, zero-training enumeration baseline
SIMPLE_SWAPS = [
    ("[cH]", "[c](F)"),
    ("[cH]", "[c](Cl)"),
    ("[cH]", "[c](C)"),
    ("[cH]", "[c](OC)"),
    ("[cH]", "[c](O)"),
    ("[cH]", "[c](C#N)"),
    ("[CH3]", "[CH2]O"),
    ("[CH3]", "C(F)(F)F"),
]


def enumerate_local_analogs(seed_smiles: list[str], max_per_seed: int = 64) -> list[str]:
    """Generate single-step RDKit structural analogs around each seed SMILES."""
    seen: set[str] = set()
    analogs: list[str] = []

    for smi in seed_smiles:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        canon_seed = Chem.MolToSmiles(mol, canonical=True)
        seen.add(canon_seed)
        count = 0

        for smarts, repl in SIMPLE_SWAPS:
            patt = Chem.MolFromSmarts(smarts)
            repl_mol = Chem.MolFromSmiles(repl)
            if patt is None or repl_mol is None:
                continue
            for prod in Chem.ReplaceSubstructs(mol, patt, repl_mol):
                try:
                    Chem.SanitizeMol(prod)
                    cand = Chem.MolToSmiles(prod, canonical=True)
                except Exception:
                    continue
                if cand not in seen:
                    seen.add(cand)
                    analogs.append(cand)
                    count += 1
                    if count >= max_per_seed:
                        break
            if count >= max_per_seed:
                break
    return analogs


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run ADMET Workbench compound generation spike.")
    parser.add_argument("--seeds", default="", help="Comma-separated seed SMILES.")
    parser.add_argument("--seeds-file", default=None, help="Optional .smi file of seed SMILES (one per line).")
    parser.add_argument(
        "--endpoints",
        default="",
        help="Comma-separated 'endpoint[@pred_col]:max|min:low:high[:weight[:uq_scale]]' specs.",
    )
    parser.add_argument(
        "--pk-panel",
        default=None,
        help="Optional PK MetaEndpoint spec: 'endpoint[:log10_aucu_low:log10_aucu_high[:weight[:species]]]'",
    )
    parser.add_argument(
        "--pk-col-map",
        default="",
        help="Optional column rename map for --pk-panel: 'src_col=pk_param,...'",
    )
    parser.add_argument("--min-anchor-sim", type=float, default=0.35)
    parser.add_argument("--out-dir", default="spike_out")
    parser.add_argument("--warmup", action="store_true", help="Warm up serverless endpoints before timing.")
    parser.add_argument("--run-reinvent", action="store_true", help="Also execute REINVENT 4 via --config.")
    parser.add_argument("--config", default="config.toml")
    parser.add_argument("--reinvent-bin", default=None, help="Path to `reinvent` CLI (auto-detects spike .venv).")
    args = parser.parse_args(argv)

    seeds = load_smiles_args(args.seeds, args.seeds_file)
    if not seeds:
        parser.error("Provide seed SMILES via --seeds and/or --seeds-file.")

    specs = [ObjectiveSpec.parse(s.strip()) for s in args.endpoints.split(",") if s.strip()]
    pk_panel = PKPanelSpec.parse(args.pk_panel, col_map=parse_col_map(args.pk_col_map)) if args.pk_panel else None
    if not specs and pk_panel is None:
        parser.error("Provide at least one of --endpoints or --pk-panel.")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    scorer = WorkbenchScorer(
        specs,
        anchor_smiles=seeds,
        min_anchor_sim=args.min_anchor_sim,
        pk_panel=pk_panel,
    )

    timings: dict[str, object] = {}
    if args.warmup or args.run_reinvent:
        warmup_s = scorer.warmup(seeds[0])
        timings["warmup_s"] = round(warmup_s, 3)
        print(f"[warmup] warmed {len(scorer.endpoints)} endpoint(s) in {warmup_s:.2f}s")

    # Save seeds for REINVENT Mol2Mol and post-run evaluation
    (out_dir / "seeds.smi").write_text("\n".join(seeds) + "\n")

    # 1. Score the seed compounds
    seed_df, seed_s = scorer.score_batch(seeds)
    seed_df.to_csv(out_dir / "seeds_scored.csv", index=False)
    print(f"[seeds] scored {len(seed_df)} compounds in {seed_s:.2f}s (mean score={seed_df['total_score'].mean():.3f})")

    # 2. Arm A: One-shot analog enumeration baseline
    analogs = enumerate_local_analogs(seeds)
    enum_df, enum_s = scorer.score_batch(analogs)
    enum_df.to_csv(out_dir / "enumeration_scored.csv", index=False)
    print(
        f"[enumeration] scored {len(enum_df)} analogs in {enum_s:.2f}s "
        f"(top-10 mean={enum_df['total_score'].nlargest(10).mean():.3f})"
    )

    timings.update(
        {
            "seed_count": len(seed_df),
            "seed_score_s": round(seed_s, 3),
            "enum_count": len(enum_df),
            "enum_score_s": round(enum_s, 3),
        }
    )

    # 3. Arm B: REINVENT 4 RL (optional)
    if args.run_reinvent:
        spike_dir = Path(__file__).resolve().parent
        local_reinvent = spike_dir / ".venv" / "bin" / "reinvent"
        default_bin = str(local_reinvent) if local_reinvent.exists() else shutil.which("reinvent")
        reinvent_bin = args.reinvent_bin or default_bin
        if reinvent_bin is None:
            raise RuntimeError(
                "`reinvent` CLI not found. Install into spikes/reinvent_gen/.venv or pass --reinvent-bin."
            )

        # Start an in-process HTTP scoring server so REINVENT avoids Workbench/AWS import
        # overhead on every RL step and records per-step scoring latency.
        server, _thread, scorer_url, server_stats = start_scoring_server(scorer, host="127.0.0.1", port=0)
        try:
            raw_cfg = Path(args.config).read_text()
            resolved_cfg = (
                raw_cfg.replace("{SCORER_URL}", scorer_url)
                .replace("{SCORER_CLIENT}", str(spike_dir / "scorer_client.py"))
                .replace("{PYTHON_BIN}", sys.executable)
                .replace("{OUT_DIR}", str(out_dir.resolve()))
                .replace("{SPIKE_DIR}", str(spike_dir))
            )
            run_cfg_path = out_dir / "reinvent_run.toml"
            run_cfg_path.write_text(resolved_cfg)

            t0 = time.perf_counter()
            subprocess.run([reinvent_bin, str(run_cfg_path)], check=True)
            rl_s = time.perf_counter() - t0
        finally:
            server.shutdown()
            server.server_close()

        timings["reinvent_total_s"] = round(rl_s, 3)
        lats = server_stats["latencies_s"]
        if lats:
            timings["reinvent_score_steps"] = len(lats)
            timings["reinvent_score_mean_s"] = round(float(np.mean(lats)), 3)
            timings["reinvent_score_median_s"] = round(float(np.median(lats)), 3)
            timings["reinvent_score_p95_s"] = round(float(np.percentile(lats, 95)), 3)
            timings["reinvent_mean_batch_size"] = round(float(np.mean(server_stats["batch_sizes"])), 1)
        print(
            f"[reinvent] completed in {rl_s:.1f}s "
            f"(scoring: {len(lats)} steps, median={timings.get('reinvent_score_median_s')}s/step)"
        )

        # Re-score unique REINVENT outputs with the exact same WorkbenchScorer so audit metrics
        # (UQ, anchor similarity, PK plausibility) are directly comparable to seeds & enumeration.
        rl_csvs = sorted(p for p in out_dir.glob("reinvent_rl_*.csv") if p.name != "reinvent_rl_scored.csv")
        if rl_csvs:
            raw_rl = pd.concat([pd.read_csv(p) for p in rl_csvs], ignore_index=True)
            s_col = "SMILES" if "SMILES" in raw_rl.columns else "smiles"
            if s_col in raw_rl.columns:
                all_smiles = raw_rl[s_col].dropna().astype(str).tolist()
                unique_smiles = list(dict.fromkeys(all_smiles))
                rl_scored, rescore_s = scorer.score_batch(unique_smiles)
                rl_scored.to_csv(out_dir / "reinvent_rl_scored.csv", index=False)
                timings["reinvent_unique_scored"] = len(rl_scored)
                timings["reinvent_rescore_s"] = round(rescore_s, 3)
                print(
                    f"[reinvent] re-scored {len(rl_scored)} unique SMILES (from {len(all_smiles)} total) "
                    f"in {rescore_s:.2f}s (top-10 mean={rl_scored['total_score'].nlargest(10).mean():.3f})"
                )

    (out_dir / "timings.json").write_text(json.dumps(timings, indent=2) + "\n")


if __name__ == "__main__":
    main()
