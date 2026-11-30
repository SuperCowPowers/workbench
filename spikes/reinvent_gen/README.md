# REINVENT 4 Compound Generation Spike

Self-contained spike testing whether steering **REINVENT 4** (Mol2Mol / staged learning) with
Workbench `Endpoint.fast_inference()` produces in-domain, multi-objective improvements without
reward-hacking QSAR blind spots—and whether it beats simple one-shot analog enumeration.

See `~/work/workbench-notes/reinvent_spike.md` for full design context and go/no-go criteria.

## Files

- `requirements.txt` — Extra dependencies (`reinvent`, `rdkit`) kept out of `pyproject.toml`.
- `workbench_scorer.py` — Scoring bridge usable as a Python library, a REINVENT 4
  `ExternalProcess` CLI (JSON over stdin/stdout), or a persistent local HTTP server (`--serve`).
  Handles concurrent `Endpoint.fast_inference()`, desirability transforms, UQ damping,
  Tanimoto AD penalties, and `--pk-panel` (`pk_utils.exposure()` + `HARD_CHECKS` gating).
- `scorer_client.py` — Zero-dependency stdlib `ExternalProcess` thin client (~25ms startup)
  that forwards SMILES to `workbench_scorer.py --serve` / `run_spike.py --run-reinvent`.
- `config.toml` — REINVENT 4 `staged_learning` (Mol2Mol) config template wired to
  `scorer_client.py` + `SAScore` + `IdenticalMurckoScaffold` diversity filter.
- `run_spike.py` — Runs the analog-enumeration baseline and (with `--run-reinvent`) the
  REINVENT 4 Mol2Mol RL arm against the exact same `WorkbenchScorer`, logging per-step latency.
- `evaluate_spike.py` — Compares both arms on validity/uniqueness, Murcko scaffold diversity,
  objective lift over seeds, UQ width drift, nearest-neighbor Tanimoto similarity, and PK metrics.

## Quick Start

```bash
# 1. Run offline unit tests
.venv/bin/pytest --no-cov spikes/reinvent_gen/test_scorer.py

# 2. Smoke-test the scorer and analog baseline against warm Workbench endpoints
AWS_PROFILE=scp_sandbox WORKBENCH_CONFIG=~/.workbench/scp_sandbox.json \
  .venv/bin/python spikes/reinvent_gen/run_spike.py --warmup \
    --seeds "CC(=O)Oc1ccccc1C(=O)O,CN1C=NC2=C1C(=O)N(C(=O)N2C)C" \
    --endpoints "ksol-reg-chemprop:max:-6.0:-2.5:1.0:0.5,hlm-clint-reg-chemprop:min:0.2:2.0:1.0:0.5"

# 3. Optional: include a 4-head PK MetaEndpoint via --pk-panel
#    --pk-panel "mouse-pk-meta:-3.0:-1.0:1.0:mouse" --pk-col-map "cl=cl_ml_min_kg,..."

# 4. Run both arms (enumeration + REINVENT 4 Mol2Mol via in-process HTTP scorer)
AWS_PROFILE=scp_sandbox WORKBENCH_CONFIG=~/.workbench/scp_sandbox.json \
  .venv/bin/python spikes/reinvent_gen/run_spike.py --run-reinvent \
    --config spikes/reinvent_gen/config.toml \
    --seeds-file spikes/reinvent_gen/spike_out/seeds.smi \
    --endpoints "ksol-reg-chemprop:max:-6.0:-2.5:1.0:0.5,hlm-clint-reg-chemprop:min:0.2:2.0:1.0:0.5,logd-reg-chemprop:min:1.0:4.0:0.5:1.0"

# 5. Audit both arms
.venv/bin/python spikes/reinvent_gen/evaluate_spike.py --results-dir spikes/reinvent_gen/spike_out
```
