"""Workbench Endpoint scoring bridge for REINVENT 4 (and baseline enumeration).

Can be used in two ways:
  1. Imported directly by `run_spike.py` to score batches of SMILES.
  2. Invoked as a REINVENT 4 `ExternalProcess` scoring component:
       - Reads SMILES (one per line) from stdin.
       - Writes REINVENT's expected JSON payload to stdout:
         {"version": 1, "payload": {"predictions": [...], ...}}

Design notes (see ~/work/workbench-notes/reinvent_spike.md):
  - Calls `Endpoint(name).fast_inference(df)` (works for both single and MetaEndpoints).
  - Applies smooth [0, 1] sigmoid desirability transforms per objective (maximize / minimize).
  - Optionally scores a 4-head PK panel via `workbench.utils.pk_utils` (`exposure()` +
    `plausibility_flags()`), rewarding `log10(auc_u)` while zeroing out physically impossible
    PK predictions (`HARD_CHECKS`) instead of treating PPB/CL/Vss/F as isolated checkboxes.
  - Optionally damps scores when Workbench UQ intervals are wide or when generated molecules
    drift far from the anchor/seed chemical space (`similarity_fingerprints`).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs

from workbench.api import Endpoint
from workbench.utils.chem_utils.fingerprints import similarity_fingerprints
from workbench.utils.pk_utils import HARD_CHECKS, PK_PARAMS, exposure, plausibility_flags


@dataclass
class ObjectiveSpec:
    """Configuration for one Workbench endpoint objective."""

    endpoint_name: str
    direction: str = "max"  # "max" (higher is better) or "min" (lower is better)
    low: float = 0.0
    high: float = 1.0
    weight: float = 1.0
    pred_col: str = "prediction"
    uq_col: str | None = "prediction_std"
    uq_scale: float | None = None  # If set, damps score as exp(-(uq / uq_scale)^2)

    @classmethod
    def parse(cls, spec: str) -> "ObjectiveSpec":
        """Parse 'endpoint[@pred_col]:max|min:low:high[:weight[:uq_scale]]' CLI shorthand."""
        parts = spec.split(":")
        if len(parts) < 4:
            raise ValueError(f"Expected 'endpoint[@pred_col]:max|min:low:high[:weight[:uq_scale]]', got '{spec}'")
        ep_part = parts[0].strip()
        if "@" in ep_part:
            endpoint_name, pred_col = [p.strip() for p in ep_part.split("@", 1)]
        else:
            endpoint_name, pred_col = ep_part, "prediction"
        direction = parts[1].strip().lower()
        if direction not in {"max", "min"}:
            raise ValueError(f"Direction must be 'max' or 'min', got '{direction}' in '{spec}'")
        weight = float(parts[4]) if len(parts) > 4 and parts[4].strip() else 1.0
        uq_scale = float(parts[5]) if len(parts) > 5 and parts[5].strip() else None
        return cls(
            endpoint_name=endpoint_name,
            direction=direction,
            low=float(parts[2]),
            high=float(parts[3]),
            weight=weight,
            pred_col=pred_col,
            uq_scale=uq_scale,
        )


def parse_col_map(spec: str | None) -> dict[str, str] | None:
    """Parse 'src1=dst1,src2=dst2' into a rename dict (or None if empty)."""
    if not spec or not spec.strip():
        return None
    mapping: dict[str, str] = {}
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"Expected 'src_col=pk_param' in col_map, got '{item}'")
        src, dst = item.split("=", 1)
        mapping[src.strip()] = dst.strip()
    return mapping or None


@dataclass
class PKPanelSpec:
    """Optional PK-panel exposure objective backed by a MetaEndpoint emitting PK_PARAMS.

    Maps a MetaEndpoint's predicted columns to `cl_ml_min_kg`, `vss_l_kg`, `f_percent`,
    and `fu_percent`, gates with `plausibility_flags()`, and scores `log10(auc_u)`.
    """

    endpoint_name: str
    log10_aucu_low: float = -3.0
    log10_aucu_high: float = -1.0
    weight: float = 1.0
    species: str = "mouse"
    col_map: dict[str, str] | None = None  # Optional rename {endpoint_col: pk_param}

    @classmethod
    def parse(cls, spec: str, col_map: dict[str, str] | None = None) -> "PKPanelSpec":
        """Parse 'endpoint[:log10_aucu_low:log10_aucu_high[:weight[:species]]]' CLI shorthand."""
        parts = spec.split(":")
        endpoint_name = parts[0].strip()
        if not endpoint_name:
            raise ValueError(f"PK panel spec missing endpoint name: '{spec}'")
        if len(parts) == 1:
            return cls(endpoint_name=endpoint_name, col_map=col_map)
        if len(parts) == 2:
            raise ValueError(
                f"Expected 'endpoint[:log10_aucu_low:log10_aucu_high[:weight[:species]]]', got '{spec}'"
            )
        return cls(
            endpoint_name=endpoint_name,
            log10_aucu_low=float(parts[1]),
            log10_aucu_high=float(parts[2]),
            weight=float(parts[3]) if len(parts) > 3 and parts[3].strip() else 1.0,
            species=parts[4].strip().lower() if len(parts) > 4 and parts[4].strip() else "mouse",
            col_map=col_map,
        )


def load_smiles_args(smiles_csv: str = "", smiles_file: str | None = None) -> list[str]:
    """Load SMILES from a comma-separated CLI string and/or a line-delimited .smi file."""
    out: list[str] = []
    if smiles_csv:
        out.extend(s.strip() for s in smiles_csv.split(",") if s.strip())
    if smiles_file:
        for line in Path(smiles_file).read_text().splitlines():
            tok = line.strip().split()[0] if line.strip() else ""
            if tok:
                out.append(tok)
    return out


def sigmoid_desirability(values: np.ndarray, low: float, high: float, direction: str) -> np.ndarray:
    """Map raw predictions smoothly into [0, 1]."""
    mid = 0.5 * (low + high)
    span = max(abs(high - low), 1e-6)
    k = 4.0 / span  # ~0.12 at low, ~0.88 at high
    z = k * (values - mid) if direction == "max" else -k * (values - mid)
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def max_tanimoto_to_anchors(query_smiles: list[str], anchor_smiles: list[str]) -> np.ndarray:
    """Max Morgan-count Tanimoto similarity of each query to an anchor set (0.0 if invalid)."""
    out = np.zeros(len(query_smiles), dtype=float)
    if not anchor_smiles:
        return np.ones(len(query_smiles), dtype=float)

    a_fps, _ = similarity_fingerprints(anchor_smiles)
    q_fps, q_pos = similarity_fingerprints(query_smiles)
    if not a_fps or not q_fps:
        return out

    for fp, pos in zip(q_fps, q_pos):
        sims = DataStructs.BulkTanimotoSimilarity(fp, a_fps)
        out[pos] = float(max(sims)) if sims else 0.0
    return out


class WorkbenchScorer:
    """Multi-objective scorer backed by Workbench sync/local Endpoints."""

    def __init__(
        self,
        objectives: list[ObjectiveSpec],
        anchor_smiles: list[str] | None = None,
        min_anchor_sim: float = 0.35,
        pk_panel: PKPanelSpec | None = None,
    ):
        self.objectives = objectives
        self.endpoints = {obj.endpoint_name: Endpoint(obj.endpoint_name) for obj in objectives}
        self.pk_panel = pk_panel
        if pk_panel is not None and pk_panel.endpoint_name not in self.endpoints:
            self.endpoints[pk_panel.endpoint_name] = Endpoint(pk_panel.endpoint_name)
        self.anchor_smiles = anchor_smiles or []
        self.min_anchor_sim = min_anchor_sim

    def warmup(self, smiles: str = "c1ccccc1") -> float:
        """Warm up all Endpoints concurrently (handles SageMaker serverless cold starts)."""
        t0 = time.perf_counter()
        if not self.endpoints:
            return 0.0
        probe_df = pd.DataFrame({"smiles": [smiles]})

        def _warm(ep_name: str) -> None:
            ep = self.endpoints[ep_name]
            if hasattr(ep, "inference"):
                ep.inference(probe_df.copy())
            else:
                ep.fast_inference(probe_df.copy())

        with ThreadPoolExecutor(max_workers=len(self.endpoints)) as pool:
            list(pool.map(_warm, self.endpoints.keys()))
        return time.perf_counter() - t0

    def _run_endpoints(self, valid_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
        """Invoke each unique Endpoint once (concurrently when >1 endpoint)."""
        if len(valid_df) == 0 or not self.endpoints:
            return {}
        names = list(self.endpoints.keys())
        if len(names) == 1:
            n0 = names[0]
            return {n0: self.endpoints[n0].fast_inference(valid_df.copy())}
        with ThreadPoolExecutor(max_workers=len(names)) as pool:
            futs = {name: pool.submit(self.endpoints[name].fast_inference, valid_df.copy()) for name in names}
            return {name: fut.result() for name, fut in futs.items()}

    def score_batch(self, smiles_list: list[str]) -> tuple[pd.DataFrame, float]:
        """Score a batch of SMILES; returns (results_df, elapsed_seconds)."""
        t0 = time.perf_counter()
        n = len(smiles_list)
        valid_mask = np.array(
            [Chem.MolFromSmiles(s) is not None if isinstance(s, str) else False for s in smiles_list],
            dtype=bool,
        )

        result = pd.DataFrame({"smiles": smiles_list, "valid": valid_mask})
        weighted_log_sum = np.zeros(n, dtype=float)
        total_weight = 0.0

        valid_df = pd.DataFrame({"smiles": [s for s, ok in zip(smiles_list, valid_mask) if ok]})
        preds_by_endpoint = self._run_endpoints(valid_df)

        for obj in self.objectives:
            raw = np.full(n, np.nan, dtype=float)
            uq = np.full(n, np.nan, dtype=float)
            desirability = np.zeros(n, dtype=float)

            if len(valid_df) > 0:
                preds = preds_by_endpoint[obj.endpoint_name]
                pred_vals = preds[obj.pred_col].to_numpy(dtype=float)
                raw[valid_mask] = pred_vals
                desirability[valid_mask] = sigmoid_desirability(pred_vals, obj.low, obj.high, obj.direction)

                # Optional UQ damping to deter RL reward hacking in high-uncertainty regions
                if obj.uq_col and obj.uq_col in preds.columns:
                    uq_vals = preds[obj.uq_col].to_numpy(dtype=float)
                    uq[valid_mask] = uq_vals
                    if obj.uq_scale:
                        damp = np.exp(-((np.nan_to_num(uq_vals, nan=0.0) / obj.uq_scale) ** 2))
                        desirability[valid_mask] *= damp

            prefix = obj.endpoint_name.replace("-", "_")
            if obj.pred_col != "prediction":
                prefix = f"{prefix}_{obj.pred_col}"
            result[f"{prefix}_pred"] = raw
            if not np.all(np.isnan(uq)):
                result[f"{prefix}_uq"] = uq
            result[f"{prefix}_score"] = desirability

            weighted_log_sum += obj.weight * np.log(np.clip(desirability, 1e-6, 1.0))
            total_weight += obj.weight

        # Optional PK-panel exposure objective (AUCu + physical plausibility gate)
        if self.pk_panel is not None:
            pk_log_aucu = np.full(n, np.nan, dtype=float)
            pk_hard_viol = np.zeros(n, dtype=bool)
            pk_score = np.zeros(n, dtype=float)

            if len(valid_df) > 0:
                pk_preds = preds_by_endpoint[self.pk_panel.endpoint_name]
                if self.pk_panel.col_map:
                    pk_preds = pk_preds.rename(columns=self.pk_panel.col_map)

                missing = [c for c in PK_PARAMS if c not in pk_preds.columns]
                if missing:
                    raise KeyError(f"PK panel endpoint '{self.pk_panel.endpoint_name}' missing columns {missing}")

                flags = plausibility_flags(pk_preds[PK_PARAMS], species=self.pk_panel.species)
                hard_bad = flags[HARD_CHECKS].any(axis=1).to_numpy(dtype=bool)
                exp_df = exposure(pk_preds[PK_PARAMS])
                with np.errstate(divide="ignore", invalid="ignore"):
                    log_aucu = np.log10(np.clip(exp_df["auc_u"].to_numpy(dtype=float), 1e-12, None))

                s_pk = sigmoid_desirability(
                    log_aucu, self.pk_panel.log10_aucu_low, self.pk_panel.log10_aucu_high, "max"
                )
                s_pk[hard_bad] = 0.0

                pk_log_aucu[valid_mask] = log_aucu
                pk_hard_viol[valid_mask] = hard_bad
                pk_score[valid_mask] = s_pk

            result["pk_log10_auc_u"] = pk_log_aucu
            result["pk_hard_violation"] = pk_hard_viol
            result["pk_exposure_score"] = pk_score

            weighted_log_sum += self.pk_panel.weight * np.log(np.clip(pk_score, 1e-6, 1.0))
            total_weight += self.pk_panel.weight

        # Geometric mean across objectives so a zero on any gate collapses the reward
        composite = np.exp(weighted_log_sum / max(total_weight, 1e-6)) if total_weight > 0 else np.zeros(n)

        # Applicability-domain / series-anchor damping
        max_sim = max_tanimoto_to_anchors(smiles_list, self.anchor_smiles)
        result["max_anchor_sim"] = max_sim
        if self.anchor_smiles and self.min_anchor_sim > 0:
            ad_factor = np.clip(max_sim / self.min_anchor_sim, 0.0, 1.0)
            composite = composite * ad_factor

        composite[~valid_mask] = 0.0
        result["total_score"] = composite
        return result, time.perf_counter() - t0


def start_scoring_server(
    scorer: WorkbenchScorer,
    host: str = "127.0.0.1",
    port: int = 0,
) -> tuple[ThreadingHTTPServer, threading.Thread, str, dict]:
    """Start a persistent local HTTP server for REINVENT 4 scoring (eliminates per-step import overhead).

    Accepts POST /score with newline-delimited SMILES and returns REINVENT 4's ExternalProcess
    JSON payload: {"version": 1, "payload": {"predictions": [...]}}.
    """
    stats: dict[str, list] = {"latencies_s": [], "batch_sizes": []}
    lock = threading.Lock()

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            if self.path not in {"/score", "/"}:
                self.send_error(404)
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8")
            smiles_list = [line.strip() for line in raw.splitlines() if line.strip()]
            df, elapsed = scorer.score_batch(smiles_list)
            with lock:
                stats["latencies_s"].append(round(elapsed, 4))
                stats["batch_sizes"].append(len(smiles_list))
            body = json.dumps({"version": 1, "payload": {"predictions": df["total_score"].tolist()}}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return  # Keep server output quiet during RL loops

    server = ThreadingHTTPServer((host, port), _Handler)
    actual_port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, f"http://{host}:{actual_port}/score", stats


def _cli(argv: list[str] | None = None) -> None:
    """REINVENT 4 ExternalProcess entrypoint (reads SMILES from stdin, writes JSON to stdout)."""
    parser = argparse.ArgumentParser(description="REINVENT 4 ExternalProcess scorer for Workbench Endpoints.")
    parser.add_argument(
        "--endpoints",
        default="",
        help="Comma-separated specs: 'endpoint[@pred_col]:max|min:low:high[:weight[:uq_scale]],...'",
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
    parser.add_argument("--anchors", default="", help="Comma-separated anchor/seed SMILES for AD damping.")
    parser.add_argument("--anchors-file", default=None, help="Optional .smi file of anchor/seed SMILES.")
    parser.add_argument("--min-anchor-sim", type=float, default=0.35)
    parser.add_argument("--serve", action="store_true", help="Run as a persistent local HTTP scoring server.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host for --serve.")
    parser.add_argument("--port", type=int, default=8765, help="Bind port for --serve.")
    parser.add_argument("--warmup", action="store_true", help="Warm up endpoints before serving.")
    args = parser.parse_args(argv)

    specs = [ObjectiveSpec.parse(s.strip()) for s in args.endpoints.split(",") if s.strip()]
    pk_panel = PKPanelSpec.parse(args.pk_panel, col_map=parse_col_map(args.pk_col_map)) if args.pk_panel else None
    if not specs and pk_panel is None:
        parser.error("Provide at least one of --endpoints or --pk-panel.")

    anchors = load_smiles_args(args.anchors, args.anchors_file)

    if args.serve:
        scorer = WorkbenchScorer(
            specs,
            anchor_smiles=anchors,
            min_anchor_sim=args.min_anchor_sim,
            pk_panel=pk_panel,
        )
        if args.warmup:
            w_s = scorer.warmup()
            print(f"[server] warmed up {len(scorer.endpoints)} endpoint(s) in {w_s:.2f}s", flush=True)
        server, thread, url, _ = start_scoring_server(scorer, host=args.host, port=args.port)
        print(f"[server] listening on {url}", flush=True)
        try:
            thread.join()
        except KeyboardInterrupt:
            server.shutdown()
        return

    smiles_list = [line.strip() for line in sys.stdin if line.strip()]

    # Keep stdout clean for REINVENT 4's JSON parser even if Workbench/AWS prints status lines.
    with contextlib.redirect_stdout(sys.stderr):
        scorer = WorkbenchScorer(
            specs,
            anchor_smiles=anchors,
            min_anchor_sim=args.min_anchor_sim,
            pk_panel=pk_panel,
        )
        df, _ = scorer.score_batch(smiles_list)

    payload = {
        "version": 1,
        "payload": {
            "predictions": df["total_score"].tolist(),
        },
    }
    sys.stdout.write(json.dumps(payload))


if __name__ == "__main__":
    _cli()
