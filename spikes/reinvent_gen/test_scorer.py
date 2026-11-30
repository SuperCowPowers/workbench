"""Unit tests for the REINVENT 4 compound generation spike (offline, mocked Endpoints).

Run from repo root:
    pytest spikes/reinvent_gen/test_scorer.py
"""

from __future__ import annotations

import io
import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from workbench_scorer import (
    ObjectiveSpec,
    PKPanelSpec,
    WorkbenchScorer,
    _cli,
    parse_col_map,
    sigmoid_desirability,
    start_scoring_server,
)


def test_sigmoid_desirability_direction():
    vals = np.array([-4.0, -2.5, -1.0])
    s_max = sigmoid_desirability(vals, low=-4.0, high=-1.0, direction="max")
    s_min = sigmoid_desirability(vals, low=-4.0, high=-1.0, direction="min")
    assert s_max[0] < s_max[1] < s_max[2]
    assert s_min[0] > s_min[1] > s_min[2]
    assert np.isclose(s_max[1], 0.5)


def test_scorer_handles_invalid_smiles_uq_and_ad_damping():
    mock_ep = MagicMock()
    mock_ep.fast_inference.return_value = pd.DataFrame(
        {
            "prediction": [-1.5, -1.5],  # Same raw prediction for both valid SMILES
            "prediction_std": [0.1, 2.0],  # Second compound has much higher uncertainty
        }
    )

    spec = ObjectiveSpec("aqsol-reg-xgb", direction="max", low=-4.0, high=-1.0, uq_scale=1.0)
    with patch("workbench_scorer.Endpoint", return_value=mock_ep):
        scorer = WorkbenchScorer([spec], anchor_smiles=["CC(=O)Oc1ccccc1C(=O)O"], min_anchor_sim=0.35)
        df, elapsed = scorer.score_batch(["CC(=O)Oc1ccccc1C(=O)O", "CC(=O)Oc1ccccc1C(=O)OC", "NOT_A_SMILES"])

    assert elapsed >= 0.0
    assert df["valid"].tolist() == [True, True, False]
    assert df.loc[2, "total_score"] == 0.0
    # Lower UQ compound should score strictly higher than high-UQ compound
    assert df.loc[0, "total_score"] > df.loc[1, "total_score"]


def test_pk_panel_hard_plausibility_gate():
    mock_pk = MagicMock()
    mock_pk.fast_inference.return_value = pd.DataFrame(
        {
            "cl_ml_min_kg": [15.0, -5.0],  # Row 1 has impossible negative clearance
            "vss_l_kg": [2.0, 2.0],
            "f_percent": [60.0, 60.0],
            "fu_percent": [10.0, 10.0],
        }
    )

    pk_spec = PKPanelSpec(endpoint_name="mouse-pk-meta", log10_aucu_low=-3.0, log10_aucu_high=-1.0)
    with patch("workbench_scorer.Endpoint", return_value=mock_pk):
        scorer = WorkbenchScorer([], pk_panel=pk_spec)
        df, _ = scorer.score_batch(["c1ccccc1", "Cc1ccccc1"])

    assert bool(df.loc[0, "pk_hard_violation"]) is False
    assert bool(df.loc[1, "pk_hard_violation"]) is True
    assert df.loc[0, "pk_exposure_score"] > 0.0
    assert df.loc[1, "pk_exposure_score"] == 0.0
    assert df.loc[1, "total_score"] < 1e-3


def test_spec_parsing_and_col_map():
    obj = ObjectiveSpec.parse("cyp-reg-v1@cyp3a4_pred:min:0.0:1.0:2.0:0.5")
    assert obj.endpoint_name == "cyp-reg-v1"
    assert obj.pred_col == "cyp3a4_pred"
    assert obj.direction == "min"
    assert obj.low == 0.0 and obj.high == 1.0
    assert obj.weight == 2.0 and obj.uq_scale == 0.5

    cmap = parse_col_map("cl=cl_ml_min_kg, vss=vss_l_kg")
    assert cmap == {"cl": "cl_ml_min_kg", "vss": "vss_l_kg"}
    assert parse_col_map("") is None

    pk_default = PKPanelSpec.parse("mouse-pk-meta")
    assert pk_default.endpoint_name == "mouse-pk-meta"
    assert pk_default.species == "mouse"

    pk_full = PKPanelSpec.parse("rat-pk-meta:-2.5:-0.5:1.5:rat", col_map=cmap)
    assert pk_full.endpoint_name == "rat-pk-meta"
    assert pk_full.log10_aucu_low == -2.5
    assert pk_full.log10_aucu_high == -0.5
    assert pk_full.weight == 1.5
    assert pk_full.species == "rat"
    assert pk_full.col_map == cmap

    with pytest.raises(ValueError):
        PKPanelSpec.parse("rat-pk-meta:-2.5")


def test_cli_pk_panel_and_stdout_isolation(monkeypatch, tmp_path):
    mock_pk = MagicMock()

    def noisy_inference(df):
        print("NOISY WORKBENCH STDOUT LOG THAT MUST NOT BREAK JSON")
        return pd.DataFrame(
            {
                "cl_pred": [15.0, -5.0],
                "vss_l_kg": [2.0, 2.0],
                "f_percent": [60.0, 60.0],
                "fu_percent": [10.0, 10.0],
            }
        )

    mock_pk.fast_inference.side_effect = noisy_inference

    anchors_file = tmp_path / "seeds.smi"
    anchors_file.write_text("c1ccccc1\n")

    fake_stdin = io.StringIO("c1ccccc1\nCc1ccccc1\n")
    fake_stdout = io.StringIO()
    fake_stderr = io.StringIO()
    monkeypatch.setattr("sys.stdin", fake_stdin)
    monkeypatch.setattr("sys.stdout", fake_stdout)
    monkeypatch.setattr("sys.stderr", fake_stderr)

    with patch("workbench_scorer.Endpoint", return_value=mock_pk):
        _cli(
            [
                "--pk-panel",
                "mouse-pk-meta:-3.0:-1.0:1.0:mouse",
                "--pk-col-map",
                "cl_pred=cl_ml_min_kg",
                "--anchors-file",
                str(anchors_file),
            ]
        )

    payload = json.loads(fake_stdout.getvalue())
    assert payload["version"] == 1
    preds = payload["payload"]["predictions"]
    assert len(preds) == 2
    assert preds[0] > 0.0
    assert preds[1] < 1e-3
    assert "NOISY WORKBENCH STDOUT LOG" in fake_stderr.getvalue()


def test_scoring_server_and_thin_client():
    mock_ep = MagicMock()
    mock_ep.fast_inference.return_value = pd.DataFrame(
        {"prediction": [-3.0, -5.0], "prediction_std": [0.1, 0.2]}
    )
    spec = ObjectiveSpec("ksol-reg-chemprop", direction="max", low=-6.0, high=-2.5, uq_scale=1.0)
    with patch("workbench_scorer.Endpoint", return_value=mock_ep):
        scorer = WorkbenchScorer([spec], anchor_smiles=["c1ccccc1"], min_anchor_sim=0.35)
        server, _thread, url, stats = start_scoring_server(scorer, host="127.0.0.1", port=0)
        try:
            client_script = Path(__file__).resolve().parent / "scorer_client.py"
            proc = subprocess.run(
                [sys.executable, str(client_script), "--url", url],
                input="c1ccccc1\nCc1ccccc1\n",
                text=True,
                capture_output=True,
                check=True,
            )
        finally:
            server.shutdown()
            server.server_close()

    payload = json.loads(proc.stdout)
    assert payload["version"] == 1
    preds = payload["payload"]["predictions"]
    assert len(preds) == 2
    assert preds[0] > preds[1] > 0.0
    assert stats["batch_sizes"] == [2]
    assert len(stats["latencies_s"]) == 1
