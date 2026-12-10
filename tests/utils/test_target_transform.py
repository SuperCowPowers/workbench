"""Tests for target transforms."""

import json
import logging

import numpy as np
import pandas as pd
import pytest

from workbench.utils.target_transform import (
    ArcSinh,
    Identity,
    Log10,
    Logit,
    OutputScaling,
    TargetAdapter,
    check_target_domain,
    clip_to_bounds,
    forward_predictions,
    load_target_adapter,
    resolve_output_scaling,
    resolve_output_scalings,
    resolve_prediction_bounds,
    resolve_target_transform,
    resolve_target_transforms,
)

TARGETS = ["ksol", "logd", "mppb"]


def assert_transform_contract(transform, values, domain_errors=()):
    """The contract every transform owes, as the module docstring states it.

    Args:
        transform: The transform under test.
        values: In-domain targets, spanning the range the transform is meant for.
        domain_errors: ``(values, message_pattern)`` pairs the transform must reject.
    """
    y = np.sort(np.asarray(values, dtype=float))
    forward = transform.forward(y)

    np.testing.assert_allclose(transform.inverse(forward), y, rtol=1e-9, atol=1e-12)
    assert np.all(np.diff(forward) > 0), "forward must be monotonic increasing"

    with_nan = transform.forward(np.array([y[0], np.nan, y[-1]]))
    assert np.isnan(with_nan[1]), "a missing target stays missing"
    np.testing.assert_allclose(with_nan[[0, 2]], forward[[0, -1]], rtol=1e-9, atol=1e-12)

    # Constructor args ride to the serving container in hyperparameters.json, and the spec
    # built from them must rebuild the same transform. repr is a label, not a spec.
    args = vars(transform)
    assert json.loads(json.dumps(args)) == args, "constructor args must be JSON-serializable"
    rebuilt = resolve_target_transform({"name": transform.name, **args})
    assert type(rebuilt) is type(transform) and vars(rebuilt) == args
    assert transform.name in repr(transform)

    for bad_values, message in domain_errors:
        with pytest.raises(ValueError, match=message):
            transform.forward(np.asarray(bad_values, dtype=float))


def test_contract_identity():
    assert_transform_contract(Identity(), [-2.0, 0.0, 3.5])


def test_contract_log10():
    assert_transform_contract(
        Log10(offset=0.01),
        [0.0, 0.5, 10.0, 250.0],
        domain_errors=[([-1.0, 1.0], r"needs target \+ offset > 0")],
    )


def test_contract_logit():
    assert_transform_contract(
        Logit(ceiling=120.0),
        [0.002, 1.0, 50.0, 99.5],
        domain_errors=[([0.0, 1.0], "needs target > 0"), ([1.0, 1345.0], "needs target < ceiling")],
    )


def test_contract_arcsinh():
    """No domain errors to check: arcsinh is defined for every real target."""
    assert_transform_contract(ArcSinh(scale=0.1), [-50.0, 0.0, 0.05, 100.0])


def test_resolve_accepts_none_bare_name_and_dict():
    assert isinstance(resolve_target_transform(None), Identity)
    assert isinstance(resolve_target_transform("identity"), Identity)
    assert isinstance(resolve_target_transform("log10"), Log10)
    resolved = resolve_target_transform({"name": "log10", "offset": 0.25})
    assert isinstance(resolved, Log10)
    assert resolved.offset == 0.25


def test_resolve_defaults_offset_to_zero():
    """A bare log10 is a plain log10, not log10(y + 1)."""
    assert resolve_target_transform("log10").offset == 0.0


def test_resolve_raises_on_typo():
    """A hyperparameter typo must fail at training time, not train on a raw target."""
    with pytest.raises(ValueError, match="Unknown target_transform"):
        resolve_target_transform("log-10")


def test_resolve_raises_on_bad_arguments():
    with pytest.raises(ValueError, match="Bad arguments"):
        resolve_target_transform({"name": "log10", "offsset": 1.0})


@pytest.mark.parametrize("offset", ["nan", "inf", float("-inf")])
def test_resolve_raises_on_a_non_finite_offset(offset):
    """A non-finite offset would turn every label into NaN rather than fail."""
    with pytest.raises(ValueError, match="needs a finite offset"):
        resolve_target_transform({"name": "log10", "offset": offset})


def test_resolve_raises_on_malformed_spec():
    with pytest.raises(ValueError, match="must be None, a name, or a dict"):
        resolve_target_transform({"offset": 1.0})


def test_identity_round_trip():
    y = np.array([-2.0, 0.0, 3.5])
    transform = Identity()
    np.testing.assert_allclose(transform.inverse(transform.forward(y)), y)


def test_log10_round_trip():
    y = np.array([0.001, 0.1, 1.0, 250.0])
    transform = Log10()
    np.testing.assert_allclose(transform.inverse(transform.forward(y)), y, rtol=1e-12)


def test_log10_round_trip_with_offset():
    y = np.array([0.0, 0.5, 10.0])
    transform = Log10(offset=0.01)
    np.testing.assert_allclose(transform.inverse(transform.forward(y)), y, atol=1e-12)


def test_log10_forward_values():
    transform = Log10()
    np.testing.assert_allclose(transform.forward(np.array([1.0, 10.0, 100.0])), [0.0, 1.0, 2.0])


def test_log10_offset_of_one_is_near_linear_on_a_fraction():
    """Why offset defaults to 0: log10(1 + p) barely stretches a 0-1 target."""
    p = np.array([0.001, 0.01, 0.1])
    stretched = Log10(offset=0.001).forward(p)
    flat = Log10(offset=1.0).forward(p)
    assert np.ptp(stretched) > 10 * np.ptp(flat)


def test_log10_raises_outside_its_domain():
    with pytest.raises(ValueError, match="needs target \\+ offset > 0"):
        Log10().forward(np.array([0.0, 1.0, 10.0]))


def test_log10_offset_brings_zeros_into_the_domain():
    result = Log10(offset=0.5).forward(np.array([0.0, 1.0]))
    assert np.isfinite(result).all()


def test_log10_passes_nan_through():
    """Missing and censored targets stay missing rather than raising."""
    result = Log10().forward(np.array([1.0, np.nan, 100.0]))
    assert np.isnan(result[1])
    np.testing.assert_allclose(result[[0, 2]], [0.0, 2.0])


def test_transforms_preserve_order():
    """The monotonicity contract: rank metrics are unaffected by a transform."""
    y = np.array([0.002, 0.04, 0.3, 7.0, 900.0])
    forward = Log10(offset=0.001).forward(y)
    assert np.all(np.diff(forward) > 0)


def test_resolve_passes_an_already_resolved_transform_through():
    transform = Log10(offset=0.01)
    assert resolve_target_transform(transform) is transform


def test_multi_target_single_spec_applies_to_every_target():
    resolved = resolve_target_transforms({"name": "log10", "offset": 0.01}, TARGETS)
    assert set(resolved) == set(TARGETS)
    assert all(isinstance(t, Log10) and t.offset == 0.01 for t in resolved.values())


def test_multi_target_bare_name_and_none():
    assert all(isinstance(t, Log10) for t in resolve_target_transforms("log10", TARGETS).values())
    assert all(isinstance(t, Identity) for t in resolve_target_transforms(None, TARGETS).values())


def test_multi_target_mapping_is_per_target():
    resolved = resolve_target_transforms({"ksol": "log10", "mppb": {"name": "log10", "offset": 0.5}}, TARGETS)
    assert isinstance(resolved["ksol"], Log10) and resolved["ksol"].offset == 0.0
    assert isinstance(resolved["mppb"], Log10) and resolved["mppb"].offset == 0.5
    assert isinstance(resolved["logd"], Identity), "omitted targets get identity"


def test_multi_target_mapping_rejects_unknown_columns():
    """A typo'd target column must fail rather than silently transform nothing."""
    with pytest.raises(ValueError, match="not targets"):
        resolve_target_transforms({"ksoll": "log10"}, TARGETS)


def test_multi_target_spec_dict_is_not_read_as_a_mapping():
    """'name' and 'offset' are not target columns, so this is one spec for every target."""
    resolved = resolve_target_transforms({"name": "log10", "offset": 0.5}, TARGETS)
    assert all(isinstance(t, Log10) and t.offset == 0.5 for t in resolved.values())


def test_multi_target_mapping_wins_when_a_target_is_called_name():
    """Every key is a target column, so the dict is a mapping even with a 'name' key."""
    targets = ["name", "logd"]
    resolved = resolve_target_transforms({"name": "log10", "logd": None}, targets)
    assert isinstance(resolved["name"], Log10)
    assert isinstance(resolved["logd"], Identity)


def test_resolve_prediction_bounds_shared_and_per_target():
    assert resolve_prediction_bounds(None, TARGETS) == {t: None for t in TARGETS}
    assert resolve_prediction_bounds((0.0, 100.0), TARGETS) == {t: (0.0, 100.0) for t in TARGETS}
    per_target = resolve_prediction_bounds({"mppb": (0.0, 1.0)}, TARGETS)
    assert per_target == {"ksol": None, "logd": None, "mppb": (0.0, 1.0)}


def test_resolve_prediction_bounds_validates():
    with pytest.raises(ValueError, match="not targets"):
        resolve_prediction_bounds({"nope": (0.0, 1.0)}, TARGETS)
    with pytest.raises(ValueError, match="must be \\(low, high\\)"):
        resolve_prediction_bounds((0.0, 1.0, 2.0), TARGETS)
    with pytest.raises(ValueError, match="low must be below high"):
        resolve_prediction_bounds({"ksol": (1.0, 0.0)}, TARGETS)


def _write_hyperparameters(model_dir, hyperparameters):
    (model_dir / "hyperparameters.json").write_text(json.dumps(hyperparameters))
    return str(model_dir)


def test_load_target_adapter_single_target(tmp_path):
    model_dir = _write_hyperparameters(
        tmp_path, {"target_transform": {"name": "log10", "offset": 0.01}, "prediction_bounds": [0.0, 1.0]}
    )
    adapter = load_target_adapter(model_dir)
    assert isinstance(adapter.transform, Log10) and adapter.transform.offset == 0.01
    assert adapter.bounds == (0.0, 1.0)


def test_load_target_adapter_multi_target(tmp_path):
    model_dir = _write_hyperparameters(tmp_path, {"target_transform": {"ksol": "log10"}})
    adapters = load_target_adapter(model_dir, TARGETS)
    assert isinstance(adapters["ksol"].transform, Log10)
    assert isinstance(adapters["logd"].transform, Identity)
    assert all(adapters[t].bounds is None for t in TARGETS)


def test_load_target_adapter_without_hyperparameters_is_identity(tmp_path):
    """A model with no spec reports its predictions unchanged."""
    adapter = load_target_adapter(str(tmp_path))
    assert isinstance(adapter.transform, Identity)
    assert adapter.bounds is None


def test_clip_to_bounds():
    values = np.array([-0.5, 0.25, 1.5])
    np.testing.assert_allclose(clip_to_bounds(values, (0.0, 1.0)), [0.0, 0.25, 1.0])
    np.testing.assert_allclose(clip_to_bounds(values, (0.0, None)), [0.0, 0.25, 1.5])
    np.testing.assert_allclose(clip_to_bounds(values, (None, 1.0)), [-0.5, 0.25, 1.0])
    np.testing.assert_allclose(clip_to_bounds(values, None), values)


def test_clip_to_bounds_validates():
    with pytest.raises(ValueError, match="must be \\(low, high\\)"):
        clip_to_bounds(np.array([1.0]), (0.0, 1.0, 2.0))
    with pytest.raises(ValueError, match="low must be below high"):
        clip_to_bounds(np.array([1.0]), (1.0, 0.0))


def test_logit_forward_values():
    """Half the ceiling is the odds midpoint, so it maps to zero."""
    transform = Logit(ceiling=2.0)
    np.testing.assert_allclose(transform.forward(np.array([1.0])), [0.0])
    np.testing.assert_allclose(Logit(ceiling=11.0).forward(np.array([1.0])), [-1.0])


def test_logit_inverse_stays_inside_zero_and_ceiling():
    """Why a logit model needs no prediction_bounds, at either extreme."""
    inverted = Logit(ceiling=120.0).inverse(np.array([-400.0, -3.0, 0.0, 3.0, 400.0]))
    assert np.all(inverted > 0.0) and np.all(inverted <= 120.0)
    assert np.isfinite(inverted).all()


def test_logit_ceiling_trades_range_between_the_tails():
    """A ceiling at the physical bound spends more of the range on the top tail."""
    y = np.linspace(0.5, 99.5, 1000)
    shares = {}
    for ceiling in (120.0, 100.5):
        forward = Logit(ceiling=ceiling).forward(y)
        full = forward[-1] - forward[0]
        shares[ceiling] = (forward[-1] - forward[-100]) / full
    assert shares[100.5] > 3 * shares[120.0]


def test_logit_rejects_sub_lloq_rows_rather_than_clamping_them():
    """Nothing is clamped here, so the forward map stays exactly invertible."""
    with pytest.raises(ValueError, match="needs target > 0"):
        Logit(ceiling=120.0).forward(np.array([0.0, 1.0]))
    with pytest.raises(ValueError, match="Clamp those rows up to the assay"):
        Logit(ceiling=120.0).forward(np.array([-2.0, 1.0]))


def test_logit_ceiling_error_names_the_offender_and_both_remedies():
    """%F data reaches 1345, and percent data holds an exact 100: different fixes, one message."""
    with pytest.raises(ValueError, match="largest target is 1345 with ceiling 120"):
        Logit(ceiling=120.0).forward(np.array([1.0, 50.0, 1345.0]))
    with pytest.raises(ValueError, match="Raise the ceiling above the data"):
        Logit(ceiling=100.0).forward(np.array([100.0]))
    with pytest.raises(ValueError, match="cap those rows in the FeatureSet"):
        Logit(ceiling=100.0).forward(np.array([100.0]))


@pytest.fixture
def workbench_warnings(caplog):
    """Capture warnings off the ``workbench`` logger.

    It sets ``propagate=False`` and owns its own handler, so caplog's root handler never
    sees these records -- attach it to the logger directly.
    """
    logger = logging.getLogger("workbench")
    logger.addHandler(caplog.handler)
    caplog.set_level(logging.WARNING, logger="workbench")
    yield caplog
    logger.removeHandler(caplog.handler)


def test_log10_warns_when_the_offset_absorbs_a_negative(workbench_warnings):
    """Usable and exactly invertible, but not what most callers expect -- so it is a warning."""
    transform = Log10(offset=0.1)
    y = np.array([-0.05, 0.5])
    forward = transform.forward(y)

    assert "absorbing negative targets" in workbench_warnings.text
    assert "smallest: -0.05" in workbench_warnings.text
    np.testing.assert_allclose(transform.inverse(forward), y, atol=1e-12), "and it round-trips exactly"


def test_log10_does_not_warn_without_negatives(workbench_warnings):
    Log10(offset=0.1).forward(np.array([0.0, 0.5]))
    assert "absorbing" not in workbench_warnings.text


@pytest.mark.parametrize("ceiling", [float("inf"), float("nan"), 0.0, -100.0])
def test_logit_validates_its_ceiling(ceiling):
    with pytest.raises(ValueError, match="needs a finite ceiling above zero"):
        Logit(ceiling=ceiling)


def test_logit_resolves_from_bare_name_and_dict():
    """A bare name cannot stand in for a ceiling, and the failure says which argument."""
    with pytest.raises(ValueError, match="Bad arguments.*ceiling"):
        resolve_target_transform("logit")
    resolved = resolve_target_transform({"name": "logit", "ceiling": 105.0})
    assert isinstance(resolved, Logit)
    assert resolved.ceiling == 105.0


def test_logit_accepts_redundant_prediction_bounds():
    """Bounds are independent of the transform, so a bound inside the ceiling is not an error."""
    assert resolve_prediction_bounds((0.0, 100.0), ["mppb"]) == {"mppb": (0.0, 100.0)}
    clipped = clip_to_bounds(Logit(ceiling=120.0).inverse(np.array([1.0])), (0.0, 100.0))
    assert clipped[0] == 100.0, "a bound below the ceiling still clips, after the inverse"


def test_arcsinh_has_no_domain_error():
    """Exact zeros, sub-LLOQ noise and negative readings all pass through."""
    result = ArcSinh(scale=0.1).forward(np.array([-1000.0, -0.5, 0.0, 0.002, 1000.0]))
    assert np.isfinite(result).all()


def test_arcsinh_defaults_to_a_plain_asinh():
    assert resolve_target_transform("arcsinh").scale == 1.0
    np.testing.assert_allclose(ArcSinh().forward(np.array([0.0, 1.0])), np.arcsinh([0.0, 1.0]))


def test_arcsinh_scale_matches_the_log10_offset_it_replaces():
    """Why scale is the same knob as offset: the bottom decile gets the same share."""
    y = np.linspace(0.0, 1.0, 1000)

    def bottom_decile_share(forward):
        return (forward[99] - forward[0]) / (forward[-1] - forward[0])

    arcsinh_share = bottom_decile_share(ArcSinh(scale=0.1).forward(y))
    log10_share = bottom_decile_share(Log10(offset=0.1).forward(y))
    assert arcsinh_share == pytest.approx(0.294, abs=0.005)
    assert arcsinh_share == pytest.approx(log10_share, abs=0.01)


def test_arcsinh_validates_its_scale():
    for scale in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="needs a finite scale above zero"):
            ArcSinh(scale=scale)


def test_multi_target_mapping_mixes_the_transforms():
    resolved = resolve_target_transforms({"ksol": "arcsinh", "mppb": {"name": "logit", "ceiling": 100.5}}, TARGETS)
    assert isinstance(resolved["ksol"], ArcSinh)
    assert isinstance(resolved["mppb"], Logit) and resolved["mppb"].ceiling == 100.5
    assert isinstance(resolved["logd"], Identity)


def test_load_target_adapter_reads_back_a_logit(tmp_path):
    """The spec that trained the model is what inference inverts."""
    model_dir = _write_hyperparameters(tmp_path, {"target_transform": {"name": "logit", "ceiling": 120.0}})
    adapter = load_target_adapter(model_dir)
    assert isinstance(adapter.transform, Logit)
    assert adapter.transform.ceiling == 120.0
    assert adapter.bounds is None


def _uq_frame():
    return pd.DataFrame(
        {
            "q_05": [-3.0, 10.0],
            "q_50": [5.0, 60.0],
            "q_95": [40.0, 130.0],
            "prediction_std": [12.0, 40.0],
            "confidence": [0.8, 0.3],
            "expected_residual": [4.0, 9.0],
        }
    )


def test_report_clips_only_the_prediction_and_quantiles():
    uq_out = _uq_frame().assign(prediction=[-2.0, 120.0])
    TargetAdapter(bounds=(0.0, 100.0)).report(uq_out)
    assert uq_out["prediction"].tolist() == [0.0, 100.0]
    assert uq_out["q_05"].tolist() == [0.0, 10.0]
    assert uq_out["q_95"].tolist() == [40.0, 100.0]
    assert uq_out["prediction_std"].tolist() == [12.0, 40.0], "a dispersion estimate is not clipped"
    assert uq_out["confidence"].tolist() == [0.8, 0.3]
    assert uq_out["expected_residual"].tolist() == [4.0, 9.0]


def test_report_without_a_transform_or_bounds_is_a_no_op():
    uq_out = _uq_frame()
    TargetAdapter().report(uq_out)
    pd.testing.assert_frame_equal(uq_out, _uq_frame())


def test_report_clipping_cannot_lose_coverage():
    """Truth obeys the bound, so a clipped interval still covers whatever it covered."""
    truth = np.array([0.0, 42.0, 100.0])
    uq_out = pd.DataFrame({"q_05": [-20.0, 30.0, 80.0], "q_95": [25.0, 150.0, 140.0]})
    covered = (truth >= uq_out["q_05"]) & (truth <= uq_out["q_95"])

    TargetAdapter(bounds=(0.0, 100.0)).report(uq_out)
    still_covered = (truth >= uq_out["q_05"]) & (truth <= uq_out["q_95"])
    assert still_covered.tolist() == covered.tolist()
    assert (uq_out["q_95"] - uq_out["q_05"]).sum() < 190.0, "and the intervals got tighter"


def _model_space_frame():
    """A log10 model's frame before it is reported: every column in log units."""
    return pd.DataFrame(
        {
            "y": [1.0, 2.0],
            "prediction": [1.0, 3.0],
            "prediction_std": [0.2, 0.3],
            "expected_residual": [0.4, 0.5],
            "confidence": [0.8, 0.3],
            "q_05": [0.0, 2.0],
            "q_95": [2.0, 4.0],
            "neighbor_target_mean": [1.0, 2.0],
        }
    )


def test_report_inverts_locations_and_leaves_spreads_in_model_space():
    df = _model_space_frame()
    TargetAdapter(Log10()).report(df, truth="y")
    np.testing.assert_allclose(df["y"], [10.0, 100.0])
    np.testing.assert_allclose(df["prediction"], [10.0, 1000.0])
    np.testing.assert_allclose(df["q_05"], [1.0, 100.0])
    np.testing.assert_allclose(df["q_95"], [100.0, 10000.0])
    np.testing.assert_allclose(df["neighbor_target_mean"], [10.0, 100.0])
    assert df["prediction_std"].tolist() == [0.2, 0.3]
    assert df["expected_residual"].tolist() == [0.4, 0.5]
    assert df["confidence"].tolist() == [0.8, 0.3]


def test_report_leaves_an_unforwarded_truth_alone():
    """Held-out and inference rows carry an original-scale target the model never saw."""
    df = _model_space_frame()
    TargetAdapter(Log10()).report(df)
    assert df["y"].tolist() == [1.0, 2.0]
    np.testing.assert_allclose(df["prediction"], [10.0, 1000.0])


def test_report_clips_after_inverting():
    df = _model_space_frame()
    TargetAdapter(Log10(), bounds=(0.0, 500.0)).report(df, truth="y")
    np.testing.assert_allclose(df["prediction"], [10.0, 500.0])
    np.testing.assert_allclose(df["q_95"], [100.0, 500.0])
    np.testing.assert_allclose(df["y"], [10.0, 100.0], err_msg="truth is inverted but never clipped")


def test_report_handles_a_prefixed_target():
    df = pd.DataFrame({"ksol_pred": [2.0], "ksol_q_95": [3.0], "ksol_pred_std": [0.1], "logd_pred": [2.0]})
    TargetAdapter(Log10()).report(df, prediction="ksol_pred", prefix="ksol_")
    assert df["ksol_pred"][0] == pytest.approx(100.0) and df["ksol_q_95"][0] == pytest.approx(1000.0)
    assert df["ksol_pred_std"][0] == 0.1 and df["logd_pred"][0] == 2.0


def test_adapter_round_trips_the_training_target():
    adapter = TargetAdapter(Log10(offset=0.01))
    truth = np.array([0.0, 0.5, 250.0])
    df = pd.DataFrame({"y": adapter.forward(truth)})
    adapter.report(df, truth="y")
    np.testing.assert_allclose(df["y"], truth, atol=1e-12)


def test_check_target_domain_passes_an_in_domain_column():
    check_target_domain({"name": "logit", "ceiling": 120.0}, ["mppb"], {"mppb": (0.002, 87.6)})
    check_target_domain("log10", ["mppb"], {"mppb": (0.1, 87.6)})
    check_target_domain("arcsinh", ["mppb"], {"mppb": (-50.0, 87.6)})


def test_check_target_domain_names_the_data_and_the_remedy():
    """What a model author sees at creation, instead of a failed training job."""
    logit = {"name": "logit", "ceiling": 120.0}
    with pytest.raises(ValueError, match=r"mppb_raw column 'mppb': target_transform 'logit'"):
        check_target_domain(logit, ["mppb"], {"mppb": (0.0, 87.6)}, "mppb_raw")
    with pytest.raises(ValueError, match="Clamp those rows up to the assay"):
        check_target_domain(logit, ["mppb"], {"mppb": (0.0, 87.6)}, "mppb_raw")
    with pytest.raises(ValueError, match="Raise the offset"):
        check_target_domain("log10", ["mppb"], {"mppb": (0.0, 87.6)}, "mppb_raw")


def test_check_target_domain_catches_a_ceiling_at_the_physical_bound():
    """Percent data holding an exact 100 is the ceiling trap, caught before training."""
    with pytest.raises(ValueError, match="needs target < ceiling"):
        check_target_domain({"name": "logit", "ceiling": 100.0}, ["ppb"], {"ppb": (0.1, 100.0)}, "ppb_raw")
    check_target_domain({"name": "logit", "ceiling": 100.5}, ["ppb"], {"ppb": (0.1, 100.0)}, "ppb_raw")


def test_check_target_domain_checks_each_target_against_its_own_transform():
    spec = {"mppb": {"name": "logit", "ceiling": 100.0}, "logd": "arcsinh"}
    ranges = {"mppb": (1.0, 90.0), "logd": (-3.0, 5.0)}
    check_target_domain(spec, ["mppb", "logd"], ranges)

    with pytest.raises(ValueError, match="column 'mppb'"):
        check_target_domain(spec, ["mppb", "logd"], {**ranges, "mppb": (0.0, 90.0)})


def test_check_target_domain_skips_what_it_cannot_judge():
    """A target with no stats, or a column of all NaN, is left to the training job."""
    check_target_domain("log10", ["mppb"], {})
    check_target_domain("log10", ["mppb"], {"mppb": (None, None)})
    check_target_domain("log10", ["mppb"], {"mppb": (float("nan"), float("nan"))})


@pytest.mark.parametrize(
    "transform, values",
    [
        (Log10(offset=0.0), [0.0, -1.0, 0.01, 1.0]),
        (Logit(ceiling=100.0), [0.0, 100.0, 1.0, 50.0]),
    ],
)
def test_lenient_forward_maps_out_of_domain_to_nan(transform, values):
    with pytest.raises(ValueError):
        transform.forward(np.array(values))

    lenient = transform.forward(np.array(values), strict=False)
    assert np.isnan(lenient[:2]).all()
    np.testing.assert_allclose(lenient[2:], transform.forward(np.array(values[2:])))


def test_forward_predictions_maps_target_prediction_and_quantiles():
    df = pd.DataFrame(
        {
            "id": [1, 2],
            "ksol": [10.0, 100.0],
            "prediction": [10.0, 0.0],
            "prediction_std": [1.0, 2.0],
            "q_05": [1.0, 10.0],
            "confidence": [0.4, 0.9],
        }
    )
    out = forward_predictions(df, {"ksol": Log10()}, primary="ksol")

    np.testing.assert_allclose(out["ksol"], [1.0, 2.0])
    np.testing.assert_allclose(out["q_05"], [0.0, 1.0])
    assert out["prediction"].iloc[0] == 1.0 and np.isnan(out["prediction"].iloc[1])
    assert out["prediction_std"].tolist() == [1.0, 2.0], "the spread is already in the model's space"
    assert out["id"].tolist() == [1, 2] and out["confidence"].tolist() == [0.4, 0.9]
    assert df["ksol"].tolist() == [10.0, 100.0]


def test_forward_predictions_maps_each_target_with_its_own_transform():
    df = pd.DataFrame(
        {
            "ksol": [10.0],
            "logd": [2.0],
            "ksol_pred": [100.0],
            "ksol_pred_std": [1.0],
            "logd_pred": [1.5],
            "logd_pred_std": [0.3],
            "prediction": [100.0],
            "prediction_std": [1.0],
        }
    )
    out = forward_predictions(df, {"ksol": Log10(), "logd": Identity()}, primary="ksol")

    assert out["ksol"].iloc[0] == 1.0 and out["ksol_pred"].iloc[0] == 2.0 and out["prediction"].iloc[0] == 2.0
    assert out["logd"].iloc[0] == 2.0 and out["logd_pred_std"].iloc[0] == 0.3
    assert out["ksol_pred_std"].iloc[0] == 1.0 and out["prediction_std"].iloc[0] == 1.0


def test_forward_predictions_is_a_no_op_for_identity():
    df = pd.DataFrame({"y": [1.0], "prediction": [1.0], "prediction_std": [0.1]})
    assert forward_predictions(df, {"y": Identity()}, primary="y") is df


def test_report_leaves_input_columns_that_look_like_quantiles_alone():
    df = pd.DataFrame({"prediction": [2.0], "q_95": [3.0], "q_feature": [3.0], "q_note": ["text"]})
    TargetAdapter(Log10()).report(df)
    assert df["prediction"][0] == pytest.approx(100.0) and df["q_95"][0] == pytest.approx(1000.0)
    assert df["q_feature"][0] == 3.0 and df["q_note"][0] == "text"


# ---------------------------------------------------------------------------
# OutputScaling
# ---------------------------------------------------------------------------


def test_resolve_output_scaling_valid_and_defaults():
    assert resolve_output_scaling(None) is None
    sc = resolve_output_scaling({"column": "dose_mg_per_kg", "reference": 5.0})
    assert isinstance(sc, OutputScaling)
    assert sc.column == "dose_mg_per_kg" and sc.reference == 5.0 and sc.exponent == 1.0
    assert resolve_output_scaling(sc) is sc

    sc2 = resolve_output_scaling({"column": "dose_mg_per_kg", "reference": 5.0, "exponent": 0.8})
    assert sc2.exponent == 0.8
    assert "dose_mg_per_kg" in repr(sc2)


def test_resolve_output_scaling_validation():
    with pytest.raises(ValueError, match="'column' and 'reference'"):
        resolve_output_scaling({"column": "dose_mg_per_kg"})
    with pytest.raises(ValueError, match="non-empty string"):
        resolve_output_scaling({"column": "  ", "reference": 5.0})
    with pytest.raises(ValueError, match="finite and > 0"):
        resolve_output_scaling({"column": "dose_mg_per_kg", "reference": 0.0})
    with pytest.raises(ValueError, match="finite and > 0"):
        resolve_output_scaling({"column": "dose_mg_per_kg", "reference": -5.0})
    with pytest.raises(ValueError, match="finite"):
        resolve_output_scaling({"column": "dose_mg_per_kg", "reference": 5.0, "exponent": float("inf")})
    with pytest.raises(ValueError, match="Bad arguments"):
        resolve_output_scaling({"column": "dose_mg_per_kg", "reference": 5.0, "bogus": 1})


def test_resolve_output_scalings_shared_and_per_target():
    pk_targets = ["cmax", "auc", "tmax"]
    assert resolve_output_scalings(None, pk_targets) == {t: None for t in pk_targets}

    shared = resolve_output_scalings({"column": "dose_mg_per_kg", "reference": 5.0, "exponent": 1.0}, pk_targets)
    assert all(isinstance(s, OutputScaling) and s.reference == 5.0 for s in shared.values())

    per_target = resolve_output_scalings(
        {
            "cmax": {"column": "dose_mg_per_kg", "reference": 5.0, "exponent": 0.8},
            "auc": {"column": "dose_mg_per_kg", "reference": 5.0, "exponent": 1.0},
        },
        pk_targets,
    )
    assert per_target["cmax"].exponent == 0.8
    assert per_target["auc"].exponent == 1.0
    assert per_target["tmax"] is None

    with pytest.raises(ValueError, match="not targets"):
        resolve_output_scalings({"unknown_target": {"column": "dose", "reference": 5.0}}, pk_targets)


def test_output_scaling_factors_missing_case_insensitive_and_nan():
    sc = OutputScaling(column="dose_mg_per_kg", reference=5.0, exponent=0.8)

    # Column absent -> default to reference (factor 1.0)
    df_no_dose = pd.DataFrame({"smiles": ["CCO", "CCC"]})
    np.testing.assert_allclose(sc.factors(df_no_dose), [1.0, 1.0])

    # Case-insensitive match + NaN row defaults to reference
    df_mixed = pd.DataFrame({"Dose_Mg_Per_Kg": [5.0, 30.0, np.nan, 10.0]})
    expected = [1.0, (30.0 / 5.0) ** 0.8, 1.0, (10.0 / 5.0) ** 0.8]
    np.testing.assert_allclose(sc.factors(df_mixed), expected)

    # Empty DataFrame
    assert len(sc.factors(pd.DataFrame({"dose_mg_per_kg": []}))) == 0


def test_output_scaling_factors_rejects_invalid_values():
    sc = OutputScaling(column="dose_mg_per_kg", reference=5.0, exponent=0.8)
    with pytest.raises(ValueError, match="finite values > 0"):
        sc.factors(pd.DataFrame({"dose_mg_per_kg": [5.0, 0.0]}))
    with pytest.raises(ValueError, match="finite values > 0"):
        sc.factors(pd.DataFrame({"dose_mg_per_kg": [-10.0]}))
    with pytest.raises(ValueError, match="numeric values"):
        sc.factors(pd.DataFrame({"dose_mg_per_kg": ["high"]}))


def test_target_adapter_report_output_scaling_inference_vs_training():
    scaling = OutputScaling(column="dose_mg_per_kg", reference=5.0, exponent=0.8)
    adapter = TargetAdapter(Log10(), bounds=(0.0, 500.0), scaling=scaling)

    base = pd.DataFrame(
        {
            "dose_mg_per_kg": [5.0, 30.0, np.nan],
            "cmax": [2.0, 2.0, 2.0],
            "prediction": [2.0, 2.0, 2.0],
            "prediction_std": [0.3, 0.3, 0.3],
            "q_10": [1.5, 1.5, 1.5],
            "q_90": [2.5, 2.5, 2.5],
            "neighbor_target_mean": [2.0, 2.0, 2.0],
            "expected_residual": [0.2, 0.2, 0.2],
        }
    )

    # Training / OOF / holdout default: apply_scaling=False ignores dose_mg_per_kg
    oof = base.copy()
    adapter.report(oof, truth="cmax")
    np.testing.assert_allclose(oof["prediction"], [100.0, 100.0, 100.0])
    np.testing.assert_allclose(oof["cmax"], [100.0, 100.0, 100.0])

    # Inference: apply_scaling=True scales prediction, quantiles, neighbor_target_mean,
    # clips to bounds AFTER scaling, and leaves spreads untouched
    inf = base.copy()
    adapter.report(inf, apply_scaling=True)
    f30 = (30.0 / 5.0) ** 0.8
    np.testing.assert_allclose(inf["prediction"], [100.0, 100.0 * f30, 100.0])
    np.testing.assert_allclose(inf["q_10"], [10**1.5, (10**1.5) * f30, 10**1.5])
    # q_90 at 30 mg/kg is 10**2.5 * f30 ≈ 1326 > 500 -> clipped to 500 AFTER scaling
    np.testing.assert_allclose(inf["q_90"], [10**2.5, 500.0, 10**2.5])
    np.testing.assert_allclose(inf["neighbor_target_mean"], [100.0, 100.0 * f30, 100.0])
    np.testing.assert_allclose(inf["prediction_std"], [0.3, 0.3, 0.3])
    np.testing.assert_allclose(inf["expected_residual"], [0.2, 0.2, 0.2])


def test_load_target_adapter_round_trips_output_scaling(tmp_path):
    model_dir = _write_hyperparameters(
        tmp_path,
        {
            "target_transform": "log10",
            "prediction_bounds": [0.0, None],
            "output_scaling": {"column": "dose_mg_per_kg", "reference": 5.0, "exponent": 0.8},
        },
    )
    adapter = load_target_adapter(model_dir)
    assert isinstance(adapter.scaling, OutputScaling)
    assert adapter.scaling.column == "dose_mg_per_kg"
    assert adapter.scaling.reference == 5.0
    assert adapter.scaling.exponent == 0.8
    assert "scaling=" in repr(adapter)
