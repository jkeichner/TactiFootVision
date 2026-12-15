"""compare.py's verdict: three-valued, never True or False with cost, VRAM or seeds missing (no data needed)."""

import json

import numpy as np
import pytest

from hbench import compare, costrecord, paths

KEYS = ("A2_auc5", "A3_p90", "B1_acc@5", "D1_p95", "D1b_p95", "C1_availability", "C1c_valid",
        "D1_coverage", "F1b_coverage", "C2_gross", "C3_beyond_horizon", "D3_motion_p90",
        "A6_penalty_p90", "A6_far_p90", "F1_speed_mae", "A9_iou", "F3_implausible_speed")  # fmt: skip
CLIPS = [f"SNGS-{i:03d}" for i in range(6)]


def _write_scores(root, method: str, shift: float) -> None:
    """Synthetic GSR valid and SN-Calib valid scores of a method; ``shift`` raises AUC5 and lowers p90."""
    base = {k: 0.5 for k in KEYS} | {"C2_gross": 0.0, "C3_beyond_horizon": 0.0}
    per_clip = {c: dict(base) | {"A2_auc5": 0.8 + shift + 0.01 * i, "A3_p90": 2.0 - 5 * shift + 0.1 * i}
                for i, c in enumerate(CLIPS)}  # fmt: skip
    agg = {
        k: {"value": float(np.mean([v[k] for v in per_clip.values()]))} for k in KEYS
    }
    c5 = {"recovery_median_s": 0.2, "recovery_worst_s": 5.0}
    tracks = {
        t: {"aggregate": agg, "per_clip": per_clip, "C5": c5}
        for t in ("final", "causal", "shared")
    }
    gsr = root / "scores" / method / "valid"
    gsr.mkdir(parents=True)
    (gsr / "metrics.json").write_text(json.dumps({"tracks": tracks}))
    jitter = np.full((10, 15), 0.3)
    np.savez(
        gsr / "detail_final.npz",
        **{f"{c}/{k}": jitter for c in CLIPS for k in ("d1", "d1b")},
    )
    calib = root / "scores" / method / "calib-valid"
    calib.mkdir(parents=True)
    views = np.array(["4", "5-6", "7+"] * 4)
    np.savez(calib / "per_image.npz", **{"final/keep": np.arange(12), "final/views": views,
                                         "final/acc": np.full((12, 3), 0.5)})  # fmt: skip
    (calib / "metrics.json").write_text("{}")


def _cost(root, method, device, p50, background=0.5, protocol=None, **extra):
    folder = root / "tables" / method
    folder.mkdir(parents=True, exist_ok=True)
    summary = {"p50": p50, "lowest_p50": p50 - 0.1, "highest_p50": p50 + 0.1, "vram_gb": 0.4,
               "max_background_load_1min": background, "own_threads_source": "measured"}  # fmt: skip
    record = {"device": device, "summary": summary, "runs": []} | extra
    if protocol:
        record["threads"] = {"protocol": protocol}
    (folder / f"cost_{device}.json").write_text(json.dumps(record))


def _seeds(root, method, spread):
    folder = root / "tables" / method
    folder.mkdir(parents=True, exist_ok=True)
    auc = {"0": 0.8, "1": 0.8 + spread / 2, "2": 0.8 + spread}
    (folder / "seeds.json").write_text(json.dumps({"auc5": auc, "spread": spread}))


@pytest.fixture
def bench(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "STORAGE", tmp_path)
    monkeypatch.setattr(paths, "TABLES", tmp_path / "tables")
    monkeypatch.setattr(compare, "DECISIONS", tmp_path / "tables" / "DECISIONS.json")
    monkeypatch.setattr(
        compare, "BASELINE", "BASE"
    )  # the gpu limit is read from the baseline's record
    _write_scores(tmp_path, "BASE", 0.0)
    _write_scores(tmp_path, "CAND", 0.05)  # AUC5 +0.05, p90 -0.25 m on every clip
    return tmp_path


def test_without_cost_or_seeds_the_verdict_is_incomplete(bench):
    v = compare.compare("BASE", "CAND")["verdict"]
    assert v["beats_baseline"] == "incomplete"
    missing = " ".join(v["missing"])
    for what in (
        "cost gpu of BASE",
        "cost gpu of CAND",
        "cost cpu of CAND",
        "VRAM of CAND",
        "seeds of CAND",
    ):
        assert what in missing


def test_with_everything_measured_the_verdict_is_boolean(bench):
    for m in ("BASE", "CAND"):
        _cost(bench, m, "gpu", 30.0)
        _cost(bench, m, "cpu", 200.0)
    _seeds(bench, "CAND", 0.001)
    result = compare.compare("BASE", "CAND")
    assert result["headline"]["A2_auc5"]["verdict"] == "improves"
    assert result["verdict"]["missing"] == []
    assert result["verdict"]["beats_baseline"] is True


def test_a_seed_spread_over_the_limit_fails(bench):
    for m in ("BASE", "CAND"):
        _cost(bench, m, "gpu", 30.0)
        _cost(bench, m, "cpu", 200.0)
    _seeds(bench, "CAND", 0.01)
    v = compare.compare("BASE", "CAND")["verdict"]
    assert v["beats_baseline"] is False
    assert v["guardrails_failed"] == ["seeds"]


def test_a_cost_run_under_load_is_not_accepted(bench):
    _cost(bench, "BASE", "gpu", 30.0)
    _cost(bench, "BASE", "cpu", 200.0)
    _cost(bench, "CAND", "gpu", 30.0, background=4.2)
    _cost(bench, "CAND", "cpu", 200.0)
    _seeds(bench, "CAND", 0.0)
    v = compare.compare("BASE", "CAND")["verdict"]
    assert v["beats_baseline"] == "incomplete"
    assert any("cost gpu of CAND" in m and "not accepted" in m for m in v["missing"])


def test_a_failed_guardrail_is_listed_even_when_incomplete():
    headline = {k: {"verdict": "neutral"} for k in compare.QUALITY} | {
        "cost_gpu_p50": {"verdict": "not measured"}
    }
    v = compare.final_verdict(
        headline,
        {"C2_gross": {"holds": False}, "seeds": {"holds": None}},
        ["seeds of X: not measured"],
    )
    assert v["beats_baseline"] == "incomplete"
    assert v["guardrails_failed"] == ["C2_gross"]
    assert "cost gpu: not measured" in v["missing"]
    assert v["guardrails_not_measured"] == ["seeds"]


def test_an_unmeasured_guardrail_alone_keeps_the_verdict_incomplete():
    headline = {k: {"verdict": "improves"} for k in compare.QUALITY}
    headline["cost_gpu_p50"] = {"base": 30.0, "cand": 30.0, "verdict": "neutral"}
    v = compare.final_verdict(
        headline, {"C2_gross": {"holds": True}, "C5_final": {"holds": None}}, []
    )
    assert v["beats_baseline"] == "incomplete"


def test_cost_status():
    assert compare.cost_status(None)[0] is None
    assert (
        "not recorded"
        in compare.cost_status({"summary": {"p50": 1.0}, "runs": [{}]})[1]
    )
    measured = {"own_threads_source": "measured"}
    quiet = {"summary": {"p50": 1.0, "max_background_load_1min": 2.9} | measured}
    assert compare.cost_status(quiet)[1] is None
    loaded = {"summary": {"p50": 1.0, "max_background_load_1min": 3.1} | measured}
    assert "not accepted" in compare.cost_status(loaded)[1]


def test_an_old_record_failing_by_its_nominal_threads_can_be_accepted_by_hand():
    old = {"device": "cpu", "summary": {"p50": 190.0, "max_background_load_1min": 4.1}}
    assert "accept_cost.py" in compare.cost_status(old)[1]
    accepted = costrecord.accept(old, "orchestrator", "idle machine, load before 0.84")
    assert compare.cost_status(accepted) == (old["summary"], None)
    assert (
        accepted["acceptance"]["by"] == "orchestrator" and accepted["acceptance"]["at"]
    )


def test_an_acceptance_needs_who_and_why():
    old = {"summary": {"p50": 1.0, "max_background_load_1min": 4.1}}
    with pytest.raises(ValueError):
        costrecord.accept(old, "orchestrator", " ")
    half = old | {"acceptance": {"by": "x", "reason": "", "at": "2026-11-15"}}
    assert compare.cost_status(half)[0] is None


def test_a_cpu_v1_candidate_is_incomparable_to_a_cpu_v2_baseline(bench):
    _cost(bench, "BASE", "gpu", 30.0)
    _cost(bench, "CAND", "gpu", 30.0)
    _cost(bench, "BASE", "cpu", 400.0, protocol="cpu-v2")
    # an old candidate record, failing its nominal load check and accepted by hand
    old = {"device": "cpu", "summary": {"p50": 190.0, "lowest_p50": 189.0, "highest_p50": 191.0,
                                        "max_background_load_1min": 4.1}}  # fmt: skip
    path = bench / "tables" / "CAND" / "cost_cpu.json"
    path.write_text(json.dumps(costrecord.accept(old, "orchestrator", "idle machine")))
    _seeds(bench, "CAND", 0.0)
    v = compare.compare("BASE", "CAND")["verdict"]
    assert v["beats_baseline"] == "incomplete"
    assert any(
        "incomparable" in m and "cpu-v1" in m and "under cpu-v2" in m
        for m in v["missing"]
    )


def test_a_cpu_v2_candidate_needs_no_manual_step(bench):
    for m in ("BASE", "CAND"):
        _cost(bench, m, "gpu", 30.0)
        _cost(bench, m, "cpu", 400.0, protocol="cpu-v2")
    _seeds(bench, "CAND", 0.0)
    result = compare.compare("BASE", "CAND")
    assert result["verdict"]["missing"] == []
    assert result["guardrails"]["cost_cpu"]["holds"] is True
    assert result["verdict"]["beats_baseline"] is True


def test_every_protocol_a_record_can_carry_is_described():
    from hbench import costrecord

    assert costrecord.protocol({"device": "cpu", "summary": {}}) == "cpu-v1"
    assert costrecord.protocol({"device": "gpu", "summary": {}}) == "gpu-v1"
    assert {"cpu-v1", "cpu-v2", "gpu-v1"} <= set(costrecord.PROTOCOLS)


def test_a_gpu_v2_candidate_waits_for_b0_under_gpu_v2(bench):
    _cost(bench, "BASE", "gpu", 96.4)  # gpu-v1, as B0's record of 2026-11-14
    _cost(bench, "CAND", "gpu", 30.0, protocol="gpu-v2")
    for m in ("BASE", "CAND"):
        _cost(bench, m, "cpu", 400.0, protocol="cpu-v2")
    _seeds(bench, "CAND", 0.0)
    v = compare.compare("BASE", "CAND")["verdict"]
    assert v["beats_baseline"] == "incomplete"
    assert any("gpu" in m and "under gpu-v1" in m for m in v["missing"])
    assert any("measure the baseline under gpu-v2" in m for m in v["missing"])


def test_the_gpu_limit_is_b0s_value_under_the_same_protocol():
    b0 = {"device": "gpu", "threads": {"protocol": "gpu-v2"},
          "summary": {"p50": 80.0, "max_background_load_1min": 0.5, "own_threads_source": "measured"}}  # fmt: skip
    cand = {"device": "gpu", "threads": {"protocol": "gpu-v2"}, "summary": {}}
    assert compare.gpu_limit(b0, cand) == (80.0, None)
    fast = b0 | {"summary": b0["summary"] | {"p50": 20.0}}
    assert compare.gpu_limit(fast, cand) == (40.0, None)
    old = {k: v for k, v in b0.items() if k != "threads"}  # gpu-v1
    assert compare.gpu_limit(old, cand)[0] is None
