"""JLV1 / HLS checks that need no engine: weighting reproduces the calibration, rules, seeds, phrasing rules."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import judged_like as J  # noqa: E402

HL1_CAM = Path("/home/deploy/team/hl_runs/hl1_cam.jsonl")   # #41-equivalent rows (kestrel eb4a01b, f864e36)


@pytest.mark.skipif(not HL1_CAM.is_file(), reason="needs the #41-equivalent hl1 camera rows")
def test_calibration_reproduces_prototype():
    tags = J.load_tags(J.default_sources()[:1])
    rows = J.read_rows(HL1_CAM)
    ref = J.hls(rows, tags, rules=J.RULES_REF)
    assert (ref["hls"], ref["ci90"], ref["ess"], ref["n"]) == (44.1, [37.9, 50.3], 127, 305)
    full = J.hls(rows, tags)
    assert abs(full["hls"] - 44.1) < 0.5 and full["n_excl"] == 18


def test_cells_and_exclusions():
    tags = J.load_tags(J.default_sources())
    by = {}
    for tid, v in tags.items():
        by.setdefault(J.cell(v["scenes"][0]), set()).add(tid)
    assert "tr019_bolt_bore" in by["X"]                    # M24 bolt in the M30 hole: loose fit
    assert {"tr061_bolt_through", "tr113_part_tray"} <= by["X"]  # three goals
    jl = {t for t in tags if t.startswith("jl1_")}
    assert jl and not (jl & by["X"])
    assert sum(t in by["M2"] for t in jl) >= 28


def test_profile_mass():
    assert J._mass_for({"public", "eval"}, None) == {"public": 0.75, "eval": 0.25}
    m = J._mass_for({"public", "eval_w20", "eval_c35"}, None)
    assert abs(m["eval_w20"] - 0.15) < 1e-9 and abs(m["eval_c35"] - 0.10) < 1e-9
    assert abs(J._mass_for({"public", "eval_w20"}, None)["eval_w20"] - 0.25) < 1e-9


def test_seeds_and_eval_reps():
    s = [J.rep_seed("r1", "bolt_to_tray", i, 2) for i in range(32)]
    assert len(set(s)) == 32 and [x % 2 for x in s] == [i % 2 for i in range(32)]
    assert all(0 <= x < 2 ** 31 for x in s)
    assert J.rep_seed("r1", "t", 0) == int.from_bytes(__import__("hashlib").sha256(b"jlv1|r1|t|0").digest()[:4], "big") & 0x7FFFFFFF
    assert len(J.eval_reps("r1", "t", 4, 1)) == 1


def test_phrasing_rules():
    for f in sorted((ROOT / "configs" / "fastener_tasks_jl1").glob("*.json")):
        d = json.loads(f.read_text())
        for sc in d.get("variants", [d]):
            pool = sc["instructions"]
            assert isinstance(pool[0], str) and 6 <= len(pool) <= 9
            texts = J._texts(pool)
            assert not any(J.MAT.search(t) for t in texts)
            assert sum(bool(J.METRIC.search(t)) for t in texts) <= 1


@pytest.mark.skipif(not (J.JL_DIR / "build" / "jlv1_w20" / "profiles" / "eval.json").is_file(), reason="run jl-build")
def test_eval_phrasings_no_metric_and_clutter_unambiguous():
    prof = json.loads((J.JL_DIR / "build" / "jlv1_w20" / "profiles" / "eval.json").read_text())
    assert "nudge" not in prof
    for key, pool in prof["instructions"].items():
        for t in J._texts(pool):
            assert not J.MAT.search(t)
            assert not J.METRIC.search(t) or "washer" in t, (key, t)
    docs = {**J.load_task_docs(J.JL_DIR / "build" / "jlv1_w20")}
    for tid, items in prof["clutter_parts"].items():
        if tid not in docs:
            continue
        kinds = {J.kind(p["part"]) for sc in docs[tid].get("variants", [docs[tid]]) for p in sc["parts"]}
        assert len(items) <= 4 and not any(J.kind(c["part"]) in kinds | {"bolt"} for c in items)


@pytest.mark.skipif(not (J.JL_DIR / "build" / "jlv1_w20" / "meta" / "cells.json").is_file(), reason="run jl-build")
def test_plan_tiers():
    man = J.load_manifest()
    q = J.plan_round("unit", "quick", man)
    f = J.plan_round("unit", "full", man)
    fin = J.plan_round("unit", "final", man)
    for jobs in (q, f):
        hid = [j for j in jobs if j["set"] != "public"]
        assert sum(j["profile"] == "eval" for j in hid) * 4 == len(hid)
        assert len({(j["task"], j["seed"], j["profile"]) for j in jobs}) == len(jobs)
    assert sum(j["task"] == "bolt_and_nut_to_fixture" for j in f) == 32
    assert len(fin) == 128 and all(j["profile"] == "eval" for j in fin)
    assert sum(j["eval_variant"] == "realcell_bright" for j in fin) in (85, 86)
