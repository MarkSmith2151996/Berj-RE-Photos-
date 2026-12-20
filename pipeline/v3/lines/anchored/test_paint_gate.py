"""Synthetic safety checks for the optional observed-paint gate."""
import json

import numpy as np

from pipeline.v3.lines.anchored import paint_gate
from pipeline.v3.lines.natural.ground import Ground


def camera(ppf=10.0):
    return Ground([[ppf, 0, 0], [0, ppf, 0], [0, 0, 1]])


def line(ident, pts, group="g", colour="blue"):
    return dict(id=ident, kind="stripe", group=group, color=colour, ground_ft=pts)


def observed(ident, pts, colour="blue"):
    return dict(id=ident, kind="observed_stroke", color=colour, ground_ft=pts)


def test_far_stroke_is_not_assigned():
    got = paint_gate.match_lines(
        [line("candidate", [[0, 0], [5, 0]])],
        [observed("far", [[0, 3], [5, 3]])], camera())
    assert not got["candidate"]["matched"]
    assert "observed_id" not in got["candidate"]
    assert got["candidate"]["distance_ft"] is None


def test_candidate_must_satisfy_local_distance_angle_and_overlap_limits():
    got = paint_gate.match_lines(
        [line("candidate", [[0, 0], [5, 0]])],
        [observed("wrong-angle", [[0, .05], [1, 1.5]])], camera())
    assert not got["candidate"]["matched"]
    assert "observed_id" not in got["candidate"]


def test_candidate_needs_gain_greater_than_local_uncertainty():
    prior = {"lines": [line("A", [[0, .16], [5, .16]])], "zones": [], "grids": []}
    candidate = {"lines": [line("A", [[0, .05], [5, .05]])], "zones": [], "grids": []}
    output, ledger, _ = paint_gate.gate_trace(
        prior, candidate, [observed("paint", [[0, 0], [5, 0]])], camera())
    assert ledger[0]["status"] == "kept"
    assert output["lines"][0]["ground_ft"] == candidate["lines"][0]["ground_ft"]

    candidate["lines"][0] = line("A", [[0, .08], [5, .08]])
    output, ledger, _ = paint_gate.gate_trace(
        prior, candidate, [observed("paint", [[0, 0], [5, 0]])], camera())
    assert ledger[0]["status"] == "rejected"
    assert output["lines"][0]["ground_ft"] == prior["lines"][0]["ground_ft"]


def test_shared_prior_corner_rolls_back_a_line_change():
    prior = {"lines": [line("horizontal", [[0, .20], [5, .20]], group="row-G"),
                       line("vertical", [[0, 0], [0, 5]], group="handicap")], "zones": [], "grids": []}
    candidate = {"lines": [line("horizontal", [[1, 0], [5, 0]], group="row-G"), prior["lines"][1]],
                 "zones": [], "grids": []}
    output, ledger, summary = paint_gate.gate_trace(
        prior, candidate, [observed("paint", [[1, 0], [5, 0]])], camera())
    assert ledger[0]["status"] == "rejected"
    assert "shared prior corner" in ledger[0]["reason"]
    assert summary["corner_failures"] == 0
    assert np.allclose(output["lines"][0]["ground_ft"], prior["lines"][0]["ground_ft"])


def test_missing_camera_scale_means_no_evidence_and_keeps_shared_prior():
    class MissingScale:
        def to_photo(self, points):
            return np.asarray(points, float)

        def ppf(self, points):
            return np.full(len(points), np.nan), np.full(len(points), np.nan)

    prior = {"lines": [line("horizontal", [[0, 0], [5, 0]], group="row"),
                       line("vertical", [[0, 0], [0, 5]], group="zone")], "zones": [], "grids": []}
    candidate = {"lines": [line("horizontal", [[1, 0], [5, 0]], group="row"), prior["lines"][1]],
                 "zones": [], "grids": []}
    output, ledger, summary = paint_gate.gate_trace(
        prior, candidate, [observed("paint", [[1, 0], [5, 0]])], MissingScale())
    assert ledger[0]["status"] == "rejected"
    assert "no stroke" in ledger[0]["reason"]
    assert np.allclose(output["lines"][0]["ground_ft"], prior["lines"][0]["ground_ft"])
    assert summary["corners_without_uncertainty"] == 1


def test_unique_evidence_can_add_a_line_and_its_zone():
    prior = {"lines": [], "zones": [], "grids": []}
    candidate = {"lines": [line("new-stripe", [[0, 0], [5, 0]], colour="blue")],
                 "zones": [dict(id="new-zone", kind="handicap", polygon=[[0, 0], [5, 0], [5, 5]])],
                 "grids": []}
    candidate["lines"][0]["zone"] = "new-zone"
    output, ledger, _ = paint_gate.gate_trace(
        prior, candidate, [observed("paint", [[0, 0], [5, 0]])], camera())
    assert ledger[0]["status"] == "kept"
    assert [x["id"] for x in output["lines"]] == ["new-stripe"]
    assert [x["id"] for x in output["zones"]] == ["new-zone"]


def test_disabled_cli_copy_preserves_candidate_bytes(tmp_path):
    prior = tmp_path / "prior.json"
    candidate = tmp_path / "candidate.json"
    out = tmp_path / "out.json"
    ledger = tmp_path / "ledger.json"
    prior.write_text("{}\n")
    candidate.write_text('{  "lines": [], "zones": [], "grids": [] }\n')
    paint_gate.run(prior, candidate, out, ledger)
    assert out.read_bytes() == candidate.read_bytes()
    assert json.loads(ledger.read_text())["candidate_bytes_preserved"] is True
