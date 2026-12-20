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
    prior = {"lines": [line("horizontal", [[0, .20], [5, .20]]),
                       line("vertical", [[0, 0], [0, 5]])], "zones": [], "grids": []}
    candidate = {"lines": [line("horizontal", [[1, 0], [5, 0]]), prior["lines"][1]],
                 "zones": [], "grids": []}
    output, ledger, summary = paint_gate.gate_trace(
        prior, candidate, [observed("paint", [[1, 0], [5, 0]])], camera())
    assert ledger[0]["status"] == "rejected"
    assert "shared prior corner" in ledger[0]["reason"]
    assert summary["corner_failures"] == 0
    assert np.allclose(output["lines"][0]["ground_ft"], prior["lines"][0]["ground_ft"])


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
