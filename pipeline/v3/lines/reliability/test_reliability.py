"""Focused tests for frozen ERT splitting and evidence-state rules."""

import numpy as np

from pipeline.v3.lines.reliability.core import (
    blur_sigma_function,
    classify_visibility,
    evidence_state,
    mark_pieces,
)


def test_mark_pieces_are_at_most_one_foot_and_keep_stable_indexes():
    pieces = mark_pieces({"id": "synthetic", "kind": "line", "pts": [[0.0, 0.0], [2.2, 0.0]]})

    assert len(pieces) == 3
    assert [piece.segment_index for piece in pieces] == [0, 0, 0]
    assert [piece.piece_index for piece in pieces] == [0, 1, 2]
    assert np.allclose([piece.length_ft for piece in pieces], [2.2 / 3] * 3)
    assert all(piece.length_ft <= 1.0 for piece in pieces)


def test_closed_fill_gets_a_closing_edge():
    pieces = mark_pieces({"id": "shape", "kind": "fill", "pts": [[0, 0], [2, 0], [2, 1]]})

    assert max(piece.segment_index for piece in pieces) == 2
    closing = [piece for piece in pieces if piece.segment_index == 2]
    assert np.allclose(closing[0].start_ft, [2, 1])
    assert np.allclose(closing[-1].end_ft, [0, 0])


def test_visibility_rule_uses_cover_width_attenuation_and_marks_colour_only():
    assert classify_visibility("lot", 1.0, 0.5, "yellow") == "could see"
    assert classify_visibility("lot", 2.0, 0.49, "yellow") == "limited"
    assert classify_visibility("lot", 2.0, 0.8, "blue") == "limited"
    assert classify_visibility("lot", 0.99, 0.8, "yellow") == "can't see"
    assert classify_visibility("lot", 2.0, 0.24, "yellow") == "can't see"
    assert classify_visibility("vehicle", 2.0, 0.8, "yellow") == "not eligible"


def test_detector_answer_only_selects_state_after_visibility_class():
    assert evidence_state("could see", True) == "support"
    assert evidence_state("could see", False) == "possible contradiction"
    assert evidence_state("limited", True) == "abstain"
    assert evidence_state("can't see", False) == "abstain"
    assert evidence_state("not eligible", True) == "not eligible"


def test_blur_sigma_uses_existing_log_resolution_interpolation():
    sigma = blur_sigma_function(
        [
            {"ppf_mid": 5.0, "photo_sigma_px": 0.6},
            {"ppf_mid": 20.0, "photo_sigma_px": 1.0},
        ]
    )

    assert np.isclose(sigma(np.array([5.0, 20.0])), [0.6, 1.0]).all()
