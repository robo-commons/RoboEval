"""#448 — deterministic preset resolution.

_resolve_preset_path must (1) return a literal path that exists unchanged,
(2) return the SOLE rglob match for a unique basename, (3) RAISE on an ambiguous
basename rather than silently picking sorted()[0], (4) defer to the caller's
open() for a genuinely-missing basename.
"""
from __future__ import annotations

import pytest

from roboeval.roboeval_env import RoboEvalEnv
from roboeval.const import PRESETS_PATH


def test_literal_path_returned_unchanged():
    p = PRESETS_PATH / "kitchen" / "counter_workspace.yaml"
    assert p.exists()
    assert RoboEvalEnv._resolve_preset_path(p) == p


def test_unique_basename_resolves_to_sole_match():
    # counter_workspace.yaml exists ONLY under kitchen/ — a unique basename, so a
    # root-level literal that doesn't exist resolves deterministically to it.
    got = RoboEvalEnv._resolve_preset_path(PRESETS_PATH / "counter_workspace.yaml")
    assert got == PRESETS_PATH / "kitchen" / "counter_workspace.yaml"


def test_ambiguous_basename_raises_not_coinflip():
    # bimanual_setup.yaml exists at BOTH the root and under blocks/. A missing-literal
    # lookup must REJECT the ambiguity (the breakfast mis-resolution), not pick one.
    missing_literal = PRESETS_PATH / "no_such_subdir" / "bimanual_setup.yaml"
    with pytest.raises(FileNotFoundError) as e:
        RoboEvalEnv._resolve_preset_path(missing_literal)
    msg = str(e.value)
    assert "AMBIGUOUS" in msg
    assert "bimanual_setup.yaml" in msg


def test_working_blocks_path_never_hits_ambiguous_branch():
    # The blocks task references PRESETS_PATH / 'bimanual_setup.yaml' which EXISTS
    # at the root -> p.exists() short-circuits, the ambiguous branch is never
    # reached, so the working path does NOT regress.
    p = PRESETS_PATH / "bimanual_setup.yaml"
    assert p.exists()
    assert RoboEvalEnv._resolve_preset_path(p) == p


def test_genuinely_missing_basename_returns_path_for_open_to_raise():
    bogus = PRESETS_PATH / "definitely_not_a_real_preset_xyz.yaml"
    got = RoboEvalEnv._resolve_preset_path(bogus)
    assert got == bogus  # caller's open() raises the clear FileNotFoundError
