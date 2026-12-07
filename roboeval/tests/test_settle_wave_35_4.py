"""Wave 35.4 — past-N-frames stability detector + fail-loud settle tests.

Covers:
  - SettleNonConvergent exception shape + diagnostic carry
  - past_n default (env var override, kwarg precedence)
  - strict mode raises vs silent return
  - back-compat: past_n=1 + strict=False matches pre-Wave-35.4 behavior
"""
from __future__ import annotations

import os

import pytest

from roboeval.envs.props.prop import SettleNonConvergent


# ---------------------------------------------------------------------------
# 1. SettleNonConvergent exception shape
# ---------------------------------------------------------------------------

def test_settle_non_convergent_carries_diagnostic_fields():
    exc = SettleNonConvergent(
        prop_name="Cube",
        max_steps=50,
        past_n=5,
        final_qvel=(0.1, 0.0, -0.05),
        last_window=(False, True, False, True, False),
    )
    assert exc.prop_name == "Cube"
    assert exc.max_steps == 50
    assert exc.past_n == 5
    assert exc.final_qvel == (0.1, 0.0, -0.05)
    assert exc.last_window == (False, True, False, True, False)


def test_settle_non_convergent_message_includes_window_and_qvel():
    exc = SettleNonConvergent(
        prop_name="Mug",
        max_steps=20,
        past_n=3,
        final_qvel=(0.0,),
        last_window=(True, False, True),
    )
    msg = str(exc)
    assert "Mug" in msg
    assert "max_steps=20" in msg
    assert "past_n=3" not in msg or "3-frame" in msg
    assert "last_window" in msg


def test_settle_non_convergent_env_scope_when_no_prop_name():
    """When raised from env.settle_environment, prop_name is empty and
    env_props is populated; message uses env(N props) form."""
    exc = SettleNonConvergent(
        env_props=("Cube", "Table"),
        max_steps=200,
        past_n=1,
        last_window=(False,),
    )
    msg = str(exc)
    assert "env(2 props)" in msg


def test_settle_non_convergent_is_runtimeerror_subclass():
    """Callers can catch with `except RuntimeError:` for back-compat."""
    exc = SettleNonConvergent(max_steps=1, past_n=1)
    assert isinstance(exc, RuntimeError)


# ---------------------------------------------------------------------------
# G2a (2026-06-18) — prop_diagnostics field + worst-offender in message
# ---------------------------------------------------------------------------

def test_settle_non_convergent_prop_diagnostics_default_empty():
    """New field is optional/defaulted so pre-G2a constructors still work."""
    exc = SettleNonConvergent(prop_name="Cube", max_steps=5, past_n=3)
    assert exc.prop_diagnostics == ()


def test_settle_non_convergent_carries_prop_diagnostics():
    diags = (
        {"name": "Apple", "pos": [0.5, 0.0, 1.2], "qvel_norm": 0.9, "settling": False},
        {"name": "Plate", "pos": [0.5, 0.0, 0.95], "qvel_norm": 0.01, "settling": True},
    )
    exc = SettleNonConvergent(
        env_props=("Apple", "Plate"),
        max_steps=200,
        past_n=3,
        prop_diagnostics=diags,
    )
    assert exc.prop_diagnostics == diags


def test_settle_non_convergent_message_names_worst_offender():
    """The one-line message must localize the highest-qvel prop so the log
    alone identifies the bad prop (SceneSmith observe-to-verify)."""
    diags = (
        {"name": "Apple", "pos": [0.5, 0.0, 1.2], "qvel_norm": 0.9, "settling": False},
        {"name": "Plate", "pos": [0.5, 0.0, 0.95], "qvel_norm": 0.01, "settling": True},
    )
    exc = SettleNonConvergent(
        env_props=("Apple", "Plate"), max_steps=200, past_n=3, prop_diagnostics=diags
    )
    msg = str(exc)
    assert "worst=Apple" in msg
    assert "Plate" not in msg.split("worst=")[1]  # worst is Apple, not Plate


def test_prop_diagnostic_helper_shape():
    """The shared _prop_diagnostic helper emits the documented entry shape."""
    import numpy as np
    from roboeval.envs.props.prop import _prop_diagnostic

    class _Body:
        def get_position(self):
            return np.array([0.1, 0.2, 0.3])

    class _Prop:
        body = _Body()

        def get_velocities(self):
            return np.array([0.3, 0.4, 0.0, 0.0, 0.0, 0.0])

    entry = _prop_diagnostic(_Prop(), settling=False)
    assert entry["name"] == "_Prop"
    assert entry["pos"] == [0.1, 0.2, 0.3]
    assert entry["qvel_norm"] == pytest.approx(0.5)  # norm([0.3,0.4,0])
    assert entry["settling"] is False


# ---------------------------------------------------------------------------
# 2. settle_until_static — past-N rolling buffer logic (no MuJoCo dep)
# ---------------------------------------------------------------------------

class _FakeProp:
    """Minimal duck-typed Prop for past-N logic testing — no MuJoCo."""

    def __init__(self, static_pattern: list[bool], kinematic: bool = True):
        # static_pattern: yield True/False for is_static checks in order;
        # repeats last value when exhausted.
        self._pattern = list(static_pattern)
        self._step_count = 0
        self.kinematic = kinematic
        # Wire the past-N detector path in settle_until_static.
        self.settle_steps_estimate = 200

    @property
    def _mojo(self):
        return self

    @property
    def physics(self):
        return self

    def step(self):
        self._step_count += 1

    def is_static(self, atol_pos: float = 1e-3) -> bool:
        idx = min(self._step_count - 1, len(self._pattern) - 1)
        return self._pattern[idx] if idx >= 0 else False

    def get_velocities(self):
        # Fake qvel — only consulted for diagnostic field in strict mode.
        import numpy as np
        return np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    # Bind the real method under test.
    from roboeval.envs.props.prop import KinematicProp
    settle_until_static = KinematicProp.settle_until_static


def test_settle_past_n_1_returns_on_first_static():
    """past_n=1 = single-frame check = pre-Wave-35.4 behavior (no floor)."""
    prop = _FakeProp([True, True, True])
    steps = prop.settle_until_static(max_steps=10, past_n=1)
    assert steps == 1


def test_settle_past_n_5_requires_five_consecutive_static():
    """past_n=5 — first 4 'static' frames not enough; 5th in a row triggers."""
    prop = _FakeProp([True, True, True, True, True, True])
    steps = prop.settle_until_static(max_steps=10, past_n=5)
    assert steps == 5


def test_settle_past_n_5_resets_on_unstable_frame():
    """past_n=5 — the rolling buffer drops oldest, so a False frame breaks
    a partial streak. Pattern: TTTTFTTTTT → first 4 T are partial; F resets;
    next 5 T (steps 6-10) trigger."""
    prop = _FakeProp([True, True, True, True, False, True, True, True, True, True])
    steps = prop.settle_until_static(max_steps=15, past_n=5)
    # Frame 10 completes the second TTTTT streak.
    assert steps == 10


def test_settle_strict_raises_on_max_steps_exhaust():
    """strict=True + never-static prop → SettleNonConvergent."""
    prop = _FakeProp([False, False, False, False, False])
    with pytest.raises(SettleNonConvergent) as exc_info:
        prop.settle_until_static(max_steps=5, past_n=3, strict=True)
    assert exc_info.value.max_steps == 5
    assert exc_info.value.past_n == 3


def test_settle_non_strict_returns_max_steps_silently():
    """Default strict=False → silent return of max_steps (back-compat)."""
    prop = _FakeProp([False, False, False, False, False])
    steps = prop.settle_until_static(max_steps=5, past_n=3, strict=False)
    assert steps == 5


def test_settle_env_var_overrides_default_past_n(monkeypatch):
    """ROBOEVAL_SETTLE_PAST_N env var changes the default past_n."""
    monkeypatch.setenv("ROBOEVAL_SETTLE_PAST_N", "5")
    prop = _FakeProp([True, True, True, True, True, True])
    # past_n not passed → reads env → 5 frames required.
    steps = prop.settle_until_static(max_steps=10)
    assert steps == 5


def test_settle_env_var_overrides_default_strict(monkeypatch):
    """ROBOEVAL_SETTLE_STRICT=1 env var flips default to strict mode."""
    monkeypatch.setenv("ROBOEVAL_SETTLE_STRICT", "1")
    prop = _FakeProp([False, False, False])
    with pytest.raises(SettleNonConvergent):
        prop.settle_until_static(max_steps=3, past_n=1)


def test_settle_kwarg_overrides_env(monkeypatch):
    """Explicit strict=False kwarg wins over env var."""
    monkeypatch.setenv("ROBOEVAL_SETTLE_STRICT", "1")
    prop = _FakeProp([False, False, False])
    # Per-call strict=False overrides env → returns max_steps silently.
    steps = prop.settle_until_static(max_steps=3, past_n=1, strict=False)
    assert steps == 3


# ---------------------------------------------------------------------------
# T1.2 — scatter_on Pillar A: no hardcoded 0.97 fallback
# ---------------------------------------------------------------------------

def test_scatter_on_raises_when_surface_z_unresolvable():
    """Pre-Wave-35.4 fell back to 0.97 silently. Now raises ValueError."""
    from roboeval.utils.geometry_mixin import GeometryMixin

    class _FakeSurface:
        pass

    class _FakeProp:
        pass

    class _Host(GeometryMixin):
        pass

    h = _Host()
    surface = _FakeSurface()  # no surface_z, no top_surface affordance
    prop = _FakeProp()  # no base_z

    import pytest
    # T3c: scatter_on now resolves the REGION first (bbox) — still
    # fail-loud ValueError, never a silent hardcoded fallback.
    with pytest.raises(ValueError):
        h.scatter_on(surface, [prop])
    # The surface-Z chain itself retains the Pillar A citation.
    with pytest.raises(ValueError) as exc_info:
        h._resolve_surface_top_z(surface, [prop])
    msg = str(exc_info.value)
    assert "Pillar A" in msg
    assert "0.97" in msg  # the violation citation is in the message
    assert "surface_z" in msg


# ---------------------------------------------------------------------------
# T3a (2026-06-10) — settle_policy single source of truth
# ---------------------------------------------------------------------------


class TestSettlePolicy:
    def test_runtime_past_n_default_is_3(self, monkeypatch):
        monkeypatch.delenv("ROBOEVAL_SETTLE_PAST_N", raising=False)
        from roboeval.utils import settle_policy
        assert settle_policy.runtime_past_n() == 3

    def test_runtime_past_n_floors_at_2(self, monkeypatch):
        """past_n=1 is the no-op class this module exists to kill —
        even an env override cannot reintroduce a single-frame check."""
        monkeypatch.setenv("ROBOEVAL_SETTLE_PAST_N", "1")
        from roboeval.utils import settle_policy
        assert settle_policy.runtime_past_n() == 2

    def test_snapshot_past_n_never_below_runtime(self, monkeypatch):
        monkeypatch.setenv("ROBOEVAL_SETTLE_PAST_N", "9")
        from roboeval.utils import settle_policy
        assert settle_policy.snapshot_past_n() == 9
        monkeypatch.setenv("ROBOEVAL_SETTLE_PAST_N", "3")
        assert settle_policy.snapshot_past_n() == 5

    def test_strict_env_toggle(self, monkeypatch):
        from roboeval.utils import settle_policy
        monkeypatch.delenv("ROBOEVAL_SETTLE_STRICT", raising=False)
        assert settle_policy.default_strict() is False
        monkeypatch.setenv("ROBOEVAL_SETTLE_STRICT", "1")
        assert settle_policy.default_strict() is True


def test_settle_until_static_default_uses_policy(monkeypatch):
    """No-kwarg settle_until_static must require ≥3 consecutive static
    frames (policy default), NOT exit on the first frame."""
    monkeypatch.delenv("ROBOEVAL_SETTLE_PAST_N", raising=False)
    prop = _FakeProp([True] * 10)
    steps = prop.settle_until_static(max_steps=10)
    assert steps == 3  # policy runtime_past_n=3, all-static from frame 1


def test_settle_environment_default_no_longer_single_frame(monkeypatch):
    """T3a regression anchor: env-level settle with all-static props
    takes past_n (3) steps, not 1 — the 2026-06-10 no-op class."""
    monkeypatch.delenv("ROBOEVAL_SETTLE_PAST_N", raising=False)
    from roboeval.utils.geometry_mixin import GeometryMixin

    class _Physics:
        def __init__(self):
            self.steps = 0

        def step(self):
            self.steps += 1

    class _Mojo:
        def __init__(self):
            self.physics = _Physics()

    class _StaticProp:
        def is_static(self, atol_pos=1e-3):
            return True

    class _Env(GeometryMixin):
        def __init__(self):
            self._mojo = _Mojo()
            self._kinematic_props = [_StaticProp()]

    env = _Env()
    steps = env.settle_environment(max_steps=50)
    assert steps == 3, (
        f"expected policy past_n=3 honest settle, got {steps} "
        f"(1 == the no-op regression)"
    )


# ---------------------------------------------------------------------------
# G1a/G2a (2026-06-18) — env-level non-convergence diagnostics
# ---------------------------------------------------------------------------

import numpy as np  # noqa: E402

from roboeval.utils.geometry_mixin import GeometryMixin  # noqa: E402


class _Physics:
    def __init__(self):
        self.steps = 0

    def step(self):
        self.steps += 1

    def forward(self):
        pass


class _Mojo:
    def __init__(self):
        self._physics = _Physics()

    @property
    def physics(self):
        return self._physics


class _MovingBody:
    def get_position(self):
        return np.array([0.5, 0.0, 1.2])


class _NeverStaticProp:
    """qvel never reaches zero → never settles."""

    def __init__(self):
        self.body = _MovingBody()

    def is_static(self, atol_pos=1e-3):
        return False

    def get_velocities(self):
        return np.array([0.7, 0.2, 0.0, 0.0, 0.0, 0.0])


class _DivergentEnv(GeometryMixin):
    def __init__(self):
        self._mojo = _Mojo()
        self._kinematic_props = [_NeverStaticProp()]


def test_env_settle_non_strict_logs_diagnostic_and_returns_ceiling(capsys):
    """G1a + C1: non-convergent + strict=False must NOT silently return — it
    emits a structured [settle][non_convergent] line with prop diagnostics and
    returns the EFFECTIVE CEILING so the scene is judged on its merits.

    C1 (2026-06-21) made settle converge-to-static: the caller's max_steps is a
    FLOOR (when > past_n) and the loop extends to settle_policy.converge_ceiling
    scaled by the live body count. So a non-convergent settle now returns that
    ceiling (here 4 + 150*1 = 154), not the raw floor — the diagnostic line
    reports both (ceiling=… (floor=…))."""
    from roboeval.utils import settle_policy
    env = _DivergentEnv()
    steps = env.settle_environment(max_steps=4, past_n=3, strict=False)
    assert steps == settle_policy.converge_ceiling(1, 4) == 154
    out = capsys.readouterr().out
    assert "[settle][non_convergent]" in out
    assert "ceiling=154 (floor=4)" in out
    assert "_NeverStaticProp" in out
    assert "qvel_norm" in out


def test_env_settle_strict_raises_with_prop_diagnostics():
    """G2a: strict=True populates SettleNonConvergent.prop_diagnostics with a
    per-prop entry (pos + qvel_norm + settling) and names the worst offender."""
    env = _DivergentEnv()
    with pytest.raises(SettleNonConvergent) as exc_info:
        env.settle_environment(max_steps=4, past_n=3, strict=True)
    exc = exc_info.value
    assert len(exc.prop_diagnostics) == 1
    entry = exc.prop_diagnostics[0]
    assert entry["name"] == "_NeverStaticProp"
    assert entry["qvel_norm"] > 0.0
    assert entry["settling"] is False
    assert "worst=_NeverStaticProp" in str(exc)
