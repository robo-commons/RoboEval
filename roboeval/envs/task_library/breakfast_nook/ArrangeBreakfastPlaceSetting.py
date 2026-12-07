"""Breakfast-nook tier-3 reference exemplar (#447, 2026-06-24).

Canonical, framework-idiomatic authoring for the heterogeneous place-setting
domain — the worked example the codegen author was missing (the cross-domain
convergence root: the system authors clean code only where an in-domain exemplar
exists). Mirrors the discipline of ``stack_blocks.py`` but uses RELATIONAL
placement (place_on / place_beside) instead of hardcoded coordinates.

Key idioms demonstrated (the exact things the failed generations guessed at):
  * preset path = a CLASS ATTR (``_PRESET_PATH``), never an ``__init__`` guess.
  * preset-provided surface is FETCHED (``self._preset.get_props(Table)[0]``),
    movable props are constructed with the ONE signature ``Cls(self._mojo)`` —
    no ``_make_asset`` multi-signature probing.
  * ``self._metric_init(...)`` is called in BOTH ``_initialize_env`` and
    ``_on_reset`` BEFORE any ``self._metric_stage(...)`` — ``_metric_init``
    allocates ``self._stage_flags`` (the precondition the model never learned).
  * placement is RELATIONAL + MEASURED (place_on / place_beside with gap tokens),
    never coordinate literals.
  * on-surface success uses the SINGLE-ARG predicate ``self.is_on(prop)`` (collides
    with the table top); the 2-arg form ``is_on(a, b)`` is a STACKING check.
"""
from roboeval.roboeval_env import RoboEvalEnv
from roboeval.const import PRESETS_PATH
from roboeval.envs.props.tables import Table
from roboeval.envs.props.kitchen_items import Plate, Mug, Apple
from roboeval.utils.metric_rollout import MetricRolloutEval


class ArrangeBreakfastPlaceSettingEnv(RoboEvalEnv, MetricRolloutEval):
    """Arrange a breakfast place setting: plate centred on the table, mug to its
    right, apple to its left — grippers empty, items not overlapping."""

    _PRESET_PATH = PRESETS_PATH / "kitchen" / "counter_workspace.yaml"

    _success_check = True
    _final_metrics = {}

    def _items(self):
        """The movable place-setting props (measured, no fixtures)."""
        return [self.plate, self.mug, self.apple]

    def _initialize_env(self):
        # Movable props: ONE construction signature each.
        # Pass env=self so relational primitives (place_beside direction tokens)
        # resolve the robot/world frame.
        self.plate = Plate(self._mojo, env=self)
        self.mug = Mug(self._mojo, env=self)
        self.apple = Apple(self._mojo, env=self)
        # Preset-provided surface: FETCH, never construct.
        self.table = self._preset.get_props(Table)[0]

        # Allocate metric/staging state (this is what defines self._stage_flags).
        self._metric_init(
            track_slippage=True,
            slip_objects=self._items(),
            robot=self.robot,
            track_collisions=True,
        )

    def _on_step(self):
        self._metric_step()

    def _on_reset(self, stage=None, **kwargs):
        super()._on_reset()
        # Re-allocate staging state BEFORE any _metric_stage call (precondition).
        self._metric_init(
            track_slippage=True,
            slip_objects=self._items(),
            robot=self.robot,
            track_collisions=True,
        )

        if stage == "goal":
            self._place_goal_layout()
        else:
            self._place_initial_layout()

        # Mark the per-subgoal stages unmet at reset (init non-triviality).
        for idx in range(1, 4):
            self._metric_stage(idx, False)

    def _place_initial_layout(self):
        """Initial: the four items scattered collision-free on the table — the
        goal predicate must NOT already hold here (non-triviality)."""
        self.scatter_on(self.table, self._items(), gap="safe")

    def _place_goal_layout(self):
        """Goal: a place setting — plate centred, mug to the right, apple to the
        left. All relational + measured, no coordinate literals."""
        self.plate.place_on(self.table)
        self.mug.place_beside(self.plate, direction="right", gap="gripper_clearance")
        self.apple.place_beside(self.plate, direction="left", gap="gripper_clearance")

    def _all_on_table(self):
        # SINGLE-ARG is_on → collides with the table top (the on-surface check).
        return all(self.is_on(item) for item in self._items())

    def _grippers_released(self):
        return not any(
            self.robot.is_gripper_holding_object(item, side)
            for item in self._items()
            for side in self.robot.grippers
        )

    def _items_separated(self):
        items = self._items()
        return not any(
            a.is_colliding(b)
            for i, a in enumerate(items)
            for b in items[i + 1:]
        )

    def _place_setting_arranged(self):
        """The ARRANGEMENT distinguishes a place setting from a random scatter:
        mug to the plate's right (robot-frame 'right' = -y), apple to its left
        (+y). Measured y-positions, no literals — keeps the goal non-trivial vs the
        scattered initial state."""
        py = self.plate.body.get_position()[1]
        return (self.mug.body.get_position()[1] < py
                < self.apple.body.get_position()[1])

    def _success(self) -> bool:
        self._success_check = True
        conditions = [
            self._all_on_table(),
            self._place_setting_arranged(),
            self._grippers_released(),
        ]
        for idx, ok in enumerate(conditions, start=1):
            self._metric_stage(idx, ok)
        return all(conditions) and self._items_separated()
