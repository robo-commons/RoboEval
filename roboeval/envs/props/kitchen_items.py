"""Kitchen prop classes for pick-place, stacking, and arrangement tasks."""
from pathlib import Path

from roboeval.const import ASSETS_PATH
from roboeval.envs.props.prop import KinematicProp
from roboeval.envs.props.articulate import ModularArticulateObject


class Plate(KinematicProp):
    """Plate."""

    @property
    def _model_path(self) -> Path:
        return ASSETS_PATH / "props/plate/plate.xml"


class Mug(KinematicProp):
    """Mug."""

    @property
    def _model_path(self) -> Path:
        return ASSETS_PATH / "props/mug/mug.xml"


class Pan(KinematicProp):
    """Pan."""

    @property
    def _model_path(self) -> Path:
        return ASSETS_PATH / "props/pan/pan.xml"


class Pot(KinematicProp):
    """Pot (saucepan model)."""

    @property
    def _model_path(self) -> Path:
        return ASSETS_PATH / "props/saucepan/saucepan.xml"


class Spatula(KinematicProp):
    """Spatula."""

    @property
    def _model_path(self) -> Path:
        return ASSETS_PATH / "props/spatula/spatula.xml"


class Fork(KinematicProp):
    """Fork."""

    @property
    def _model_path(self) -> Path:
        return ASSETS_PATH / "props/cutlery/fork/fork.xml"


class Knife(KinematicProp):
    """Knife."""

    @property
    def _model_path(self) -> Path:
        return ASSETS_PATH / "props/cutlery/knife/knife.xml"


class Spoon(KinematicProp):
    """Spoon."""

    @property
    def _model_path(self) -> Path:
        return ASSETS_PATH / "props/cutlery/spoon/spoon.xml"


class Apple(KinematicProp):
    """Apple."""

    @property
    def _model_path(self) -> Path:
        return ASSETS_PATH / "props/apple/apple.xml"


class Bin(KinematicProp):
    """Small open-top storage bin — a GENUINELY HOLLOW container (decomposed
    floor + 4 thin walls, not a convex-filled mesh), footprint ~0.105 m so it
    fits the counter workspace.

    Added 2026-06-18 to give small-container containment a physically-valid
    target: mug/pot/pan are convex-filled (no MuJoCo hollow), the microwave is
    hollow but huge. NO hardcoded 'container' capability — the interior cavity
    is AUTO-DISCOVERED by ``interior_cavity()`` / the probe (measure, don't
    declare); authored code places into it via ``item.place_inside(bin)``.
    """

    @property
    def _model_path(self) -> Path:
        return ASSETS_PATH / "props/bin/bin.xml"


class Microwave(ModularArticulateObject):
    """Articulated kitchen appliance (PartNet mobility) — door hinge + tray slides.

    Auto-discovery test asset (#356, 2026-06-17): registered with ONLY an
    asset_path. Its ARTICULATED / OPENABLE / STATEFUL capabilities and the
    set_state / get_state joint API are introspected + empirically probed by
    the pipeline — NEVER hand-declared (Pillar A). Demonstrates the mental-model
    claim that an unseen articulated object is grounded through system plumbing
    with minimal human engineering (a thin subclass + one manifest entry).
    """

    def _parse_kwargs(self, kwargs):
        kwargs.setdefault("asset_path", "partnet/microwave/mobility.xml")
        super()._parse_kwargs(kwargs)


class Dishwasher(ModularArticulateObject):
    """Second articulated appliance — door hinge + pull-out trays.

    Generality check for the #363/#365 auto-discovery plumbing: same thin
    contract as Microwave (one asset_path, no per-asset logic), a DIFFERENT
    XML/joint topology. Proves the discovery is general, not asset-specific.
    """

    def _parse_kwargs(self, kwargs):
        kwargs.setdefault("asset_path", "props/dishwasher/dishwasher.xml")
        super()._parse_kwargs(kwargs)


class Toaster(ModularArticulateObject):
    """SMALL articulated appliance (PartNet mobility) — lever + slot mechanism.

    Added 2026-06-18: a counter-scale articulated asset (footprint_radius ~0.19)
    that comfortably fits the kitchen workspace (x∈[0.30,0.88] ⇒ 0.58 m), unlike
    the Microwave (~0.44, larger than the workspace). Same thin contract (one
    asset_path, no per-asset logic); its 4 joints + set_state/get_state API are
    AUTO-DISCOVERED by the introspect+probe plumbing. Supports actuation tasks
    (press the lever / pop-up) without dominating the scene.
    """

    def _parse_kwargs(self, kwargs):
        kwargs.setdefault("asset_path", "partnet/toaster/mobility.xml")
        super()._parse_kwargs(kwargs)
