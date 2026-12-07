"""Tables."""
from pathlib import Path

import numpy as np
from mojo.elements import Body, MujocoElement, Joint, Site


from roboeval.const import ASSETS_PATH
from roboeval.envs.props.prop import CollidableProp


def _bbox_top_z(prop: "CollidableProp") -> float:
    """Read the world Z of the top of a prop's bounding box.

    Helper shared by Table.surface_z and SmallTable.surface_z. Reads
    `prop.bbox.update()` then computes max Z across the (potentially
    multi-geom) bbox-corner array. Mirrors the flatten-then-max pattern
    used by `roboeval/utils/prop_placement.py`.
    """
    prop.bbox.update()
    arr = np.array(prop.bbox.max).flatten()
    # bbox.max may be shape (3,) for single-geom bodies or (N, 3) for
    # multi-geom bodies (BodyBoundingBox.update broadcasts via np.maximum).
    # `arr[2::3]` selects the Z components from the flattened layout.
    return float(np.max(arr[2::3]))


class Table(CollidableProp):
    """Default Table."""

    @property
    def _model_path(self) -> Path:
        return ASSETS_PATH / "props/table/table.xml"

    def _on_loaded(self, model):
        object = MujocoElement(self._mojo, model)
        self.table_top = Body.get(self._mojo, "counter", object).geoms[-1]

    @property
    def surface_z(self) -> float:
        """Z of this table's TOP SURFACE — where other props rest when placed on it.

        Returns ~0.95 for the default table preset (calibrated value:
        `gensim/asset_registry/calibration.json :: table_surface_z = 0.95`;
        empirical bbox top is 0.945 due to mesh extent). Stable
        post-instantiation because tables are static (CollidableProp).

        Semantic NOTE — this is "Z OF my top surface" (semantic #1).
        Distinct from `KinematicProp.surface_z` which returns
        `_ASSET_DIMENSIONS["base_z"]` = "Z where I rest when placed on
        the default table" (semantic #2). The two semantics live under
        one name during the Phase 13 bridge period; Plan 13-01 (queued)
        will disambiguate via capability flags + a `rest_z` rename.

        Phase 12 v3 benchmark exposed: codegen LLM emits
            `target_z = surface.surface_z + self.footprint_radius_z`
        in `_on_reset()` for placement on Table. Without this property
        the call AttributeErrors and the fix-loop spins. Plan 13-04 is
        the narrowest unblock for Phase 12 criterion #8 (live-LLM
        pile_sorting 3/3 PASS).
        """
        return _bbox_top_z(self)


class SmallTable(CollidableProp):
    """Shorter version of the default table."""

    @property
    def _model_path(self) -> Path:
        return ASSETS_PATH / "props/table_dishwasher/table_dishwasher.xml"

    @property
    def surface_z(self) -> float:
        """Z of this dishwasher-table's TOP SURFACE.

        Returns the bbox-derived top Z. The dishwasher table model is
        shaped differently from the default Table; the empirical top is
        determined at runtime from the loaded MuJoCo geometry rather
        than a calibrated constant. See `Table.surface_z` for the
        semantic disambiguation note (semantic #1 vs semantic #2).
        """
        return _bbox_top_z(self)
