from enum import Enum
from typing import List, Optional, Tuple

import mujoco as mj
import numpy as np

from mojo import Mojo
from mojo.elements import Site

from roboeval.envs.props.prop import Prop


class BoundaryCode(Enum):
    NO_ERROR = 0
    ERROR_CANT_FIT = 1
    ERROR_COLLISION = 2
    ERROR_MIN_DISTANCE = 3


class BoundaryObject:
    def __init__(self, mojo: Mojo, site: Site):
        self.mojo = mojo
        self.site = site
        self._contained_objects: List[Prop] = []

        self._min = np.array([np.inf, np.inf, np.inf], dtype=np.float32)
        self._max = np.array([-np.inf, -np.inf, -np.inf], dtype=np.float32)
        # F1-spawnsite — the manifest-declared reachable workspace in the same
        # WORLD/table-top XY frame as the site, or ``None`` (fail-OPEN). The
        # spawn-site YAML is a coarse preset hint that can be WIDER than (and
        # divergent from) the manifest workspace; when bounds are set the
        # effective XY extent is the INTERSECTION so a randomized distribution
        # never samples outside the manifest bench. Only XY is clamped — Z is
        # left to the hand-authored site (z/quat carry the resting height).
        self._workspace_bounds: Optional[Tuple[Tuple[float, float], Tuple[float, float]]] = None
        self._compute_bounds()

    def set_workspace_bounds(
        self,
        bounds: Optional[Tuple[Tuple[float, float], Tuple[float, float]]],
    ) -> None:
        """F1-spawnsite — clamp this site's XY extent to the manifest workspace.

        ``bounds`` is ``((x_lo, x_hi), (y_lo, y_hi))`` in the site's own
        WORLD/table-top XY frame, or ``None`` to clear (fail-OPEN — sampling
        uses the raw site box, byte-identical to before this contract).
        Idempotent: it does not mutate the cached site ``_min``/``_max``; the
        intersection is taken lazily so re-setting/clearing bounds is exact.
        """
        self._workspace_bounds = bounds

    @property
    def min(self) -> np.ndarray:
        """Effective lower corner: the site box clamped (XY only) to the
        manifest workspace when one is set (F1-spawnsite). Z is untouched."""
        return self._effective_corner(self._min, is_max=False)

    @property
    def max(self) -> np.ndarray:
        """Effective upper corner: the site box clamped (XY only) to the
        manifest workspace when one is set (F1-spawnsite). Z is untouched."""
        return self._effective_corner(self._max, is_max=True)

    def _effective_corner(self, corner: np.ndarray, *, is_max: bool) -> np.ndarray:
        """Intersect the cached site ``corner`` with the manifest workspace in
        XY (``max(lo)`` / ``min(hi)``). Fail-OPEN when no bounds are set, and
        fail-OPEN (return the raw site corner) when the intersection is empty /
        degenerate (workspace and site do not overlap — a misconfiguration)
        rather than collapse sampling to an unusable region."""
        bounds = self._workspace_bounds
        if bounds is None:
            return corner
        (wx0, wx1), (wy0, wy1) = bounds
        ix0, iy0 = max(self._min[0], wx0), max(self._min[1], wy0)
        ix1, iy1 = min(self._max[0], wx1), min(self._max[1], wy1)
        if not (ix1 > ix0 and iy1 > iy0):
            return corner
        out = np.array(corner, dtype=corner.dtype)
        if is_max:
            out[0], out[1] = ix1, iy1
        else:
            out[0], out[1] = ix0, iy0
        return out

    def add_no_sample(self, obj: Prop) -> None:
        obj.bbox.update()
        self._contained_objects.append(obj)

    def add(
        self,
        obj: Prop,
        ignore_collisions: bool = False,
        min_distance: float = 0.01,
    ) -> BoundaryCode:
        obj.bbox.update()

        # Check that the object can fit in this boundary. ``self.min``/``self.max``
        # are the effective corners — the site box intersected (XY) with the
        # manifest workspace when set (F1-spawnsite), else the raw site box.
        eff_min, eff_max = self.min, self.max
        boundary_width = np.abs(eff_max[0] - eff_min[0])
        boundary_depth = np.abs(eff_max[1] - eff_min[1])
        object_width = np.abs(obj.bbox.max[0] - obj.bbox.min[0])
        object_depth = np.abs(obj.bbox.max[1] - obj.bbox.min[1])
        if boundary_width < object_width or boundary_depth < object_depth:
            return BoundaryCode.ERROR_CANT_FIT

        _, _, z = obj.body.get_position()
        x, y = self._get_position_within_boundary(obj)
        new_pos = np.array([x, y, z])
        obj.set_pose(position=new_pos)
        obj.bbox.update()

        if not ignore_collisions:
            for contained_obj in self._contained_objects:
                contained_obj.bbox.update()
                if obj.bbox.intersects(contained_obj.bbox):
                    return BoundaryCode.ERROR_COLLISION
                dist = np.linalg.norm(new_pos - contained_obj.body.get_position())
                if dist < min_distance:
                    return BoundaryCode.ERROR_MIN_DISTANCE
            self._contained_objects.append(obj)
        return BoundaryCode.NO_ERROR

    def _compute_bounds(self) -> None:
        site_type = self.mojo.physics.bind(self.site.mjcf).type
        site_size = self.mojo.physics.bind(self.site.mjcf).size
        site_pos = self.mojo.physics.bind(self.site.mjcf).xpos
        site_rot = self.mojo.physics.bind(self.site.mjcf).xmat.reshape(3, 3)

        assert site_type == mj.mjtGeom.mjGEOM_BOX, "Boundary site must be a box"

        points = np.array(
            [
                [-site_size[0], -site_size[1], -site_size[2]],
                [site_size[0], -site_size[1], -site_size[2]],
                [site_size[0], site_size[1], -site_size[2]],
                [-site_size[0], site_size[1], -site_size[2]],
                [-site_size[0], -site_size[1], site_size[2]],
                [site_size[0], -site_size[1], site_size[2]],
                [site_size[0], site_size[1], site_size[2]],
                [-site_size[0], site_size[1], site_size[2]],
            ]
        )

        new_points = np.dot(points, site_rot.T) + site_pos

        self._min = np.min(new_points, axis=0)
        self._max = np.max(new_points, axis=0)

    def _get_position_within_boundary(self, obj: Prop, rng=None) -> List[float]:
        # ``rng``: optional seeded ``np.random.Generator`` for reproducible
        # placement at a fixed seed; ``None`` falls back to the process-global
        # ``np.random`` stream (back-compatible behavior).
        sampler = rng if rng is not None else np.random
        # Effective corners: site box ∩ manifest workspace in XY (F1-spawnsite),
        # else the raw site box. ``SpawnBoundary.sample`` already shrinks the
        # range by width/2 here (robosuite boundary-in-range), so clamping the
        # corners keeps the whole footprint inside the manifest workspace.
        eff_min, eff_max = self.min, self.max
        width = np.abs(obj.bbox.max[0] - obj.bbox.min[0])
        depth = np.abs(obj.bbox.max[1] - obj.bbox.min[1])
        x = sampler.uniform(
            eff_min[0] + width / 2,
            eff_max[0] - width / 2,
        )
        y = sampler.uniform(
            eff_min[1] + depth / 2,
            eff_max[1] - depth / 2,
        )
        return [x, y]

    def clear(self) -> None:
        self._contained_objects.clear()


class SpawnBoundary:
    """Spawn boundary for objects."""

    MAX_SAMPLES = 100

    def __init__(self, mojo: Mojo, site: Site):
        self.mojo = mojo
        self.boundary = BoundaryObject(mojo, site)

    def set_workspace_bounds(
        self,
        bounds: Optional[Tuple[Tuple[float, float], Tuple[float, float]]],
    ) -> None:
        """F1-spawnsite — clamp sampling to the manifest workspace (XY ∩),
        delegating to the underlying boundary. ``None`` clears (fail-OPEN)."""
        self.boundary.set_workspace_bounds(bounds)

    def add_no_sample(self, prop: Prop) -> None:
        self.boundary.add_no_sample(prop)

    def sample(
        self,
        prop: Prop,
        ignore_collisions: bool = False,
        min_distance: float = 0.01,
    ) -> None:
        n_collision_fails = n_boundary_fails = SpawnBoundary.MAX_SAMPLES
        while n_collision_fails > 0 and n_boundary_fails > 0:
            error_code = self.boundary.add(
                prop,
                ignore_collisions,
                min_distance,
            )
            if error_code == BoundaryCode.ERROR_CANT_FIT:
                n_boundary_fails -= 1
            elif error_code == BoundaryCode.ERROR_COLLISION:
                n_collision_fails -= 1
            elif error_code == BoundaryCode.ERROR_MIN_DISTANCE:
                n_boundary_fails -= 1
            else:
                break
        if n_boundary_fails <= 0:
            raise RuntimeError(
                "Cannot fit object in boundary, maybe object is too big for it?"
            )
        elif n_collision_fails <= 0:
            raise RuntimeError(
                "Cannot spawn object without collision with other objects"
            )

    def clear(self) -> None:
        self.boundary.clear()
