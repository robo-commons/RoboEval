"""Phase 31.5 primitive-layer exceptions."""


class PrimitiveResolutionError(RuntimeError):
    """Raised when a KinematicProp primitive cannot resolve a direction/gap token.

    The most common cause: the prop was constructed without an env reference
    (e.g., ColoredCube(self._mojo) instead of ColoredCube(self._mojo, env=self)),
    so the robot-frame direction tokens 'forward' / 'behind' / 'left' / 'right'
    have no frame of reference to rotate into.

    Fix: pass env=self when constructing the prop inside _initialize_env.
    """
