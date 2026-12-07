"""F2-seedorder (#435) — next-seed chain is independent of placement draws.

ROOT CAUSE this pins: ``_update_seed`` historically advanced ``self._next_seed``
via ``np.random.randint(2**32)`` drawn FROM the process-global ``np.random``
stream — the SAME stream the placement primitives consume. Because the next
seed was rolled off the global stream, the cross-reset seed CHAIN became a
function of how many global draws the placement code performed between resets.
Two envs that placed a *different number* of objects between resets therefore
diverged into different seed sequences, even when started from the same
``start_seed`` and reset without an explicit seed.

THE FIX: a dedicated ``self._seed_gen = np.random.default_rng(start_seed)`` is
seeded ONCE in ``__init__``; ``_update_seed`` rolls ``self._next_seed`` from
``self._seed_gen.integers(2**32)``. The chain is now a pure function of the root
seed — placement consumption of the global stream cannot perturb it.

This test drives the GENUINE production ``RoboEvalEnv._update_seed`` /
``__init__`` seed logic. The ``override_seed=None`` reset path touches only the
seed attributes (no MuJoCo / robot / preset bring-up), so a real instance is
built with ``object.__new__`` + the exact seed-state ``__init__`` establishes,
then the real bound method is invoked. "Extra placement draws" are simulated by
consuming the global ``np.random`` stream between resets — faithful to the root
cause, which is precisely global-stream coupling.
"""
from __future__ import annotations

import numpy as np

from roboeval.roboeval_env import RoboEvalEnv


def _make_seed_env(start_seed: int) -> RoboEvalEnv:
    """A bare RoboEvalEnv whose seed-state mirrors ``__init__`` exactly.

    Only the seed bookkeeping is initialized — the ``override_seed=None`` reset
    path exercises nothing else, so this avoids the full MuJoCo bring-up while
    invoking the real production ``_update_seed`` method unchanged.
    """
    if not isinstance(start_seed, int):
        raise ValueError("start_seed must be int")
    env = object.__new__(RoboEvalEnv)
    # Mirror the seed-state init block of RoboEvalEnv.__init__ verbatim.
    env._next_seed = start_seed
    env._current_seed = None
    env._seed_gen = np.random.default_rng(start_seed)
    return env


def _reset_no_seed(env: RoboEvalEnv) -> int:
    """Drive the real _update_seed reset path (no explicit seed); return seed."""
    env._update_seed(override_seed=None)
    return env._current_seed


def _seed_chain(start_seed: int, placement_draws_per_reset: int, n_resets: int):
    """Collect the _current_seed sequence over ``n_resets`` seedless resets.

    Between resets, consume ``placement_draws_per_reset`` values from the
    process-global ``np.random`` stream to mimic placement primitives drawing
    from it — the very coupling the fix must break.
    """
    env = _make_seed_env(start_seed)
    chain = []
    for _ in range(n_resets):
        chain.append(_reset_no_seed(env))
        if placement_draws_per_reset:
            # Simulate per-reset placement consuming the global stream.
            np.random.random(placement_draws_per_reset)
    return chain


def test_seed_chain_independent_of_placement_draws():
    """Same start_seed → identical _current_seed chain despite differing draws.

    Env A performs ZERO simulated placement draws between resets; env B performs
    many. Pre-fix, B's next-seed rolled off the global stream that those draws
    advanced, so the chains diverged after the first reset. Post-fix, both roll
    from the dedicated per-env generator → byte-identical chains.
    """
    start_seed = 4242
    # Seed the global stream identically so any *residual* global coupling would
    # still line up at reset #1 — the divergence (if present) must come purely
    # from the differing placement-draw counts, isolating the contract.
    np.random.seed(0)
    chain_a = _seed_chain(start_seed, placement_draws_per_reset=0, n_resets=3)

    np.random.seed(0)
    chain_b = _seed_chain(start_seed, placement_draws_per_reset=37, n_resets=3)

    assert chain_a == chain_b, (
        "next-seed chain diverged when one env performed extra placement draws "
        f"between resets: {chain_a} != {chain_b} — the seed chain is still "
        "coupled to global-stream (placement) consumption"
    )


def test_seed_chain_deterministic_for_same_root_seed():
    """Two envs at the same start_seed yield identical chains (no draws)."""
    chain_a = _seed_chain(101, placement_draws_per_reset=0, n_resets=3)
    chain_b = _seed_chain(101, placement_draws_per_reset=0, n_resets=3)
    assert chain_a == chain_b
    # Sanity: the chain actually advances (distinct seeds per reset, not stuck).
    assert len(set(chain_a)) == len(chain_a)


def test_first_seed_is_start_seed_and_chain_advances():
    """Reset contract preserved: first _current_seed == start_seed."""
    start_seed = 7
    chain = _seed_chain(start_seed, placement_draws_per_reset=5, n_resets=3)
    assert chain[0] == start_seed
    # The next seed is rolled from the dedicated generator, not the global one.
    expected_next = int(np.random.default_rng(start_seed).integers(2**32))
    assert chain[1] == expected_next


def test_different_root_seed_changes_chain():
    """A different start_seed produces a different chain (generator is seeded)."""
    chain_a = _seed_chain(1, placement_draws_per_reset=0, n_resets=3)
    chain_b = _seed_chain(2, placement_draws_per_reset=0, n_resets=3)
    assert chain_a != chain_b
