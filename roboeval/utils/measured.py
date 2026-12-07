"""Measured-vocabulary markers — the zero-wiring seam for the open vocabulary.

The auto-authoring orchestration layer advertises a framework's MEASURED
vocabulary (relational predicates + named affordances) to the code-author agent
and dispatches affordance lookups. Historically both were hand-maintained lists
(``DISCOVERY_INCLUDES`` in the introspector + ``_MEASURED_AFFORDANCES`` in Prop),
so adding ONE measured relation meant editing TWO files in two packages — exactly
the residual "human engineering" the mental model is trying to drive to zero.

This module replaces those lists with a **co-located marker**: tag a method with
``@measured_predicate`` / ``@measured_affordance`` right where it is defined, and
it auto-advertises (to the author) and auto-dispatches (for affordances) with no
second edit. Adding to the open vocabulary becomes a single, local act.

Substrate-generality (the longer arc): the marker writes a plain attribute
(``_roboeval_measured``) onto the function. The orchestration layer discovers it
by **attribute convention**, never by importing this module or any RoboEval name
(see ``gensim/introspection/roboeval_introspector.py``). So a *different* MuJoCo
task framework can expose its own measured methods to the same auto-author loop
just by tagging them with the same attribute — the discovery code is already
framework-agnostic. This module is the RoboEval-side spelling of a substrate
contract, not a RoboEval-only mechanism.

Decorators are non-invasive: they set one attribute and return the SAME function
object, so ``inspect.signature`` / binding / docstrings are untouched.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Iterator, Optional, Tuple

#: Attribute the orchestration layer looks for. Public + stable: it IS the
#: cross-framework contract. Value is a small dict ``{kind, ...}``.
MARK_ATTR = "_roboeval_measured"


def measured_predicate(
    fn: Optional[Callable] = None,
    *,
    category: str = "relation",
    advertise: bool = True,
) -> Callable:
    """Mark a method as a MEASURED predicate/helper the author may compose.

    Args:
        category: grouping hint for advertisement — ``"relation"`` (is_left_of,
            is_inside, …), ``"analysis"`` (fit_line, centroid, …), or
            ``"placement"`` (scatter_on, place_in_grid, …). Free-form; new
            categories need no registration.
        advertise: when False the mark is recorded but the method is NOT shown
            to the author (useful for measured internals that dispatch but
            shouldn't be called directly).

    Usable bare (``@measured_predicate``) or parameterized
    (``@measured_predicate(category="placement")``).
    """
    def _wrap(f: Callable) -> Callable:
        setattr(f, MARK_ATTR, {
            "kind": "predicate", "category": category, "advertise": bool(advertise),
        })
        return f
    return _wrap(fn) if fn is not None else _wrap


def measured_affordance(name: str, *, advertise: bool = True) -> Callable:
    """Mark a method as computing a named MEASURED affordance site.

    The decorated method returns a ``{"center": [...], ...}`` dict (world frame)
    or None. ``name`` is the affordance key the author requests via
    ``prop.get_affordance(name)`` — it auto-joins the dispatch table, so no
    second registration is needed.

    Example::

        @measured_affordance("rim")
        def rim_opening(self): ...   # → prop.get_affordance("rim")
    """
    def _wrap(f: Callable) -> Callable:
        setattr(f, MARK_ATTR, {
            "kind": "affordance", "name": name, "advertise": bool(advertise),
        })
        return f
    return _wrap


def authoring_idiom(role: str, note: str = "", *, advertise: bool = True) -> Callable:
    """Mark a method as a canonical AUTHORING idiom the code-author MUST use
    instead of hand-rolling the behaviour — e.g. computing a labeled-face
    orientation quaternion, or verifying readable identity.

    Surfaced GENERICALLY by the auto-author hydration layer via the same
    ``_roboeval_measured`` attribute convention the measured vocabulary uses, so
    SimGen names NO asset-specific method: any asset (seen or unseen) that tags
    its idioms is advertised automatically. This is the orientation/identity
    analogue of ``measured_predicate`` — co-located with the method, zero second
    edit, framework-agnostic discovery.

    Args:
        role: free-form grouping hint (e.g. ``"orientation"``,
            ``"identity_check"``). New roles need no registration.
        note: one-line usage string the author sees alongside the method name.
        advertise: when False the mark is recorded but not shown to the author.
    """
    def _wrap(f: Callable) -> Callable:
        setattr(f, MARK_ATTR, {
            "kind": "authoring_idiom", "role": role, "note": note,
            "advertise": bool(advertise),
        })
        return f
    return _wrap


def iter_measured(
    cls: type, *, kind: Optional[str] = None,
) -> Iterator[Tuple[str, Callable, Dict[str, Any]]]:
    """Yield ``(method_name, fn, mark)`` for marked methods across ``cls.__mro__``.

    Most-derived definition wins: a subclass override shadows the base mark.
    ``kind`` filters to ``"predicate"`` or ``"affordance"`` when given.
    """
    seen: set[str] = set()
    for klass in cls.__mro__:
        for method_name, fn in vars(klass).items():
            if method_name in seen:
                continue
            mark = getattr(fn, MARK_ATTR, None)
            if mark is None:
                continue
            if kind is not None and mark.get("kind") != kind:
                continue
            seen.add(method_name)
            yield method_name, fn, mark


def collect_affordances(cls: type) -> Dict[str, str]:
    """Return ``{affordance_name: method_name}`` for every measured affordance
    reachable on ``cls`` — the auto-built replacement for a hand-kept dispatch
    table. Most-derived definition wins.
    """
    out: Dict[str, str] = {}
    for method_name, _fn, mark in iter_measured(cls, kind="affordance"):
        out.setdefault(mark["name"], method_name)
    return out


__all__ = [
    "MARK_ATTR",
    "measured_predicate",
    "measured_affordance",
    "authoring_idiom",
    "iter_measured",
    "collect_affordances",
]
