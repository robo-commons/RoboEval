"""Marker-based measured vocabulary (#400) — the zero-wiring property.

The whole "open-ended vocabulary without human engineering" claim reduces to a
testable invariant: decorating ONE method must make it auto-advertise (to the
author) and auto-dispatch (for affordances) with NO second edit anywhere. These
tests pin that — if someone reintroduces an allowlist, they break here.
"""
from __future__ import annotations

import numpy as np

from roboeval.utils.measured import (
    authoring_idiom,
    collect_affordances,
    iter_measured,
    measured_affordance,
    measured_predicate,
)


def test_authoring_idiom_is_discovered_by_convention_not_name():
    """An authoring idiom auto-advertises via the SAME ``_roboeval_measured``
    attribute convention — discovered by KIND, never by method/class name. This
    is the loose-coupling invariant: an UNSEEN asset with DIFFERENT method names
    is surfaced identically (#461/#459)."""
    class UnseenLabeledAsset:                  # not SemanticCube; novel names
        @authoring_idiom("orientation", "point the printed face")
        def orient_to_face(self):
            return None

        @authoring_idiom("identity_check", "check the printed glyph reads up")
        def glyph_is_visible(self):
            return True

    found = {name: mark for name, _fn, mark in
             iter_measured(UnseenLabeledAsset, kind="authoring_idiom")}
    assert set(found) == {"orient_to_face", "glyph_is_visible"}
    assert found["orient_to_face"]["role"] == "orientation"
    assert found["glyph_is_visible"]["note"]  # one-line usage reaches the author
    # An asset that tags nothing exposes no idioms.
    class Plain:
        def set_color(self, c):
            return None
    assert list(iter_measured(Plain, kind="authoring_idiom")) == []


def test_decorated_method_auto_advertises_no_allowlist():
    class Base:
        @measured_predicate(category="relation")
        def is_thing(self, a, b):
            return True

    # A brand-new predicate on a SUBCLASS — added with one decorator, nothing else.
    class Extended(Base):
        @measured_predicate(category="relation")
        def is_novel_relation(self, a, b):
            return False

    names = {n for n, _, _ in iter_measured(Extended, kind="predicate")}
    assert "is_thing" in names
    assert "is_novel_relation" in names, "new decorated method must auto-advertise"


def test_advertise_false_is_recorded_but_hidden():
    class C:
        @measured_predicate(category="relation", advertise=False)
        def _internal(self, a):
            return True

    marks = {n: m for n, _, m in iter_measured(C, kind="predicate")}
    assert "_internal" in marks
    assert marks["_internal"]["advertise"] is False


def test_new_affordance_auto_joins_dispatch_table():
    class Widget:
        @measured_affordance("rim")
        def rim_opening(self):
            return {"center": [1.0, 2.0, 3.0], "frame": "world"}

        @measured_affordance("support_region")
        def support_region(self):
            return {"center": [0.0, 0.0, 0.5], "frame": "world"}

    table = collect_affordances(Widget)
    assert table == {"rim": "rim_opening", "support_region": "support_region"}


def test_subclass_override_shadows_base_mark():
    class Base:
        @measured_affordance("cavity")
        def cavity(self):
            return {"center": [0, 0, 0]}

    class Sub(Base):
        @measured_affordance("cavity")
        def cavity(self):  # noqa: F811 — intentional override
            return {"center": [9, 9, 9]}

    table = collect_affordances(Sub)
    assert table["cavity"] == "cavity"  # one entry, not duplicated


def test_decorator_preserves_function_identity_and_signature():
    import inspect

    def make():
        @measured_predicate(category="placement")
        def place_somehow(self, props, *, gap="safe"):
            return None
        return place_somehow

    fn = make()
    # signature untouched (decorator returns the SAME function)
    params = list(inspect.signature(fn).parameters)
    assert params == ["self", "props", "gap"]
    assert fn(None, []) is None  # still callable, behavior unchanged


def test_live_geometry_mixin_and_prop_carry_marks():
    # Integration: the real framework classes are tagged, so the introspector's
    # auto-collection has something to find (guards against an un-decorated regression).
    from roboeval.utils.geometry_mixin import GeometryMixin
    from roboeval.envs.props.prop import Prop

    gm = {n for n, _, _ in iter_measured(GeometryMixin, kind="predicate")}
    assert {"is_left_of", "is_supported", "is_between", "scatter_on"} <= gm

    aff = collect_affordances(Prop)
    assert "interior_cavity" in aff and "support_region" in aff
