"""Render-context texture dedup (#457).

MuJoCo's GPU render context (``mjrContext``, ``mujoco/mjrender.h``) hard-caps the
number of uploaded textures at 100 (``unsigned int texture[100]`` /
``int textureType[100]``). A scene that spawns many props each carrying their
own per-instance textures — e.g. 17+ ``SemanticCube`` props, which ship six
unique glyph textures apiece, so ``ntex = 3(base) + 6*N`` — pushes ``model.ntex``
past 100. The over-budget textures silently fail to bind (OpenGL name 0), so the
offscreen renderer samples an unbound texture and the whole frame washes out to
white (the black gradient skybox and all geometry render saturated). Verified
empirically: the snapshot is correct/dark at ``ntex <= 100`` (N=16 cubes) and
flips to a fully white frame at ``ntex > 100`` (N=17), a sharp step — a discrete
buffer-overflow ceiling, not continuous resource pressure.

The props legitimately need those textures, but ACROSS instances the PNGs repeat
(the same letter renders the same bytes), so the model holds many duplicate-
CONTENT textures. Collapsing each distinct PNG to a single shared texture asset
drops ``model.ntex`` back under the cap WITHOUT changing a single rendered pixel
(identical content), WITHOUT touching geometry/physics, and WITHOUT altering any
material's appearance. It is a general scene-assembly hygiene pass — ANY asset
that over-replicates identical textures benefits — and a no-op when the scene is
already under budget or carries no duplicate-content textures.

Pillar A: purely measured (content identity via dm_control's content-hashed VFS
filename); no asset names, no per-domain special-casing.

Ordering contract: run AFTER all props are attached and BEFORE the render
context is built (``mujoco.Renderer`` creation) AND before placement/settle — a
recompile at assembly time is free; after placement it would reset runtime
state.
"""
from __future__ import annotations

from typing import Optional


def _content_key(tex) -> Optional[str]:
    """Content identity of a texture element. dm_control stages each file asset
    under a content-hashed VFS filename (e.g. ``A-a6a28d7a….png``), so two
    ``<texture>`` elements with byte-identical files share a key. Returns None
    for builtin/file-less textures (skybox gradient, checker groundplane), which
    are unique by construction and must never be deduped."""
    f = getattr(tex, "file", None)
    if f is None:
        return None
    try:
        return f.get_vfs_filename()
    except Exception:
        return None


def dedup_scene_textures(mojo) -> int:
    """Collapse duplicate-content ``<texture>`` assets in the assembled scene to
    one shared element each, repointing every referencing ``<material>`` at the
    survivor. Returns the number of texture elements removed.

    Never raises — a dedup failure must not break env construction (fail-open:
    leave the scene exactly as-is). Idempotent: a second call removes 0.
    """
    try:
        root = mojo.root_element.mjcf
        textures = list(root.find_all("texture"))
    except Exception:
        return 0

    canonical: dict = {}      # content_key -> survivor texture element
    duplicates: dict = {}     # duplicate element -> survivor element
    for tex in textures:
        key = _content_key(tex)
        if key is None:
            continue
        if key in canonical:
            duplicates[tex] = canonical[key]
        else:
            canonical[key] = tex

    if not duplicates:
        return 0

    # Repoint every material that references a duplicate at the survivor BEFORE
    # removing the duplicate — else the material would reference a dead element
    # and the model would fail to compile.
    try:
        for mat in root.find_all("material"):
            ref = getattr(mat, "texture", None)
            if ref in duplicates:
                mat.texture = duplicates[ref]
    except Exception:
        return 0

    removed = 0
    for tex in duplicates:
        try:
            tex.remove()
            removed += 1
        except Exception:
            pass

    if removed:
        try:
            mojo.mark_dirty()
        except Exception:
            pass
    return removed
