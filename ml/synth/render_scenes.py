"""Procedural renderer of nested pallet stacks with automatic labels.

Runs INSIDE Blender (tested with Blender 4.0.2, Cycles on CPU):

    blender -b -P ml/synth/render_scenes.py -- --out OUT_DIR --start 0 --n 50 --seed 1 \
        [--assets ASSET_DIR] [--res 960x1280] [--samples 10] [--pallet-source mix]

For every scene it writes
    OUT_DIR/raw/stackNNNNN_01.png         portrait render (postprocess.py adds phone-like degradation)
    OUT_DIR/meta/stackNNNNN_01.json       per front-row stack: exact pallet count, orientation, stack box
                                          and EVERY visible block (pallet index, block position, box)

Labels are decided in postprocess.py from the meta file (all visible blocks or one edge only, with or
without a separate `stack_side` class), so one render set serves every label design.

Geometry (millimetres; a standard pallet is 1200 x 800 x 144): x runs along the long side, y along the
short side, z up. A nested pair = lower pallet upside down and an upper pallet face up, shifted by s
along y so that its block rows fall into the gaps of the lower one; the upper pallet rests on the lower
pallet's stringer boards (EPAL: pair 188 mm high instead of 288). Pallets are EPAL (own boxes or the
external asset) or crude non-EPAL pallets (random board count/width, blocks of random size, no stamps),
mixed within a stack. Stacks can be messy (shifted, rotated, an occasional pallet lying flat).

Visibility is ray-cast: a block is labelled when enough of its camera-facing side faces is visible;
a stack is labelled when enough of its projected area is visible and it is in the front row.
"""
import bpy
import bmesh
import json
import math
import os
import random
import sys
from mathutils import Vector, Matrix, Euler
from bpy_extras.object_utils import world_to_camera_view

MM = 0.001


# ---------------------------------------------------------------- pallet geometry (mm, face up)
class PalletSpec:
    """Dimensions of one pallet. Blocks are given per (ix, iy) as (x0, x1, y0, y1, height)."""

    def __init__(self, style, rng, s_shift):
        self.style = style
        if style == "eur":
            self.t_bot = self.t_str = self.t_deck = 22.0
            self.bh = 78.0
            rows = [(0, 100), (327.5, 472.5), (700, 800)]
            cols = [(0, 145), (527.5, 672.5), (1055, 1200)]
            self.blocks = {(ix, iy): (cols[ix][0], cols[ix][1], rows[iy][0], rows[iy][1], self.bh)
                           for ix in range(3) for iy in range(3)}
            self.bottom = [(r[0], r[1]) for r in rows]
            self.stringers = [(c[0], c[1]) for c in cols]
            self.deck = self._deck_layout([145, 100, 145, 100, 145])
            self.missing = set()
        else:  # crude non-EPAL pallet: cruder, varying boards and blocks
            self.t_bot = rng.uniform(16, 25)
            self.t_str = rng.uniform(16, 25)
            self.t_deck = rng.uniform(15, 24)
            self.bh = rng.uniform(70, 110)
            by_o = rng.uniform(80, min(130, s_shift - 8))
            by_m = rng.uniform(90, max(95, min(150, 2 * (400 - s_shift - by_o) - 12)))
            bx = rng.uniform(95, 160)
            rows = [(0, by_o), (400 - by_m / 2, 400 + by_m / 2), (800 - by_o, 800)]
            cols = [(0, bx), (600 - bx / 2, 600 + bx / 2), (1200 - bx, 1200)]
            self.blocks = {}
            for ix in range(3):
                for iy in range(3):
                    jx, jy = rng.gauss(0, 6), rng.gauss(0, 4)
                    dx, dy = rng.uniform(-8, 8), rng.uniform(-6, 6)
                    x0, x1 = cols[ix][0] + jx - dx / 2, cols[ix][1] + jx + dx / 2
                    y0, y1 = rows[iy][0] + jy - dy / 2, rows[iy][1] + jy + dy / 2
                    x0, x1 = max(-15, x0), min(1215, x1)
                    self.blocks[(ix, iy)] = (x0, x1, y0, y1, self.bh + rng.uniform(-4, 4))
            self.bottom = [(r[0], r[1]) for r in rows]
            if rng.random() < 0.15:  # some have no middle bottom board
                self.bottom = [self.bottom[0], self.bottom[2]]
            self.stringers = [(c[0], c[1]) for c in cols]
            k = rng.randint(3, 9)
            widths = [rng.uniform(65, 150) for _ in range(k)]
            while sum(widths) > 780:
                widths = [w * 0.9 for w in widths]
            self.deck = self._deck_layout(widths, jitter=rng)
            self.missing = set()
            if rng.random() < 0.06:
                self.missing.add((1, rng.randint(0, 2)))  # a missing middle block
        self.h = self.t_bot + self.bh + self.t_str + self.t_deck

    @staticmethod
    def _deck_layout(widths, jitter=None):
        gap = (800 - sum(widths)) / (len(widths) - 1)
        out, y = [], 0.0
        for w in widths:
            g = jitter.uniform(-0.25, 0.25) * gap if jitter else 0.0
            out.append((max(0, y + g), min(800, y + g + w)))
            y += w + gap
        return out

    def parts(self, rng, lengths_jitter=0.0):
        """(kind, (x0,x1,y0,y1,z0,z1), tag) for a face-up pallet."""
        P = []
        tb, ts, td = self.t_bot, self.t_str, self.t_deck
        for i, (y0, y1) in enumerate(self.bottom):
            P.append(("board", (0, 1200, y0, y1, 0, tb), f"bottom{i}"))
        for (ix, iy), (x0, x1, y0, y1, h) in self.blocks.items():
            if (ix, iy) in self.missing:
                continue
            P.append(("block", (x0, x1, y0, y1, tb, tb + h), (ix, iy)))
        for i, (x0, x1) in enumerate(self.stringers):
            P.append(("board", (x0, x1, 0, 800, tb + self.bh, tb + self.bh + ts), f"stringer{i}"))
        z0 = tb + self.bh + ts
        for i, (y0, y1) in enumerate(self.deck):
            a = -rng.uniform(0, lengths_jitter)
            b = 1200 + rng.uniform(0, lengths_jitter)
            P.append(("board", (a, b, y0, y1, z0, z0 + td), f"deck{i}"))
        return P


# ---------------------------------------------------------------- materials
WOOD_TONES = {
    "fresh": [(0.80, 0.62, 0.38), (0.85, 0.68, 0.42), (0.75, 0.55, 0.30)],
    "brown": [(0.62, 0.40, 0.18), (0.55, 0.36, 0.17), (0.70, 0.45, 0.22), (0.66, 0.52, 0.33)],
    "grey": [(0.45, 0.42, 0.38), (0.38, 0.36, 0.33), (0.55, 0.50, 0.44)],
    "dark": [(0.22, 0.19, 0.16), (0.28, 0.24, 0.20)],
}


def wood_material(name, base_rgb, img_paths, rng):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    for n in list(nt.nodes):
        nt.nodes.remove(n)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = rng.uniform(0.7, 0.95)
    nt.links.new(bsdf.outputs[0], out.inputs[0])
    info = nt.nodes.new("ShaderNodeObjectInfo")
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    r, g, b = base_rgb
    spread = rng.uniform(0.15, 0.45)
    ramp.color_ramp.elements[0].color = (r * (1 - spread), g * (1 - spread), b * (1 - spread * 1.1), 1)
    ramp.color_ramp.elements[1].color = (min(1, r * (1 + spread)), min(1, g * (1 + spread)), min(1, b * (1 + spread * 0.8)), 1)
    # some boards weathered grey / dark, some fresh replacement boards
    e = ramp.color_ramp.elements.new(rng.uniform(0.7, 0.95))
    grey = rng.uniform(0.12, 0.4)
    e.color = (grey, grey * 0.95, grey * 0.88, 1)
    e2 = ramp.color_ramp.elements.new(rng.uniform(0.02, 0.15))
    e2.color = (0.85, 0.68, 0.45, 1)
    ramp.color_ramp.interpolation = "CONSTANT" if rng.random() < 0.6 else "LINEAR"
    nt.links.new(info.outputs["Random"], ramp.inputs[0])
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mp = nt.nodes.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (rng.uniform(2, 6), rng.uniform(30, 80), rng.uniform(30, 80))
    nt.links.new(tc.outputs["Object"], mp.inputs[0])
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = rng.uniform(1.5, 6)
    noise.inputs["Detail"].default_value = 8
    nt.links.new(mp.outputs[0], noise.inputs["Vector"])
    mix = nt.nodes.new("ShaderNodeMixRGB")
    mix.blend_type = "MULTIPLY"
    mix.inputs["Fac"].default_value = rng.uniform(0.3, 0.8)
    nt.links.new(ramp.outputs[0], mix.inputs[1])
    nt.links.new(noise.outputs["Color"], mix.inputs[2])
    col_out = mix.outputs[0]
    # dirt / stain blotches (large-scale noise darkening)
    if rng.random() < 0.6:
        n2 = nt.nodes.new("ShaderNodeTexNoise")
        n2.inputs["Scale"].default_value = rng.uniform(4, 15)
        n2.inputs["Detail"].default_value = 4
        nt.links.new(tc.outputs["Object"], n2.inputs["Vector"])
        r2 = nt.nodes.new("ShaderNodeValToRGB")
        r2.color_ramp.elements[0].position = rng.uniform(0.45, 0.6)
        r2.color_ramp.elements[0].color = (0.35, 0.33, 0.3, 1)
        r2.color_ramp.elements[1].position = r2.color_ramp.elements[0].position + 0.1
        r2.color_ramp.elements[1].color = (1, 1, 1, 1)
        nt.links.new(n2.outputs["Fac"], r2.inputs[0])
        mix3 = nt.nodes.new("ShaderNodeMixRGB")
        mix3.blend_type = "MULTIPLY"
        mix3.inputs["Fac"].default_value = rng.uniform(0.3, 0.9)
        nt.links.new(col_out, mix3.inputs[1])
        nt.links.new(r2.outputs[0], mix3.inputs[2])
        col_out = mix3.outputs[0]
    if img_paths and rng.random() < 0.6:
        img = bpy.data.images.load(rng.choice(img_paths), check_existing=True)
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = img
        tex.projection = "BOX"
        tex.projection_blend = 0.2
        mp2 = nt.nodes.new("ShaderNodeMapping")
        mp2.inputs["Scale"].default_value = (rng.uniform(3, 8),) * 3
        mp2.inputs["Location"].default_value = (rng.random(), rng.random(), rng.random())
        add = nt.nodes.new("ShaderNodeVectorMath")
        add.operation = "ADD"
        rnd3 = nt.nodes.new("ShaderNodeCombineXYZ")
        nt.links.new(info.outputs["Random"], rnd3.inputs[0])
        nt.links.new(info.outputs["Random"], rnd3.inputs[1])
        nt.links.new(tc.outputs["Object"], add.inputs[0])
        nt.links.new(rnd3.outputs[0], add.inputs[1])
        nt.links.new(add.outputs[0], mp2.inputs[0])
        nt.links.new(mp2.outputs[0], tex.inputs[0])
        mix2 = nt.nodes.new("ShaderNodeMixRGB")
        mix2.blend_type = "OVERLAY" if rng.random() < 0.5 else "MIX"
        mix2.inputs["Fac"].default_value = rng.uniform(0.4, 0.9)
        nt.links.new(col_out, mix2.inputs[1])
        nt.links.new(tex.outputs["Color"], mix2.inputs[2])
        col_out = mix2.outputs[0]
    nt.links.new(col_out, bsdf.inputs["Base Color"])
    bump = nt.nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = rng.uniform(0.05, 0.3)
    nt.links.new(noise.outputs["Fac"], bump.inputs["Height"])
    nt.links.new(bump.outputs[0], bsdf.inputs["Normal"])
    return m


def simple_material(name, rgb, rough=0.9, noise_scale=None, noise_amt=0.5, img=None, img_scale=1.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Roughness"].default_value = rough
    col = (*rgb, 1)
    if img is not None:
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = bpy.data.images.load(img, check_existing=True)
        tc = nt.nodes.new("ShaderNodeTexCoord")
        nt.links.new(tc.outputs["UV"], tex.inputs[0])
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
        # backgrounds are photos: emissive so the scene light does not change them much
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Emission Color"])
        bsdf.inputs["Emission Strength"].default_value = img_scale
        return m
    if noise_scale:
        noise = nt.nodes.new("ShaderNodeTexNoise")
        noise.inputs["Scale"].default_value = noise_scale
        noise.inputs["Detail"].default_value = 10
        ramp = nt.nodes.new("ShaderNodeValToRGB")
        ramp.color_ramp.elements[0].color = tuple(c * (1 - noise_amt) for c in rgb) + (1,)
        ramp.color_ramp.elements[1].color = tuple(min(1, c * (1 + noise_amt)) for c in rgb) + (1,)
        nt.links.new(noise.outputs["Fac"], ramp.inputs[0])
        nt.links.new(ramp.outputs[0], bsdf.inputs["Base Color"])
    else:
        bsdf.inputs["Base Color"].default_value = col
    return m


# ---------------------------------------------------------------- external pallet asset (optional)
ASSET_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")


def build_asset_library(rng, n=4, snow=False):
    """Build n pallets with assets/eur_pallet.py once per scene and bake them to plain meshes.

    The asset builds ONE pallet per call (and replaces the previous one), so every pallet is baked
    (modifiers and boolean nail seats applied) into shared mesh data; stacks then reuse that data
    with per-instance transforms."""
    if ASSET_DIR not in sys.path:
        sys.path.insert(0, ASSET_DIR)
    import eur_pallet as E
    lib = []
    for k in range(n):
        variant = rng.choices(["fresh", "brown", "gray", "mixed", "black"], weights=[2, 4, 3, 5, 1])[0]
        defects = {}
        for key, pr in (("missing_board", 0.08), ("missing_block", 0.05), ("chip", 0.3), ("crack", 0.3), ("skew", 0.1)):
            if rng.random() < pr:
                defects[key] = True
        E.build_pallet(variant, defects, rng.randrange(1 << 30))
        E.set_layers(epal=rng.random() < 0.5, paint=rng.random() < 0.3, snow=snow and rng.random() < 0.6,
                     dirt=rng.random() < 0.5)
        dg = bpy.context.evaluated_depsgraph_get()
        parts = []
        for ob in bpy.data.collections[E.COL].all_objects:
            if ob.type != "MESH" or any(c.hide_render for c in ob.users_collection):
                continue
            me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
            parts.append({"mesh": me, "matrix": ob.matrix_world.copy(), "color": tuple(ob.color),
                          "block_id": ob.get("block_id"), "name": ob.name})
        lib.append(parts)
    E.clear_asset()
    return lib


def add_asset_pallet(parts, M, coll, prefix):
    """Instance one baked asset pallet. M maps pallet-local metres (corner origin) to world."""
    objs, blocks = [], {}
    centre = Matrix.Translation(Vector((0.6, 0.4, 0.0)))
    for pt in parts:
        ob = bpy.data.objects.new(prefix + pt["name"], pt["mesh"])
        coll.objects.link(ob)
        ob.matrix_world = M @ centre @ pt["matrix"]
        ob.color = pt["color"]
        objs.append(ob)
        bid = pt["block_id"]
        if bid:
            ob["block_id"] = bid
            blocks[((bid - 1) % 3, (bid - 1) // 3)] = ob
    return objs, blocks


# ---------------------------------------------------------------- scene helpers
def add_box(name, x0, x1, y0, y1, z0, z1, mat, parent_mat, coll):
    """Box in local mm coords, transformed by parent_mat (world)."""
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    coll.objects.link(ob)
    ob.data.materials.append(mat)
    loc = Vector(((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2)) * MM
    scl = Vector((max(x1 - x0, 1), max(y1 - y0, 1), max(z1 - z0, 1))) * MM
    ob.matrix_world = parent_mat @ Matrix.Translation(loc) @ Matrix.Diagonal((*scl, 1.0))
    return ob


def add_own_pallet(rng, spec, M, mat, paint, coll, prefix, snow_mat=None, messy=0.0):
    objs, blocks = [], {}
    for kind, (x0, x1, y0, y1, a, b), tag in spec.parts(rng, lengths_jitter=25 if spec.style == "crude" else 0):
        if kind == "board" and str(tag).startswith("deck") and rng.random() < 0.03 + messy * 0.05:
            continue  # missing / broken deck board
        m_use = paint if (kind == "block" and paint is not None and rng.random() < 0.03) else mat
        ob = add_box(f"{prefix}{kind}{tag}", x0, x1, y0, y1, a, b, m_use, M, coll)
        objs.append(ob)
        if kind == "block":
            blocks[tag] = ob
    return objs, blocks


def build_stack(rng, n_pallets, origin, yaw, ctx, coll, stack_id, front=True):
    """Build one nested stack. ctx: materials, asset library, style mix, snow."""
    shift = rng.uniform(140, 200)
    shift_sign = rng.choice([-1, 1])
    p_crude = ctx["p_crude"] if front else rng.choice([0.0, 0.5, 1.0])
    mats_stack = rng.sample(ctx["woods"], k=min(len(ctx["woods"]), rng.choice([1, 2, 2, 3])))
    messy = rng.choice([0.0, 0.0, 0.5, 1.0])
    centre_local = Vector((600, 400 + shift * shift_sign / 2, 0)) * MM
    stack_mat = Matrix.Translation(Vector(origin)) @ Matrix.Rotation(yaw, 4, "Z") @ Matrix.Translation(-centre_local)
    pallets, objects = [], []
    lean = Vector((rng.gauss(0, 3 + 4 * messy), rng.gauss(0, 3 + 4 * messy)))
    z = 0.0
    state = "lower"
    lower = None  # (z_base, spec) of the pending lower pallet
    single_top = n_pallets % 2 == 1
    snow = ctx["snow"] and front is not None
    stack_spec = None
    for p in range(n_pallets):
        use_asset = bool(ctx["asset_lib"]) and rng.random() < ctx["p_asset"] * (1 - p_crude)
        style = "crude" if rng.random() < p_crude else "eur"
        if stack_spec is None or rng.random() < 0.5:
            spec = PalletSpec("eur" if use_asset else style, rng, shift)
            stack_spec = spec
        else:
            spec = stack_spec  # consecutive pallets often of the same make
        loose = messy > 0 and rng.random() < 0.03 * messy  # a pallet lying flat, not nested
        last = p == n_pallets - 1
        if state == "lower" and not loose:
            flipped = True
            if last and single_top:
                flipped = rng.random() < 0.5
            z0, dy = z, 0.0
        elif state == "upper" and not loose:
            flipped, dy = False, shift * shift_sign
            zl, ls = lower
            z0 = zl + max(ls.t_deck + ls.t_str, ls.h - spec.t_bot - spec.bh)
        else:
            flipped, dy, z0 = rng.random() < 0.5, rng.uniform(-60, 60), z
        jx = rng.gauss(0, 8 + 25 * messy) + lean.x * p
        jy = rng.gauss(0, 8 + 25 * messy) + lean.y * p
        rot = math.radians(rng.gauss(0, 0.6 + 2.0 * messy))
        local = (Matrix.Translation(Vector((jx + 600, jy + dy + 400, z0)) * MM) @ Matrix.Rotation(rot, 4, "Z")
                 @ Matrix.Translation(Vector((-600, -400, 0)) * MM))
        if flipped:
            local = local @ Matrix.Translation(Vector((0, 0, spec.h)) * MM) @ Matrix.Diagonal((1, 1, -1, 1))
        M = stack_mat @ local
        prefix = f"s{stack_id}p{p}_"
        if use_asset:
            objs, blocks = add_asset_pallet(rng.choice(ctx["asset_lib"]), M, coll, prefix)
        else:
            objs, blocks = add_own_pallet(rng, spec, M, rng.choice(mats_stack), ctx["paint"], coll, prefix,
                                          messy=messy)
        objects += objs
        pallets.append({"index": p, "flipped": flipped, "blocks": blocks, "style": "asset" if use_asset else spec.style,
                        "nested": not loose and state == "upper"})
        top = z0 + spec.h
        if loose:
            z = max(z, top)
        elif state == "lower":
            lower = (z0, spec)
            state = "upper"
            z = max(z, top)
        else:
            state = "lower"
            z = max(z, top)
        # snow caps on random boards / on the top pallet
        if snow and (rng.random() < 0.25 or last):
            w = rng.uniform(0.3, 1.0) * 800
            y0 = rng.uniform(0, 800 - w)
            th = rng.uniform(15, 60) if last else rng.uniform(4, 20)
            ob = add_box(f"snow{stack_id}_{p}", rng.uniform(-20, 300), rng.uniform(900, 1220), y0, y0 + w, top, top + th,
                         ctx["snow_mat"], stack_mat @ Matrix.Translation(Vector((jx, jy + dy, 0)) * MM), coll)
            objects.append(ob)
    return {
        "stack_id": stack_id, "n_pallets": n_pallets, "single_top": single_top,
        "origin": list(origin), "yaw": yaw, "height_mm": z, "shift_mm": shift * shift_sign,
        "pallets": pallets, "messy": messy, "p_crude": p_crude,
        "footprint": (stack_mat, 1200, 800 + shift, z), "objects": objects,
        "styles": sorted({p["style"] for p in pallets}),
    }


# ---------------------------------------------------------------- pallet asset v2 (default source)
def _rows_from_parts(objs):
    """Geometry of a baked v2 pallet (local mm, origin at the footprint centre on the floor):
    y-intervals of the three block rows (blocks + bottom board of the row) and z sizes."""
    rows = [[1e9, -1e9] for _ in range(3)]
    info = {"top": 22.0, "cross": 22.0, "base": 22.0}
    for name, M, bb, size, bid in objs:
        ys = [(M @ Vector(c)).y * 1000 for c in bb]
        if bid:
            j = (bid - 1) // 3
        elif name.startswith("bottom_board_"):
            j = int(name.split("_")[-1]) - 1
        else:
            j = None
        if j is not None and 0 <= j < 3:
            rows[j][0] = min(rows[j][0], min(ys))
            rows[j][1] = max(rows[j][1], max(ys))
        if size:
            if name.startswith("deck_board"):
                info["top"] = size[2]
            elif name.startswith("cross_board"):
                info["cross"] = size[2]
            elif name.startswith("bottom_board"):
                info["base"] = size[2]
    info["rows"] = [tuple(r) for r in rows if r[0] < r[1]]
    return info


def build_v2_library(rng, n=14, snow=False, p_generic=0.7):
    """Build n pallets with assets/pallet_v2.py (low detail) and bake them to plain meshes that keep the
    per-object colour/alpha (wear) and the mesh attributes the shared wood material reads."""
    if ASSET_DIR not in sys.path:
        sys.path.insert(0, ASSET_DIR)
    import pallet_v2 as E
    lib = []
    for k in range(n):
        ptype = "generic" if rng.random() < p_generic else "epal"
        # real yard wood is mostly light honey/brown; grey and black boards are a minority
        variant = rng.choices(["fresh", "brown", "gray", "black", "mixed"], weights=[3, 4, 2, 0.5, 4])[0]
        defects = {}
        for key, pr in (("missing_board", 0.06), ("missing_block", 0.04), ("chip", 0.4), ("crack", 0.3), ("skew", 0.06)):
            if rng.random() < pr:
                defects[key] = True
        root = E.build_pallet(variant, defects, rng.randrange(1 << 30), pallet_type=ptype, detail="low")
        E.set_layers(epal=ptype == "epal" and rng.random() < 0.85, paint=rng.random() < 0.2,
                     snow=snow and rng.random() < 0.7, dirt=True)
        W, h = float(root["size_mm"][1]), float(root["size_mm"][2])
        dg = bpy.context.evaluated_depsgraph_get()
        parts, geo = [], []
        for ob in bpy.data.collections[E.COL].all_objects:
            if ob.type != "MESH" or any(c.hide_render for c in ob.users_collection):
                continue
            me = bpy.data.meshes.new_from_object(ob.evaluated_get(dg))
            M = ob.matrix_world.copy()
            parts.append({"mesh": me, "matrix": M, "color": tuple(ob.color), "block_id": ob.get("block_id"),
                          "name": ob.name, "tint": list(ob["tint"]) if "tint" in ob else None,
                          "wood": "mixed_wood" in ob, "wear": ob.get("wear")})
            geo.append((ob.name, M, [Vector(c) for c in ob.bound_box],
                        list(ob["size_mm"]) if "size_mm" in ob else None, ob.get("block_id")))
        info = _rows_from_parts(geo)
        info.update({"W": W, "h": h, "type": ptype, "parts": parts})
        info["bh"] = h - info["top"] - info["cross"] - info["base"]
        lib.append(info)
    palette = {k: E.rgb(v) for k, v in E.PALETTE.items()}
    E.clear_asset()
    return lib, palette


def add_v2_pallet(pal, M, coll, prefix, rng, palette):
    """Instance one baked v2 pallet (M: pallet frame, origin at its footprint centre on the floor).
    Each instance gets its own wood colours and wear (object colour + alpha drive the material), so a
    small library still gives varied pallets."""
    objs, blocks = [], {}
    repaint = rng.random() < 0.5
    keys = list(palette)
    tone = rng.uniform(0.85, 1.15)
    wear_f = rng.uniform(0.85, 1.12)
    for pt in pal["parts"]:
        ob = bpy.data.objects.new(prefix + pt["name"], pt["mesh"])
        coll.objects.link(ob)
        ob.matrix_world = M @ pt["matrix"]
        c = pt["color"]
        if pt["wood"] and pt["tint"]:
            if repaint:
                base = palette[rng.choices(keys, weights=[4, 4, 2, 0.5])[0]]
                c = tuple(base[i] * pt["tint"][i] for i in range(3)) + (c[3],)
            c = (c[0] * tone, c[1] * tone, c[2] * tone, min(0.99, c[3] * wear_f))
        ob.color = c
        objs.append(ob)
        bid = pt["block_id"]
        if bid:
            ob["block_id"] = bid
            blocks[((bid - 1) % 3, (bid - 1) // 3)] = ob
    return objs, blocks


def nest_shift(lower, upper, rng, sign, margin=8.0):
    """Offset s (mm, along the short side) that puts the upper pallet's block rows into the gaps of the
    lower one; None when the two do not nest (then the upper pallet just lies on top)."""
    ok = []
    for s10 in range(-300, 301, 4):
        s = float(s10)
        if abs(s) < 50:
            continue
        if all(u1 + s + margin <= l0 or u0 + s - margin >= l1
               for (l0, l1) in lower["rows"] for (u0, u1) in upper["rows"]):
            ok.append(s)
    if not ok:
        return None
    same = [s for s in ok if s * sign > 0] or ok
    # feasible offsets form short intervals: take a random one near the middle of an interval
    return rng.choice(same)


def build_stack_v2(rng, n_pallets, origin, yaw, ctx, coll, stack_id, front=True):
    lib = ctx["v2_lib"]
    gen = [p for p in lib if p["type"] == "generic"] or lib
    epal = [p for p in lib if p["type"] == "epal"] or lib
    p_gen = rng.choice([0.5, 0.7, 0.85, 1.0]) if front else 0.7
    sign = rng.choice([-1, 1])
    messy = rng.choice([0.0, 0.0, 0.5, 1.0])
    stack_mat = Matrix.Translation(Vector(origin)) @ Matrix.Rotation(yaw, 4, "Z")
    lean = Vector((rng.gauss(0, 3 + 4 * messy), rng.gauss(0, 3 + 4 * messy)))
    pallets, objects = [], []
    z, p = 0.0, 0
    cur = None
    n_nested = 0
    ymin, ymax = 1e9, -1e9
    while p < n_pallets:
        def pick():
            nonlocal cur
            if cur is None or rng.random() < 0.6:  # runs of the same make are common
                cur = rng.choice(gen if rng.random() < p_gen else epal)
            return cur
        lower = pick()
        pair = [(lower, True, 0.0, z)]
        top = z + lower["h"]
        if p + 1 < n_pallets and not (messy and rng.random() < 0.04 * messy):
            upper = pick()
            s = nest_shift(lower, upper, rng, sign)
            if s is None:
                pair.append((upper, False, rng.uniform(-40, 40), top + 1.0))
                top = top + 1.0 + upper["h"]
            else:
                z0 = z + max(lower["top"] + lower["cross"], lower["h"] - upper["base"] - upper["bh"]) + 3.0
                pair.append((upper, False, s, z0))
                top = max(top, z0 + upper["h"])
                n_nested += 1
        elif p + 1 == n_pallets and rng.random() < 0.5:
            pair = [(lower, False, 0.0, z)]  # single top pallet lying face up
        for pal, flipped, dy, z0 in pair:
            jx = rng.gauss(0, 8 + 25 * messy) + lean.x * p
            jy = rng.gauss(0, 8 + 25 * messy) + lean.y * p
            rot = math.radians(rng.gauss(0, 0.6 + 2.0 * messy))
            local = Matrix.Translation(Vector((jx, jy + dy, z0)) * MM) @ Matrix.Rotation(rot, 4, "Z")
            if flipped:
                local = local @ Matrix.Translation(Vector((0, 0, pal["h"])) * MM) @ Matrix.Diagonal((1, 1, -1, 1))
            objs, blocks = add_v2_pallet(pal, stack_mat @ local, coll, f"s{stack_id}p{p}_", rng, ctx["v2_palette"])
            objects += objs
            pallets.append({"index": p, "flipped": flipped, "blocks": blocks, "style": pal["type"]})
            ymin = min(ymin, jy + dy - pal["W"] / 2)
            ymax = max(ymax, jy + dy + pal["W"] / 2)
            p += 1
        z = top
        if ctx["snow"] and rng.random() < (0.6 if p >= n_pallets else 0.08):
            w = rng.uniform(0.3, 0.9) * 800
            y0 = rng.uniform(-400, 400 - w)
            th = rng.uniform(15, 60) if p >= n_pallets else rng.uniform(4, 15)
            objects.append(add_box(f"snow{stack_id}_{p}", rng.uniform(-620, -300), rng.uniform(300, 620), y0, y0 + w,
                                   z, z + th, ctx["snow_mat"], stack_mat, coll))
    corners = [stack_mat @ (Vector((x, y, zz)) * MM) for x in (-600, 600) for y in (ymin, ymax) for zz in (0, z)]
    return {
        "stack_id": stack_id, "n_pallets": n_pallets, "single_top": n_pallets % 2 == 1,
        "origin": list(origin), "yaw": yaw, "height_mm": z, "shift_mm": 0.0, "n_nested_pairs": n_nested,
        "pallets": pallets, "messy": messy, "p_crude": p_gen, "corners": corners,
        "footprint": (stack_mat @ Matrix.Translation(Vector((-0.6, -0.4, 0))), 1200, ymax - ymin, z),
        "objects": objects, "styles": sorted({q["style"] for q in pallets}),
    }


def make_stack(rng, n_pallets, origin, yaw, ctx, coll, stack_id, front=True):
    if ctx.get("v2_lib"):
        return build_stack_v2(rng, n_pallets, origin, yaw, ctx, coll, stack_id, front)
    return build_stack(rng, n_pallets, origin, yaw, ctx, coll, stack_id, front)


def stack_corners_world(st):
    if "corners" in st:
        return st["corners"]
    M, L, W, H = st["footprint"]
    sgn = 1 if st["shift_mm"] > 0 else -1
    y0, y1 = (0, W) if sgn > 0 else (-(W - 800), 800)
    pts = []
    for x in (0, L):
        for y in (y0, y1):
            for z in (0, H):
                pts.append(M @ (Vector((x, y, z)) * MM))
    return pts


# ---------------------------------------------------------------- clutter
def add_clutter(rng, coll, ctx, centre, normal, row_dir, extent, front_stacks):
    """Loose pallets, boards, debris and plastic sheets on the ground around the front row.
    None of it is labelled."""
    mats = ctx["woods"]
    n_items = 0
    # loose pallets lying flat or leaning, in front of / beside the row
    for k in range(rng.choice([0, 0, 1, 1, 2, 3])):
        spec = PalletSpec("crude" if rng.random() < 0.6 else "eur", rng, 170)
        side = rng.choice([-1, 1])
        pos = centre + row_dir * side * (extent / 2 + rng.uniform(0.3, 1.5)) + normal * rng.uniform(-0.5, 1.8)
        yaw = rng.uniform(0, 2 * math.pi)
        M = Matrix.Translation(pos) @ Matrix.Rotation(yaw, 4, "Z")
        if rng.random() < 0.4:  # leaning / standing on edge
            M = M @ Matrix.Rotation(math.radians(rng.uniform(60, 85)), 4, "X")
        n_flat = rng.choice([1, 1, 2, 3])
        for j in range(n_flat):
            Mj = M @ Matrix.Translation(Vector((-0.6, -0.4, j * spec.h * MM)))
            if ctx.get("v2_lib"):
                pal = rng.choice(ctx["v2_lib"])
                add_v2_pallet(pal, M @ Matrix.Translation(Vector((0, 0, j * pal["h"] * MM))), coll, f"loose{k}_{j}_",
                              rng, ctx["v2_palette"])
            else:
                add_own_pallet(rng, spec, Mj, rng.choice(mats), None, coll, f"loose{k}_{j}_")
        n_items += 1
    # loose boards, some broken
    for k in range(rng.choice([0, 3, 6, 12])):
        L = rng.uniform(300, 1250)
        w = rng.uniform(70, 150)
        t = rng.uniform(15, 25)
        pos = centre + row_dir * rng.uniform(-extent, extent) + normal * rng.uniform(0.2, 3.0)
        M = (Matrix.Translation(pos) @ Matrix.Rotation(rng.uniform(0, 2 * math.pi), 4, "Z")
             @ Matrix.Rotation(math.radians(rng.choice([0, 0, rng.uniform(-25, 25)])), 4, "X"))
        add_box(f"board{k}", -L / 2, L / 2, -w / 2, w / 2, 0, t, rng.choice(mats), M, coll)
        n_items += 1
    # debris: small dark lumps, bricks
    for k in range(rng.choice([0, 4, 10])):
        s = rng.uniform(40, 250)
        pos = centre + row_dir * rng.uniform(-extent, extent) + normal * rng.uniform(0.1, 3.0)
        g = rng.uniform(0.05, 0.5)
        M = Matrix.Translation(pos) @ Matrix.Rotation(rng.uniform(0, 6.3), 4, "Z")
        add_box(f"debris{k}", -s / 2, s / 2, -s * 0.4, s * 0.4, 0, s * rng.uniform(0.2, 0.7),
                simple_material("deb", (g, g * 0.9, g * 0.8), 0.9), M, coll)
    # plastic sheet / tarp lying on the ground
    if rng.random() < 0.35:
        pos = centre + normal * rng.uniform(0.3, 2.5) + row_dir * rng.uniform(-extent / 2, extent / 2)
        add_tarp(rng, coll, pos, rng.uniform(1.0, 3.0), rng.uniform(0.8, 2.0), 0.0, drape=0.0)
    return n_items


TARP_COLOURS = [(0.05, 0.15, 0.55), (0.05, 0.25, 0.1), (0.6, 0.6, 0.62), (0.85, 0.85, 0.85), (0.1, 0.1, 0.1)]


def add_tarp(rng, coll, centre, sx, sy, z_top, drape=0.6, yaw=None):
    """A crumpled sheet: grid with random displacement; edges hang down by `drape` metres."""
    me = bpy.data.meshes.new("tarp")
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=16, y_segments=16, size=0.5)
    for v in bm.verts:
        x, y = v.co.x * 2, v.co.y * 2  # -1..1
        edge = max(abs(x), abs(y))
        v.co.x *= sx * (1 + 0.3 * drape)
        v.co.y *= sy * (1 + 0.3 * drape)
        v.co.z = rng.uniform(-0.03, 0.03) - (drape * max(0.0, edge - 0.6) / 0.4 if drape else 0.0)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new("tarp", me)
    coll.objects.link(ob)
    ob.location = (centre.x, centre.y, z_top + 0.01)
    ob.rotation_euler = (0, 0, rng.uniform(0, 6.3) if yaw is None else yaw)
    ob.data.materials.append(simple_material("tarp", rng.choice(TARP_COLOURS), rng.uniform(0.3, 0.7),
                                             noise_scale=rng.uniform(3, 10), noise_amt=0.25))
    for p in me.polygons:
        p.use_smooth = True
    return ob


# ---------------------------------------------------------------- labelling
def project(scene, cam, p):
    v = world_to_camera_view(scene, cam, p)
    W = scene.render.resolution_x
    H = scene.render.resolution_y
    return v.x * W, (1 - v.y) * H, v.z


def block_visibility(scene, cam, ob, depsgraph, grid=4):
    """Fraction of sample points on the camera-facing SIDE faces of ob (local x/y faces; top and bottom
    are always covered by boards) that the camera sees, and image bbox of the visible points."""
    cam_loc = cam.matrix_world.translation
    W = scene.render.resolution_x
    H = scene.render.resolution_y
    M = ob.matrix_world
    bb = [Vector(c) for c in ob.bound_box]
    lo = Vector((min(c[0] for c in bb), min(c[1] for c in bb), min(c[2] for c in bb)))
    hi = Vector((max(c[0] for c in bb), max(c[1] for c in bb), max(c[2] for c in bb)))
    mid, half = (lo + hi) / 2, (hi - lo) / 2

    def to_local(u):
        return Vector((mid[i] + 2 * u[i] * half[i] for i in range(3)))
    tot = vis = 0
    xs, ys = [], []
    N3 = M.to_3x3().inverted().transposed()
    for axis in (0, 1):
        for sgn in (-1, 1):
            n_local = Vector((0, 0, 0))
            n_local[axis] = sgn
            c = M @ to_local(n_local * 0.5)
            n = (N3 @ n_local).normalized()
            facing = n.dot((cam_loc - c).normalized())
            if facing <= 0.12:
                continue
            a1, a2 = [i for i in range(3) if i != axis]
            for i in range(grid):
                for j in range(grid):
                    pl = Vector((0, 0, 0))
                    pl[axis] = 0.5 * sgn
                    pl[a1] = -0.5 + (i + 0.5) / grid
                    pl[a2] = -0.5 + (j + 0.5) / grid
                    pw = M @ to_local(pl)
                    u, v, d = project(scene, cam, pw)
                    tot += 1
                    if d <= 0 or not (0 <= u < W and 0 <= v < H):
                        continue
                    direction = (pw - cam_loc)
                    dist = direction.length
                    hit, loc, nrm, idx, hob, _ = scene.ray_cast(depsgraph, cam_loc, direction.normalized(), distance=dist + 1e-3)
                    if hit and (hob.name == ob.name or (loc - pw).length < 2e-3):
                        vis += 1
                        xs.append(u)
                        ys.append(v)
    if tot == 0 or vis == 0:
        return 0.0, None
    return vis / tot, (min(xs), min(ys), max(xs), max(ys))


def bbox_of(scene, cam, pts):
    uv = [project(scene, cam, p) for p in pts]
    if any(d <= 0 for _, _, d in uv):
        return None
    xs = [u for u, _, _ in uv]
    ys = [v for _, v, _ in uv]
    return min(xs), min(ys), max(xs), max(ys)


def stack_pixel_visibility(scene, cam, depsgraph, box, names, nx=18, ny=26):
    """Cast camera rays through a grid inside the projected stack box; fraction that hits the stack and
    the bbox of those hits."""
    W, H = scene.render.resolution_x, scene.render.resolution_y
    frame = [cam.matrix_world @ v for v in cam.data.view_frame(scene=scene)]
    # view_frame: top-right, bottom-right, bottom-left, top-left
    tr, br, bl, tl = frame
    cam_loc = cam.matrix_world.translation
    x0, y0, x1, y1 = box
    hits = tot = 0
    xs, ys = [], []
    for i in range(nx):
        for j in range(ny):
            u = x0 + (i + 0.5) / nx * (x1 - x0)
            v = y0 + (j + 0.5) / ny * (y1 - y0)
            fu, fv = u / W, v / H
            top = tl.lerp(tr, fu)
            bot = bl.lerp(br, fu)
            p = top.lerp(bot, fv)
            d = (p - cam_loc).normalized()
            tot += 1
            hit, loc, nrm, idx, hob, _ = scene.ray_cast(depsgraph, cam_loc, d, distance=200)
            if hit and hob.name in names:
                hits += 1
                xs.append(u)
                ys.append(v)
    if not hits:
        return 0.0, None
    gx, gy = (x1 - x0) / nx, (y1 - y0) / ny
    return hits / tot, (max(x0, min(xs) - gx), max(y0, min(ys) - gy), min(x1, max(xs) + gx), min(y1, max(ys) + gy))


def label_scene(scene, cam, stacks, min_block_w=8, min_block_h=6, min_vis=0.3):
    depsgraph = bpy.context.evaluated_depsgraph_get()
    W = scene.render.resolution_x
    H = scene.render.resolution_y
    cam_loc = cam.matrix_world.translation
    out = []
    for st in stacks:
        pts = [ob.matrix_world @ Vector(c) for ob in st["objects"] if not ob.name.startswith("snow") for c in ob.bound_box]
        bb = bbox_of(scene, cam, pts)
        if bb is None:
            continue
        x0, y0, x1, y1 = bb
        area = (x1 - x0) * (y1 - y0)
        cx0, cy0, cx1, cy1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        if cx1 <= cx0 or cy1 <= cy0:
            continue
        in_frame = (cx1 - cx0) * (cy1 - cy0) / area
        names = {ob.name for ob in st["objects"]}
        pix_vis, vbox = stack_pixel_visibility(scene, cam, depsgraph, (cx0, cy0, cx1, cy1), names)
        M = st["footprint"][0]
        centre = M @ (Vector((600, 400, st["height_mm"] / 2)) * MM)
        view = (cam_loc - centre)
        view.z = 0
        view.normalize()
        ax = (M.to_3x3() @ Vector((1, 0, 0))).normalized()
        cosx = abs(view.dot(ax))  # 1 -> looking at the 800 end (face view: both blocks of a pair show)
        # projected width of the short (800) face vs the long (1200) face
        short_w = 800 * cosx
        long_w = 1200 * math.sqrt(max(0.0, 1 - cosx * cosx))
        short_share = short_w / max(1e-6, short_w + long_w)
        orientation = "face" if short_share >= 0.3 else "side"
        blocks = []
        for pal in st["pallets"]:
            for (ix, iy), ob in pal["blocks"].items():
                full = bbox_of(scene, cam, [ob.matrix_world @ Vector(c) for c in ob.bound_box])
                if full is None or full[2] < 0 or full[0] > W or full[3] < 0 or full[1] > H:
                    continue
                if (full[2] - full[0]) < min_block_w * 0.8 or (full[3] - full[1]) < min_block_h * 0.8:
                    continue
                frac, vb = block_visibility(scene, cam, ob, depsgraph)
                if vb is None or frac < min_vis:
                    continue
                gx = (full[2] - full[0]) / 8
                gy = (full[3] - full[1]) / 8
                b = (max(full[0], vb[0] - gx), max(full[1], vb[1] - gy), min(full[2], vb[2] + gx), min(full[3], vb[3] + gy))
                b = (max(0, b[0]), max(0, b[1]), min(W, b[2]), min(H, b[3]))
                if (b[2] - b[0]) < min_block_w or (b[3] - b[1]) < min_block_h:
                    continue
                blocks.append({"pallet": pal["index"], "ix": ix, "iy": iy, "box": [round(v, 1) for v in b],
                               "vis": round(frac, 2)})
        # one-edge subset (label design b): the corner column with the most visible blocks
        best = None
        for cx in (0, 2):
            for cy in (0, 2):
                col = [k for k, b in enumerate(blocks) if b["ix"] == cx and b["iy"] == cy]
                score = (len(col), sum(blocks[k]["vis"] for k in col))
                if best is None or score > best[0]:
                    best = (score, (cx, cy), col)
        n_vis_blocks = len(blocks)
        # a stack is labelled when it is visible enough: >= 12% of its box pixels hit it and either it
        # shows blocks or it is small/far (then it gets a box without blocks, as in the labelling rules)
        keep = pix_vis >= 0.12 and in_frame >= 0.3 and (n_vis_blocks >= 2 or (y1 - y0) < 0.25 * H)
        sbox = [round(v, 1) for v in (vbox if vbox else (cx0, cy0, cx1, cy1))]
        out.append({
            "stack_id": st["stack_id"], "n_pallets": st["n_pallets"], "single_top": st["single_top"],
            "orientation": orientation, "cos_face": round(cosx, 3), "short_share": round(short_share, 3),
            "box": sbox, "in_frame": round(in_frame, 3), "pix_vis": round(pix_vis, 3),
            "truncated": in_frame < 0.98, "keep": keep,
            "edge": list(best[1]), "edge_blocks": best[2], "blocks": blocks,
            "n_visible_blocks": n_vis_blocks, "n_visible_edge_blocks": len(best[2]),
            "styles": st["styles"], "messy": st["messy"], "height_mm": round(st["height_mm"]),
            "n_nested_pairs": st.get("n_nested_pairs"),
        })
    return out


# ---------------------------------------------------------------- scene generation
def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def setup_world(rng, scene, p_sun=0.55):
    world = bpy.data.worlds.new("w")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    bg = nt.nodes["Background"]
    sunny = rng.random() < p_sun
    if sunny:
        sky = nt.nodes.new("ShaderNodeTexSky")
        sky.sky_type = "NISHITA"
        sky.sun_elevation = math.radians(rng.uniform(6, 55))
        sky.sun_rotation = rng.uniform(0, 2 * math.pi)
        sky.sun_intensity = rng.uniform(0.3, 1.0)
        sky.air_density = rng.uniform(0.5, 2)
        sky.dust_density = rng.uniform(0.5, 4)
        nt.links.new(sky.outputs[0], bg.inputs[0])
        bg.inputs[1].default_value = rng.uniform(0.08, 0.35)  # low sky fill = deep shadows
        sun_elev, sun_rot = sky.sun_elevation, sky.sun_rotation
    else:
        g = rng.uniform(0.6, 0.9)
        bg.inputs[0].default_value = (g, g, g * rng.uniform(1.0, 1.1), 1)
        bg.inputs[1].default_value = rng.uniform(0.5, 1.4)
    if sunny:
        sd = bpy.data.lights.new("sun", "SUN")
        sd.energy = rng.uniform(1.2, 3.5)
        sd.angle = math.radians(rng.uniform(0.5, 3))
        so = bpy.data.objects.new("sun", sd)
        scene.collection.objects.link(so)
        so.rotation_euler = Euler((math.pi / 2 - sun_elev, 0, sun_rot + math.pi / 2), "XYZ")
    return {"sunny": sunny}


def add_ground(rng, scene, coll, kind):
    me = bpy.data.meshes.new("ground")
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=60)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new("ground", me)
    coll.objects.link(ob)
    if kind == "snow":
        m = simple_material("g", (0.7, 0.72, 0.76), 0.6, noise_scale=rng.uniform(1, 8), noise_amt=0.15)
    elif kind == "asphalt":
        g = rng.uniform(0.08, 0.2)
        m = simple_material("g", (g, g, g * 1.05), 0.9, noise_scale=rng.uniform(5, 40), noise_amt=0.4)
    elif kind == "sand":
        m = simple_material("g", (0.6, 0.5, 0.38), 0.95, noise_scale=rng.uniform(2, 20), noise_amt=0.3)
    else:
        m = simple_material("g", (rng.uniform(0.2, 0.35), rng.uniform(0.17, 0.27), rng.uniform(0.12, 0.18)), 0.95,
                            noise_scale=rng.uniform(1, 15), noise_amt=0.5)
    ob.data.materials.append(m)


def add_backdrop(rng, coll, cam_pos, target, bg_imgs):
    """Photo billboard far behind the scene (trees, fences, yards) for clutter."""
    if not bg_imgs or rng.random() < 0.15:
        return
    d = (target - cam_pos)
    d.z = 0
    d.normalize()
    dist = rng.uniform(10, 22)
    centre = target + d * dist
    me = bpy.data.meshes.new("bd")
    w, h = rng.uniform(25, 45), rng.uniform(10, 18)
    verts = [(-w / 2, 0, 0), (w / 2, 0, 0), (w / 2, 0, h), (-w / 2, 0, h)]
    me.from_pydata(verts, [], [(0, 1, 2, 3)])
    uv = me.uv_layers.new()
    for i, (u, v) in enumerate([(0, 0), (1, 0), (1, 1), (0, 1)]):
        uv.data[i].uv = (u, v)
    ob = bpy.data.objects.new("bd", me)
    coll.objects.link(ob)
    ob.location = (centre.x, centre.y, -0.5)
    ob.rotation_euler = (0, 0, math.atan2(d.y, d.x) - math.pi / 2)
    ob.data.materials.append(simple_material("bdm", (1, 1, 1), img=rng.choice(bg_imgs), img_scale=rng.uniform(0.4, 1.0)))


def add_truck(rng, coll, origin, yaw, width=2.45, height=2.6, depth=7.0):
    """Box-truck body: floor at ~1.1 m, dark interior, open towards -y (local)."""
    M = Matrix.Translation(Vector(origin)) @ Matrix.Rotation(yaw, 4, "Z")
    g = rng.uniform(0.05, 0.3)
    inner = simple_material("truck_in", (g * 1.0, g * 0.8, g * 0.6), 0.9, noise_scale=3, noise_amt=0.3)
    outer = simple_material("truck_out", (rng.uniform(.4, .8),) * 3, 0.5, noise_scale=2, noise_amt=0.2)
    fl = rng.uniform(1.0, 1.25)
    t = 0.05
    specs = [
        ((-width / 2 - t, width / 2 + t), (0, depth), (fl - 0.25, fl), outer),  # floor slab
        ((-width / 2 - t, -width / 2), (0, depth), (fl, fl + height), inner),   # left wall
        ((width / 2, width / 2 + t), (0, depth), (fl, fl + height), inner),     # right wall
        ((-width / 2 - t, width / 2 + t), (0, depth), (fl + height, fl + height + t), inner),  # roof
        ((-width / 2, width / 2), (depth, depth + t), (fl, fl + height), inner),  # front wall
        ((-width / 2 - t, width / 2 + t), (-0.02, 0.02), (fl - 0.45, fl - 0.15), outer),  # bumper
        ((-width / 2 - t, -width / 2 + 0.05), (-0.06, 0.0), (fl, fl + height), outer),  # door frame
        ((width / 2 - 0.05, width / 2 + t), (-0.06, 0.0), (fl, fl + height), outer),
        ((-width / 2 - t, width / 2 + t), (-0.06, 0.0), (fl + height - 0.12, fl + height + t), outer),
    ]
    for (x0, x1), (y0, y1), (z0, z1), m in specs:
        add_box("truck", x0 / MM, x1 / MM, y0 / MM, y1 / MM, z0 / MM, z1 / MM, m, M, coll)
    for sx in (-1, 1):
        ang = rng.uniform(1.2, 1.65) * sx
        D = M @ Matrix.Translation(Vector((sx * width / 2, 0, 0))) @ Matrix.Rotation(-ang, 4, "Z")
        x0, x1 = (0, sx * width / 2) if sx > 0 else (sx * width / 2, 0)
        add_box("door", x0 / MM, x1 / MM, -0.04 / MM, 0, fl / MM, (fl + height) / MM, outer, D, coll)
    return M, fl


def make_scene(rng, idx, args, wood_imgs, bg_imgs):
    clear_scene()
    scene = bpy.context.scene
    coll = scene.collection
    kind = rng.choices(["single", "corner", "row", "yard", "truck"], weights=[2, 3, 3, 3, 2])[0]
    if args.kind:
        kind = args.kind
    ground = rng.choice(["dirt", "dirt", "snow", "snow", "asphalt", "sand"])
    light = setup_world(rng, scene, p_sun=0.3 if ground == "snow" else 0.55)
    if kind != "truck" or rng.random() < 0.9:
        add_ground(rng, scene, coll, "asphalt" if kind == "truck" and rng.random() < 0.6 else ground)
    snow = ground == "snow" and kind != "truck"
    # wood materials for this scene: a mix of fresh, brown, grey and dark tones
    tones = []
    for k in range(rng.randint(3, 5)):
        fam = rng.choices(["fresh", "brown", "grey", "dark"], weights=[3, 4, 3, 1])[0]
        tones.append(rng.choice(WOOD_TONES[fam]))
    ctx = {
        "woods": [wood_material(f"wood{k}", t, wood_imgs, rng) for k, t in enumerate(tones)],
        "paint": simple_material("paint", rng.choice([(0.1, 0.5, 0.15), (0.7, 0.1, 0.1), (0.1, 0.2, 0.6)]), 0.7),
        "snow_mat": simple_material("snow", (0.72, 0.74, 0.78), 0.7, noise_scale=20, noise_amt=0.08),
        "snow": snow, "asset_lib": None, "p_asset": 0.0, "v2_lib": None,
        # most real pallets are NOT EPAL: crude pallets dominate
        "p_crude": rng.choice([0.3, 0.6, 0.8, 1.0]),
    }
    if args.pallet_source == "v2":
        ctx["v2_lib"], ctx["v2_palette"] = build_v2_library(rng, n=args.asset_lib_size, snow=snow)
    if args.pallet_source in ("asset", "mix"):
        ctx["asset_lib"] = build_asset_library(rng, n=args.asset_lib_size, snow=snow)
        ctx["p_asset"] = 1.0 if args.pallet_source == "asset" else 0.6
    if args.pallet_source == "asset":
        ctx["p_crude"] = 0.0

    def count():
        r = rng.random()
        if r < 0.45:
            return 20
        if r < 0.65:
            return 25
        if r < 0.82:
            return rng.randint(8, 14)
        return rng.randint(4, 28)

    stacks, front = [], []
    sid = 0
    n_back = 0
    if kind == "truck":
        tyaw = rng.uniform(-0.1, 0.1)
        TM, fl = add_truck(rng, coll, (0, 0, 0), tyaw)
        for k, cx in enumerate((-0.62, 0.62)):
            n = rng.choice([25, 25, 24, 26, 20, 22, 23])
            side = rng.random() < 0.5  # True: the 1200 face looks out of the truck (side view)
            yaw = tyaw + (0 if side else math.pi / 2) + rng.gauss(0, 0.02)
            o = TM @ Vector((cx + rng.uniform(-0.04, 0.04), (0.5 if side else 0.6) + rng.uniform(0.03, 0.3), fl))
            st = make_stack(rng, n, o, yaw, ctx, coll, sid)
            stacks.append(st)
            front.append(st)
            sid += 1
        target = TM @ Vector((0, 0.3, fl + rng.uniform(0.9, 1.4)))
        az = rng.uniform(-0.35, 0.35)
        cam_dir = Matrix.Rotation(tyaw + az, 3, "Z") @ Vector((0, 1, 0))
        cam_h = rng.uniform(1.3, 1.9)
        fill = rng.uniform(0.45, 0.9)
        n_clutter = 0
    else:
        n_front = 1 if kind in ("single", "corner") else rng.randint(2, 4)
        if kind == "yard" and rng.random() < 0.3:
            n_front = rng.randint(1, 2)
        base_yaw = rng.uniform(0, 2 * math.pi)
        side_face = rng.random() < 0.5  # which face points along the row front
        gap = rng.uniform(0.02, 0.5)
        pos = 0.0
        row_dir = Vector((math.cos(base_yaw), math.sin(base_yaw), 0))
        normal = Vector((-math.sin(base_yaw), math.cos(base_yaw), 0))  # row front direction (towards camera)
        for k in range(n_front):
            n = count() if k == 0 or rng.random() < 0.35 else front[0]["n_pallets"]
            yaw = base_yaw + (0 if side_face else math.pi / 2) + rng.gauss(0, 0.04)
            o = row_dir * pos + normal * rng.gauss(0, 0.08) + Vector((rng.gauss(0, 0.04), rng.gauss(0, 0.04), 0))
            st = make_stack(rng, n, o, yaw, ctx, coll, sid)
            stacks.append(st)
            front.append(st)
            sid += 1
            pos += (1.25 if side_face or args.pallet_source == "v2" else 1.05) + gap
        cs = [stack_corners_world(s) for s in front]
        allp = [p for c in cs for p in c]
        cen = sum(allp, Vector()) / len(allp)
        cen.z = 0
        depth = 1.0 if side_face else 1.2
        extent = pos
        # back row: BEHIND the front row (away from the camera), often close behind it
        if kind == "yard" or rng.random() < 0.25:
            n_back = rng.randint(1, 5)
            bgap = rng.uniform(0.1, 1.5)
            for k in range(n_back):
                along = rng.uniform(-extent / 2 - 1.5, extent / 2 + 1.5)
                o = cen - normal * (depth + bgap + rng.uniform(0, 0.3)) + row_dir * along
                bst = make_stack(rng, rng.randint(8, 26), o, base_yaw + rng.choice([0, math.pi / 2]) + rng.gauss(0, 0.05),
                                  ctx, coll, 100 + k, front=False)
                stacks.append(bst)
                if rng.random() < 0.3:  # tarp on a back stack
                    add_tarp(rng, coll, o, 1.4, 1.1, bst["height_mm"] * MM, drape=rng.uniform(0.2, 0.8))
        n_clutter = add_clutter(rng, coll, ctx, cen, normal, row_dir, extent, front) if (kind == "yard" or rng.random() < 0.5) else 0
        if kind == "single":
            az = rng.uniform(-0.35, 0.35)
        elif kind == "corner":
            az = rng.choice([-1, 1]) * rng.uniform(0.45, 1.0)
        else:
            az = rng.choice([-1, 1]) * rng.uniform(0.2, 1.1)
        cam_dir = Matrix.Rotation(az, 3, "Z") @ (-normal)
        target = cen.copy()
        target.z = rng.uniform(0.3, 0.65) * max(s["height_mm"] for s in front) * MM
        cam_h = rng.uniform(0.9, 1.85)
        fill = rng.uniform(0.6, 1.15) if kind in ("single", "corner") else rng.uniform(0.55, 1.05)
        if max(s["height_mm"] for s in front) < 1300:  # low stacks: not photographed from up close
            fill = rng.uniform(0.35, 0.7)
    # camera: phone main camera (about 26 mm equivalent; sometimes 2x), distance solved for the framing
    W, H = args.res
    scene.render.resolution_x, scene.render.resolution_y = W, H
    cam_data = bpy.data.cameras.new("cam")
    cam_data.sensor_fit = "VERTICAL"
    cam_data.sensor_height = 36
    cam_data.lens = rng.uniform(24, 29) if rng.random() < 0.85 else rng.uniform(45, 55)
    cam = bpy.data.objects.new("cam", cam_data)
    coll.objects.link(cam)
    scene.camera = cam
    front_pts = [p for s in front for p in stack_corners_world(s)]
    d = args.cam_dist or 5.0
    if args.cam_h:
        cam_h = args.cam_h
        cam_data.lens = 26.0

    def place(dist):
        p = target - cam_dir * dist
        p.z = cam_h
        cam.location = p
        cam.rotation_euler = (target - p).to_track_quat("-Z", "Y").to_euler()
        bpy.context.view_layer.update()
        return p
    for _ in range(0 if args.cam_dist else 7):
        place(d)
        bb = bbox_of(scene, cam, front_pts)
        if bb is None:
            d *= 1.5
            continue
        ext = max((bb[2] - bb[0]) / W, (bb[3] - bb[1]) / H)
        d = min(max(d * ext / fill, 1.3), 25)
    pos = place(d)
    cam.rotation_euler.y += rng.gauss(0, 0.025)
    cam_data.shift_x = rng.uniform(-0.1, 0.1)
    cam_data.shift_y = rng.uniform(-0.1, 0.08)
    bpy.context.view_layer.update()
    add_backdrop(rng, coll, pos, target, bg_imgs)
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = args.samples
    # the Ubuntu Blender build has no OpenImageDenoise: no denoiser, adaptive sampling on; the residual
    # noise is smoothed in postprocess.py and looks like phone sensor noise anyway
    scene.cycles.use_denoising = False
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.05
    scene.cycles.sample_clamp_indirect = 3.0
    scene.cycles.max_bounces = 3
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 1
    scene.cycles.transparent_max_bounces = 2
    scene.render.film_transparent = False
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = (rng.uniform(-1.0, 0.0) - (0.3 if light["sunny"] else 0.0)
                                    - (0.6 if ground == "snow" else 0.0))
    scene.render.image_settings.file_format = "PNG"
    bpy.context.view_layer.update()
    import time as _t
    t_l = _t.time()
    labels = label_scene(scene, cam, front)
    t_l = _t.time() - t_l
    kept = [s for s in labels if s["keep"]]
    meta = {"kind": kind, "pallet_source": args.pallet_source, "ground": ground, "light": light,
            "lens_mm": round(cam_data.lens, 1), "cam_dist_m": round(d, 2), "cam_h_m": round(cam_h, 2),
            "res": [W, H], "stacks": labels, "total_front_row": sum(s["n_pallets"] for s in kept),
            "n_back_stacks": len(stacks) - len(front), "n_clutter": n_clutter, "label_s": round(t_l, 2)}
    return scene, meta


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--assets", default="")
    ap.add_argument("--res", default="960x1280")
    ap.add_argument("--samples", type=int, default=10)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--pallet-source", choices=["v2", "own", "asset", "mix"], default="v2",
                    help="v2 = assets/pallet_v2.py, ~70%% generic / 30%% EPAL (default); own = procedural box "
                         "pallets of this file (EPAL + crude); asset = assets/eur_pallet.py (v1) EPAL only; "
                         "mix = v1 EPAL, own EPAL and own crude pallets mixed (the r1 render set)")
    ap.add_argument("--asset-lib-size", type=int, default=0, help="pallets built per scene (default v2: 14, v1: 4)")
    ap.add_argument("--cam-dist", type=float, default=0.0, help="preview: fixed camera distance (m)")
    ap.add_argument("--cam-h", type=float, default=0.0, help="preview: fixed camera height (m)")
    ap.add_argument("--kind", default="", help="force a scene kind (single/corner/row/yard/truck)")
    ap.add_argument("--no-render", action="store_true", help="labels/meta only (for checking scene logic)")
    args = ap.parse_args(argv)
    args.res = tuple(int(v) for v in args.res.split("x"))
    if not args.asset_lib_size:
        args.asset_lib_size = 14 if args.pallet_source == "v2" else 4
    wood_imgs, bg_imgs = [], []
    if args.assets:
        for sub, lst in (("wood", wood_imgs), ("bg", bg_imgs)):
            d = os.path.join(args.assets, sub)
            if os.path.isdir(d):
                lst += [os.path.join(d, f) for f in sorted(os.listdir(d)) if f.lower().endswith((".jpg", ".png"))]
    for sub in ("raw", "meta"):
        os.makedirs(os.path.join(args.out, sub), exist_ok=True)
    import time
    for i in range(args.start, args.start + args.n):
        t0 = time.time()
        rng = random.Random(args.seed * 1000003 + i)
        scene, meta = make_scene(rng, i, args, wood_imgs, bg_imgs)
        if args.threads:
            scene.render.threads_mode = "FIXED"
            scene.render.threads = args.threads
        name = f"stack{i:05d}_01"
        if not any(s["keep"] for s in meta["stacks"]):
            print(f"[synth] {name}: no visible front-row stack, skipped")
            continue
        scene.render.filepath = os.path.join(args.out, "raw", name + ".png")
        t1 = time.time()
        if not args.no_render:
            bpy.ops.render.render(write_still=True)
        meta["render_only_s"] = round(time.time() - t1, 2)
        meta["render_s"] = round(time.time() - t0, 2)
        meta["name"] = name
        with open(os.path.join(args.out, "meta", name + ".json"), "w") as f:
            json.dump(meta, f, indent=1)
        print(f"[synth] {name} kind={meta['kind']} total={meta['total_front_row']} label={meta['label_s']}s "
              f"t={meta['render_s']}s")


if __name__ == "__main__":
    main()
