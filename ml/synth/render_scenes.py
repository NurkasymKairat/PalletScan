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


def build_v2_library(rng, n=14, snow=False, p_generic=0.7, version="v2"):
    """Build n pallets with assets/pallet_v2.py (or pallet_v3.py, version='v3') at low detail and bake them to
    plain meshes that keep the per-object colour/alpha (wear) and the mesh attributes the shared wood
    material reads. v3: about half the library is 1200x1000 (`generic_1000`), the rest 1200x800 (generic
    pallets forced to 800 wide by re-seeding, EPAL); wet / two_tone wood, mud, broken boards and rotated
    blocks at modest rates."""
    if ASSET_DIR not in sys.path:
        sys.path.insert(0, ASSET_DIR)
    if version == "v3":
        import pallet_v3 as E
    else:
        import pallet_v2 as E
    lib = []
    for k in range(n):
        ptype = "generic" if rng.random() < p_generic else "epal"
        variants, vw = ["fresh", "brown", "gray", "black", "mixed"], [3, 4, 2, 0.5, 4]
        dl = [("missing_board", 0.06), ("missing_block", 0.04), ("chip", 0.4), ("crack", 0.3), ("skew", 0.06)]
        kw = {}
        if version == "v3":
            ptype = "generic_1000" if k % 2 == 0 else ptype
            variants, vw = variants + ["wet", "two_tone"], vw + [1.2, 1.5]
            # rotated_block: built into ~15% of the library, but build_stack_v2 lets only a share of the
            # stacks (--rot-block-stacks) use those pallets; otherwise nearly every stack had one
            dl += [("broken_board", 0.15), ("rotated_block", 0.15)]
            if rng.random() < 0.3:
                kw["pressed_ratio"] = rng.random()
        # real yard wood is mostly light honey/brown; grey and black boards are a minority
        variant = rng.choices(variants, weights=vw)[0]
        defects = {}
        for key, pr in dl:
            if rng.random() < pr:
                defects[key] = True
        seed = rng.randrange(1 << 30)
        if version == "v3" and ptype == "generic":  # keep the 800 class 800 wide (generic is 800 or 1000)
            while E.layout(seed, ptype)[0] != 800:
                seed = rng.randrange(1 << 30)
        root = E.build_pallet(variant, defects, seed, pallet_type=ptype, detail="low", **kw)
        layers = dict(epal=ptype == "epal" and rng.random() < 0.85, paint=rng.random() < 0.2,
                      snow=snow and rng.random() < 0.7, dirt=True)
        if version == "v3":
            layers["mud"] = rng.random() < 0.25
        E.set_layers(**layers)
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
        info.update({"W": W, "h": h, "type": ptype, "parts": parts, "variant": variant,
                     "defects": sorted(defects)})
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
                pw = {"fresh": 4, "brown": 4, "gray": 2, "black": 0.5, "wet": 0.8}
                base = palette[rng.choices(keys, weights=[pw.get(k, 1) for k in keys])[0]]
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


def stack_layout(rng, n, mode=""):
    """Layers of a stack, bottom to top: 'S' = single pallet, 'P' = nested pair.

    Real stacks (DECISIONS.md entry 17): a yard stack of 20 = S + 9 P + S, a truck stack of 25 = 12 P + S.
    Third run: per stack a random choice among single+pairs+single, pairs+single on top and pure pairs,
    restricted by the parity of n (an odd stack cannot be pure pairs). mode 'pairs' = the second run
    (pure pairs from the ground, odd stacks with a single on top)."""
    if n <= 1:
        return "S" * n, "S" * n
    if mode == "pairs":
        name = "P" if n % 2 == 0 else "PS"
    elif n % 2 == 0:
        name = rng.choices(["SPS", "P"], weights=[0.65, 0.35])[0]
    else:
        name = rng.choices(["PS", "SP"], weights=[0.75, 0.25])[0]
    k = (n - name.count("S")) // 2
    layers = ("S" if name.startswith("S") else "") + "P" * k + ("S" if name.endswith("S") and name != "S" else "")
    assert sum(2 if c == "P" else 1 for c in layers) == n, (n, name, layers)
    return name, layers


def build_stack_v2(rng, n_pallets, origin, yaw, ctx, coll, stack_id, front=True, sign=None, untidy=None,
                   wide=None):
    """One stack of v2 pallets. Layout per stack_layout(); `untidy` (None = random) shifts/rotates the top
    1-2 pallets and sometimes lays the last pallet crooked on top (not nested)."""
    lib = ctx["v2_lib"]
    size = None
    if ctx.get("one_size"):  # v3: a stack is made of ONE pallet size (all 1200x800 or all 1200x1000)
        if wide is None:
            wide = rng.random() < ctx.get("p_wide", 0.5)
        size = 1000 if wide else 800
        lib = [p for p in lib if (p["W"] > 900) == wide] or lib
    rot_first = None
    if ctx.get("one_size"):  # v3: only some stacks contain a pallet with a rotated block
        rot = [p for p in lib if "rotated_block" in p.get("defects", [])]
        if rot and rng.random() < ctx.get("p_rot_stack", 1.0):
            rot_first = rng.choice(rot)
        else:
            lib = [p for p in lib if "rotated_block" not in p.get("defects", [])] or lib
    gen = [p for p in lib if p["type"] != "epal"] or lib
    epal = [p for p in lib if p["type"] == "epal"] or lib
    p_gen = rng.choice([0.5, 0.7, 0.85, 1.0]) if front else 0.7
    sign = sign or rng.choice([-1, 1])
    messy = rng.choice([0.0, 0.0, 0.5, 1.0])
    stack_mat = Matrix.Translation(Vector(origin)) @ Matrix.Rotation(yaw, 4, "Z")
    lean = Vector((rng.gauss(0, 3 + 4 * messy), rng.gauss(0, 3 + 4 * messy)))
    layout_name, layers = stack_layout(rng, n_pallets, ctx.get("layout_mode", ""))
    if untidy is None:
        p_untidy = ctx.get("p_untidy", 0.0)
        if n_pallets not in (20, 25):
            p_untidy = min(1.0, p_untidy * 2)
        untidy = rng.random() < p_untidy
    crooked = untidy and n_pallets >= 3 and rng.random() < 0.3
    if crooked and layers.endswith("P"):  # the last pallet comes off its pair and lies crooked on top
        layers = layers[:-1] + "UC"
    elif crooked:
        layers = layers[:-1] + "C"
    n_untidy = rng.choice([1, 2]) if untidy else 0
    pallets, objects = [], []
    z, p = 0.0, 0
    cur = None
    n_nested = 0
    ymin, ymax = 1e9, -1e9
    base_local = None  # (jx, jy + dy, rot, W) of the bottom pallet: snow heaps are built around it
    base_block_z = None  # z range (mm) of the bottom pallet's blocks

    def pick():
        nonlocal cur, rot_first
        if rot_first is not None:  # this stack contains a rotated-block pallet: start the first run with it
            cur, rot_first = rot_first, None
            return cur
        if cur is None or rng.random() < 0.6:  # runs of the same make are common
            cur = rng.choice(gen if rng.random() < p_gen else epal)
        return cur
    for li, lay in enumerate(layers):
        lower = pick()
        top_layer = li == len(layers) - 1
        if lay == "P":
            pair = [(lower, True, 0.0, z, 0.0)]
            top = z + lower["h"]
            if messy and rng.random() < 0.04 * messy:  # upper pallet lying flat, not nested
                upper = pick()
                pair.append((upper, rng.random() < 0.5, rng.uniform(-60, 60), top + 1.0, 0.0))
                top = top + 1.0 + upper["h"]
            else:
                upper = pick()
                s = nest_shift(lower, upper, rng, sign)
                if s is None:
                    pair.append((upper, False, rng.uniform(-40, 40), top + 1.0, 0.0))
                    top = top + 1.0 + upper["h"]
                else:
                    z0 = z + max(lower["top"] + lower["cross"], lower["h"] - upper["base"] - upper["bh"]) + 3.0
                    pair.append((upper, False, s, z0, 0.0))
                    top = max(top, z0 + upper["h"])
                    n_nested += 1
        elif lay == "U":  # lower pallet of a pair whose partner lies crooked on top
            pair = [(lower, True, 0.0, z, 0.0)]
            top = z + lower["h"]
        elif lay == "C":  # crooked pallet on top: tilted a few degrees, turned 10-40 degrees
            tilt = math.radians(rng.uniform(2, 7)) * rng.choice([-1, 1])
            raise_mm = lower["W"] / 2 * abs(math.sin(tilt)) + 2.0
            pair = [(lower, rng.random() < 0.5, rng.uniform(-150, 150), z + raise_mm, tilt)]
            top = z + raise_mm + lower["h"]
        else:  # single: bottom one face up (mostly), top one either way
            flipped = rng.random() < (0.2 if li == 0 else 0.5)
            pair = [(lower, flipped, rng.uniform(-30, 30) + (sign * rng.uniform(0, 90) if li else 0.0), z, 0.0)]
            top = z + lower["h"]
        for pal, flipped, dy, z0, tilt in pair:
            jx = rng.gauss(0, 8 + 25 * messy) + lean.x * p
            jy = rng.gauss(0, 8 + 25 * messy) + lean.y * p
            rot = math.radians(rng.gauss(0, 0.6 + 2.0 * messy))
            if p >= n_pallets - n_untidy:  # untidy top: shifted a few cm and turned a few degrees
                jx += rng.choice([-1, 1]) * rng.uniform(20, 110)
                jy += rng.choice([-1, 1]) * rng.uniform(10, 70)
                rot += math.radians(rng.choice([-1, 1]) * rng.uniform(1.5, 7))
            if tilt:
                rot += math.radians(rng.choice([-1, 1]) * rng.uniform(10, 40))
            local = Matrix.Translation(Vector((jx, jy + dy, z0)) * MM) @ Matrix.Rotation(rot, 4, "Z")
            if tilt:
                local = local @ Matrix.Rotation(tilt, 4, "X")
            if p == 0:
                base_local = (jx, jy + dy, rot, pal["W"])
                zb = pal["top"] + pal["cross"] if flipped else pal["base"]
                base_block_z = (z0 + zb, z0 + zb + pal["bh"])
            if flipped:
                local = local @ Matrix.Translation(Vector((0, 0, pal["h"])) * MM) @ Matrix.Diagonal((1, 1, -1, 1))
            objs, blocks = add_v2_pallet(pal, stack_mat @ local, coll, f"s{stack_id}p{p}_", rng, ctx["v2_palette"])
            objects += objs
            pallets.append({"index": p, "flipped": flipped, "blocks": blocks, "style": pal["type"], "layer": li,
                            "variant": pal.get("variant"), "defects": pal.get("defects", [])})
            ext = pal["W"] / 2 + (250 if tilt else 0)
            ymin = min(ymin, jy + dy - ext)
            ymax = max(ymax, jy + dy + ext)
            p += 1
        z = top
        last = p >= n_pallets
        if ctx["snow"] and rng.random() < (0.6 if last else 0.08):
            w = rng.uniform(0.3, 0.9) * 800
            y0 = rng.uniform(-400, 400 - w)
            th = rng.uniform(15, 60) if last else rng.uniform(4, 15)
            objects.append(add_box(f"snow{stack_id}_{p}", rng.uniform(-620, -300), rng.uniform(300, 620), y0, y0 + w,
                                   z, z + th, ctx["snow_mat"], stack_mat, coll))
    assert p == n_pallets, (p, n_pallets, layers)
    corners = [stack_mat @ (Vector((x, y, zz)) * MM) for x in (-600, 600) for y in (ymin, ymax) for zz in (0, z)]
    return {
        "stack_id": stack_id, "n_pallets": n_pallets, "single_top": layers[-1] in "SC",
        "layout": layout_name, "layers": layers, "untidy": bool(untidy), "crooked": bool(crooked),
        "pallet_size": size, "variants": sorted({q.get("variant", "") for q in pallets}),
        "defects": sorted({d for q in pallets for d in q.get("defects", [])}),
        "origin": list(origin), "yaw": yaw, "height_mm": z, "shift_mm": 0.0, "n_nested_pairs": n_nested,
        "pallets": pallets, "messy": messy, "p_crude": p_gen, "corners": corners, "role": "front",
        "footprint": (stack_mat @ Matrix.Translation(Vector((-0.6, -0.4, 0))), 1200, ymax - ymin, z),
        "objects": objects, "styles": sorted({q["style"] for q in pallets}),
        "stack_mat": stack_mat, "base_local": base_local, "base_block_z": base_block_z,
    }


def add_snow_heap(rng, st, coll, mat, level_mm, max_burial=0.7, margin=0.6, n=44):
    """Snow heaped against the base of a stack (fourth run, base 'snow'). The ground snow surface is at
    `level_mm`; around the bottom pallet the surface rises by 0-50 mm per side and falls off over 0.1-0.35 m.
    The heap never covers more than `max_burial` of the bottom pallet's block height, so the top of the
    lowest edge block stays visible (it must still be labelled). Inside the footprint the snow lies at the
    ground level (between the blocks). Named 'snow*': label_scene treats it as a soft occluder."""
    if st.get("base_local") is None:
        return None
    jx, jy, rot, W = st["base_local"]
    zb0, zb1 = st["base_block_z"]
    cap = zb0 + max_burial * (zb1 - zb0)  # highest snow surface allowed against the base
    level = min(level_mm, cap - 8)
    amp = [max(0.0, min(rng.choice([0, 15, 25, 40, 50]), cap - level)) for _ in range(4)]  # -x, +x, -y, +y
    r = rng.uniform(100, 350)
    hx, hy = 600.0, W / 2
    ex, ey = hx + margin * 1000, hy + margin * 1000
    me = bpy.data.meshes.new("snowheap")
    bm = bmesh.new()
    vs = {}
    ph = [rng.uniform(0, 6.3) for _ in range(4)]
    for i in range(n + 1):
        for j in range(n + 1):
            x = -ex + 2 * ex * i / n
            y = -ey + 2 * ey * j / n
            dx, dy = abs(x) - hx, abs(y) - hy
            if dx <= 0 and dy <= 0:
                z = level
            else:
                d = math.hypot(max(dx, 0), max(dy, 0))
                a = max(amp[0 if x < 0 else 1] if dx > 0 else 0, amp[2 if y < 0 else 3] if dy > 0 else 0)
                if dx > 0 and dy > 0:
                    a = min(amp[0 if x < 0 else 1], amp[2 if y < 0 else 3])
                wob = 1 + 0.25 * math.sin(x / 140 + ph[0]) * math.sin(y / 170 + ph[1])
                z = level + a * wob * math.exp(-(d / r) ** 2) + 3 * math.sin(x / 60 + ph[2]) * math.sin(y / 45 + ph[3])
            if i in (0, n) or j in (0, n):
                z = level - 3  # border sinks under the ground snow plane
            vs[(i, j)] = bm.verts.new((x * MM, y * MM, z * MM))
    for i in range(n):
        for j in range(n):
            bm.faces.new((vs[(i, j)], vs[(i + 1, j)], vs[(i + 1, j + 1)], vs[(i, j + 1)]))
    bm.to_mesh(me)
    bm.free()
    for f in me.polygons:
        f.use_smooth = True
    ob = bpy.data.objects.new(f"snowheap{st['stack_id']}", me)
    coll.objects.link(ob)
    ob.data.materials.append(mat)
    ob.matrix_world = st["stack_mat"] @ Matrix.Translation(Vector((jx, jy, 0)) * MM) @ Matrix.Rotation(rot, 4, "Z")
    return {"level_mm": round(level), "heap_mm": [round(a) for a in amp], "block_z_mm": [round(zb0), round(zb1)]}


def add_shadow_caster(rng, coll, target, sun_dir_xy, dist, sun_elev, z_shadow):
    """Low wall of uneven boxes (sheds, stacks, vehicles) far behind the photographer, between the low sun
    and the stacks: its shadow covers the bottom `z_shadow` metres of the stacks (fourth run, base 'shadow').
    It stands behind the camera, so it is never in view and never between the camera and a stack."""
    u = Vector((sun_dir_xy.x, sun_dir_xy.y, 0)).normalized()
    side = Vector((-u.y, u.x, 0))
    yaw = math.atan2(u.y, u.x) - math.pi / 2
    m = simple_material("caster", (0.3, 0.3, 0.3), 0.9)
    x = -12.0
    while x < 12.0:
        w = rng.uniform(1.0, 4.0)
        dd = dist + rng.uniform(-0.3, 0.6)
        h = max(0.2, z_shadow + rng.uniform(-0.12, 0.2) + dd * math.tan(sun_elev))
        c = target + u * dd + side * (x + w / 2)
        ob = add_box("caster", -w / 2 * 1000, w / 2 * 1000, -150, 150, 0, h * 1000, m,
                     Matrix.Translation(Vector((c.x, c.y, 0))) @ Matrix.Rotation(yaw, 4, "Z"), coll)
        ob.visible_camera = False
        x += w


def make_stack(rng, n_pallets, origin, yaw, ctx, coll, stack_id, front=True, **kw):
    if ctx.get("v2_lib"):
        return build_stack_v2(rng, n_pallets, origin, yaw, ctx, coll, stack_id, front, **kw)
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


def block_visibility(scene, cam, ob, depsgraph, grid=4, with_soft=False):
    """Fraction of sample points on the camera-facing SIDE faces of ob (local x/y faces; top and bottom
    are always covered by boards) that the camera sees, and image bbox of the visible points.
    with_soft: also the fraction hidden by snow (objects named 'snow*': ground snow, heaps, caps)."""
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
    tot = vis = soft = 0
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
                    elif hit and hob.name.startswith("snow"):
                        soft += 1
    if with_soft:
        if tot == 0 or vis == 0:
            return 0.0, None, (soft / tot if tot else 0.0)
        return vis / tot, (min(xs), min(ys), max(xs), max(ys)), soft / tot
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


def _pixel_ray(scene, cam, depsgraph, frame, u, v):
    """Ray through pixel (u, v); frame = world corners of the camera's view frame."""
    W, H = scene.render.resolution_x, scene.render.resolution_y
    tr, br, bl, tl = frame
    p = tl.lerp(tr, u / W).lerp(bl.lerp(br, u / W), v / H)
    cam_loc = cam.matrix_world.translation
    return scene.ray_cast(depsgraph, cam_loc, (p - cam_loc).normalized(), distance=200)


def refine_box(scene, cam, depsgraph, names, box, cell, n_lines=20, step=1.5):
    """Tighten the coarse grid box (fourth run, `fine`): every edge is scanned from outside inwards in a band
    of +-1.5 grid cells around it, with rays every `step` px along `n_lines` lines; the edge moves to the
    outermost pixel that hits the stack. The coarse box is the hit bbox grown by one cell and clipped to
    the stack's projected bbox, so the true edge lies inside the band."""
    W, H = scene.render.resolution_x, scene.render.resolution_y
    x0, y0, x1, y1 = box
    gx, gy = cell
    out = list(box)
    frame = [cam.matrix_world @ c for c in cam.data.view_frame(scene=scene)]
    for edge in range(4):  # 0 left, 1 top, 2 right, 3 bottom
        horiz = edge in (0, 2)
        g, size = (gx, W) if horiz else (gy, H)
        e = box[edge]
        if edge in (0, 1):  # scan upwards in t
            t0, t1, dt = max(0.25, e - 1.5 * g), e + 1.5 * g, step
        else:
            t0, t1, dt = min(size - 0.25, e + 1.5 * g), e - 1.5 * g, -step
        a0, a1 = (y0, y1) if horiz else (x0, x1)
        best = None
        for k in range(n_lines):
            a = a0 + (k + 0.5) / n_lines * (a1 - a0)
            t = t0
            while (t <= t1) if dt > 0 else (t >= t1):
                hit, loc, nrm, idx, hob, _ = _pixel_ray(scene, cam, depsgraph, frame, *((t, a) if horiz else (a, t)))
                if hit and hob.name in names:
                    if best is None or (t < best if dt > 0 else t > best):
                        best = t
                    break
                t += dt
        if best is not None:
            out[edge] = best - 0.5 * dt
    return [max(0.0, out[0]), max(0.0, out[1]), min(float(W), out[2]), min(float(H), out[3])]


def amodal_bottom(scene, cam, depsgraph, st, names, box):
    """Bottom of a stack whose base is hidden by something in front of it (a neighbour stack in a van,
    clutter): the box is extended down to the projected floor contact of the bottom pallet when the
    rays to those points hit another object first. Snow does not count (snow hides the base for real:
    the box ends at the snow line). Returns the new bottom edge or None."""
    W, H = scene.render.resolution_x, scene.render.resolution_y
    cam_loc = cam.matrix_world.translation
    base = [ob for ob in st["objects"] if ob.name.startswith(f"s{st['stack_id']}p0_")]
    best = None
    for ob in base:
        cs = [ob.matrix_world @ Vector(c) for c in ob.bound_box]
        zmin = min(c.z for c in cs)
        for c in cs:
            if c.z > zmin + 0.03:
                continue
            u, v, d = project(scene, cam, c)
            if d <= 0 or not (box[0] <= u <= box[2]) or v <= box[3] or v > H:
                continue
            dvec = c - cam_loc
            hit, loc, nrm, idx, hob, _ = scene.ray_cast(depsgraph, cam_loc, dvec.normalized(), distance=dvec.length - 0.01)
            if hit and hob.name not in names and not hob.name.startswith("snow") and hob.name != "ground":
                best = v if best is None else max(best, v)
    return None if best is None else min(float(H), best)


KEEP_CUT_EDGE_BLOCKS = 4  # same rule as postprocess.py --keep-cut


def label_scene(scene, cam, stacks, min_block_w=8, min_block_h=6, min_vis=0.3, fine=False):
    """fine (fourth run): exact stack box edges (refine_box), the box reaches the floor when the base is
    hidden by a neighbour (amodal_bottom), blocks of the two lowest pallets that are partly under snow are
    labelled when >= 10% of their sides is visible and visible + snow-covered >= min_vis, and among edge
    columns with the same block count the one nearest to the camera is taken."""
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
                soft = 0.0
                if fine and pal["index"] <= 1:  # lowest pallets: snow may cover part of the block
                    frac, vb, soft = block_visibility(scene, cam, ob, depsgraph, with_soft=True)
                    if vb is None or not (frac >= min_vis or (frac >= 0.1 and frac + soft >= min_vis)):
                        continue
                else:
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
                if soft >= 0.05:
                    blocks[-1]["snow"] = round(soft, 2)
                if fine:
                    blocks[-1]["dist"] = round((ob.matrix_world.translation - cam_loc).length, 3)
        # one-edge subset (label design b): the corner column with the most visible blocks
        best = None
        for cx in (0, 2):
            for cy in (0, 2):
                col = [k for k, b in enumerate(blocks) if b["ix"] == cx and b["iy"] == cy]
                score = (len(col), sum(blocks[k]["vis"] for k in col))
                if fine and col:  # same count: the column nearest to the camera (manual labelling rule)
                    score = (len(col), -sum(blocks[k]["dist"] for k in col) / len(col))
                if best is None or score > best[0]:
                    best = (score, (cx, cy), col)
        n_vis_blocks = len(blocks)
        # a stack is labelled when it is visible enough: >= 12% of its box pixels hit it and either it
        # shows blocks or it is small/far (then it gets a box without blocks, as in the labelling rules)
        keep = pix_vis >= 0.12 and in_frame >= 0.3 and (n_vis_blocks >= 2 or (y1 - y0) < 0.25 * H)
        # share of the stack's projected height covered by its visible edge column
        eb = [blocks[k]["box"] for k in best[2]]
        edge_vis = (max(b[3] for b in eb) - min(b[1] for b in eb)) / max(1.0, y1 - y0) if eb else 0.0
        if not keep and pix_vis >= 0.12 and len(eb) >= KEEP_CUT_EDGE_BLOCKS and st.get("role") != "behind":
            # stack cut by the frame (close shots, ultra-wide in trucks): its visible edge column is labelled
            # anyway, otherwise the detector learns to ignore clearly visible blocks
            keep = True
        if st.get("role") == "behind":
            # a stack standing behind another one (truck interiors): labelled only when more than half of
            # its edge is visible; a mostly hidden stack gets no label at all (it cannot be counted)
            keep = keep and edge_vis > 0.5 and len(eb) >= 3
        box = list(vbox if vbox else (cx0, cy0, cx1, cy1))
        amodal = 0.0
        if fine and vbox:
            box = refine_box(scene, cam, depsgraph, names, box, ((cx1 - cx0) / 18, (cy1 - cy0) / 26))
            for k in best[2]:  # the box holds every labelled edge block
                b = blocks[k]["box"]
                box = [min(box[0], b[0]), min(box[1], b[1]), max(box[2], b[2]), max(box[3], b[3])]
            yb = amodal_bottom(scene, cam, depsgraph, st, names, box)
            if yb is not None and yb > box[3]:
                amodal = yb - box[3]
                box[3] = yb
        sbox = [round(v, 1) for v in box]
        out.append({
            "stack_id": st["stack_id"], "n_pallets": st["n_pallets"], "single_top": st["single_top"],
            "orientation": orientation, "cos_face": round(cosx, 3), "short_share": round(short_share, 3),
            "box": sbox, "in_frame": round(in_frame, 3), "pix_vis": round(pix_vis, 3),
            "truncated": in_frame < 0.98, "keep": keep,
            "edge": list(best[1]), "edge_blocks": best[2], "blocks": blocks,
            "n_visible_blocks": n_vis_blocks, "n_visible_edge_blocks": len(best[2]),
            "styles": st["styles"], "messy": st["messy"], "height_mm": round(st["height_mm"]),
            "n_nested_pairs": st.get("n_nested_pairs"), "edge_vis": round(edge_vis, 3),
            "role": st.get("role", "front"), "layout": st.get("layout"), "layers": st.get("layers"),
            "untidy": st.get("untidy"), "crooked": st.get("crooked"), "pallet_size": st.get("pallet_size"),
            "variants": st.get("variants"), "defects": st.get("defects"),
            "amodal_bottom_px": round(amodal, 1), "snow_base": st.get("snow_base"),
        })
    return out


# ---------------------------------------------------------------- scene generation
def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def setup_world(rng, scene, p_sun=0.55, mode="", handles=None):
    """mode (fourth run): 'sun_low' = sun 5-14 degrees high with a weak sky fill (deep shadows; the sun is
    turned towards the camera's back later, see make_scene); 'overcast' = no sun. handles: filled with the
    sky node and sun object so that the sun can be re-aimed."""
    world = bpy.data.worlds.new("w")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    bg = nt.nodes["Background"]
    sunny = rng.random() < p_sun if not mode else mode == "sun_low"
    if sunny:
        sky = nt.nodes.new("ShaderNodeTexSky")
        sky.sky_type = "NISHITA"
        sky.sun_elevation = math.radians(rng.uniform(6, 55) if mode != "sun_low" else rng.uniform(5, 14))
        sky.sun_rotation = rng.uniform(0, 2 * math.pi)
        sky.sun_intensity = rng.uniform(0.3, 1.0)
        sky.air_density = rng.uniform(0.5, 2)
        sky.dust_density = rng.uniform(0.5, 4)
        nt.links.new(sky.outputs[0], bg.inputs[0])
        bg.inputs[1].default_value = rng.uniform(0.08, 0.35) if mode != "sun_low" else rng.uniform(0.06, 0.18)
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
        if handles is not None:
            handles.update(sky=sky, sun=so, elev=sun_elev)
    return {"sunny": sunny}


def add_ground(rng, scene, coll, kind, z=0.0, name="ground"):
    """z > 0 (fourth run, base 'snow'): the snow surface lies above the stack floor and buries the bottom
    few centimetres of every stack; such a plane is named 'snowground' (a soft occluder for labels)."""
    me = bpy.data.meshes.new("ground")
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=150)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    ob.location.z = z
    coll.objects.link(ob)
    if kind == "snow":
        m = simple_material("g", (0.7, 0.72, 0.76), 0.6, noise_scale=rng.uniform(1, 8), noise_amt=0.15)
    elif kind == "asphalt":
        g = rng.uniform(0.08, 0.2)
        m = simple_material("g", (g, g, g * 1.05), 0.9, noise_scale=rng.uniform(5, 40), noise_amt=0.4)
    elif kind == "grass":  # trampled grass / weeds with bare patches
        m = simple_material("g", (rng.uniform(0.12, 0.25), rng.uniform(0.2, 0.32), rng.uniform(0.06, 0.12)), 0.95,
                            noise_scale=rng.uniform(3, 25), noise_amt=0.6)
    elif kind == "sand":
        m = simple_material("g", (0.6, 0.5, 0.38), 0.95, noise_scale=rng.uniform(2, 20), noise_amt=0.3)
    elif kind == "mud":  # dark wet soil (fourth run, base 'shadow')
        g = rng.uniform(0.04, 0.1)
        m = simple_material("g", (g * 1.2, g, g * 0.8), rng.uniform(0.5, 0.85), noise_scale=rng.uniform(2, 20),
                            noise_amt=0.45)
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


def add_proc_background(rng, coll, cam_pos, target):
    """Cluttered background from simple geometry (no photos): tree lines, sheds/warehouses, fences,
    containers and parked vehicles 6-35 m behind the scene."""
    d = target - cam_pos
    d.z = 0
    d.normalize()
    side = Vector((-d.y, d.x, 0))
    yaw = math.atan2(d.y, d.x) - math.pi / 2
    greens = [(0.05, 0.12, 0.04), (0.08, 0.15, 0.06), (0.12, 0.13, 0.08), (0.2, 0.17, 0.1), (0.1, 0.09, 0.07)]
    walls = [(0.6, 0.6, 0.58), (0.75, 0.72, 0.65), (0.45, 0.25, 0.18), (0.3, 0.35, 0.4), (0.55, 0.5, 0.42),
             (0.15, 0.3, 0.5), (0.7, 0.7, 0.72)]
    n = 0
    # tree line: trees made of clumps of smooth blobs on a trunk
    tree_mats = [simple_material("tree", rng.choice(greens), 0.95, noise_scale=rng.uniform(4, 12), noise_amt=0.7)
                 for _ in range(3)]
    trunk_mat = simple_material("trunk", (0.12, 0.09, 0.07), 0.9)
    for k in range(rng.randint(0, 12)):
        p = target + d * rng.uniform(12, 35) + side * rng.uniform(-25, 25)
        r = rng.uniform(1.0, 2.8)
        zc = rng.uniform(r * 1.0, r * 2.0)
        add_box("trunk", -100, 100, -100, 100, 0, zc * 1000, trunk_mat, Matrix.Translation(Vector((p.x, p.y, 0))), coll)
        for j in range(rng.randint(3, 6)):
            me = bpy.data.meshes.new("tree")
            bm = bmesh.new()
            bmesh.ops.create_icosphere(bm, subdivisions=3, radius=1.0)
            for v in bm.verts:
                v.co *= rng.uniform(0.9, 1.1)
            bm.to_mesh(me)
            bm.free()
            for f in me.polygons:
                f.use_smooth = True
            ob = bpy.data.objects.new("tree", me)
            coll.objects.link(ob)
            rr = r * rng.uniform(0.5, 0.8)
            ob.location = (p.x + rng.uniform(-r, r) * 0.6, p.y + rng.uniform(-r, r) * 0.6, zc + rng.uniform(-0.3, 0.8) * r)
            ob.scale = (rr, rr * rng.uniform(0.8, 1.2), rr * rng.uniform(0.9, 1.3))
            ob.data.materials.append(rng.choice(tree_mats))
        n += 1
    # buildings / sheds / containers
    for k in range(rng.randint(0, 4)):
        p = target + d * rng.uniform(7, 30) + side * rng.uniform(-18, 18)
        w, dp, h = rng.uniform(3, 20), rng.uniform(2.5, 10), rng.uniform(2.4, 8)
        if rng.random() < 0.35:  # shipping container
            w, dp, h = rng.choice([6.06, 12.2]), 2.44, 2.6
        M = Matrix.Translation(Vector((p.x, p.y, 0))) @ Matrix.Rotation(yaw + rng.choice([0, 0, math.pi / 2]) +
                                                                        rng.gauss(0, 0.2), 4, "Z")
        m = simple_material("bld", rng.choice(walls), rng.uniform(0.5, 0.9), noise_scale=rng.uniform(2, 30),
                            noise_amt=rng.uniform(0.1, 0.4))
        add_box("bld", -w / 2 * 1000, w / 2 * 1000, -dp / 2 * 1000, dp / 2 * 1000, 0, h * 1000, m, M, coll)
        if rng.random() < 0.5:  # door / window band
            dm = simple_material("dw", (0.05, 0.05, 0.06), 0.4)
            add_box("dw", -w / 4 * 1000, w / 6 * 1000, -dp / 2 * 1000 - 30, -dp / 2 * 1000 - 5,
                    rng.uniform(0, 0.6) * 1000, rng.uniform(1.8, 2.4) * 1000, dm, M, coll)
        n += 1
    # fence: posts + panels
    if rng.random() < 0.5:
        p0 = target + d * rng.uniform(5, 15)
        fm = simple_material("fence", rng.choice([(0.25, 0.25, 0.27), (0.4, 0.3, 0.2), (0.15, 0.35, 0.2),
                                                  (0.6, 0.6, 0.62)]), 0.6, noise_scale=40, noise_amt=0.3)
        h = rng.uniform(1.5, 2.5)
        L = rng.uniform(10, 40)
        M = Matrix.Translation(Vector((p0.x, p0.y, 0))) @ Matrix.Rotation(yaw + rng.gauss(0, 0.15), 4, "Z")
        if rng.random() < 0.5:
            add_box("fence", -L / 2 * 1000, L / 2 * 1000, -20, 0, 0, h * 1000, fm, M, coll)
        else:
            for k in range(int(L / 2.5)):
                x = (-L / 2 + k * 2.5) * 1000
                add_box("post", x - 40, x + 40, -40, 40, 0, h * 1000, fm, M, coll)
                add_box("rail", x, x + 2500, -10, 10, h * 1000 * 0.75, h * 1000 * 0.8, fm, M, coll)
                add_box("rail", x, x + 2500, -10, 10, h * 1000 * 0.25, h * 1000 * 0.3, fm, M, coll)
        n += 1
    # parked vehicles (boxes with dark windows)
    for k in range(rng.choice([0, 0, 1, 2])):
        p = target + d * rng.uniform(5, 20) + side * rng.uniform(-12, 12)
        M = Matrix.Translation(Vector((p.x, p.y, 0.3))) @ Matrix.Rotation(rng.uniform(0, 6.3), 4, "Z")
        cm = simple_material("car", rng.choice(walls + [(0.05, 0.05, 0.05), (0.6, 0.05, 0.05)]), 0.3)
        L, Wc, Hc = rng.uniform(4, 7), rng.uniform(1.8, 2.3), rng.uniform(1.2, 2.2)
        add_box("car", -L / 2 * 1000, L / 2 * 1000, -Wc / 2 * 1000, Wc / 2 * 1000, 0, Hc * 1000, cm, M, coll)
        n += 1
    return n


def add_truck(rng, coll, origin, yaw, width=2.45, height=2.6, depth=7.0, fl=None, van=False):
    """Box-truck body: floor at ~1.1 m (or `fl`), dark interior, open towards -y (local). van=True: small
    van body (tarp or light metal box: lighter, often coloured walls)."""
    M = Matrix.Translation(Vector(origin)) @ Matrix.Rotation(yaw, 4, "Z")
    g = rng.uniform(0.05, 0.3)
    if van and rng.random() < 0.6:  # tent body: the tarp lets light through, walls take its colour
        c = rng.choice(TARP_COLOURS)
        inner = simple_material("truck_in", tuple(min(1, 0.5 * v + 0.08) for v in c), 0.8, noise_scale=4, noise_amt=0.3)
    else:
        inner = simple_material("truck_in", (g * 1.0, g * 0.8, g * 0.6), 0.9, noise_scale=3, noise_amt=0.3)
    outer = simple_material("truck_out", (rng.uniform(.4, .8),) * 3, 0.5, noise_scale=2, noise_amt=0.2)
    fl = rng.uniform(1.0, 1.25) if fl is None else fl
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


SCENE_MIX = {
    # second run
    "v2": {"single": 2, "corner": 3, "row": 3, "yard": 3, "truck": 2},
    # third run: more long-side views, truck/van interiors from the open back, close corner phone shots
    "v3": {"truck_back": 30, "close": 25, "long": 13, "corner": 8, "row": 9, "yard": 10, "single": 5},
    # fourth run: groups. plain = a v3 scene (kind drawn from the v3 mix) with v3 pallets; base = an outdoor
    # v3 scene whose stack bases are in snow or deep shadow; angled = a yard row seen at a strong angle;
    # van_hidden = truck_back in a van where a low stack hides part of the bottom of a set-back one
    "v4": {"plain": 45, "base": 30, "angled": 13, "van_hidden": 12},
}
BASE_KINDS = {"close": 35, "row": 20, "yard": 20, "corner": 15, "single": 10}


def count_v3(rng):
    """Pallets per stack, 4..25 with peaks at 20 (yard) and 25 (truck)."""
    r = rng.random()
    if r < 0.33:
        return 20
    if r < 0.5:
        return 25
    return rng.randint(4, 25)


def count_v2(rng):
    r = rng.random()
    if r < 0.45:
        return 20
    if r < 0.65:
        return 25
    if r < 0.82:
        return rng.randint(8, 14)
    return rng.randint(4, 28)


def truck_back_scene(rng, ctx, coll, hidden=False, fit_depth=False):
    """Inside a truck or small van body seen from its open back: a front row of two stacks side by side
    (one shows its short face, the other its long face) or one stack, sometimes further stacks behind
    (mostly hidden: labelled only when more than half of their edge is visible). Van: roof just above
    the tallest stack (a van loaded to the roof holds about 23).
    hidden (fourth run, kind 'van_hidden'): a van with a low stack (5-16) near the door in one lane and a
    full stack set back by 0.35-1.3 m in the other lane; the camera stands on the low stack's side, so the
    low stack hides part of the bottom layers of the set-back one."""
    van = hidden or rng.random() < 0.5
    tyaw = rng.uniform(-0.08, 0.08)
    fl = rng.uniform(0.75, 1.05) if van else rng.uniform(1.0, 1.3)
    full = (lambda: rng.choice([21, 22, 23, 23, 23, 24])) if van else (lambda: rng.choice([25, 25, 25, 24, 23, 22, 20]))
    n_front = 2 if (hidden or rng.random() < 0.8) else 1
    views = ["face", "long"]
    rng.shuffle(views)
    views = views[:n_front]
    # v3 pallets: the whole load is one pallet size (1200x800 or 1200x1000)
    wide = (rng.random() < ctx.get("p_wide", 0.5)) if ctx.get("one_size") else None
    ew = 0.2 if wide else 0.0
    lat = {"face": 1.02 + ew, "long": 1.22}  # width across the truck (face: 800 + nesting shift)
    dep = {"face": 1.22, "long": 1.02 + ew}
    c = rng.uniform(0.02, 0.1)
    need = sum(lat[v] for v in views) + (n_front + 1) * c
    width = max(need, rng.uniform(2.05, 2.25) if van else rng.uniform(2.35, 2.48))
    if n_front == 1:
        width = max(width, lat[views[0]] + 1.1)
    depth = rng.uniform(3.0, 4.2) if van else rng.uniform(5.0, 7.0)
    TM = Matrix.Translation(Vector((0, 0, 0))) @ Matrix.Rotation(tyaw, 4, "Z")
    stacks, front, behind = [], [], []
    slots = []
    x = -width / 2 + c
    order = views if rng.random() < 0.5 else views[::-1]
    for v in order:
        slots.append((v, x + lat[v] / 2))
        x += lat[v] + c
    if n_front == 1 and rng.random() < 0.5:  # single stack on the right instead of the left
        v, cx = slots[0]
        slots = [(v, -cx)]
    sid = 0
    y_front_end = 0.0
    occ = rng.randrange(len(slots)) if hidden else None  # lane of the low stack near the door
    occ_x = None
    for li, (v, cx) in enumerate(slots):
        n = full() if rng.random() < 0.55 else rng.randint(6, full())
        gap = rng.uniform(0.03, 0.5)
        if hidden and li == occ:
            n, gap, occ_x = rng.randint(5, 16), rng.uniform(0.03, 0.3), cx
        elif hidden:
            n, gap = full(), rng.uniform(0.35, 1.3)
        yc = gap + dep[v] / 2
        y_front_end = max(y_front_end, gap + dep[v])
        if v == "long":  # 1200 face looks out of the truck; nesting shift goes inwards
            yaw, sign, o = tyaw + rng.gauss(0, 0.02), 1, TM @ Vector((cx, gap + 0.4 + ew / 2, fl))
        else:  # 800 face looks out; nesting shift towards the truck's middle
            yaw = tyaw + math.pi / 2 + rng.gauss(0, 0.02)
            sign = 1 if cx > 0 else -1
            o = TM @ Vector((cx + sign * 0.1, yc, fl))  # footprint centre is 0.1 m off the base pallet
        st = make_stack(rng, n, o, yaw, ctx, coll, sid, sign=sign, **({"wide": wide} if ctx.get("one_size") else {}))
        stacks.append(st)
        front.append(st)
        sid += 1
    # further stacks behind the front row (often taller), the trader knows them from loading
    n_behind = rng.choices([0, 1, 2], weights=[0.3, 0.45, 0.25])[0] if not hidden else rng.choice([0, 0, 1])
    free_x = [-width / 2 + c + 0.6 + ew / 2, width / 2 - c - 0.6 - ew / 2]
    rng.shuffle(free_x)
    for k in range(n_behind):
        v = rng.choice(["face", "long"])
        cx = free_x[k % 2] + rng.uniform(-0.05, 0.05)
        yb = y_front_end + rng.uniform(0.03, 0.35)
        sign = 1 if (v == "long" or cx > 0) else -1
        if v == "long":
            o, yaw = TM @ Vector((cx, yb + 0.4 + ew / 2, fl)), tyaw
        else:
            o, yaw = TM @ Vector((cx + sign * 0.1, yb + 0.61, fl)), tyaw + math.pi / 2
        st = make_stack(rng, full(), o, yaw + rng.gauss(0, 0.02), ctx, coll, 50 + k, sign=sign,
                        **({"wide": wide} if ctx.get("one_size") else {}))
        st["role"] = "behind"
        stacks.append(st)
        behind.append(st)
    if fit_depth:  # fourth run: the body is deep enough for every stack (a stack behind the front row of
        depth = max(depth, y_front_end + (1.6 if behind else 0.3))  # a short van stuck out of its front wall)
    hmax = max(st["height_mm"] for st in stacks) * MM
    height = hmax + (rng.uniform(0.03, 0.2) if van else rng.uniform(0.12, 0.5))
    if not van:
        height = max(height, rng.uniform(2.3, 2.7))
    TM, fl = add_truck(rng, coll, (0, 0, 0), tyaw, width=width, height=height, depth=depth, fl=fl, van=van)
    return {"van": van, "front": front, "behind": behind, "stacks": stacks, "TM": TM, "fl": fl, "tyaw": tyaw, "wide": wide,
            "width": width, "height": height, "hmax": hmax, "occ_x": occ_x}


def add_cyl(name, r, length, mat, M, coll, seg=16):
    """Cylinder of radius r and length `length` (m) along local x, centred at M's origin."""
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=seg, radius1=r, radius2=r, depth=length)
    bm.to_mesh(me)
    bm.free()
    for f in me.polygons:
        f.use_smooth = True
    ob = bpy.data.objects.new(name, me)
    coll.objects.link(ob)
    ob.data.materials.append(mat)
    ob.matrix_world = M @ Matrix.Rotation(math.pi / 2, 4, "Y")
    return ob


CARDBOARD = [(0.55, 0.4, 0.25), (0.6, 0.45, 0.3), (0.5, 0.36, 0.22), (0.7, 0.6, 0.45)]


def add_distractors(rng, coll, ctx, centre, normal, row_dir, n_groups, spread=1.0):
    """Block-like things that are NOT pallets (negative scenes): plank stacks, loose boards, cardboard boxes,
    bricks (loose and stacked), slatted wooden crates, concrete blocks. Returns the list of item kinds."""
    woods = ctx["woods"]
    kinds = []
    for g in range(n_groups):
        kind = rng.choices(["planks", "boards", "cardboard", "bricks", "crate", "concrete"],
                           weights=[3, 2, 3, 2, 3, 1])[0]
        pos = centre + row_dir * rng.uniform(-2.0, 2.0) * spread + normal * rng.uniform(-1.0, 1.5) * spread
        M = Matrix.Translation(Vector((pos.x, pos.y, centre.z))) @ Matrix.Rotation(rng.uniform(0, 6.3), 4, "Z")
        if kind == "planks":  # stack of sawn planks with spacer sticks: rows of end faces like blocks
            L, w, t = rng.uniform(1.0, 3.0), rng.uniform(80, 200), rng.uniform(20, 50)
            n_wide, n_high = rng.randint(3, 8), rng.randint(3, 14)
            mat = rng.choice(woods)
            z = 0.0
            for j in range(n_high):
                for i in range(n_wide):
                    y0 = i * (w + rng.uniform(5, 40))
                    add_box("plank", -L * 500, L * 500, y0, y0 + w, z, z + t, mat, M, coll)
                if rng.random() < 0.6:  # spacer sticks
                    for x in (-L * 400, 0, L * 400):
                        add_box("stick", x - 25, x + 25, 0, n_wide * (w + 20), z + t, z + t + 25, mat, M, coll)
                    z += 25
                z += t
        elif kind == "boards":
            for k in range(rng.randint(3, 10)):
                L = rng.uniform(300, 1300)
                Mk = M @ Matrix.Translation(Vector((rng.uniform(-0.6, 0.6), rng.uniform(-0.6, 0.6), 0))) \
                    @ Matrix.Rotation(rng.uniform(0, 6.3), 4, "Z") @ Matrix.Rotation(math.radians(rng.choice([0, 0, 70])), 4, "X")
                add_box("board", -L / 2, L / 2, -60, 60, 0, rng.uniform(18, 25), rng.choice(woods), Mk, coll)
        elif kind == "cardboard":
            n = rng.randint(1, 9)
            mat = simple_material("cb", rng.choice(CARDBOARD), 0.85, noise_scale=30, noise_amt=0.1)
            tape = simple_material("tape", rng.choice([(0.7, 0.6, 0.4), (0.8, 0.8, 0.8), (0.1, 0.2, 0.6)]), 0.4)
            sx, sy, sz = rng.uniform(250, 600), rng.uniform(200, 500), rng.uniform(150, 450)
            cols = rng.randint(1, 3)
            for k in range(n):
                i, j = k % cols, k // cols
                Mk = M @ Matrix.Translation(Vector((i * sx * MM * 1.02, 0, j * sz * MM))) @ Matrix.Rotation(rng.gauss(0, 0.05), 4, "Z")
                add_box("box", 0, sx, 0, sy, 0, sz, mat, Mk, coll)
                add_box("tape", -2, sx + 2, sy / 2 - 25, sy / 2 + 25, sz, sz + 1.5, tape, Mk, coll)
        elif kind == "bricks":
            mat = simple_material("brick", rng.choice([(0.55, 0.2, 0.12), (0.6, 0.3, 0.2), (0.75, 0.7, 0.6)]), 0.9,
                                  noise_scale=40, noise_amt=0.3)
            stacked = rng.random() < 0.6
            for k in range(rng.randint(6, 40)):
                if stacked:
                    i, j, l = k % 4, (k // 4) % 3, k // 12
                    Mk = M @ Matrix.Translation(Vector((i * 0.255, j * 0.125, l * 0.068)))
                else:
                    Mk = M @ Matrix.Translation(Vector((rng.uniform(-1, 1), rng.uniform(-1, 1), 0))) \
                        @ Matrix.Rotation(rng.uniform(0, 6.3), 4, "Z")
                add_box("brick", 0, 250, 0, 120, 0, 65, mat, Mk, coll)
        elif kind == "crate":  # slatted wooden crates, sometimes stacked
            mat = rng.choice(woods)
            sx, sy, sz = rng.uniform(400, 800), rng.uniform(300, 600), rng.uniform(250, 500)
            for l in range(rng.randint(1, 4)):
                Ml = M @ Matrix.Translation(Vector((0, 0, l * (sz + 5) * MM))) @ Matrix.Rotation(rng.gauss(0, 0.06), 4, "Z")
                n_sl = rng.randint(2, 4)
                for s in range(n_sl):
                    z0 = s * sz / n_sl
                    z1 = z0 + sz / n_sl * 0.6
                    add_box("slat", 0, sx, 0, 15, z0, z1, mat, Ml, coll)
                    add_box("slat", 0, sx, sy - 15, sy, z0, z1, mat, Ml, coll)
                    add_box("slat", 0, 15, 0, sy, z0, z1, mat, Ml, coll)
                    add_box("slat", sx - 15, sx, 0, sy, z0, z1, mat, Ml, coll)
                for cx in (0, sx - 45):
                    for cy in (0, sy - 45):
                        add_box("post", cx, cx + 45, cy, cy + 45, 0, sz, mat, Ml, coll)
                add_box("bottom", 0, sx, 0, sy, 0, 12, mat, Ml, coll)
        else:  # concrete blocks / kerb stones
            g = rng.uniform(0.4, 0.65)
            mat = simple_material("conc", (g, g, g * 0.97), 0.9, noise_scale=50, noise_amt=0.2)
            for k in range(rng.randint(2, 10)):
                Mk = M @ Matrix.Translation(Vector(((k % 3) * 0.42, (k // 3) * 0.22, 0)))
                add_box("cblock", 0, 400, 0, 200, 0, 200, mat, Mk, coll)
        kinds.append(kind)
    return kinds


def table_scene(rng, ctx, coll):
    """Negative scene: a wooden desk or workbench with small objects (tools, a soldering iron, a mug,
    small wooden blocks, boxes, papers) in front of a wall, lit by a ceiling lamp and the window sky."""
    th = rng.uniform(0.72, 0.9)
    L, D = rng.uniform(1.2, 2.2), rng.uniform(0.6, 0.9)
    yaw = rng.uniform(0, 6.3)
    M = Matrix.Translation(Vector((0, 0, 0))) @ Matrix.Rotation(yaw, 4, "Z")
    top = rng.choice(ctx["woods"]) if rng.random() < 0.8 else simple_material("lam", (0.75, 0.65, 0.5), 0.4,
                                                                               noise_scale=60, noise_amt=0.15)
    add_box("table", -L * 500, L * 500, -D * 500, D * 500, th * 1000 - 30, th * 1000, top, M, coll)
    for sx in (-1, 1):
        for sy in (-1, 1):
            x, y = sx * (L * 500 - 50), sy * (D * 500 - 50)
            add_box("leg", x - 25, x + 25, y - 25, y + 25, 0, th * 1000 - 30, top, M, coll)
    wall = simple_material("wall", rng.choice([(0.8, 0.8, 0.78), (0.7, 0.75, 0.8), (0.6, 0.55, 0.5)]), 0.8,
                           noise_scale=20, noise_amt=0.05)
    add_box("wall", -4000, 4000, D * 500 + 50, D * 500 + 150, 0, 3000, wall, M, coll)
    z = th * 1000
    dark = [simple_material("obj", c, rng.uniform(0.2, 0.6)) for c in
            [(0.03, 0.03, 0.03), (0.15, 0.15, 0.17), (0.6, 0.1, 0.1), (0.1, 0.3, 0.6), (0.85, 0.85, 0.85), (0.9, 0.75, 0.1)]]
    metal = simple_material("metal", (0.6, 0.6, 0.62), 0.25)
    items = []
    for k in range(rng.randint(4, 14)):
        x, y = rng.uniform(-L * 450, L * 450), rng.uniform(-D * 420, D * 420)
        Mk = M @ Matrix.Translation(Vector((x, y, z)) * MM) @ Matrix.Rotation(rng.uniform(0, 6.3), 4, "Z")
        it = rng.choice(["iron", "mug", "woodblock", "box", "paper", "tool", "woodblock"])
        if it == "iron":  # soldering iron: handle + thin metal tip, and a stand
            add_cyl("handle", 0.012, 0.12, rng.choice(dark), Mk @ Matrix.Translation(Vector((0, 0, 0.012))), coll)
            add_cyl("tip", 0.003, 0.09, metal, Mk @ Matrix.Translation(Vector((0.105, 0, 0.012))), coll)
            add_box("stand", -40, 40, 40, 110, 0, 25, rng.choice(dark), Mk, coll)
        elif it == "mug":
            ob = add_cyl("mug", 0.04, 0.1, rng.choice(dark), Mk @ Matrix.Translation(Vector((0, 0, 0.05))), coll)
            ob.rotation_euler = (0, 0, 0)
            ob.location = (Mk @ Vector((0, 0, 0.05)))
        elif it == "woodblock":  # small wooden blocks / offcuts: shaped like pallet blocks, but no pallet
            s = rng.uniform(30, 120)
            for j in range(rng.randint(1, 4)):
                add_box("wblock", 0, s * rng.uniform(1, 1.6), 0, s, j * s * 0.8, (j + 1) * s * 0.8, rng.choice(ctx["woods"]),
                        Mk @ Matrix.Translation(Vector((j * 0.01, 0, 0))), coll)
        elif it == "box":
            add_box("sbox", 0, rng.uniform(60, 250), 0, rng.uniform(50, 200), 0, rng.uniform(20, 120),
                    rng.choice(dark + [simple_material("cb", rng.choice(CARDBOARD), 0.85)]), Mk, coll)
        elif it == "paper":
            add_box("paper", 0, 297, 0, 210, 0, 0.5, dark[4], Mk, coll)
        else:  # pliers / screwdriver-like
            add_cyl("tool", 0.008, rng.uniform(0.12, 0.25), rng.choice(dark), Mk @ Matrix.Translation(Vector((0, 0, 0.008))), coll)
        items.append(it)
    lamp = bpy.data.lights.new("lamp", "AREA")
    lamp.size = rng.uniform(0.3, 1.2)
    lamp.energy = rng.uniform(8, 50)
    lo = bpy.data.objects.new("lamp", lamp)
    coll.objects.link(lo)
    lo.location = M @ Vector((rng.uniform(-0.5, 0.5), rng.uniform(-0.6, 0.2), th + rng.uniform(1.0, 1.8)))
    centre = M @ Vector((rng.uniform(-0.2, 0.2), rng.uniform(-0.1, 0.1), th))
    to_cam = M.to_3x3() @ Vector((0, -1, 0))
    return centre, to_cam, th, items


def make_scene(rng, idx, args, wood_imgs, bg_imgs):
    clear_scene()
    scene = bpy.context.scene
    coll = scene.collection
    mix = SCENE_MIX[args.mix]
    kind = rng.choices(list(mix), weights=list(mix.values()))[0]
    group, base, psrc = kind, "", args.pallet_source
    if args.mix == "v4":
        if group == "plain":
            kind = rng.choices(list(SCENE_MIX["v3"]), weights=list(SCENE_MIX["v3"].values()))[0]
        elif group == "base":
            kind = rng.choices(list(BASE_KINDS), weights=list(BASE_KINDS.values()))[0]
            base = rng.choice(["snow", "shadow"])
        if psrc == "auto":
            psrc = "v3" if group == "plain" or rng.random() < args.p_v3 else "v2"
    elif psrc == "auto":
        psrc = "v3"
    if args.kind:  # forced kind: the base variant only from --base
        kind, group, base = args.kind, "forced", ""
    if args.base:
        base = args.base
    v3 = args.mix in ("v3", "v4")
    fine = args.mix == "v4" or args.fine
    if kind == "close":
        ground = rng.choice(["dirt", "dirt", "grass", "grass", "snow", "snow", "asphalt"])
    elif v3:
        ground = rng.choice(["dirt", "dirt", "grass", "snow", "snow", "asphalt", "sand"])
    else:
        ground = rng.choice(["dirt", "dirt", "snow", "snow", "asphalt", "sand"])
    in_truck = kind in ("truck", "truck_back", "van_hidden")
    if in_truck:
        base = ""
    light_mode, snow_level = "", 0.0
    if base == "snow":
        ground = "snow"
        snow_level = rng.uniform(30, 80)  # mm of snow on the ground: buries the bottom of every stack
        light_mode = "sun_low" if rng.random() < 0.3 else ""
    elif base == "shadow":
        ground = rng.choice(["mud", "mud", "asphalt", "dirt", "snow"])
        light_mode = "sun_low" if rng.random() < 0.65 else "overcast"
    handles = {}
    light = setup_world(rng, scene, p_sun=0.3 if ground == "snow" else 0.55, mode=light_mode, handles=handles)
    if not in_truck or rng.random() < 0.9:
        if snow_level:
            add_ground(rng, scene, coll, ground, z=snow_level * MM, name="snowground")
        else:
            add_ground(rng, scene, coll, "asphalt" if in_truck and rng.random() < 0.6 else ground)
    snow = ground == "snow" and not in_truck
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
        "layout_mode": "" if v3 else "pairs", "p_untidy": 0.25 if v3 else 0.0,
    }
    lib_size = args.asset_lib_size or {"v2": 14, "v3": 16}.get(psrc, 4)
    if kind == "negative":
        psrc = "none"  # no pallets at all in a negative scene
    if psrc in ("v2", "v3"):
        ctx["v2_lib"], ctx["v2_palette"] = build_v2_library(rng, n=lib_size, snow=snow, version=psrc)
        if psrc == "v3":
            ctx["one_size"], ctx["p_wide"], ctx["p_rot_stack"] = True, args.p_wide, args.rot_block_stacks
    if psrc in ("asset", "mix"):
        ctx["asset_lib"] = build_asset_library(rng, n=lib_size, snow=snow)
        ctx["p_asset"] = 1.0 if psrc == "asset" else 0.6
    if psrc == "asset":
        ctx["p_crude"] = 0.0
    def count():
        return (count_v3 if v3 else count_v2)(rng)

    stacks, front, behind = [], [], []
    sid = 0
    n_back = 0
    fixed_d = None  # camera distance given directly (m from the target) instead of solved for a framing
    lens = None
    roll = 0.025
    if kind in ("truck_back", "van_hidden"):
        tb = truck_back_scene(rng, ctx, coll, hidden=kind == "van_hidden", fit_depth=args.mix == "v4")
        stacks, front, behind = tb["stacks"], tb["front"], tb["behind"]
        TM, fl, tyaw = tb["TM"], tb["fl"], tb["tyaw"]
        fh = max(st["height_mm"] for st in front) * MM
        target = TM @ Vector((rng.uniform(-0.35, 0.35), 0.5, fl + fh * rng.uniform(0.35, 0.65)))
        az = rng.uniform(-0.4, 0.4)
        if tb["occ_x"] is not None:  # stand on the low stack's side and look past it at the set-back stack
            sgn = 1 if tb["occ_x"] > 0 else -1
            az = sgn * rng.uniform(0.15, 0.45)
            target = TM @ Vector((-sgn * rng.uniform(0.0, 0.5), 0.8, fl + fh * rng.uniform(0.3, 0.55)))
        cam_dir = Matrix.Rotation(tyaw + az, 3, "Z") @ Vector((0, 1, 0))
        # phone held by someone standing on the ground, sometimes on the bumper / in the doorway
        cam_h = max(rng.uniform(1.3, 1.9), fl + 0.3) if rng.random() < 0.8 else fl + rng.uniform(1.2, 1.6)
        if tb["occ_x"] is not None:
            cam_h = max(rng.uniform(1.3, 1.8), fl + 0.3)
        door = rng.uniform(0.5, 3.0)  # camera distance to the open back
        if tb["occ_x"] is not None:  # far enough back to see both lanes and the hidden part
            door = rng.uniform(1.5, 3.2)
        fixed_d = door + 0.5
        if door < 1.4 and rng.random() < 0.7:
            lens = rng.uniform(13, 16)  # ultra-wide when standing close
        roll = 0.04
        n_clutter = 0
    elif kind == "negative":
        # negative scene (no pallets, empty labels): an empty yard / truck body with block-like distractors,
        # or a wooden table with small objects
        neg_variant = rng.choices(["yard", "truck", "table"], weights=[5, 2, 3])[0]
        n_clutter = 0
        roll = 0.04
        if neg_variant == "table":
            centre, to_cam, th, neg_items = table_scene(rng, ctx, coll)
            target = centre.copy()
            cam_dir = -(Matrix.Rotation(rng.uniform(-0.6, 0.6), 3, "Z") @ to_cam)
            cam_h = th + rng.uniform(0.3, 0.75)
            fixed_d = rng.uniform(0.5, 1.3)
        elif neg_variant == "truck":
            tyaw = rng.uniform(-0.08, 0.08)
            van = rng.random() < 0.5
            tw = rng.uniform(2.05, 2.25) if van else rng.uniform(2.35, 2.48)
            tht = rng.uniform(1.8, 2.3) if van else rng.uniform(2.3, 2.7)
            TM, fl = add_truck(rng, coll, (0, 0, 0), tyaw, width=tw, height=tht, depth=rng.uniform(3.0, 7.0),
                               fl=rng.uniform(0.75, 1.05) if van else rng.uniform(1.0, 1.3), van=van)
            tb = {"width": tw, "height": tht}
            neg_items = []
            if rng.random() < 0.6:  # boards, boxes or crates left in the body
                c = TM @ Vector((0, rng.uniform(0.8, 2.0), fl))
                neg_items = add_distractors(rng, coll, ctx, c, TM.to_3x3() @ Vector((0, -1, 0)),
                                            TM.to_3x3() @ Vector((1, 0, 0)), rng.randint(1, 2), spread=0.35)
            target = TM @ Vector((rng.uniform(-0.3, 0.3), 0.8, fl + rng.uniform(0.4, 1.2)))
            cam_dir = Matrix.Rotation(tyaw + rng.uniform(-0.4, 0.4), 3, "Z") @ Vector((0, 1, 0))
            cam_h = max(rng.uniform(1.3, 1.9), fl + 0.3)
            fixed_d = rng.uniform(1.0, 3.5)
        else:
            base_yaw = rng.uniform(0, 2 * math.pi)
            row_dir = Vector((math.cos(base_yaw), math.sin(base_yaw), 0))
            normal = Vector((-math.sin(base_yaw), math.cos(base_yaw), 0))
            cen = Vector((0, 0, 0))
            neg_items = add_distractors(rng, coll, ctx, cen, normal, row_dir, rng.choice([0, 1, 2, 3, 4]))
            if rng.random() < 0.4:
                add_tarp(rng, coll, cen + normal * rng.uniform(0, 1.5), rng.uniform(1.0, 3.0), rng.uniform(0.8, 2.0), 0.0,
                         drape=0.0)
            target = cen.copy()
            target.z = rng.uniform(0.2, 0.8)
            cam_dir = Matrix.Rotation(rng.uniform(-1.0, 1.0), 3, "Z") @ (-normal)
            cam_h = rng.uniform(1.2, 1.8)
            fixed_d = rng.uniform(2.0, 6.0)
    elif kind == "truck":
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
        if kind == "close":
            n_front = rng.choice([1, 1, 2, 2, 3])
        if kind == "long":
            n_front = rng.choice([1, 1, 2, 2, 3])
        if kind == "angled":
            n_front = rng.randint(3, 5)
        base_yaw = rng.uniform(0, 2 * math.pi)
        side_face = rng.random() < 0.5  # which face points along the row front
        if kind == "long":
            side_face = True  # the 1200 face looks at the camera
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
            pos += (1.25 if side_face or args.pallet_source in ("v2", "v3") else 1.05) + gap
        cs = [stack_corners_world(s) for s in front]
        allp = [p for c in cs for p in c]
        cen = sum(allp, Vector()) / len(allp)
        cen.z = 0
        depth = 1.0 if side_face else 1.2
        extent = pos
        # back row: BEHIND the front row (away from the camera), often close behind it
        if kind == "yard" or rng.random() < {"close": 0.6, "angled": 0.5}.get(kind, 0.25):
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
        p_cl = 1.0 if kind in ("yard", "close") else (0.7 if kind == "angled" else 0.5)
        n_clutter = add_clutter(rng, coll, ctx, cen, normal, row_dir, extent, front) if rng.random() < p_cl else 0
        if kind == "single":
            az = rng.uniform(-0.35, 0.35)
        elif kind in ("corner", "close"):
            az = rng.choice([-1, 1]) * rng.uniform(0.45, 1.0)
        elif kind == "long":
            az = rng.uniform(-0.3, 0.3)
        elif kind == "angled":  # row seen at 54-75 degrees off its front: the far stacks get small
            az = rng.choice([-1, 1]) * rng.uniform(0.95, 1.3)
        else:
            az = rng.choice([-1, 1]) * rng.uniform(0.2, 1.1)
        cam_dir = Matrix.Rotation(az, 3, "Z") @ (-normal)
        target = cen.copy()
        target.z = rng.uniform(0.3, 0.65) * max(s["height_mm"] for s in front) * MM
        cam_h = rng.uniform(0.9, 1.85)
        fill = rng.uniform(0.6, 1.15) if kind in ("single", "corner") else rng.uniform(0.55, 1.05)
        if max(s["height_mm"] for s in front) < 1300:  # low stacks: not photographed from up close
            fill = rng.uniform(0.35, 0.7)
        if kind == "angled":
            # aim between the near end of the row and its middle; framing for the whole row
            near_sgn = 1 if (-cam_dir).dot(row_dir) > 0 else -1
            target = cen + row_dir * near_sgn * extent * rng.uniform(0.1, 0.35)
            target.z = rng.uniform(0.35, 0.6) * max(s["height_mm"] for s in front) * MM
            cam_h = rng.uniform(1.2, 1.8)
            fill = rng.uniform(0.8, 1.1)
        if kind == "close":
            # portrait phone shot from a corner of the nearest stack at 1.5-4 m, camera 1.2-1.7 m high
            near = front[0] if az > 0 else front[-1]  # az > 0 puts the camera on the side of front[0]
            nc = Vector(near["origin"])
            target = nc.lerp(cen, rng.uniform(0.0, 0.35)) if len(front) > 1 else nc
            target.z = rng.uniform(0.35, 0.6) * near["height_mm"] * MM
            cam_h = rng.uniform(1.2, 1.7)
            fixed_d = rng.uniform(1.5, 4.0) + 0.7
            roll = 0.045
    snow_heaps = []
    if snow_level:
        front_ids = {id(s) for s in front}
        for st in stacks:
            if id(st) in front_ids or rng.random() < 0.5:
                h = add_snow_heap(rng, st, coll, ctx["snow_mat"], snow_level)
                st["snow_base"] = h
                if h and id(st) in front_ids:
                    snow_heaps.append(h)
    # camera: phone main camera (about 26 mm equivalent; sometimes 2x), distance solved for the framing
    W, H = args.res
    if args.res_mix:
        W, H = rng.choices(args.res_mix, weights=args.res_w)[0]
    if kind == "angled" and args.res_mix and rng.random() < 0.5:  # small far blocks: more pixels
        W, H = max(args.res_mix, key=lambda r: r[0] * r[1])
    scene.render.resolution_x, scene.render.resolution_y = W, H
    cam_data = bpy.data.cameras.new("cam")
    cam_data.sensor_fit = "VERTICAL"
    cam_data.sensor_height = 36
    cam_data.lens = rng.uniform(24, 29) if rng.random() < 0.85 else rng.uniform(45, 55)
    if fixed_d is not None:
        cam_data.lens = lens or rng.uniform(24, 29)
    cam = bpy.data.objects.new("cam", cam_data)
    coll.objects.link(cam)
    scene.camera = cam
    front_pts = [p for s in front for p in stack_corners_world(s)]
    d = args.cam_dist or fixed_d or 5.0
    if args.cam_h:
        cam_h = args.cam_h
        cam_data.lens = 26.0

    def place(dist):
        p = target - cam_dir * dist
        p.z = cam_h
        if fixed_d is not None:  # a phone held close is not pointed up/down by more than ~25 degrees
            lim = math.tan(math.radians(25)) * dist
            target.z = min(max(target.z, cam_h - lim), cam_h + lim)
        cam.location = p
        cam.rotation_euler = (target - p).to_track_quat("-Z", "Y").to_euler()
        bpy.context.view_layer.update()
        return p
    for _ in range(0 if (args.cam_dist or fixed_d) else 7):
        place(d)
        bb = bbox_of(scene, cam, front_pts)
        if bb is None:
            d *= 1.5
            continue
        ext = max((bb[2] - bb[0]) / W, (bb[3] - bb[1]) / H)
        d = min(max(d * ext / fill, 1.3), 25)
    pos = place(d)
    cam.rotation_euler.y += rng.gauss(0, roll)
    cam.rotation_euler.x += rng.gauss(0, 0.03) if fixed_d else 0.0
    cam_data.shift_x = rng.uniform(-0.1, 0.1)
    cam_data.shift_y = rng.uniform(-0.1, 0.08)
    bpy.context.view_layer.update()
    add_backdrop(rng, coll, pos, target, bg_imgs)
    n_bg = add_proc_background(rng, coll, pos, target) if (v3 and not bg_imgs) else 0
    shadow = None
    if light_mode == "sun_low" and handles.get("sun"):
        # low sun from behind the photographer (within 40 degrees); something far behind the photographer
        # (sheds, stacks, vehicles; invisible to the camera) shades the bottom 0.15-0.6 m of the stacks
        to_cam = (pos - target)
        to_cam.z = 0
        to_cam.normalize()
        to_sun = Matrix.Rotation(rng.uniform(-0.7, 0.7), 3, "Z") @ to_cam
        phi = math.atan2(to_sun.x, -to_sun.y)  # the sun light shines along -(to_sun) with this Z turn
        elev = handles["elev"]
        handles["sun"].rotation_euler = Euler((math.pi / 2 - elev, 0, phi), "XYZ")
        handles["sky"].sun_rotation = (phi - math.pi / 2) % (2 * math.pi)
        horiz = (pos - target)
        horiz.z = 0
        z_sh = rng.uniform(0.15, 0.6)
        add_shadow_caster(rng, coll, target, to_sun, horiz.length / max(0.3, to_sun.dot(to_cam)) + rng.uniform(1.5, 4.0),
                          elev, z_sh)
        shadow = {"z_m": round(z_sh, 2), "sun_elev_deg": round(math.degrees(elev), 1)}
    flash = False
    if kind in ("truck_back", "van_hidden") or (kind == "negative" and neg_variant == "truck"):
        # daylight coming in through the open back (sky + ground bounce), sometimes the phone flash
        al = bpy.data.lights.new("door", "AREA")
        al.shape = "RECTANGLE"
        al.size, al.size_y = tb["width"], tb["height"]
        # radiance of a bright overcast sky (~0.4-1.2 of a white world of strength 1)
        al.energy = tb["width"] * tb["height"] * math.pi * rng.uniform(0.3, 1.0)
        ao = bpy.data.objects.new("door", al)
        coll.objects.link(ao)
        ao.matrix_world = (TM @ Matrix.Translation(Vector((0, -0.3, fl + tb["height"] / 2)))
                           @ Matrix.Rotation(math.pi / 2, 4, "X"))  # area light emits along local -Z: now +y, into the body
        if rng.random() < 0.35:
            flash = True
            fd = bpy.data.lights.new("flash", "SPOT")
            fd.energy = rng.uniform(4, 15)
            fd.spot_size = math.radians(100)
            fd.shadow_soft_size = 0.01
            fo = bpy.data.objects.new("flash", fd)
            coll.objects.link(fo)
            fo.matrix_world = cam.matrix_world.copy()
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
                                    - (0.6 if ground == "snow" and kind not in ("truck_back", "van_hidden") else 0.0)
                                    + (0.2 if kind in ("truck_back", "van_hidden") else 0.0))
    expose_top = base == "shadow"
    if expose_top:  # phone exposes for the bright upper part of the stacks: the shaded base stays dark
        scene.view_settings.exposure = (rng.uniform(-0.6, 0.0) if light["sunny"] else rng.uniform(-0.3, 0.3)) \
            - (0.4 if ground == "snow" else 0.0)
    scene.render.image_settings.file_format = "PNG"
    bpy.context.view_layer.update()
    import time as _t
    t_l = _t.time()
    labels = label_scene(scene, cam, front + behind, fine=fine)
    t_l = _t.time() - t_l
    kept = [s for s in labels if s["keep"]]
    meta = {"kind": kind, "group": group if args.mix == "v4" else None, "base": base or None,
            "negative": ({"variant": neg_variant, "items": neg_items} if kind == "negative" else None),
            "snow_level_mm": round(snow_level) if snow_level else None, "snow_heaps": snow_heaps or None,
            "light_mode": light_mode or None, "base_shadow": shadow, "expose_top": expose_top, "fine_labels": fine,
            "pallet_source": psrc, "ground": ground, "light": light,
            "lens_mm": round(cam_data.lens, 1), "cam_dist_m": round(d, 2), "cam_h_m": round(cam_h, 2),
            "res": [W, H], "stacks": labels, "mix": args.mix, "n_bg_objects": n_bg, "flash": flash,
            "truck": ({"van": tb["van"], "width_m": round(tb["width"], 2), "height_m": round(tb["height"], 2),
                       "n_behind": len(behind), "hidden_bottom": tb["occ_x"] is not None}
                      if kind in ("truck_back", "van_hidden") else None), "total_front_row": sum(s["n_pallets"] for s in kept),
            "n_back_stacks": len(stacks) - len(front) - len(behind), "n_clutter": n_clutter, "label_s": round(t_l, 2)}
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
    ap.add_argument("--p-wide", type=float, default=0.55, help="v3: share of stacks made of 1200x1000 pallets")
    ap.add_argument("--pallet-source", choices=["v2", "v3", "own", "asset", "mix", "auto"], default="v2",
                    help="v2 = assets/pallet_v2.py, ~70%% generic / 30%% EPAL (default); own = procedural box "
                         "pallets of this file (EPAL + crude); asset = assets/eur_pallet.py (v1) EPAL only; "
                         "mix = v1 EPAL, own EPAL and own crude pallets mixed (the r1 render set); auto = per "
                         "scene (with --mix v4: v3 for 'plain' scenes, v3 with --p-v3 otherwise v2 for the rest)")
    ap.add_argument("--p-v3", type=float, default=0.5, help="--pallet-source auto, --mix v4: share of v3 pallets "
                                                             "in the base/angled/van_hidden scenes")
    ap.add_argument("--rot-block-stacks", type=float, default=0.17,
                    help="v3: share of stacks allowed to use a rotated-block pallet (when the scene library has one)")
    ap.add_argument("--base", choices=["", "snow", "shadow"], default="",
                    help="force the stack-base variant (fourth run): snow buries the base, shadow = dark base")
    ap.add_argument("--fine", action="store_true", help="fourth-run label refinements without --mix v4")
    ap.add_argument("--asset-lib-size", type=int, default=0, help="pallets built per scene (default v2: 14, v1: 4)")
    ap.add_argument("--cam-dist", type=float, default=0.0, help="preview: fixed camera distance (m)")
    ap.add_argument("--cam-h", type=float, default=0.0, help="preview: fixed camera height (m)")
    ap.add_argument("--kind", default="", help="force a scene kind (single/corner/row/yard/truck; v3 also "
                                                "truck_back/close/long; v4 also angled/van_hidden)")
    ap.add_argument("--mix", choices=sorted(SCENE_MIX), default="v3",
                    help="scene mix and stacking: v2 = second run (pure pairs), v3 = third run (default), "
                         "v4 = fourth run (v3 stacking + snow/shadow bases, angled rows, vans with hidden "
                         "bottoms; exact stack boxes, see label_scene)")
    ap.add_argument("--res-mix", default="", help="per-image random resolution, e.g. 768x1024:0.6,960x1280:0.4")
    ap.add_argument("--no-render", action="store_true", help="labels/meta only (for checking scene logic)")
    args = ap.parse_args(argv)
    args.res = tuple(int(v) for v in args.res.split("x"))
    args.res_w = []
    if args.res_mix:
        rm = [t.split(":") for t in args.res_mix.split(",")]
        args.res_mix = [tuple(int(v) for v in r[0].split("x")) for r in rm]
        args.res_w = [float(r[1]) if len(r) > 1 else 1.0 for r in rm]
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
        if not any(s["keep"] for s in meta["stacks"]) and meta["kind"] != "negative":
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
