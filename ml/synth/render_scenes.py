"""Procedural renderer of nested pallet stacks with automatic labels.

Runs INSIDE Blender (tested with Blender 4.0, Cycles on CPU):

    blender -b -P ml/synth/render_scenes.py -- --out OUT_DIR --start 0 --n 50 --seed 1 \
        [--assets ASSET_DIR] [--res 600x800] [--samples 16]

For every scene it writes
    OUT_DIR/images/stackNNNNN_01.jpg      phone-like portrait render (noise + JPEG)
    OUT_DIR/labels/stackNNNNN_01.txt      YOLO: class 0 = stack (front row), 1 = block (edge blocks)
    OUT_DIR/meta/stackNNNNN_01.json       exact per-stack pallet count, orientation, pairs, boxes

Geometry (millimetres, EUR 1200 x 800 x 144): x runs along 1200, y along 800, z up.
A nested pair = lower pallet upside down (deck on the floor, blocks pointing up) and an upper
pallet face up, shifted by s (145..227 mm) along y so that its block rows fall into the gaps of the
lower one. The upper pallet's bottom boards rest on the lower pallet's stringer boards, so a pair is
188 mm high instead of 288. Every pallet has one corner block on each vertical edge of the stack.

Labels are computed from the 3D scene: boxes are projected with the camera and every edge block is
ray-cast on a grid of points on its camera-facing faces, so blocks the camera cannot see are not
labelled.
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
BOT_Y = [(0, 100), (327.5, 472.5), (700, 800)]          # bottom boards / block rows across 800
BLK_X = [(0, 145), (527.5, 672.5), (1055, 1200)]          # block columns along 1200
DECK_W = [145, 100, 145, 100, 145]


def pallet_parts(rng, block_h=78.0, board_t=22.0, variant="eur"):
    """Return list of (kind, (x0,x1,y0,y1,z0,z1), tag) for a face-up pallet, plus total height."""
    t = board_t
    parts = []
    for iy, (y0, y1) in enumerate(BOT_Y):
        parts.append(("board", (0, 1200, y0, y1, 0, t), f"bottom{iy}"))
    for ix, (x0, x1) in enumerate(BLK_X):
        for iy, (y0, y1) in enumerate(BOT_Y):
            parts.append(("block", (x0, x1, y0, y1, t, t + block_h), (ix, iy)))
        parts.append(("board", (x0, x1, 0, 800, t + block_h, 2 * t + block_h), f"stringer{ix}"))
    if variant == "eur":
        widths = DECK_W
    else:  # non-standard: 4..7 deck boards of random widths
        k = rng.randint(4, 7)
        widths = [rng.uniform(90, 150) for _ in range(k)]
    gap = (800 - sum(widths)) / (len(widths) - 1)
    y = 0.0
    for i, w in enumerate(widths):
        parts.append(("board", (0, 1200, y, y + w, 2 * t + block_h, 3 * t + block_h), f"deck{i}"))
        y += w + gap
    return parts, 3 * t + block_h


# ---------------------------------------------------------------- materials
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
    # per-board tone variation: ramp over Object Info random between darker/lighter tones
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    r, g, b = base_rgb
    spread = rng.uniform(0.15, 0.45)
    ramp.color_ramp.elements[0].color = (r * (1 - spread), g * (1 - spread), b * (1 - spread * 1.1), 1)
    ramp.color_ramp.elements[1].color = (min(1, r * (1 + spread)), min(1, g * (1 + spread)), min(1, b * (1 + spread * 0.8)), 1)
    # some boards grey / dark (weathered)
    e = ramp.color_ramp.elements.new(rng.uniform(0.75, 0.97))
    grey = rng.uniform(0.12, 0.35)
    e.color = (grey, grey * 0.95, grey * 0.85, 1)
    ramp.color_ramp.interpolation = "CONSTANT" if rng.random() < 0.5 else "LINEAR"
    nt.links.new(info.outputs["Random"], ramp.inputs[0])
    # grain: stretched noise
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
    # optional photo wood patch (domain randomisation)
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
    # small bump for grain/end-grain roughness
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
        # backgrounds are photos: make them emissive so lighting does not change them much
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


def build_asset_library(rng, n=8, snow=False):
    """Build n pallets with assets/eur_pallet.py once per scene and bake them to plain meshes.

    The asset builds ONE pallet per call (and replaces the previous one), so every pallet is baked
    (modifiers and boolean nail seats applied) into shared mesh data; stacks then reuse that data
    with per-instance transforms. Per-object colour (drives the grain offset in its material) and
    the block_id custom property are copied to every instance.
    """
    if ASSET_DIR not in sys.path:
        sys.path.insert(0, ASSET_DIR)
    import eur_pallet as E
    lib = []
    for k in range(n):
        variant = rng.choices(["fresh", "brown", "gray", "mixed", "black"], weights=[3, 4, 2, 5, 0.5])[0]
        defects = {}
        for key, pr in (("missing_board", 0.08), ("missing_block", 0.05), ("chip", 0.3), ("crack", 0.3), ("skew", 0.1)):
            if rng.random() < pr:
                defects[key] = True
        E.build_pallet(variant, defects, rng.randrange(1 << 30))
        E.set_layers(epal=rng.random() < 0.6, paint=rng.random() < 0.25, snow=snow and rng.random() < 0.6,
                     dirt=rng.random() < 0.4)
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
    objs, corner = [], {}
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
            ix, iy = (bid - 1) % 3, (bid - 1) // 3
            if ix in (0, 2) and iy in (0, 2):
                corner[(ix, iy)] = ob
    return objs, corner

# ---------------------------------------------------------------- scene helpers
def add_box(name, x0, x1, y0, y1, z0, z1, mat, parent_mat, coll):
    """Box in stack-local mm coords, transformed by parent_mat (world)."""
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    coll.objects.link(ob)
    ob.data.materials.append(mat)
    loc = Vector(((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2)) * MM
    scl = Vector((x1 - x0, y1 - y0, z1 - z0)) * MM
    ob.matrix_world = parent_mat @ Matrix.Translation(loc) @ Matrix.Diagonal((*scl, 1.0))
    return ob


def build_stack(rng, n_pallets, origin, yaw, mats, coll, stack_id, img_paths, asset_lib=None):
    """Build one nested stack. Returns dict with metadata and per-pallet corner-block objects."""
    use_asset = bool(asset_lib)
    block_h = 78 if use_asset else rng.choice([78, 78, 78, 78, 70, 90, 95])
    board_t = 22 if use_asset else rng.choice([22, 22, 22, 20, 25])
    variant = "asset" if use_asset else ("eur" if rng.random() < 0.8 else "nonstd")
    shift = rng.uniform(145, 227)
    shift_sign = rng.choice([-1, 1])
    mat = wood_material(f"wood_{stack_id}", rng.choice(mats["wood_tones"]), img_paths, rng)
    paint = mats["paint"]
    # origin = centre of the footprint on the floor
    centre_local = Vector((600, 400 + shift * shift_sign / 2, 0)) * MM
    stack_mat = Matrix.Translation(Vector(origin)) @ Matrix.Rotation(yaw, 4, "Z") @ Matrix.Translation(-centre_local)
    parts, h = pallet_parts(rng, block_h, board_t, variant)
    pair_h = h + board_t * 2  # upper pallet sits on lower pallet's stringers
    pallets = []
    objects = []
    z = 0.0
    n_pairs = n_pallets // 2
    single_top = n_pallets % 2 == 1
    lean = Vector((rng.gauss(0, 4), rng.gauss(0, 4)))  # mm per pallet drift (leaning stack)
    for p in range(n_pallets):
        in_pair = p % 2  # 0 = lower (upside down), 1 = upper (face up)
        flipped = in_pair == 0
        if p == n_pallets - 1 and single_top:
            flipped = rng.random() < 0.5
        dy = shift * shift_sign if in_pair == 1 else 0.0
        jx, jy = rng.gauss(0, 12) + lean.x * p, rng.gauss(0, 12) + lean.y * p
        rot = math.radians(rng.gauss(0, 0.8))
        if in_pair == 0:
            z0 = z
        else:
            z0 = z + 2 * board_t  # rests on lower pallet's stringers
        local = (Matrix.Translation(Vector((jx + 600, jy + dy + 400, z0)) * MM) @ Matrix.Rotation(rot, 4, "Z")
                 @ Matrix.Translation(Vector((-600, -400, 0)) * MM))
        if flipped:
            local = local @ Matrix.Translation(Vector((0, 0, h)) * MM) @ Matrix.Diagonal((1, 1, -1, 1))
        M = stack_mat @ local
        if use_asset:
            objs, corner = add_asset_pallet(rng.choice(asset_lib), M, coll, f"s{stack_id}p{p}_")
            objects += objs
            pallets.append({"index": p, "flipped": flipped, "corner": corner})
            if in_pair == 1:
                z += pair_h
            elif p == n_pallets - 1:
                z += h
            continue
        corner = {}
        missing_deck = rng.random() < 0.08
        for kind, (x0, x1, y0, y1, a, b), tag in parts:
            if kind == "board" and missing_deck and tag in ("deck1", "deck3") and rng.random() < 0.5:
                continue
            if kind == "block" and tag[1] == 1 and tag[0] == 1 and rng.random() < 0.03:
                continue  # missing centre block (broken pallet)
            m_use = paint if (kind == "block" and rng.random() < 0.02) else mat
            ob = add_box(f"s{stack_id}p{p}{kind}{tag}", x0, x1, y0, y1, a, b, m_use, M, coll)
            ob.pass_index = 1
            objects.append(ob)
            if kind == "block" and tag[0] in (0, 2) and tag[1] in (0, 2):
                corner[(tag[0], tag[1])] = ob
        pallets.append({"index": p, "flipped": flipped, "corner": corner})
        if in_pair == 1:
            z += pair_h
        elif p == n_pallets - 1:
            z += h
    return {
        "stack_id": stack_id, "n_pallets": n_pallets, "n_pairs": n_pairs, "single_top": single_top,
        "origin": list(origin), "yaw": yaw, "height_mm": z, "shift_mm": shift * shift_sign,
        "block_h": block_h, "variant": variant, "pallets": pallets,
        "footprint": (stack_mat, 1200, 800 + shift, z), "objects": objects,
    }


def stack_corners_world(st):
    M, L, W, H = st["footprint"]
    sgn = 1 if st["shift_mm"] > 0 else -1
    y0, y1 = (0, W) if sgn > 0 else (-(W - 800), 800)
    pts = []
    for x in (0, L):
        for y in (y0, y1):
            for z in (0, H):
                pts.append(M @ (Vector((x, y, z)) * MM))
    return pts


# ---------------------------------------------------------------- labelling
def project(scene, cam, p):
    v = world_to_camera_view(scene, cam, p)
    W = scene.render.resolution_x
    H = scene.render.resolution_y
    return v.x * W, (1 - v.y) * H, v.z


def block_visibility(scene, cam, ob, depsgraph, grid=4):
    """Fraction of sample points on the camera-facing faces of ob that the camera sees,
    and image-space bbox of the visible points."""
    cam_loc = cam.matrix_world.translation
    W = scene.render.resolution_x
    H = scene.render.resolution_y
    M = ob.matrix_world
    bb = [Vector(c) for c in ob.bound_box]
    lo = Vector((min(c[0] for c in bb), min(c[1] for c in bb), min(c[2] for c in bb)))
    hi = Vector((max(c[0] for c in bb), max(c[1] for c in bb), max(c[2] for c in bb)))
    mid, half = (lo + hi) / 2, (hi - lo) / 2

    def to_local(u):  # unit-cube coords (-0.5..0.5) -> object-local bound box
        return Vector((mid[i] + 2 * u[i] * half[i] for i in range(3)))
    tot = vis = 0
    xs, ys = [], []
    for axis in range(3):
        for sgn in (-1, 1):
            n_local = Vector((0, 0, 0))
            n_local[axis] = sgn
            c_local = n_local * 0.5
            c = M @ to_local(c_local)
            n = (M.to_3x3().inverted().transposed() @ n_local).normalized()
            if n.dot(cam_loc - c) <= 0:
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


def label_scene(scene, cam, stacks, min_block_px=10, min_vis=0.35):
    depsgraph = bpy.context.evaluated_depsgraph_get()
    W = scene.render.resolution_x
    H = scene.render.resolution_y
    cam_loc = cam.matrix_world.translation
    out = []
    for st in stacks:
        pts = [ob.matrix_world @ Vector(c) for ob in st["objects"] for c in ob.bound_box]
        bb = bbox_of(scene, cam, pts)
        if bb is None:
            continue
        x0, y0, x1, y1 = bb
        area = (x1 - x0) * (y1 - y0)
        cx0, cy0, cx1, cy1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        if cx1 <= cx0 or cy1 <= cy0 or (cx1 - cx0) * (cy1 - cy0) < 0.4 * area:
            continue
        # orientation: which face the camera looks at more squarely (stack-local x axis = 1200 length)
        M = st["footprint"][0]
        centre = M @ (Vector((600, 400, st["height_mm"] / 2)) * MM)
        view = (cam_loc - centre)
        view.z = 0
        view.normalize()
        ax = (M.to_3x3() @ Vector((1, 0, 0))).normalized()
        cosx = abs(view.dot(ax))  # 1 -> looking at the 800 end (face view: both pallets' blocks)
        orientation = "face" if cosx > 0.7071 else "side"
        # best vertical edge: the corner whose edge blocks are visible the most
        best = None
        for cx in (0, 2):
            for cy in (0, 2):
                boxes = []
                score = 0.0
                for pal in st["pallets"]:
                    ob = pal["corner"].get((cx, cy))
                    if ob is None:
                        continue
                    frac, vb = block_visibility(scene, cam, ob, depsgraph)
                    score += frac
                    if vb is None or frac < min_vis:
                        continue
                    full = bbox_of(scene, cam, [ob.matrix_world @ Vector(c) for c in ob.bound_box])
                    # visible part: sample bbox grown by half a grid cell, clipped to the full box
                    gx = (full[2] - full[0]) / 8
                    gy = (full[3] - full[1]) / 8
                    b = (max(full[0], vb[0] - gx), max(full[1], vb[1] - gy), min(full[2], vb[2] + gx), min(full[3], vb[3] + gy))
                    b = (max(0, b[0]), max(0, b[1]), min(W, b[2]), min(H, b[3]))
                    if (b[2] - b[0]) < min_block_px or (b[3] - b[1]) < min_block_px * 0.7:
                        continue
                    boxes.append({"pallet": pal["index"], "box": [round(v, 1) for v in b], "vis": round(frac, 2)})
                key = (len(boxes), score)
                if best is None or key > best[0]:
                    best = (key, (cx, cy), boxes)
        out.append({
            "stack_id": st["stack_id"], "n_pallets": st["n_pallets"], "n_pairs": st["n_pairs"],
            "single_top": st["single_top"], "orientation": orientation, "cos_face": round(cosx, 3),
            "box": [round(cx0, 1), round(cy0, 1), round(cx1, 1), round(cy1, 1)],
            "truncated": (cx1 - cx0) * (cy1 - cy0) < 0.98 * area,
            "edge": list(best[1]), "blocks": best[2], "n_visible_edge_blocks": len(best[2]),
            "variant": st["variant"], "height_mm": round(st["height_mm"]),
        })
    return out


# ---------------------------------------------------------------- scene generation
WOOD_TONES = [(0.62, 0.40, 0.18), (0.72, 0.50, 0.26), (0.55, 0.36, 0.17), (0.66, 0.52, 0.33),
              (0.45, 0.36, 0.26), (0.78, 0.60, 0.36), (0.58, 0.48, 0.38), (0.70, 0.45, 0.22)]


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def setup_world(rng, scene):
    world = bpy.data.worlds.new("w")
    scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    bg = nt.nodes["Background"]
    sunny = rng.random() < 0.55
    if sunny:
        sky = nt.nodes.new("ShaderNodeTexSky")
        sky.sky_type = "NISHITA"
        sky.sun_elevation = math.radians(rng.uniform(8, 55))
        sky.sun_rotation = rng.uniform(0, 2 * math.pi)
        sky.sun_intensity = rng.uniform(0.3, 1.0)
        sky.air_density = rng.uniform(0.5, 2)
        sky.dust_density = rng.uniform(0.5, 4)
        nt.links.new(sky.outputs[0], bg.inputs[0])
        bg.inputs[1].default_value = rng.uniform(0.15, 0.35)
        sun_elev, sun_rot = sky.sun_elevation, sky.sun_rotation
    else:
        g = rng.uniform(0.6, 0.9)
        bg.inputs[0].default_value = (g, g, g * rng.uniform(1.0, 1.1), 1)
        bg.inputs[1].default_value = rng.uniform(0.6, 1.3)
        sun_elev, sun_rot = None, None
    if sunny:
        sd = bpy.data.lights.new("sun", "SUN")
        sd.energy = rng.uniform(1.5, 3.5)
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
    dist = rng.uniform(12, 25)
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
    """Open box-truck body: floor at ~1.1 m, dark interior, open towards -y (local)."""
    M = Matrix.Translation(Vector(origin)) @ Matrix.Rotation(yaw, 4, "Z")
    g = rng.uniform(0.05, 0.2)
    inner = simple_material("truck_in", (g * 1.0, g * 0.8, g * 0.6), 0.9, noise_scale=3, noise_amt=0.3)
    outer = simple_material("truck_out", (rng.uniform(.4, .7),) * 3, 0.5, noise_scale=2, noise_amt=0.2)
    fl = 1.1
    t = 0.05
    specs = [
        ((-width / 2 - t, width / 2 + t), (0, depth), (fl - 0.25, fl), outer),  # floor slab
        ((-width / 2 - t, -width / 2), (0, depth), (fl, fl + height), inner),   # left wall
        ((width / 2, width / 2 + t), (0, depth), (fl, fl + height), inner),     # right wall
        ((-width / 2 - t, width / 2 + t), (0, depth), (fl + height, fl + height + t), inner),  # roof
        ((-width / 2, width / 2), (depth, depth + t), (fl, fl + height), inner),  # front wall
        ((-width / 2 - t, width / 2 + t), (-0.02, 0.02), (fl - 0.45, fl - 0.15), outer),  # bumper
    ]
    for (x0, x1), (y0, y1), (z0, z1), m in specs:
        add_box("truck", x0 / MM, x1 / MM, y0 / MM, y1 / MM, z0 / MM, z1 / MM, m, M, coll)
    # open door leaves
    for sx in (-1, 1):
        ang = rng.uniform(0.3, 1.5) * sx
        D = M @ Matrix.Translation(Vector((sx * width / 2, 0, 0))) @ Matrix.Rotation(-ang, 4, "Z")
        x0, x1 = (0, sx * width / 2) if sx > 0 else (sx * width / 2, 0)
        add_box("door", x0 / MM, x1 / MM, -0.04 / MM, 0, fl / MM, (fl + height) / MM, outer, D, coll)
    return M, fl


def make_scene(rng, idx, args, wood_imgs, bg_imgs):
    clear_scene()
    scene = bpy.context.scene
    coll = scene.collection
    mats = {"wood_tones": WOOD_TONES,
            "paint": simple_material("paint", rng.choice([(0.1, 0.5, 0.15), (0.7, 0.1, 0.1), (0.1, 0.2, 0.6)]), 0.7)}
    light = setup_world(rng, scene)
    kind = rng.choices(["single", "corner", "row", "truck"], weights=[3, 2, 3, 2])[0]
    ground = rng.choice(["dirt", "dirt", "snow", "asphalt", "sand"])
    if kind != "truck" or rng.random() < 0.9:
        add_ground(rng, scene, coll, "asphalt" if kind == "truck" and rng.random() < 0.6 else ground)

    asset_lib = None
    if args.pallet_source in ("asset", "mix"):
        asset_lib = build_asset_library(rng, n=args.asset_lib_size, snow=ground == "snow")

    def pick_lib():
        # per stack: asset pallets, own procedural pallets, or (mix) either
        if args.pallet_source == "asset" or (args.pallet_source == "mix" and rng.random() < 0.5):
            return asset_lib
        return None

    def count():
        r = rng.random()
        if r < 0.45:
            return 20
        if r < 0.70:
            return 25
        if r < 0.85:
            return rng.randint(8, 12)
        return rng.randint(5, 26)

    stacks = []
    sid = 0
    front = []
    if kind == "truck":
        tyaw = rng.uniform(-0.1, 0.1)
        TM, fl = add_truck(rng, coll, (0, 0, 0), tyaw)
        # two stacks side by side near the opening; each independently face or side oriented
        for k, cx in enumerate((-0.62, 0.62)):
            n = rng.choice([25, 25, 24, 26, 20, 22])
            side = rng.random() < 0.5  # True: the 1200 face looks out of the truck (side view)
            yaw = tyaw + (0 if side else math.pi / 2) + rng.gauss(0, 0.02)
            o = TM @ Vector((cx + rng.uniform(-0.04, 0.04), (0.5 if side else 0.6) + rng.uniform(0.03, 0.3), fl))
            st = build_stack(rng, n, o, yaw, mats, coll, sid, wood_imgs, pick_lib())
            stacks.append(st)
            front.append(st)
            sid += 1
        target = TM @ Vector((0, 0.3, fl + 1.2))
        az = rng.uniform(-0.35, 0.35)
        cam_dir = Matrix.Rotation(tyaw + az, 3, "Z") @ Vector((0, 1, 0))  # looking into the open back
        cam_h = rng.uniform(1.4, 1.9)
    else:
        n_front = 1 if kind in ("single", "corner") else rng.randint(2, 4)
        base_yaw = rng.uniform(0, 2 * math.pi)
        side_face = rng.random() < 0.5  # which face points along the row front
        gap = rng.uniform(0.02, 0.6)
        pos = 0.0
        for k in range(n_front):
            n = count() if k == 0 or rng.random() < 0.3 else front[0]["n_pallets"]
            row_dir = Vector((math.cos(base_yaw), math.sin(base_yaw), 0))
            yaw = base_yaw + (0 if side_face else math.pi / 2) + rng.gauss(0, 0.03)
            o = row_dir * pos + Vector((rng.gauss(0, 0.05), rng.gauss(0, 0.05), 0))
            st = build_stack(rng, n, o, yaw, mats, coll, sid, wood_imgs, pick_lib())
            stacks.append(st)
            front.append(st)
            sid += 1
            pos += (1.2 if side_face else 1.0) + gap
        # centre of the front row
        cs = [stack_corners_world(s) for s in front]
        allp = [p for c in cs for p in c]
        cen = sum(allp, Vector()) / len(allp)
        normal = Vector((-math.sin(base_yaw), math.cos(base_yaw), 0))  # row front direction
        # distractor back-row stacks
        if rng.random() < 0.4:
            for k in range(rng.randint(1, 4)):
                o = cen + normal * rng.uniform(2.6, 5.0) * -1 + Vector((math.cos(base_yaw), math.sin(base_yaw), 0)) * rng.uniform(-3, 3)
                st = build_stack(rng, rng.randint(6, 25), o, base_yaw + rng.choice([0, math.pi / 2]), mats, coll, 100 + k, wood_imgs, pick_lib())
                stacks.append(st)
        if kind == "single":
            az = rng.uniform(-0.3, 0.3)
        elif kind == "corner":
            az = rng.choice([-1, 1]) * rng.uniform(0.5, 1.0)
        else:
            az = rng.choice([-1, 1]) * rng.uniform(0.3, 1.1)
        cam_dir = Matrix.Rotation(az, 3, "Z") @ (-normal)
        target = cen.copy()
        target.z = rng.uniform(0.35, 0.6) * max(s["height_mm"] for s in front) * MM
        cam_h = rng.uniform(1.3, 1.9)
    # camera
    W, H = args.res
    scene.render.resolution_x, scene.render.resolution_y = W, H
    cam_data = bpy.data.cameras.new("cam")
    cam_data.sensor_fit = "VERTICAL"
    cam_data.sensor_height = 36
    cam_data.lens = rng.uniform(26, 34)  # ~ phone main camera in portrait (36 mm vertical)
    cam = bpy.data.objects.new("cam", cam_data)
    coll.objects.link(cam)
    scene.camera = cam
    fill = rng.uniform(0.55, 0.95)
    if kind == "truck":
        d = rng.uniform(3.5, 6.5)
    elif kind == "row":
        d = rng.uniform(3.0, 8.0)
    else:
        d = rng.uniform(2.2, 5.5)
    front_pts = [p for s in front for p in stack_corners_world(s)]
    for _ in range(5):
        pos = target - cam_dir * d
        pos.z = cam_h
        cam.location = pos
        cam.rotation_euler = (target - pos).to_track_quat("-Z", "Y").to_euler()
        bpy.context.view_layer.update()
        bb = bbox_of(scene, cam, front_pts)
        if bb is None:
            d *= 1.5
            continue
        ext = max((bb[2] - bb[0]) / W, (bb[3] - bb[1]) / H)
        cam_data.lens = min(max(cam_data.lens * fill / ext, 18), 90)
    pos = target - cam_dir * d
    pos.z = cam_h
    cam.location = pos
    cam.rotation_euler = (target - pos).to_track_quat("-Z", "Y").to_euler()
    cam.rotation_euler.y += rng.gauss(0, 0.02)
    # shift the target a little so stacks are not always centred
    cam_data.shift_x = rng.uniform(-0.08, 0.08)
    cam_data.shift_y = rng.uniform(-0.08, 0.05)
    bpy.context.view_layer.update()
    add_backdrop(rng, coll, pos, target, bg_imgs)
    # render settings
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = args.samples
    # the Ubuntu Blender build has no OpenImageDenoise: render without the denoiser, adaptive sampling on;
    # residual noise is smoothed in postprocess.py and looks like phone sensor noise anyway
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
    scene.view_settings.exposure = rng.uniform(-0.9, 0.0) - (0.4 if ground == "snow" else 0.0)
    scene.render.image_settings.file_format = "PNG"
    bpy.context.view_layer.update()
    import time as _t
    t_l = _t.time()
    labels = label_scene(scene, cam, front)
    t_l = _t.time() - t_l
    meta = {"kind": kind, "pallet_source": args.pallet_source, "ground": ground, "light": light, "lens_mm": cam_data.lens, "cam_dist_m": round(d, 2),
            "res": [W, H], "stacks": labels, "total_front_row": sum(s["n_pallets"] for s in labels),
            "n_distractor_stacks": len(stacks) - len(front), "label_s": round(t_l, 2)}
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
    ap.add_argument("--res", default="480x640")
    ap.add_argument("--samples", type=int, default=12)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--pallet-source", choices=["own", "asset", "mix"], default="own",
                    help="own = procedural boxes in this file; asset = assets/eur_pallet.py; mix = per stack")
    ap.add_argument("--asset-lib-size", type=int, default=6)
    args = ap.parse_args(argv)
    args.res = tuple(int(v) for v in args.res.split("x"))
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
        if not meta["stacks"]:
            print(f"[synth] {name}: no front-row stack in view, skipped")
            continue
        scene.render.filepath = os.path.join(args.out, "raw", name + ".png")
        t1 = time.time()
        bpy.ops.render.render(write_still=True)
        meta["render_only_s"] = round(time.time() - t1, 2)
        meta["render_s"] = round(time.time() - t0, 2)
        meta["name"] = name
        with open(os.path.join(args.out, "meta", name + ".json"), "w") as f:
            json.dump(meta, f, indent=1)
        print(f"[synth] {name} kind={meta['kind']} total={meta['total_front_row']} t={meta['render_s']}s")


if __name__ == "__main__":
    main()
