# Blender worker for the Synthetic Data Workspace: builds and renders the scenes
# that workspace/scene.py planned. It runs inside Blender's own Python through
# BlenderProc, so it must not import the workspace package:
#
#     blenderproc run workspace/blender_worker.py <job.json> <out_dir>
#     blenderproc run workspace/blender_worker.py --check
#
# For each planned sample it writes into out_dir:
#
#     sample_0007.rgb    raw RGB bytes, width x height x 3
#     sample_0007.ids    raw bytes, one per pixel: 0 = no labelled object, k = the config's k-th object
#     sample_0007.depth  raw float32 per pixel: distance from the camera plane in metres (for the diffusion pass)
#     sample_0007.json   per object: visible pixels, the box around them, visible share (written last)
#
# Generated textures (Phase 4): job["textures"] lists the swatch files per surface (table, wall,
# floor, finish), and each scene's "textures" says which swatch each surface uses, shifted and
# turned how. They are image textures with box projection (no UV unwrap) and a little bump.
#
# BlenderProc requires `import blenderproc` to be the first import of the script.
import blenderproc as bproc

import json
import math
import os
import random
import sys
import time

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

VISIBILITY_POINTS = 400  # surface points per object used to estimate how much of it is visible
KEY_LIGHT_WATTS = 70
AWAY = [0.0, 0.0, -50.0]  # where objects that aren't in a scene wait (far below the floor, out of every view)
POSE_TILT = {"upright": 0.0, "side": math.pi / 2, "upside_down": math.pi}


def main() -> None:
    if "--check" in sys.argv:
        bproc.init()
        use_gpu_only()
        print("WORKER_READY", bpy.app.version_string, bpy.context.preferences.addons["cycles"].preferences.compute_device_type, flush=True)
        return

    job_path, out_dir = sys.argv[-2], sys.argv[-1]
    with open(job_path, encoding="utf-8") as f:
        job = json.load(f)

    bproc.init()
    use_gpu_only()
    bproc.renderer.set_max_amount_of_samples(job["samples_per_pixel"])
    bproc.renderer.set_denoiser("INTEL")
    bproc.renderer.set_light_bounces(diffuse_bounces=3, glossy_bounces=3, max_bounces=6, transmission_bounces=4, transparent_max_bounces=4)
    bproc.camera.set_resolution(job["width"], job["height"])
    bpy.context.scene.view_settings.view_transform = "AgX"
    bpy.context.scene.view_settings.look = "AgX - Medium High Contrast"

    table, surfaces, room = build_room()
    generated = GeneratedTextures(job.get("textures") or {})
    objects = [build_object(i, model, job["models"][model]) for i, model in enumerate(job["objects"])]
    distractors = [build_distractor(i, d["type"], d["size"]) for i, d in enumerate(job["distractors"])]
    bproc.renderer.enable_segmentation_output(map_by=["category_id"], default_values={"category_id": 0})
    bproc.renderer.enable_depth_output(activate_antialiasing=False)
    key, fill = make_lights()
    surfaces_points = [surface_points(obj) for obj, _ in objects]

    for scene in job["scenes"]:
        started = time.time()
        bproc.utility.reset_keyframes()
        textures = scene.get("textures") or {}
        table.replace_materials(generated.material("table", textures["table"]) if "table" in textures else surfaces[scene["table"]])
        for name, (obj, plain) in room.items():
            obj.replace_materials(generated.material(name, textures[name]) if name in textures else plain)
        finishes = textures.get("finish") or [None] * len(objects)
        for (obj, look), spec, finish in zip(objects, scene["objects"], finishes):
            dress(look, spec)
            generated.finish(look, finish)
            place(obj, spec if spec["present"] else None)
        shown = {d["slot"]: d for d in scene["distractors"]}
        for slot, (obj, look) in enumerate(distractors):
            if slot in shown:
                dress(look, {"colour": shown[slot]["colour"], "pattern": None, "pattern_colour": None, "gloss_change": 0.0})
            place(obj, shown.get(slot))
        cam = set_camera(scene["camera"])
        set_lights(key, fill, scene["lights"], cam["target"])
        for (obj, _), spec in zip(objects, scene["objects"]):
            if spec["present"] and spec["push_out"]:
                push_out_of_frame(obj, spec["push_out"], cam, job["width"])
        bpy.context.scene.cycles.seed = scene["seed"]

        data = bproc.renderer.render()
        rendered = time.time()
        rgb = np.ascontiguousarray(data["colors"][0][:, :, :3], dtype=np.uint8)
        ids = np.ascontiguousarray(data["category_id_segmaps"][0], dtype=np.uint8)
        depth = np.ascontiguousarray(data["depth"][0], dtype=np.float32)
        stats = []
        for k, ((obj, _), surface, spec) in enumerate(zip(objects, surfaces_points, scene["objects"]), start=1):
            if not spec["present"]:
                stats.append({"pixels": 0, "bbox": None, "visible": 0.0})
            else:
                stats.append(object_stats(k, ids, visible_share(obj, surface, cam["origin"], job["width"], job["height"])))
        info = {"objects": stats, "seconds": round(time.time() - started, 3), "render_seconds": round(rendered - started, 3)}
        write_sample(out_dir, scene["index"], rgb, ids, depth, info)


def use_gpu_only() -> None:
    """BlenderProc turns on the GPU and the CPU together; on Apple silicon the GPU alone is faster."""
    bproc.renderer.set_render_devices()
    preferences = bpy.context.preferences.addons["cycles"].preferences
    if bpy.context.scene.cycles.device == "GPU":
        for device in preferences.devices:
            device.use = device.type != "CPU"


# ---------- the room ----------


def build_room():
    table = bproc.object.create_primitive("CUBE")
    table.set_scale([0.7, 0.45, 0.02])  # 1.4 m x 0.9 m, 4 cm thick
    table.set_location([0, 0, -0.02])  # the top is at z = 0

    floor = bproc.object.create_primitive("PLANE")
    floor.set_scale([4, 4, 1])
    floor.set_location([0, 0, -0.75])
    floor_plain = bproc.types.Material(plain_material("floor", (0.32, 0.30, 0.28), 0.8))
    floor.replace_materials(floor_plain)

    wall = bproc.object.create_primitive("PLANE")
    wall.set_scale([4, 2, 1])
    wall.set_location([0, 1.2, 0.5])
    wall.set_rotation_euler([math.pi / 2, 0, 0])
    wall_plain = bproc.types.Material(plain_material("wall", (0.78, 0.77, 0.74), 0.9))
    wall.replace_materials(wall_plain)

    surfaces = {
        "dark_wood": wood_material("dark_wood", (0.11, 0.05, 0.02), (0.30, 0.15, 0.065)),
        "light_wood": wood_material("light_wood", (0.33, 0.19, 0.085), (0.62, 0.42, 0.22)),
        "grey_laminate": plain_material("grey_laminate", (0.16, 0.16, 0.16), 0.35),
        "white_laminate": plain_material("white_laminate", (0.72, 0.72, 0.70), 0.25),
        "granite": granite_material(),
        "checked_cloth": checked_material(),
    }
    room = {"wall": (wall, wall_plain), "floor": (floor, floor_plain)}
    return table, {key: bproc.types.Material(material) for key, material in surfaces.items()}, room


# ---------- generated textures (Phase 4) ----------

# Surface: (object scale in metres per object unit, tile size in metres, roughness, bump strength). The table is a cube
# scaled to 1.4 x 0.9 x 0.04 m, the wall a plane scaled to 8 x 4 m, the floor one scaled to 8 x 8 m. Tile sizes match
# textures.SURFACES.
SURFACE_LOOK = {
    "table": ((0.7, 0.45, 0.02), 0.6, 0.45, 0.25),
    "wall": ((4.0, 2.0, 1.0), 1.2, 0.85, 0.35),
    "floor": ((4.0, 4.0, 1.0), 1.0, 0.7, 0.3),
}
FINISH_TILE = 0.15  # m: a finish repeats about twice up a bottle
# A finish multiplies the object's colour by 1 + FINISH_CONTRAST x (the swatch's brightness / its mean - 1): the swatch's
# light and dark pattern, stretched (most swatches only vary by about +-10%, which was invisible at first), around 1 so
# the object keeps its own colour.
FINISH_CONTRAST, FINISH_BUMP = 2.5, 0.5


class GeneratedTextures:
    """One image-texture material per room surface (its image swapped per sample), and the swatch images for finishes."""

    def __init__(self, files: dict):
        self.swatches = {surface: [bpy.data.images.load(f["path"], check_existing=True) for f in entries]
                         for surface, entries in files.items()}
        self.gains = {surface: [f["gain"] for f in entries] for surface, entries in files.items()}
        self.looks = {}
        for surface, (scale, tile, roughness, bump) in SURFACE_LOOK.items():
            if self.swatches.get(surface):
                look = image_material(f"generated_{surface}", [s / tile for s in scale], roughness, bump)
                look["wrapped"] = bproc.types.Material(look["material"])
                self.looks[surface] = look

    def material(self, surface: str, spec: dict):
        look = self.looks[surface]
        look["image"].image = self.swatches[surface][spec["slot"]]
        aim_texture(look["mapping"], spec)
        return look["wrapped"]

    def finish(self, look: dict, spec: dict | None) -> None:
        """Detail only: the swatch's brightness pattern, around an average of 1, multiplies the object's own colour."""
        if spec is None or not self.swatches.get("finish"):
            socket(look["finish_mix"].inputs, "Factor_Float").default_value = 0.0
            look["finish_bump"].inputs["Strength"].default_value = 0.0
            return
        look["finish_image"].image = self.swatches["finish"][spec["slot"]]
        look["finish_gain"].inputs[1].default_value = self.gains["finish"][spec["slot"]] * FINISH_CONTRAST
        aim_texture(look["finish_mapping"], spec)
        socket(look["finish_mix"].inputs, "Factor_Float").default_value = 1.0
        look["finish_bump"].inputs["Strength"].default_value = FINISH_BUMP


def image_nodes(nodes, links, scale) -> tuple:
    """Object coordinates -> mapping (metres to tiles, then the per-sample shift and turn) -> image with box projection."""
    coords = nodes.new("ShaderNodeTexCoord")
    mapping = nodes.new("ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = scale
    image = nodes.new("ShaderNodeTexImage")
    image.projection = "BOX"  # each face takes the projection its normal faces most, blended at the corners
    image.projection_blend = 0.2
    image.extension = "REPEAT"
    links.new(coords.outputs["Object"], mapping.inputs["Vector"])
    links.new(mapping.outputs["Vector"], image.inputs["Vector"])
    height = nodes.new("ShaderNodeRGBToBW")
    links.new(image.outputs["Color"], height.inputs["Color"])
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Distance"].default_value = 0.002
    links.new(height.outputs["Val"], bump.inputs["Height"])
    return mapping, image, height, bump


def image_material(name: str, scale, roughness: float, bump_strength: float) -> dict:
    material, nodes, links, bsdf = _nodes(name)
    mapping, image, _, bump = image_nodes(nodes, links, scale)
    bump.inputs["Strength"].default_value = bump_strength
    links.new(image.outputs["Color"], bsdf.inputs["Base Color"])
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    bsdf.inputs["Roughness"].default_value = roughness
    return {"material": material, "image": image, "mapping": mapping}


def aim_texture(mapping, spec: dict) -> None:
    mapping.inputs["Location"].default_value = (spec["offset"][0], spec["offset"][1], 0.0)
    mapping.inputs["Rotation"].default_value = (0.0, 0.0, math.radians(spec["turn"]))


def _nodes(name: str):
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    return material, material.node_tree.nodes, material.node_tree.links, material.node_tree.nodes["Principled BSDF"]


def wood_material(name: str, dark, light) -> bpy.types.Material:
    """Procedural wood: noise stretched along x into long grain lines, coloured by a brown ramp."""
    material, nodes, links, bsdf = _nodes(name)
    coords = nodes.new("ShaderNodeTexCoord")
    mapping = nodes.new("ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = (0.35, 14.0, 1.0)
    grain = nodes.new("ShaderNodeTexNoise")
    grain.inputs["Scale"].default_value = 3.0
    grain.inputs["Detail"].default_value = 8.0
    grain.inputs["Roughness"].default_value = 0.55
    ramp = nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.35
    ramp.color_ramp.elements[0].color = (*dark, 1)
    ramp.color_ramp.elements[1].position = 0.7
    ramp.color_ramp.elements[1].color = (*light, 1)
    links.new(coords.outputs["Object"], mapping.inputs["Vector"])
    links.new(mapping.outputs["Vector"], grain.inputs["Vector"])
    links.new(grain.outputs["Fac"], ramp.inputs["Fac"])
    links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.45
    return material


def granite_material() -> bpy.types.Material:
    """Fine dark and light speckles, measured in metres so they look the same size everywhere."""
    material, nodes, links, bsdf = _nodes("granite")
    position = nodes.new("ShaderNodeNewGeometry")
    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 160.0
    noise.inputs["Detail"].default_value = 2.0
    ramp = nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.42
    ramp.color_ramp.elements[0].color = (0.025, 0.025, 0.028, 1)
    ramp.color_ramp.elements[1].position = 0.6
    ramp.color_ramp.elements[1].color = (0.32, 0.31, 0.30, 1)
    links.new(position.outputs["Position"], noise.inputs["Vector"])
    links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.2
    return material


def checked_material() -> bpy.types.Material:
    """A red and white tablecloth with 4 cm checks: (floor(x / 4 cm) + floor(y / 4 cm)) mod 2."""
    material, nodes, links, bsdf = _nodes("checked_cloth")
    position = nodes.new("ShaderNodeNewGeometry")
    xyz = nodes.new("ShaderNodeSeparateXYZ")
    links.new(position.outputs["Position"], xyz.inputs["Vector"])
    floors = []
    for axis in ("X", "Y"):
        divide = nodes.new("ShaderNodeMath")
        divide.operation = "DIVIDE"
        divide.inputs[1].default_value = 0.04
        links.new(xyz.outputs[axis], divide.inputs[0])
        floor = nodes.new("ShaderNodeMath")
        floor.operation = "FLOOR"
        links.new(divide.outputs[0], floor.inputs[0])
        floors.append(floor)
    add = nodes.new("ShaderNodeMath")
    add.operation = "ADD"
    links.new(floors[0].outputs[0], add.inputs[0])
    links.new(floors[1].outputs[0], add.inputs[1])
    parity = nodes.new("ShaderNodeMath")
    parity.operation = "FLOORED_MODULO"
    parity.inputs[1].default_value = 2.0
    links.new(add.outputs[0], parity.inputs[0])
    mix = colour_mix(nodes)
    socket(mix.inputs, "A_Color").default_value = (0.45, 0.035, 0.035, 1)
    socket(mix.inputs, "B_Color").default_value = (0.78, 0.78, 0.75, 1)
    links.new(parity.outputs[0], socket(mix.inputs, "Factor_Float"))
    links.new(socket(mix.outputs, "Result_Color"), bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.9
    return material


def colour_mix(nodes):
    mix = nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    return mix


def socket(sockets, identifier: str):
    """A node socket by identifier: Blender 4's Mix node has an "A" socket for each data type."""
    return next(s for s in sockets if s.identifier == identifier)


def plain_material(name: str, linear_rgb, roughness: float) -> bpy.types.Material:
    material, _, _, bsdf = _nodes(name)
    bsdf.inputs["Base Color"].default_value = (*linear_rgb, 1)
    bsdf.inputs["Roughness"].default_value = roughness
    return material


# ---------- the objects ----------

FINISH = {  # material: (roughness, metallic)
    "ceramic": (0.18, 0.0),
    "cardboard": (0.85, 0.0),
    "plastic": (0.35, 0.0),
    "metal": (0.28, 0.9),
}


def build_object(index: int, model: str, spec: dict):
    """One labelled object and the material nodes that change per sample (colour, gloss, pattern)."""
    size = spec["size"]
    if model in ("box", "block"):
        obj = rounded_box(size, bevel=0.003 if model == "box" else 0.014)
    else:
        obj = lathe(model, *size)
    obj.name = f"object_{index + 1}"
    obj["category_id"] = index + 1
    look = patterned_material(f"{model}_{index + 1}", *FINISH[spec["material"]])
    obj.data.materials.append(look["material"])
    result = bproc.types.MeshObject(obj)
    result.set_shading_mode("auto", 35)
    return result, look


def build_distractor(slot: int, kind: str, size: list):
    """Unlabelled clutter (category 0, like the table): a ball, a flat pouch or a tube lying down."""
    if kind == "ball":
        bpy.ops.mesh.primitive_uv_sphere_add(radius=size[0], segments=32, ring_count=16)
        obj = bpy.context.active_object
        bpy.ops.object.shade_smooth()
    elif kind == "pouch":
        obj = rounded_box(size, bevel=0.009)
    else:
        bpy.ops.mesh.primitive_cylinder_add(radius=size[0], depth=size[1], vertices=24)
        obj = bpy.context.active_object
        obj.data.transform(Matrix.Rotation(math.pi / 2, 4, "Y"))  # lying down, whatever turn place() gives it
    obj.name = f"distractor_{slot + 1}"
    obj["category_id"] = 0
    look = patterned_material(f"distractor_{slot + 1}", 0.4, 0.0)
    obj.data.materials.append(look["material"])
    result = bproc.types.MeshObject(obj)
    result.set_location(AWAY)
    return result, look


def patterned_material(name: str, roughness: float, metallic: float) -> dict:
    """A finish whose colour, gloss and pattern (none, stripes or dots) can change per sample.

    Stripes: sin(z * 2pi / 1.5 cm) > 0, in the object's own coordinates, so they follow it when it lies down.
    Dots: Voronoi cells of 1/60 m, a dot where the distance to the cell centre is under 0.3 cells.
    """
    material, nodes, links, bsdf = _nodes(name)
    coords = nodes.new("ShaderNodeTexCoord")
    xyz = nodes.new("ShaderNodeSeparateXYZ")
    links.new(coords.outputs["Object"], xyz.inputs["Vector"])
    wave = nodes.new("ShaderNodeMath")
    wave.operation = "MULTIPLY"
    wave.inputs[1].default_value = 2 * math.pi / 0.015
    links.new(xyz.outputs["Z"], wave.inputs[0])
    sine = nodes.new("ShaderNodeMath")
    sine.operation = "SINE"
    links.new(wave.outputs[0], sine.inputs[0])
    stripes = nodes.new("ShaderNodeMath")
    stripes.operation = "GREATER_THAN"
    stripes.inputs[1].default_value = 0.0
    links.new(sine.outputs[0], stripes.inputs[0])

    voronoi = nodes.new("ShaderNodeTexVoronoi")
    voronoi.inputs["Scale"].default_value = 60.0
    links.new(coords.outputs["Object"], voronoi.inputs["Vector"])
    dots = nodes.new("ShaderNodeMath")
    dots.operation = "LESS_THAN"
    dots.inputs[1].default_value = 0.3
    links.new(voronoi.outputs["Distance"], dots.inputs[0])

    stripes_on, dots_on = nodes.new("ShaderNodeMath"), nodes.new("ShaderNodeMath")
    for switch, pattern in ((stripes_on, stripes), (dots_on, dots)):
        switch.operation = "MULTIPLY"
        switch.inputs[1].default_value = 0.0
        links.new(pattern.outputs[0], switch.inputs[0])
    either = nodes.new("ShaderNodeMath")
    either.operation = "MAXIMUM"
    links.new(stripes_on.outputs[0], either.inputs[0])
    links.new(dots_on.outputs[0], either.inputs[1])
    mix = colour_mix(nodes)
    links.new(either.outputs[0], socket(mix.inputs, "Factor_Float"))

    # A generated finish (Phase 4): brightness x gain x contrast + (1 - contrast), at least 0.05, multiplies the colour
    # above (gain = 1 / the swatch's mean brightness, so the result averages 1). Off (factor 0, no bump) unless used.
    finish_mapping, finish_image, height, finish_bump = image_nodes(nodes, links, [1 / FINISH_TILE] * 3)
    gain = nodes.new("ShaderNodeMath")
    gain.operation = "MULTIPLY_ADD"
    gain.inputs[2].default_value = 1.0 - FINISH_CONTRAST
    links.new(height.outputs["Val"], gain.inputs[0])
    floor = nodes.new("ShaderNodeMath")
    floor.operation = "MAXIMUM"
    floor.inputs[1].default_value = 0.05
    links.new(gain.outputs[0], floor.inputs[0])
    finish_mix = colour_mix(nodes)
    finish_mix.blend_type = "MULTIPLY"
    socket(finish_mix.inputs, "Factor_Float").default_value = 0.0
    finish_bump.inputs["Strength"].default_value = 0.0
    links.new(socket(mix.outputs, "Result_Color"), socket(finish_mix.inputs, "A_Color"))
    links.new(floor.outputs[0], socket(finish_mix.inputs, "B_Color"))
    links.new(socket(finish_mix.outputs, "Result_Color"), bsdf.inputs["Base Color"])
    links.new(finish_bump.outputs["Normal"], bsdf.inputs["Normal"])
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    return {"material": material, "bsdf": bsdf, "mix": mix, "stripes": stripes_on, "dots": dots_on, "roughness": roughness,
            "finish_mapping": finish_mapping, "finish_image": finish_image, "finish_gain": gain, "finish_mix": finish_mix,
            "finish_bump": finish_bump}


def dress(look: dict, spec: dict) -> None:
    """Set one object's colour, gloss and pattern for this sample."""
    socket(look["mix"].inputs, "A_Color").default_value = (*[_linear(c) for c in spec["colour"]], 1)
    socket(look["mix"].inputs, "B_Color").default_value = (*[_linear(c) for c in (spec["pattern_colour"] or spec["colour"])], 1)
    look["stripes"].inputs[1].default_value = 1.0 if spec["pattern"] == "stripes" else 0.0
    look["dots"].inputs[1].default_value = 1.0 if spec["pattern"] == "dots" else 0.0
    look["bsdf"].inputs["Roughness"].default_value = min(1.0, max(0.02, look["roughness"] + spec["gloss_change"]))


def lathe(model: str, radius: float, height: float) -> bpy.types.Object:
    """A round object made by spinning its side profile (r, z) around the vertical axis."""
    r, h = radius, height
    if model == "mug":
        profile = [(0, 0), (r, 0), (r, h), (r - 0.004, h), (r - 0.004, 0.008), (0, 0.008)]
    elif model == "can":
        profile = [(0, 0.002), (r - 0.004, 0), (r, 0.006), (r, h - 0.008), (r - 0.004, h), (0, h - 0.003)]
    elif model == "bottle":
        neck = 0.013
        profile = [(0, 0), (r, 0), (r, 0.6 * h)]
        profile += [(neck + (r - neck) * math.cos(t * math.pi / 2), 0.6 * h + 0.22 * h * math.sin(t * math.pi / 2)) for t in (0.25, 0.5, 0.75, 1.0)]
        profile += [(neck, 0.95 * h), (neck + 0.002, 0.95 * h), (neck + 0.002, h), (0, h)]
    else:  # bowl and plate: a foot, a curved wall up to the rim, and the inside back down
        foot = 0.45 * r
        outer = [(foot + (r - foot) * math.sin(t * math.pi / 2), 0.006 + (h - 0.006) * (1 - math.cos(t * math.pi / 2))) for t in np.linspace(0, 1, 9)]
        inner = [(x - 0.004, max(0.009, z)) for x, z in reversed(outer)]
        profile = [(0, 0), (foot, 0), *outer, *inner, (0, 0.009)]

    mesh = bpy.data.meshes.new(model)
    bm = bmesh.new()
    verts = [bm.verts.new((x, 0, z)) for x, z in profile]
    edges = [bm.edges.new((a, b)) for a, b in zip(verts, verts[1:])]
    bmesh.ops.spin(bm, geom=verts + edges, cent=(0, 0, 0), axis=(0, 0, 1), angle=2 * math.pi, steps=48, use_merge=True)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(model, mesh)
    bpy.context.collection.objects.link(obj)

    if model == "mug":  # add a handle on the +x side, half sunk into the wall
        bpy.ops.mesh.primitive_torus_add(major_radius=0.026, minor_radius=0.0055, major_segments=32, minor_segments=12,
                                         location=(r + 0.006, 0, 0.52 * h), rotation=(math.pi / 2, 0, 0))
        handle = bpy.context.active_object
        with bpy.context.temp_override(active_object=obj, selected_editable_objects=[obj, handle]):
            bpy.ops.object.join()
    return obj


def rounded_box(size, bevel: float) -> bpy.types.Object:
    w, d, h = size
    bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, 0))
    obj = bpy.context.active_object
    obj.data.transform(Matrix.Diagonal((w, d, h, 1)) @ Matrix.Translation((0, 0, 0.5)))  # the base sits at z = 0
    modifier = obj.modifiers.new("bevel", "BEVEL")
    modifier.width = bevel
    modifier.segments = 3
    return obj


def place(obj, spec: dict | None) -> None:
    """Put an object on the table: tipped into its pose, turned, then shifted so its bounding box is centred
    on the planned spot and rests on the table top. None sends it away (not in this scene)."""
    if spec is None:
        obj.set_location(AWAY)
        return
    obj.set_rotation_euler([POSE_TILT[spec.get("pose", "upright")], 0, math.radians(spec["turn"])])
    obj.set_location([spec["x"], spec["y"], 0.0])
    bpy.context.view_layer.update()
    corners = np.array(obj.get_bound_box())
    centre = (corners.min(axis=0) + corners.max(axis=0)) / 2
    obj.set_location([2 * spec["x"] - centre[0], 2 * spec["y"] - centre[1], -corners[:, 2].min()])
    bpy.context.view_layer.update()


# ---------- camera and lights ----------


def set_camera(spec: dict) -> dict:
    az, el, dist = math.radians(spec["azimuth"]), math.radians(spec["elevation"]), spec["distance"]
    target = np.array(spec["target"])
    origin = target + dist * np.array([math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)])
    bproc.camera.set_intrinsics_from_blender_params(lens=math.radians(spec["fov"]), lens_unit="FOV")
    rotation = bproc.camera.rotation_from_forward_vec(target - origin)
    bproc.camera.add_camera_pose(bproc.math.build_transformation_mat(origin, rotation), frame=0)
    bpy.context.scene.frame_set(0)
    bpy.context.view_layer.update()
    return {"origin": origin, "target": target, "right": np.array([math.cos(az), math.sin(az), 0.0])}


def make_lights():
    key = bproc.types.Light(light_type="AREA", name="key")
    fill = bproc.types.Light(light_type="AREA", name="fill")
    fill.blender_obj.data.size = 1.2
    return key, fill


def set_lights(key, fill, spec: dict, target) -> None:
    def aim(light, azimuth: float, elevation: float, distance: float) -> None:
        az, el = math.radians(azimuth), math.radians(elevation)
        location = target + distance * np.array([math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)])
        light.set_location(location)
        light.set_rotation_mat(bproc.camera.rotation_from_forward_vec(target - location))

    k = spec["key"]
    aim(key, k["azimuth"], k["elevation"], 1.6)
    key.blender_obj.data.size = k["size"]  # small = hard shadows
    key.set_energy(KEY_LIGHT_WATTS * k["power"])
    key.set_color(k["colour"])
    aim(fill, k["azimuth"] + 150, 30, 2.0)  # softer light from the other side
    fill.set_energy(KEY_LIGHT_WATTS * spec["fill_power"])
    bproc.renderer.set_world_background([0.85, 0.87, 0.9], strength=spec["ambient"])


def push_out_of_frame(obj, overhang: float, cam: dict, width: int) -> None:
    """Slide the object to the right until `overhang` of its width lies past the image's right edge."""
    start = np.array(obj.get_location())

    def overhang_at(shift: float) -> float:
        obj.set_location(start + shift * cam["right"])
        bpy.context.view_layer.update()
        xs = bproc.camera.project_points(np.array(obj.get_bound_box()), frame=0)[:, 0]
        return (xs.max() - width) / max(1e-6, xs.max() - xs.min())

    low, high = -0.5, 1.5
    for _ in range(30):
        middle = (low + high) / 2
        low, high = (middle, high) if overhang_at(middle) < overhang else (low, middle)
    overhang_at(high)


# ---------- measuring what the camera sees ----------


def surface_points(obj) -> tuple[np.ndarray, np.ndarray]:
    """Points spread evenly over the object's surface, with their normals, in the object's own coordinates."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    evaluated = obj.blender_obj.evaluated_get(depsgraph)
    mesh = evaluated.to_mesh()
    mesh.calc_loop_triangles()
    triangles = [(np.array([mesh.vertices[v].co for v in tri.vertices]), np.array(tri.normal), tri.area) for tri in mesh.loop_triangles]
    evaluated.to_mesh_clear()

    rng = random.Random(1234)
    picks = rng.choices(triangles, weights=[t[2] for t in triangles], k=VISIBILITY_POINTS)
    points, normals = [], []
    for corners, normal, _ in picks:
        a, b = rng.random(), rng.random()
        if a + b > 1:
            a, b = 1 - a, 1 - b
        points.append(corners[0] + a * (corners[1] - corners[0]) + b * (corners[2] - corners[0]))
        normals.append(normal)
    return np.array(points), np.array(normals)


def visible_share(obj, surface, origin, width: int, height: int) -> float:
    """How much of the object the camera would see if nothing else were in the way and the frame were endless,
    that it actually does see: hidden behind other objects and cut off by the frame both count as not visible.
    Each surface point is weighted by the area it covers on screen."""
    local_points, local_normals = surface
    matrix = np.array(obj.blender_obj.matrix_world)
    points = local_points @ matrix[:3, :3].T + matrix[:3, 3]
    normals = local_normals @ np.linalg.inv(matrix[:3, :3])
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    pixels = bproc.camera.project_points(points, frame=0)

    depsgraph = bpy.context.evaluated_depsgraph_get()
    scene = bpy.context.scene
    seen = total = 0.0
    for point, normal, pixel in zip(points, normals, pixels):
        ray = point - origin
        distance = float(np.linalg.norm(ray))
        direction = ray / distance
        facing = -float(direction @ normal)
        if facing <= 0:
            continue  # the back of the object: the object hides it from itself
        weight = facing / distance**2
        hit, location, _, _, hit_object, _ = scene.ray_cast(depsgraph, Vector(origin), Vector(direction), distance=distance + 0.002)
        if hit and hit_object.name == obj.blender_obj.name and (np.array(location) - point) @ (np.array(location) - point) > 0.003**2:
            continue  # another part of the same object is in front (e.g. the far inside wall of a mug)
        total += weight
        blocked = hit and hit_object.name != obj.blender_obj.name
        if not blocked and 0 <= pixel[0] < width and 0 <= pixel[1] < height:
            seen += weight
    return round(seen / total, 3) if total else 0.0


def object_stats(k: int, ids: np.ndarray, visible: float) -> dict:
    ys, xs = np.nonzero(ids == k)
    if len(xs) == 0:
        return {"pixels": 0, "bbox": None, "visible": 0.0}
    return {"pixels": int(len(xs)), "bbox": [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1], "visible": visible}


def write_sample(out_dir: str, index: int, rgb: np.ndarray, ids: np.ndarray, depth: np.ndarray, info: dict) -> None:
    stem = os.path.join(out_dir, f"sample_{index:04d}")
    for suffix, array in ((".rgb", rgb), (".ids", ids), (".depth", depth)):
        with open(stem + suffix, "wb") as f:
            f.write(array.tobytes())
    with open(stem + ".json.tmp", "w", encoding="utf-8") as f:
        json.dump(info, f)
    os.replace(stem + ".json.tmp", stem + ".json")  # the app waits for this file, so it must appear complete
    print(f"WORKER_SAMPLE {index} {info['seconds']}s", flush=True)


def _linear(c: float) -> float:
    """sRGB (what people mean by a colour) to the linear values Blender's shaders use."""
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


if __name__ == "__main__":
    main()
