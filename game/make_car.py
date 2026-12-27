"""Builds game/car.glb: an original open-wheel car with PBR paint, carbon and rubber, and normal maps.
Run with Blender:  blender -b -P game/make_car.py      or plain Python with the bpy wheel:  pip install bpy; python game/make_car.py
Blender axes: x forward (nose), y left, z up. glTF turns that into Godot's x forward, y up, -z left.
Front wheels are empties named wheel_fl / wheel_fr so the game can steer them. Paint is tinted per car in world.gd."""
import math
import os
import bpy
import numpy as np
from mathutils import Vector

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "car.glb")
bpy.ops.wm.read_factory_settings(use_empty=True)


# ---------- normal maps, made with numpy so there are no texture files to keep ----------

def normal_image(name, h, strength):
    gy, gx = np.gradient(h * strength)
    n = np.dstack([-gx, gy, np.ones_like(h)])
    n /= np.linalg.norm(n, axis=2, keepdims=True)
    img = bpy.data.images.new(name, h.shape[1], h.shape[0], alpha=False)
    img.colorspace_settings.name = "Non-Color"
    img.pixels = np.dstack([n * 0.5 + 0.5, np.ones_like(h)]).ravel()
    img.pack()
    return img


s = 512
y, x = np.mgrid[0:s, 0:s] / 32.0                  # 16 tows across the tile
i, j = np.floor(x), np.floor(y)
warp = ((i - j) % 4) < 2                          # 2x2 twill: the diagonal steps of real carbon weave
weave = np.where(warp, np.sin(np.pi * (y % 1)), np.sin(np.pi * (x % 1)))
CARBON_N = normal_image("carbon_n", weave, 6.0)
rng = np.random.default_rng(1)
grain = rng.random((s, s))
for _ in range(3):                                # a soft, fine rubber grain
    grain = (grain + np.roll(grain, 1, 0) + np.roll(grain, 1, 1)) / 3
RUBBER_N = normal_image("rubber_n", grain, 40.0)


# ---------- materials ----------

def mat(name, col, metal=0.0, rough=0.5, normal=None, nstrength=1.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*col, 1)
    b.inputs["Metallic"].default_value = metal
    b.inputs["Roughness"].default_value = rough
    if normal:
        t = m.node_tree.nodes.new("ShaderNodeTexImage")
        t.image = normal
        nm = m.node_tree.nodes.new("ShaderNodeNormalMap")
        nm.inputs["Strength"].default_value = nstrength
        m.node_tree.links.new(t.outputs["Color"], nm.inputs["Color"])
        m.node_tree.links.new(nm.outputs["Normal"], b.inputs["Normal"])
    return m


PAINT = mat("paint", (0.015, 0.12, 0.2), metal=0.35, rough=0.3)        # deep petrol blue, metallic
ACCENT = mat("accent", (0.95, 0.35, 0.03), metal=0.3, rough=0.3)       # orange
CARBON = mat("carbon", (0.025, 0.025, 0.028), rough=0.4, normal=CARBON_N, nstrength=0.6)
RUBBER = mat("rubber", (0.03, 0.03, 0.03), rough=0.92, normal=RUBBER_N, nstrength=0.3)
RIM = mat("rim", (0.12, 0.12, 0.13), metal=1.0, rough=0.3)
BAND = mat("band", (0.95, 0.8, 0.05), rough=0.6)                       # medium-compound sidewall stripe
BLACK = mat("black", (0.01, 0.01, 0.01), rough=0.6)
VISOR = mat("visor", (0.02, 0.02, 0.03), metal=0.5, rough=0.05)
WHITE = mat("helmet", (0.9, 0.9, 0.92), rough=0.25)


def finish(o, m, smooth=True, subdiv=0, bevel=0.0, uv=0.0):
    o.data.materials.append(m)
    bpy.ops.object.select_all(action="DESELECT")
    o.select_set(True)
    bpy.context.view_layer.objects.active = o
    if bevel:
        o.modifiers.new("b", "BEVEL").width = bevel
    if subdiv:
        o.modifiers.new("s", "SUBSURF").levels = subdiv
    for md in list(o.modifiers):
        bpy.ops.object.modifier_apply(modifier=md.name)
    if smooth == "all":
        bpy.ops.object.shade_smooth()
    elif smooth:
        bpy.ops.object.shade_auto_smooth(angle=math.radians(40))
    if uv:   # box-projected UVs so the weave tiles at the same size everywhere
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.cube_project(cube_size=uv)
        bpy.ops.object.mode_set(mode="OBJECT")
    return o


# ---------- shapes ----------

def loft(name, sections, m, k=2.6, n=24, uv=0.0):
    """Smooth body through cross-sections (x, half width, half height, centre z); k is the squareness."""
    verts, faces = [], []
    for x, w, h, z in sections:
        for a in range(n):
            t = 2 * math.pi * a / n
            c, s_ = math.cos(t), math.sin(t)
            verts.append((x, w * math.copysign(abs(c) ** (2 / k), c), z + h * math.copysign(abs(s_) ** (2 / k), s_)))
    for r in range(len(sections) - 1):
        for a in range(n):
            faces.append((r * n + a, r * n + (a + 1) % n, (r + 1) * n + (a + 1) % n, (r + 1) * n + a))
    faces.append(tuple(range(n))[::-1])
    faces.append(tuple(range((len(sections) - 1) * n, len(sections) * n)))
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    o = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(o)
    return finish(o, m, smooth="all", subdiv=1, uv=uv)


def box(name, size, pos, m, rot=(0, 0, 0), bevel=0.01, uv=0.3):
    bpy.ops.mesh.primitive_cube_add(location=pos, rotation=rot)
    o = bpy.context.object
    o.name = name
    o.scale = [v / 2 for v in size]
    bpy.ops.object.transform_apply(scale=True)
    return finish(o, m, bevel=bevel, uv=uv)


def rod(p, q, r, m):
    p, q = np.array(p), np.array(q)
    d = q - p
    bpy.ops.mesh.primitive_cylinder_add(vertices=8, radius=r, depth=float(np.linalg.norm(d)), location=(p + q) / 2)
    o = bpy.context.object
    o.rotation_mode = "QUATERNION"
    o.rotation_quaternion = Vector((0, 0, 1)).rotation_difference(Vector(d))
    return finish(o, m, uv=0.3)


# monocoque, nose and engine cover
loft("body", [(2.95, 0.07, 0.04, 0.20), (2.6, 0.12, 0.07, 0.23), (2.0, 0.16, 0.11, 0.30), (1.4, 0.21, 0.15, 0.38),
              (0.9, 0.29, 0.21, 0.46), (0.4, 0.33, 0.24, 0.51), (0.0, 0.33, 0.28, 0.54), (-0.4, 0.28, 0.36, 0.60),
              (-1.0, 0.22, 0.28, 0.56), (-1.6, 0.16, 0.20, 0.48), (-2.1, 0.09, 0.13, 0.41), (-2.4, 0.05, 0.07, 0.37)],
     PAINT)
# sidepods
loft("sidepods", [(0.55, 0.36, 0.06, 0.40), (0.42, 0.72, 0.15, 0.42), (0.0, 0.79, 0.17, 0.42), (-0.6, 0.71, 0.14, 0.38),
                  (-1.2, 0.48, 0.11, 0.33), (-1.85, 0.20, 0.07, 0.30)], PAINT, k=3.5)
for sy in (1, -1):
    box("inlet", (0.04, 0.32, 0.16), (0.47, sy * 0.55, 0.42), BLACK, bevel=0.02)
    box("mirror", (0.06, 0.14, 0.07), (0.72, sy * 0.47, 0.80), ACCENT)
    rod((0.72, sy * 0.30, 0.66), (0.72, sy * 0.44, 0.79), 0.012, CARBON)

# floor, cockpit, driver, halo
box("floor", (3.3, 1.8, 0.04), (-0.35, 0, 0.08), CARBON, bevel=0.015)
box("plank", (2.6, 0.3, 0.02), (-0.3, 0, 0.05), BLACK)
bpy.ops.mesh.primitive_uv_sphere_add(radius=1, location=(0.45, 0, 0.73))
o = bpy.context.object
o.scale = (0.42, 0.24, 0.07)
bpy.ops.object.transform_apply(scale=True)
finish(o, BLACK)
bpy.ops.mesh.primitive_uv_sphere_add(radius=0.14, location=(0.28, 0, 0.83))
finish(bpy.context.object, WHITE)
bpy.ops.mesh.primitive_uv_sphere_add(radius=1, location=(0.33, 0, 0.84))
o = bpy.context.object
o.scale = (0.11, 0.125, 0.045)
bpy.ops.object.transform_apply(scale=True)
finish(o, VISOR)
bpy.ops.mesh.primitive_torus_add(major_radius=0.3, minor_radius=0.028, location=(0.38, 0, 0.92))
o = bpy.context.object
o.scale = (1.3, 1, 1)
bpy.ops.object.transform_apply(scale=True)
finish(o, CARBON, uv=0.3)
rod((0.77, 0, 0.92), (1.0, 0, 0.68), 0.03, CARBON)
for sy in (1, -1):
    rod((0.0, sy * 0.3, 0.92), (-0.05, sy * 0.28, 0.75), 0.028, CARBON)

# airbox, camera pod, fin
bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=1, depth=0.05, location=(-0.08, 0, 0.9), rotation=(0, math.pi / 2, 0))
o = bpy.context.object
o.scale = (0.1, 0.13, 1)
bpy.ops.object.transform_apply(scale=True, rotation=True)
finish(o, BLACK)
box("tcam", (0.12, 0.05, 0.04), (-0.25, 0, 1.0), BLACK)
box("fin", (1.4, 0.012, 0.16), (-1.35, 0, 0.82), ACCENT, rot=(0, 0.12, 0))

# front wing: three elements rising towards the endplates, plus endplates
for k, (cx, chord, z, tilt) in enumerate([(2.88, 0.30, 0.10, 0.05), (2.70, 0.20, 0.15, 0.25), (2.58, 0.15, 0.21, 0.45)]):
    box(f"fw{k}", (chord, 1.9, 0.018), (cx, 0, z), CARBON, rot=(0, tilt, 0), bevel=0.006)
for sy in (1, -1):
    box("fw_end", (0.55, 0.018, 0.24), (2.75, sy * 0.96, 0.17), ACCENT)
# rear wing, beam wing, pylon
box("rw0", (0.32, 1.0, 0.02), (-2.68, 0, 0.86), CARBON, rot=(0, 0.1, 0), bevel=0.006)
box("rw1", (0.2, 1.0, 0.02), (-2.55, 0, 0.97), CARBON, rot=(0, 0.45, 0), bevel=0.006)
box("beam", (0.2, 0.8, 0.02), (-2.55, 0, 0.42), CARBON, rot=(0, 0.2, 0), bevel=0.006)
box("pylon", (0.12, 0.03, 0.45), (-2.5, 0, 0.62), CARBON)
for sy in (1, -1):
    box("rw_end", (0.55, 0.02, 0.6), (-2.62, sy * 0.51, 0.72), CARBON)
    box("rw_tip", (0.56, 0.025, 0.06), (-2.62, sy * 0.51, 1.0), ACCENT)
box("rain_light", (0.03, 0.08, 0.05), (-2.42, 0, 0.36), mat("light", (0.6, 0.02, 0.02), rough=0.2))


# ---------- wheels ----------

def wheel(name, pos, width):
    e = bpy.data.objects.new(name, None)
    bpy.context.collection.objects.link(e)
    e.location = pos
    side = math.copysign(1, pos[1])
    bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=0.36, depth=width, location=pos, rotation=(math.pi / 2, 0, 0))
    tyre = bpy.context.object
    bpy.ops.object.transform_apply(rotation=True)
    tyre.modifiers.new("b", "BEVEL").width = 0.07
    tyre.modifiers["b"].segments = 5
    finish(tyre, RUBBER, uv=0.2)
    bpy.ops.mesh.primitive_cylinder_add(vertices=32, radius=0.24, depth=width + 0.012, location=pos, rotation=(math.pi / 2, 0, 0))
    rim = bpy.context.object
    bpy.ops.object.transform_apply(rotation=True)
    finish(rim, RIM, bevel=0.01)
    bpy.ops.mesh.primitive_torus_add(major_radius=0.29, minor_radius=0.008, location=(pos[0], pos[1] + side * width / 2, pos[2]),
                                     rotation=(math.pi / 2, 0, 0))
    finish(bpy.context.object, BAND)
    for o in (tyre, rim, bpy.context.object):
        o.parent = e
        o.matrix_parent_inverse = e.matrix_world.inverted()
    return e


for name, x, y, w in [("wheel_fl", 1.75, 0.80, 0.30), ("wheel_fr", 1.75, -0.80, 0.30),
                      ("wheel_rl", -1.75, 0.78, 0.40), ("wheel_rr", -1.75, -0.78, 0.40)]:
    wheel(name, (x, y, 0.36), w)
    for dz in (0.05, -0.08):   # wishbones, upper and lower
        rod((x + 0.25, math.copysign(0.25, y), 0.42 + dz), (x, math.copysign(0.62, y), 0.36 + dz), 0.018, CARBON)
        rod((x - 0.25, math.copysign(0.25, y), 0.42 + dz), (x, math.copysign(0.62, y), 0.36 + dz), 0.018, CARBON)

bpy.ops.export_scene.gltf(filepath=OUT, export_format="GLB", export_tangents=False, export_apply=True)
print("wrote", OUT)
