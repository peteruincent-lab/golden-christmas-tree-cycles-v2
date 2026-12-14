"""Run inside Blender 4.5.3 in background mode."""
import argparse
import csv
from pathlib import Path
import sys

import bpy
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from motion import FOCAL_RATIO, FPS, END, STAR_Z, Particles, camera_at, project, smooth, spiral

CORNERS = np.array([[1,0,0],[0,1,0],[-1,0,0],[0,-1,0],[0,0,1.4],[0,0,-1.4]], dtype=np.float32)
FACETS = np.array([(j,(j+1)%4,4) for j in range(4)] +
                  [((j+1)%4,j,5) for j in range(4)], dtype=np.int32)


def emissive(name, color, strength):
    material = bpy.data.materials.new(name)
    material.use_nodes = True
    nodes = material.node_tree.nodes
    emission = nodes.new("ShaderNodeEmission")
    emission.inputs["Color"].default_value = (*color, 1)
    emission.inputs["Strength"].default_value = strength
    material.node_tree.links.new(emission.outputs[0], nodes.get("Material Output").inputs["Surface"])
    return material


def mesh_object(name, vertices, faces, materials):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices, [], faces)
    for mat in materials:
        mesh.materials.append(mat)
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def sparkle_cloud(name, bands, materials):
    count = len(bands)
    faces = (FACETS[None] + (6*np.arange(count, dtype=np.int32))[:,None,None]).reshape(-1,3)
    obj = mesh_object(name, np.zeros((count*6,3), np.float32), faces.tolist(), materials)
    obj.data.polygons.foreach_set("material_index", np.repeat(bands, 8).astype(np.int32))
    return obj


def update_cloud(obj, centers, sizes):
    coords = centers[:,None,:] + sizes[:,None,None]*CORNERS[None]
    obj.data.vertices.foreach_set("co", np.ascontiguousarray(coords, dtype=np.float32).ravel())
    obj.data.update()


def build_ribbon(track, material):
    # Four vertices per section. Adjacent sections share faces for a continuous ribbon.
    faces = [(4*i+j, 4*i+(j+1)%4, 4*(i+1)+(j+1)%4, 4*(i+1)+j)
             for i in range(len(track)-1) for j in range(4)]
    return mesh_object("Helix light ribbon", np.zeros((4*len(track),3), np.float32), faces, [material])


def update_ribbon(obj, track, t):
    head = np.clip(t/6.65, 0, 1)
    centers = spiral(track, t*.29)
    tangent = np.gradient(centers, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1)[:,None]
    right = np.cross(tangent, [0,0,1])
    right /= np.linalg.norm(right, axis=1)[:,None]
    second = np.cross(tangent, right)
    light = smooth((head-track)/.025)
    pulse = np.exp(-((head-track)/.029)**2)*smooth(t/.25)*(1-smooth((t-6.50)/.70))
    thickness = .012*light + .014*pulse
    offsets = np.stack([right, second, -right, -second], axis=1)
    coords = centers[:,None,:] + offsets*thickness[:,None,None]
    obj.data.vertices.foreach_set("co", np.ascontiguousarray(coords, dtype=np.float32).ravel())
    obj.data.update()
    return head


def set_device(scene, device):
    scene.cycles.device = "CPU"
    if device == "cuda":
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = "CUDA"
        prefs.refresh_devices()
        gpus = [d.name for d in prefs.devices if d.type == "CUDA"]
        if not gpus:
            raise RuntimeError("This runtime has no Blender CUDA device")
        for d in prefs.devices:
            d.use = d.type == "CUDA"
        scene.cycles.device = "GPU"
        print("Cycles CUDA:", ", ".join(gpus), flush=True)


def set_camera(scene, camera, t, frame):
    origin, target = camera_at(t)
    camera.location = Vector(origin)
    camera.rotation_euler = (Vector(target)-camera.location).to_track_quat("-Z","Y").to_euler()
    bpy.context.view_layer.update()
    if frame in (102, 205, 447):
        unit = world_to_camera_view(scene, camera, Vector((0,0,STAR_Z)))
        width, height = scene.render.resolution_x, scene.render.resolution_y
        xy = project((0,0,STAR_Z), t, width, height)
        assert np.allclose([unit.x*width, (1-unit.y)*height], xy, atol=.5), (unit, xy)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dest", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu","cuda"], default="cuda")
    parser.add_argument("--width", type=int, default=1080)
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("frames", nargs="+", type=int)
    args = parser.parse_args(sys.argv[sys.argv.index("--")+1:])
    if args.width % 18 or not all(1 <= f <= END for f in args.frames):
        raise ValueError("Use a width divisible by 18 and frames between 1 and 480")
    dest = args.dest.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    remaining = [f for f in args.frames if not (dest/f"{f:04d}.png").is_file()]
    if not remaining:
        return

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    set_device(scene, args.device)
    scene.render.resolution_x = args.width
    scene.render.resolution_y = args.width*16//9
    scene.render.resolution_percentage = 100
    scene.render.fps = FPS
    scene.frame_end = END
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.compression = 15
    scene.cycles.samples = args.samples
    scene.cycles.use_denoising = False
    scene.cycles.max_bounces = 1
    scene.view_settings.view_transform = "AgX"
    scene.world = bpy.data.worlds.new("Midnight")
    scene.world.use_nodes = True
    scene.world.node_tree.nodes.get("Background").inputs["Color"].default_value = (.0014,.0020,.0055,1)

    scene.use_nodes = True
    compositor = scene.node_tree
    compositor.nodes.clear()
    layers = compositor.nodes.new("CompositorNodeRLayers")
    glare = compositor.nodes.new("CompositorNodeGlare")
    glare.glare_type = "FOG_GLOW"
    glare.quality = "MEDIUM"
    glare.inputs["Threshold"].default_value = 1.3
    glare.inputs["Strength"].default_value = .82
    output = compositor.nodes.new("CompositorNodeComposite")
    compositor.links.new(layers.outputs["Image"], glare.inputs["Image"])
    compositor.links.new(glare.outputs["Image"], output.inputs["Image"])

    camera_data = bpy.data.cameras.new("Portrait camera")
    camera_data.sensor_fit = "VERTICAL"
    camera_data.sensor_height = 24
    camera_data.lens = FOCAL_RATIO*camera_data.sensor_height
    camera = bpy.data.objects.new("Portrait camera", camera_data)
    scene.collection.objects.link(camera)
    scene.camera = camera

    with Path(__file__).with_name("palette.csv").open(encoding="ascii", newline="") as handle:
        materials = {p["name"]: emissive(p["name"], tuple(float(p[c]) for c in "rgb"), float(p["strength"]))
                     for p in csv.DictReader(handle)}
    particles = Particles()
    tree = sparkle_cloud("Tree particles", particles.band,
                         [materials[name] for name in ("Amber", "Gold", "Champagne")])
    rings = sparkle_cloud("Base rings", np.zeros(len(particles.orbit), dtype=np.int32), [materials["Gold"]])
    embers = sparkle_cloud("Floating embers", np.zeros(len(particles.background), dtype=np.int32), [materials["Ember"]])
    track = np.linspace(0, 1, 1000)
    ribbon = build_ribbon(track, materials["Ribbon"])
    tip = sparkle_cloud("Light tip", [0], [materials["Star"]])
    theta = np.pi/2+np.arange(10)*np.pi/5
    radius = np.tile([.134, .050], 5)
    points = list(zip(radius*np.cos(theta), radius*np.sin(theta), np.zeros(10)))
    star = mesh_object("Star", points, [tuple(range(10))], [materials["Star"]])

    for frame in remaining:
        t = (frame-1)/FPS
        scene.frame_set(frame)
        set_camera(scene, camera, t, frame)
        update_cloud(tree, *particles.at(t))
        update_cloud(rings, particles.rings_at(t), np.full(len(particles.orbit), .008))
        update_cloud(embers, particles.background + [0,0,.12*np.sin(t*.46)], np.full(len(particles.background), .008))
        head = update_ribbon(ribbon, track, t)
        update_cloud(tip, spiral(np.array([head]), t*.29),
                     np.array([.041*smooth(t/.30)*(1-smooth((t-6.55)/.48))]))
        star.location = (0, 0, STAR_Z)
        star.rotation_euler = camera.rotation_euler
        scale = smooth((t-6.72)/.29)*(1+.45*np.exp(-((t-7)/.22)**2))
        star.scale = (scale,)*3
        pending = dest/f"{frame:04d}.pending.png"
        scene.render.filepath = str(pending)
        bpy.ops.render.render(write_still=True)
        pending.replace(dest/f"{frame:04d}.png")
        print(f"Completed frame {frame:04d}", flush=True)


if __name__ == "__main__":
    main()
