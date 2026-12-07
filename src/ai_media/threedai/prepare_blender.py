"""Internal script invoked with Blender's Python, never imported by the CLI."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import bpy


def triangle_count(obj):
    obj.data.calc_loop_triangles()
    return len(obj.data.loop_triangles)


def bake_vertex_color(obj, size, mesh_path):
    color_attrs = list(obj.data.color_attributes)
    if not color_attrs:
        raise ValueError("vertex-color baking requires an input color attribute")
    color_name = color_attrs[0].name
    bpy.ops.object.mode_set(mode="EDIT")
    try:
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.smart_project(island_margin=0.02)
    finally:
        bpy.ops.object.mode_set(mode="OBJECT")
    if obj.data.uv_layers.active is None:
        raise ValueError("UV projection produced no UV layer")

    material = bpy.data.materials.new("Baked vertex color")
    material.use_nodes = True
    nodes = material.node_tree.nodes
    links = material.node_tree.links
    obj.data.materials.clear()
    obj.data.materials.append(material)
    for face in obj.data.polygons:
        face.material_index = 0
    output = nodes.get("Material Output")
    pbr = nodes.get("Principled BSDF")
    color = nodes.new("ShaderNodeVertexColor")
    color.layer_name = color_name
    emission = nodes.new("ShaderNodeEmission")
    links.new(color.outputs["Color"], emission.inputs["Color"])
    links.new(emission.outputs[0], output.inputs["Surface"])
    image = bpy.data.images.new("Vertex color atlas", width=size, height=size, alpha=False)
    image.colorspace_settings.name = "sRGB"
    tex = nodes.new("ShaderNodeTexImage")
    tex.image = image
    nodes.active = tex

    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 1
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 4
    if "FINISHED" not in bpy.ops.object.bake(type="EMIT", margin=4, use_clear=True):
        raise RuntimeError("Blender vertex-color bake did not finish")
    image.filepath_raw = str(mesh_path.with_name("color.png"))
    image.file_format = "PNG"
    image.save()
    image.pack()

    links.new(pbr.outputs[0], output.inputs["Surface"])
    links.new(tex.outputs["Color"], pbr.inputs["Base Color"])
    pbr.inputs["Metallic"].default_value = 0
    pbr.inputs["Roughness"].default_value = 0.55
    nodes.remove(emission)
    nodes.remove(color)


def main():
    src, output, report, ratio_str, size_str = sys.argv[sys.argv.index("--") + 1:]
    path, ratio, size = Path(output), float(ratio_str), int(size_str)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=src)
    objects = list(bpy.context.scene.objects)
    meshes = [obj for obj in objects if obj.type == "MESH"]
    if (len(meshes) != 1 or any(obj.type == "ARMATURE" for obj in objects)
            or len(bpy.data.actions) or meshes[0].data.shape_keys):
        raise ValueError("prepare requires one static mesh, without armature, animation or morph targets")
    obj = meshes[0]
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    before = triangle_count(obj)
    if not before:
        raise ValueError("input has no triangles")
    if ratio < 1:
        decimate = obj.modifiers.new("Renaissance decimation", "DECIMATE")
        decimate.ratio = ratio
        bpy.ops.object.modifier_apply(modifier=decimate.name)
    after = triangle_count(obj)
    if not after or after > before:
        raise ValueError("triangle reduction produced an invalid mesh")
    if size:
        bake_vertex_color(obj, size, path)
    result = bpy.ops.export_scene.gltf(filepath=str(path), export_format="GLB",
        use_selection=True, export_animations=False, export_vertex_color="NONE" if size else "ACTIVE")
    if "FINISHED" not in result:
        raise RuntimeError("Blender GLB export did not finish")
    Path(report).write_text(json.dumps({"triangles_before": before, "triangles_after": after,
        "texture_size": size, "blender": bpy.app.version_string})+"\n")


if __name__ == "__main__":
    main()
