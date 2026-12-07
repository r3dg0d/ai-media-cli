"""Invoked by trusted Blender, not imported by the CLI."""

import hashlib
import json
import math
import sys
from pathlib import Path

import bpy


def geometry(objects):
    """Collect world-space triangle winding and vertex bounds for readback."""
    faces = []
    low, high = [math.inf] * 3, [-math.inf] * 3
    points_seen = 0
    for obj in objects:
        if len(obj.data.vertices) + points_seen > 750_000:
            raise RuntimeError("mesh exceeds the vertex limit")
        points_seen += len(obj.data.vertices)
        points = [tuple(obj.matrix_world @ vertex.co) for vertex in obj.data.vertices]
        for point in points:
            for axis, value in enumerate(point):
                if not math.isfinite(value) or abs(value) > 1_000_000:
                    raise RuntimeError("mesh has a nonfinite or out-of-range vertex")
                low[axis] = min(low[axis], value)
                high[axis] = max(high[axis], value)
        if len(obj.data.polygons) + len(faces) > 250_000:
            raise RuntimeError("mesh exceeds the triangle limit")
        for triangle in obj.data.polygons:
            if len(triangle.vertices) != 3 or len(set(triangle.vertices)) != 3:
                raise RuntimeError("mesh has an invalid triangle")
            i, j, k = triangle.vertices
            a, b, c = points[i], points[j], points[k]
            faces.append(min((a, b, c), (b, c, a), (c, a, b)))
    return sorted(faces), (low, high)


def same_point(left, right):
    return all(math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-6) for a, b in zip(left, right, strict=True))


def standalone_digest(dest, signature, *, check_usda_paths=False):
    digest = hashlib.sha256()
    with Path(dest).open("rb") as file:
        header = file.read(len(signature))
        if header != signature:
            raise RuntimeError("export has an invalid file signature")
        digest.update(header)
        size = len(header)
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            size += len(chunk)
            if size > 48 * 1024 * 1024 or (check_usda_paths and b"@" in chunk):
                raise RuntimeError("export must be bounded and standalone with no asset paths")
            digest.update(chunk)
    return digest.hexdigest()


def verify_readback(original, digest):
    faces, bounds = original
    meshes = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    exported_faces, exported_bounds = geometry(meshes)
    if (len(exported_faces) != len(faces)
            or not all(same_point(a, b) for a, b in zip(bounds, exported_bounds, strict=True))
            or not all(all(same_point(a, b) for a, b in zip(left, right, strict=True))
                       for left, right in zip(faces, exported_faces, strict=True))):
        raise RuntimeError("export readback geometry differs from the imported GLB")
    return {"bounds": exported_bounds, "sha256": digest}


def export_usda(dest, objects):
    original = geometry(objects)
    if bpy.ops.wm.usd_export(
        filepath=dest, check_existing=False, export_animation=False, export_hair=False,
        export_uvmaps=False, export_mesh_colors=False, export_normals=False, export_materials=False,
        export_armatures=False, export_shapekeys=False, export_subdivision="IGNORE", use_instancing=False,
        export_custom_properties=False, author_blender_name=False, convert_world_material=False,
        export_meshes=True, export_cameras=False, export_lights=False, export_curves=False,
        export_points=False, export_volumes=False, triangulate_meshes=True,
        convert_orientation=False, xform_op_mode="MAT", convert_scene_units="METERS",
    ) != {"FINISHED"}:
        raise RuntimeError("Blender USD exporter did not finish")
    digest = standalone_digest(dest, b"#usda 1.0\n", check_usda_paths=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if bpy.ops.wm.usd_import(
        filepath=dest, set_frame_range=False, import_materials=False, import_textures_mode="IMPORT_NONE",
        import_subdivision=False, apply_unit_conversion_scale=True,
    ) != {"FINISHED"}:
        raise RuntimeError("Blender could not read back the USDA geometry")
    return verify_readback(original, digest)


def export_fbx(dest, objects):
    original = geometry(objects)
    for obj in objects:
        source = obj.data
        mesh = bpy.data.meshes.new(source.name + "_geometry")
        mesh.from_pydata([tuple(point.co) for point in source.vertices], [],
                         [tuple(face.vertices) for face in source.polygons])
        obj.data = mesh
    if bpy.ops.export_scene.fbx(
        filepath=dest, check_existing=False, use_triangles=True, bake_anim=False,
        object_types={"MESH", "EMPTY"}, use_mesh_modifiers=False, use_custom_props=False,
        apply_scale_options="FBX_SCALE_UNITS",
        colors_type="NONE", axis_forward="Y", axis_up="Z", add_leaf_bones=False, embed_textures=False,
    ) != {"FINISHED"}:
        raise RuntimeError("Blender FBX exporter did not finish")
    digest = standalone_digest(dest, b"Kaydara FBX Binary  \x00\x1a\x00")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    if bpy.ops.import_scene.fbx(
        filepath=dest, use_anim=False, use_image_search=False, use_custom_props=False,
        use_custom_normals=False, colors_type="NONE",
    ) != {"FINISHED"}:
        raise RuntimeError("Blender could not read back the FBX geometry")
    if bpy.data.materials or bpy.data.actions or any(
        obj.type == "MESH" and obj.data.uv_layers for obj in bpy.context.scene.objects
    ):
        raise RuntimeError("FBX readback contained material, UV or animation data")
    return verify_readback(original, digest)


src, dest, summary = sys.argv[sys.argv.index("--") + 1:]
bpy.ops.wm.read_factory_settings(use_empty=True)
if bpy.ops.import_scene.gltf(filepath=src) != {"FINISHED"}:
    raise RuntimeError("Blender could not import the staged GLB")
mesh = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
for obj in mesh:
    obj.data.calc_loop_triangles()
triangles = sum(len(obj.data.loop_triangles) for obj in mesh)
if not 0 < triangles <= 250_000:
    raise RuntimeError("Blender import did not produce a bounded static mesh")
metrics = {"blender": bpy.app.version_string, "triangles": triangles}
if dest.endswith(".usda"):
    metrics.update(export_usda(dest, mesh))
    result = {"FINISHED"}
elif dest.endswith(".fbx"):
    metrics.update(export_fbx(dest, mesh))
    result = {"FINISHED"}
elif dest.endswith(".obj"):
    result = bpy.ops.wm.obj_export(filepath=dest, export_eval_mode="DAG_EVAL_VIEWPORT",
                                  forward_axis="Y", up_axis="Z", export_selected_objects=False,
                                  export_uv=False, export_normals=False, export_materials=False,
                                  export_triangulated_mesh=True)
elif dest.endswith(".stl"):
    result = bpy.ops.wm.stl_export(filepath=dest, forward_axis="Y", up_axis="Z",
                                  ascii_format=False, export_selected_objects=False,
                                  apply_modifiers=False, use_scene_unit=False, global_scale=1)
else:
    result = bpy.ops.wm.ply_export(filepath=dest, forward_axis="Y", up_axis="Z",
                                  ascii_format=False, export_selected_objects=False, apply_modifiers=False,
                                  global_scale=1, export_normals=False, export_uv=False, export_colors="NONE",
                                  export_attributes=False, export_triangulated_mesh=True)
if result != {"FINISHED"}:
    raise RuntimeError("Blender mesh exporter did not finish")
Path(summary).write_text(json.dumps(metrics))
