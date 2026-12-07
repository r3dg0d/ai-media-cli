# Offline Blender mesh exchange

    3dai export object.glb --expected-sha256 <trusted-glb-sha256> --blender /absolute/path/to/blender -o object.obj
    3dai export object.glb --expected-sha256 <trusted-glb-sha256> --blender /absolute/path/to/blender -o object.stl
    3dai export object.glb --expected-sha256 <trusted-glb-sha256> --blender /absolute/path/to/blender -o object.ply
    3dai export object.glb --expected-sha256 <trusted-glb-sha256> --blender /absolute/path/to/blender -o object.usda
    3dai export object.glb --expected-sha256 <trusted-glb-sha256> --blender /absolute/path/to/blender -o object.fbx

Run headless with a locally trusted Blender executable (verified
with 5.1.1). No install, download or model is needed. This lane accepts
a pinned, self-contained static GLB with triangle primitives and one
embedded binary buffer. It refuses external resources, textures/images,
animations, skins, cameras, nontriangle primitives, sparse accessors,
extensions and symlink/FIFO input. It snapshots and checks the expected
digest before starting Blender, uses factory preferences with autoexec
disabled under a bounded timeout, and validates the output before
publishing a new file without overwriting. A digest does not
authenticate the model's authorship or provenance.

The output is geometry only. Choose text OBJ without companion MTL,
binary STL, little-endian binary PLY with indexed triangles, standalone
ASCII USD (`.usda`), or binary FBX. All use Blender world coordinates
(Z up, unit scale). USDA and FBX record one metre per unit. Both preserve
world-space placement through scene transforms. Before publication the
tool reopens the file in Blender and compares its triangles with the GLB
import. FBX derives face normals from the geometry. The Z-up FBX and PLY
geometry can also be loaded with three.js. Its FBX loader rotates the
scene to Y-up for display. Engine-specific import profiles remain
unverified.
It does not preserve UVs, materials, custom normals, vertex colors,
textures, skinning, animation, cameras, lights or an editable glTF scene.
Use GLB when those matter. STL does not carry physical units, repair
geometry, guarantee printability, or imply a slicer/game engine profile.
These interchange formats preserve the supported triangle geometry.
Input and output cap: 48 MiB. Import/export cap: 250,000 triangles.
The JSON receipt includes both SHA-256 values, the output byte count,
triangle tally, bounds, and Blender version. An output directory must
already exist. The user-chosen Blender executable is not itself
OS-sandboxed by the CLI.

## Portable glTF 2.0 with materials

    3dai pack-gltf source.glb --expected-sha256 <trusted-glb-sha256> -o new-folder

Use this for an intentionally limited static GLB asset where materials
and texture bytes matter more than conversion to another scene format.
No Blender binary, plugin, network or GPU is needed to pack it.
Move the new folder as a unit. Import model.gltf; its only external
reference is the literal sibling model.bin. Originally embedded PNG/JPEG
images remain in that companion at their original buffer view offsets.
No textures, mesh data, UVs, material factors or scene metadata are
resampled or re-encoded. manifest.json provides hashes and sizes of
the two files plus the input SHA-256, not authorship or certification.

The input must be a GLB 2.0 with one embedded BIN buffer and standard
static triangle geometry. It refuses URIs (including data URIs),
extensions, extras, sparse accessors, animated/skinned/camera assets,
duplicated keys, and unsupported texture resources. Bounds: 48 MiB
input, 4 MiB JSON, up to eight 8 MiB PNG/JPEG stills with 4096 pixels
per dimension and 16,777,216 total decoded pixels, and 250,000
declared triangles. These are resource and supported-subset checks,
not complete glTF schema, content, design, or topology certification.
The output directory must not exist. Atomic no-replace publication
requires Linux and filesystem support for renameat2.

### Verify a received portable folder

    3dai verify-gltf received-folder --trusted-manifest /separate/retained-manifest.json

Retain a byte-for-byte copy of manifest.json separately when you
produce or receive the expected hashes from a trusted source. Do not
treat an arbitrary folder's included manifest as evidence of origin.
The trusted copy is separately supplied, not a link or hardlink to
the bundled manifest. This command does not rewrite either file or
contact any service and does not need the original GLB or Blender.
Use it before importing a received folder with another tool.

A successful version-1 JSON receipt has verified=true, both file
hashes and sizes, the trusted manifest digest, input digest recorded
by the producer, embedded texture count, and validation scope. The
verifier checks the fixed three-file layout, regular bounded members,
resource data and canonical descriptor, rejects links/extra files or
mismatched hashes, and refuses a knowingly changing bundle. The input
digest is a manifest claim, not recomputed without the original GLB.
Successful verification does not authenticate who supplied the trusted
record or certify every geometry/renderer property. Recheck a bundle
if its bytes change before use. On failure the CLI exits nonzero with
no success receipt.
