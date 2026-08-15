# BlitzGS Training Dataset Contract

Status: Implemented for v1/v2 RGB and v2 geometry evaluation
Schema versions: 1 (RGB compatibility), 2 (current)
Scope: On-disk training and evaluation data consumed by the canonical reader.

Authority note: the canonical disk schema and producer/consumer boundary are
owned by the sibling `dataset-toolkit` project:

```text
/data1/jzy/Projects/dataset-toolkit/docs/DATASET_CONTRACT.md
/data1/jzy/Projects/dataset-toolkit/docs/TOOLKIT_BLITZGS_BOUNDARY.md
```

This document records BlitzGS-facing context only. If rules differ, the
`dataset-toolkit` documents and machine-readable schemas are authoritative.

## 1. Design Goals

This contract defines one canonical handoff layout for BlitzGS datasets. Raw
datasets may use different layouts and file formats, but converters map them
to this contract. BlitzGS reader support lives in separate consumer code and
does not constrain the producer contract to legacy behavior.

The contract is designed to:

- support real and synthetic scenes with the same runtime layout;
- keep train, validation, and test splits independent and explicit;
- use COLMAP as the canonical camera representation;
- align RGB images and optional geometry priors by a stable frame ID;
- allow multiple depth and normal prior producers without changing the core
  dataset layout;
- avoid inferring data semantics from dataset names or path substrings.

## 2. Terminology

- **dataset**: A source collection, for example MatrixCity or Mill-19.
- **scene**: One independently trainable reconstruction, for example
  `small_city_aerial`, `building`, or `rubble`.
- **split**: An explicit camera subset named `train`, `val`, or `test`.
- **frame ID**: A scene-local, split-local stable identifier shared by all
  files belonging to one camera observation.
- **prior set**: Depth, normal, mask, or confidence data produced by one source
  or method, for example `matrixcity_gt` or `method_a`.

## 3. Canonical Layout

Each independently trainable scene must have its own root directory:

```text
<scene_root>/
|-- dataset.json
|-- train/
|   |-- images/
|   |-- sparse/0/
|   |   |-- cameras.bin
|   |   |-- images.bin
|   |   `-- points3D.bin
|   |-- frames.json
|   `-- priors/
|       `-- <prior_id>/
|           |-- metadata.json
|           |-- depth/
|           |-- normal/
|           |-- depth_mask/
|           |-- normal_mask/
|           `-- confidence/
|-- val/
|   `-- ...
`-- test/
    `-- ...
```

Only declared splits need to exist. For example, MatrixCity may use
`train/test`, while Mill-19 may use `train/val`.

The canonical scene roots for the initial datasets are:

```text
processed/
|-- MatrixCity/
|   `-- small_city_aerial/
|       |-- dataset.json
|       |-- train/
|       `-- test/
`-- Mill_19/
    |-- building/
    |   |-- dataset.json
    |   |-- train/
    |   `-- val/
    `-- rubble/
        |-- dataset.json
        |-- train/
        `-- val/
```

## 4. Required and Optional Entries

### 4.1 Scene root

| Entry | Requirement | Description |
|---|---|---|
| `dataset.json` | Required | Scene-level schema, provenance, coordinate convention, and split declarations. |
| `train/` | Required for training | Training split. |
| `val/` | Optional | Validation split. |
| `test/` | Optional | Test split. |

### 4.2 Split directory

| Entry | Requirement | Description |
|---|---|---|
| `images/` | Required | RGB observations referenced by the COLMAP model. |
| `sparse/0/cameras.*` | Required | COLMAP camera intrinsics. |
| `sparse/0/images.*` | Required | COLMAP camera extrinsics and image names. |
| `sparse/0/points3D.*` | Required for train | Initial sparse or generated point cloud. |
| `sparse/0/points3D.*` | Optional for val/test | Not required for camera-only rendering and evaluation. |
| `frames.json` | Required | Stable frame mapping and source provenance. |
| `priors/` | Optional | Geometry prior sets. |

COLMAP binary files are preferred for formal training. Text files are allowed:

```text
cameras.bin, images.bin, points3D.bin
```

or:

```text
cameras.txt, images.txt, points3D.txt
```

If both forms exist, the binary form is authoritative. A training split may
use `points3D.ply` as the initial point cloud only when the reader explicitly
supports it. Converters should otherwise emit `points3D.bin`.

## 5. Split Rules

1. Every split is explicit and self-contained.
2. A reader must not discover a split by replacing `train` with `val` or
   `test` in a path.
3. A reader must not infer split membership from frame-number intervals.
4. `dataset.json` declares all available splits.
5. Image names may differ across splits and do not need matching counterparts.
6. COLMAP image entries must reference files present in that split's
   `images/` directory.
7. Missing required images or cameras are contract violations, not silently
   skipped samples.

## 6. Frame ID and File Naming

All per-frame modalities are joined by `frame_id`.

Requirements:

- a frame ID is unique within a split;
- it contains only ASCII letters, digits, `_`, and `-`;
- it does not contain a directory separator or filename extension;
- all files belonging to a frame use the same stem where practical;
- a converter must preserve the source identity in `frames.json` when it
  renames a frame.

Example:

```text
images/b01_0001.png
priors/matrixcity_gt/depth/b01_0001.exr
priors/matrixcity_gt/normal/b01_0001.exr
```

MatrixCity blocks contain duplicate numeric filenames. A merged split must
therefore prefix the source block:

```text
b01_0001
b02_0001
b10_0001
```

Mill-19 names are already unique within each split and may retain stems such
as `000001`.

## 7. Scene Manifest: dataset.json

`dataset.json` is the authoritative scene-level manifest.

Minimum example:

```json
{
  "schema_version": 1,
  "dataset": "MatrixCity",
  "scene": "small_city_aerial",
  "camera_format": "colmap",
  "camera_convention": "opencv",
  "splits": {
    "train": "train",
    "test": "test"
  }
}
```

Required fields:

| Field | Type | Meaning |
|---|---|---|
| `schema_version` | integer | Contract version. Must be `1` for this document. |
| `dataset` | string | Source dataset name. Informational; it must not select reader behavior. |
| `scene` | string | Stable scene identifier. |
| `camera_format` | string | Must be `colmap` in schema version 1. |
| `camera_convention` | string | Must be `opencv` in schema version 1. |
| `splits` | object | Mapping from logical split name to relative directory. |

Optional provenance and normalization example:

```json
{
  "source_root": "/original/read-only/dataset/path",
  "coordinate_transform": {
    "origin_drb": [-2.0358737, -78.11539, -159.04555],
    "pose_scale_factor": 225.0
  },
  "conversion": {
    "tool": "convert_mill19.py",
    "version": "1"
  }
}
```

Absolute source paths are provenance only. Runtime loading must not depend on
them.

## 8. Split Manifest: frames.json

`frames.json` records the authoritative frame ID and image mapping. Camera
matrices are not duplicated here; COLMAP remains authoritative for cameras.

Example for MatrixCity:

```json
{
  "schema_version": 1,
  "split": "train",
  "frames": [
    {
      "frame_id": "b01_0001",
      "image": "images/b01_0001.png",
      "source": {
        "block": "block_1",
        "frame_index": 1,
        "original_image": "0001.png"
      }
    }
  ]
}
```

Example for Mill-19:

```json
{
  "schema_version": 1,
  "split": "train",
  "frames": [
    {
      "frame_id": "000001",
      "image": "images/000001.jpg",
      "source": {
        "original_image": "P2223229.JPG",
        "original_metadata": "metadata/000001.pt"
      }
    }
  ]
}
```

Required frame fields:

| Field | Type | Meaning |
|---|---|---|
| `frame_id` | string | Stable modality join key. |
| `image` | string | Path relative to the split root. |

The optional `source` object is free-form provenance and must not alter
runtime interpretation.

Consistency requirements:

- every manifest image must exist;
- every manifest image must have exactly one matching COLMAP image entry;
- every COLMAP image used by the split must have exactly one manifest frame;
- duplicate frame IDs or image paths are invalid.

## 9. Geometry Prior Sets

Prior sets are producer-independent extensions under:

```text
<split>/priors/<prior_id>/
```

`prior_id` is an opaque experiment-facing identifier such as:

```text
matrixcity_gt
method_a_v1
method_b_metric
```

The core reader must not branch on these names.

Each prior set must contain `metadata.json`. All modality directories are
optional and declared by that metadata:

```text
<prior_id>/
|-- metadata.json
|-- depth/
|-- normal/
|-- depth_mask/
|-- normal_mask/
`-- confidence/
```

Multiple prior sets must coexist without overwriting each other. Generated
priors must not replace ground truth files.

### 9.1 Prior metadata

Example:

```json
{
  "schema_version": 1,
  "producer": {
    "name": "matrixcity_gt",
    "version": "source"
  },
  "depth": {
    "directory": "depth",
    "extension": ".exr",
    "representation": "z_depth",
    "unit": "scene_unit",
    "scale": 0.01,
    "invalid": "nan"
  },
  "normal": {
    "directory": "normal",
    "extension": ".exr",
    "space": "camera",
    "convention": "opencv",
    "encoding": "float_xyz",
    "orientation": "declared_by_source"
  }
}
```

The metadata describes stored values before any runtime normalization.

Depth metadata must declare:

- directory and extension;
- representation: `z_depth`, `ray_depth`, `inverse_depth`, or `disparity`;
- unit: for example `meter`, `scene_unit`, `relative`, or `unknown`;
- numeric scale applied as `decoded_value * scale`;
- invalid-value convention.

Normal metadata must declare:

- directory and extension;
- space: `camera` or `world`;
- convention when space is `camera`: `opencv` or `opengl`;
- encoding, for example `float_xyz` or `uint8_xyz`;
- orientation convention or `unknown`.

Mask and confidence metadata must be added when those modalities exist.
Confidence values should normalize to `[0, 1]` before reaching a loss.

### 9.2 Prior file matching

Prior files use the frame ID as their stem unless metadata provides an
explicit per-frame mapping. The default lookup is:

```text
<directory>/<frame_id><extension>
```

A visualization-only image must never be declared as a numeric depth or normal
prior.

## 10. Image and Geometry Requirements

### 10.1 RGB

- Supported canonical image encodings are JPEG and PNG.
- All images in a split should have the same resolution. Mixed resolutions
  require explicit reader support and validation.
- COLMAP width and height must agree with the corresponding decoded image.
- Images referenced by a COLMAP distortion model must be compatible with the
  projection used by training. Pre-undistorted PINHOLE images are recommended.

### 10.2 Depth

The storage format may be EXR, PNG, NPY, NPZ, PFM, or another declared format.
The file extension alone does not define semantics.

Before a depth loss is computed, a prior adapter must produce:

```text
float32 [1, H, W] depth
bool    [1, H, W] valid mask
```

The adapter is responsible for representation conversion, scale alignment,
invalid-value handling, and resizing.

### 10.3 Normals

The storage format may be EXR, PNG, NPY, NPZ, or another declared format.
Before a normal loss is computed, a prior adapter must produce:

```text
float32 [3, H, W] unit normals
bool    [1, H, W] valid mask
```

The normalized internal convention should be camera-space OpenCV coordinates:
`+x` right, `+y` down, and `+z` forward. Stored priors may use other declared
conventions, but the adapter must convert them.

## 11. Dataset-Specific Conversion Rules

### 11.1 MatrixCity small_city aerial

Source characteristics:

- ten train blocks and ten test blocks;
- RGB PNG, depth EXR, and normal EXR;
- duplicate numeric filenames across blocks;
- camera data in `transforms.json` and `transforms_origin.json`;
- `transforms.json` contains a selected subset, while
  `transforms_origin.json` covers all source images.

Canonical conversion rules:

1. Keep the source dataset read-only.
2. Use `transforms.json` for the default benchmark export unless the conversion
   configuration explicitly requests all frames.
3. Merge blocks within each split.
4. Prefix frame IDs with `b01_` through `b10_`.
5. Convert source camera poses to one COLMAP model per split.
6. Correct the source pose scaling and coordinate convention during
   conversion, not in the runtime reader.
7. Generate a train initialization point cloud from ground-truth depth or
   another explicitly recorded source.
8. Export GT depth and normals as `priors/matrixcity_gt` without changing
   their source files when links are sufficient.
9. Record block, original frame index, and original filename in `frames.json`.

### 11.2 Mill-19

Source characteristics:

- independently trainable `building` and `rubble` scenes;
- explicit train and val splits;
- RGB JPEG files and matching per-frame `.pt` metadata;
- a complete COLMAP model in each split;
- `mappings.txt` maps original image names to normalized frame names;
- `coordinates.pt` contains `origin_drb` and `pose_scale_factor`.

Canonical conversion rules:

1. Map or link `rgbs/` to canonical `images/`.
2. Preserve each split's existing `sparse/0` model.
3. Retain current numeric frame IDs.
4. Convert `mappings.txt` provenance into `frames.json`.
5. Record `origin_drb` and `pose_scale_factor` in `dataset.json`.
6. Original `.pt` metadata may be archived or linked for provenance, but is
   not required by the canonical runtime contract.
7. Future predicted geometry must be stored as a new prior set and must not be
   mixed with source metadata.

## 12. Storage and Immutability

- Raw datasets should remain read-only.
- Canonical datasets may use relative symbolic links for unchanged RGB or
  prior files when the deployment environment supports them.
- Generated manifests and COLMAP models must be real versioned artifacts.
- Converters must not overwrite an existing prior set unless explicitly run in
  a documented replacement mode.
- Temporary files and caches must not be placed under canonical split
  directories.

## 13. Validation Requirements

A canonical dataset validator must eventually check:

1. JSON schema version and required fields.
2. Declared split directories exist.
3. Frame IDs and image paths are unique.
4. `frames.json`, COLMAP entries, and disk images form a one-to-one mapping.
5. Camera models and decoded image dimensions agree.
6. The train split contains a readable, non-empty initial point cloud.
7. Every declared prior directory and file extension is valid.
8. Required prior coverage is complete for the selected frames.
9. Depth and normal shapes match their RGB images or declare a resize policy.
10. Numeric priors contain enough valid finite samples.
11. Normal vectors are nonzero and can be normalized.
12. Symlink targets resolve.

Formal training should fail before GPU initialization when required contract
checks fail. Missing optional priors may be accepted only when the experiment
configuration explicitly selects an optional policy.

## 14. Non-Goals

Schema version 1 does not define:

- Python reader class structure;
- loss functions or loss weights;
- tool-specific prediction commands;
- online conversion from raw dataset formats;
- partition metadata for distributed city-scale reconstruction;
- dynamic objects, semantic labels, or temporal sequences.

Those features may extend the contract without changing its core frame,
camera, split, and prior-set rules.

## 15. BlitzGS Consumer Responsibilities

BlitzGS consumes independent readiness declarations:

```text
contract-valid   structural and numeric disk contract passed
RGB-ready        RGB + verified COLMAP cameras + train initializer
prior readiness  geometry-ready, partial, or source-only per metadata
```

Current status:

- `dataset-toolkit` can publish contract-valid, RGB-ready MatrixCity and
  Mill-19 scenes independently of BlitzGS implementation status;
- `dataset.json`, `conversion_report.json`, and `frames.json` are consumed by
  the canonical scene-root reader;
- formal geometry evaluation consumes contract-v2 `geometry_references` and
  rejects v1 geometry inputs;
- raw and generic COLMAP layouts are not supported as runtime inputs;
- geometry-reference depth decoding and normalization are implemented; generic
  depth and normal training losses are not;
- MatrixCity GT depth is declared geometry-ready with canonical scale `0.0001`
  and maximum `6.5`, while the combined prior set is partial;
- MatrixCity GT normals must not be used for an oriented normal loss while
  their coordinate space and orientation remain unknown.

At runtime BlitzGS may perform only deterministic operations completely
specified by metadata:

- decode supported JPEG, PNG, EXR, NPY, or NPZ data;
- convert dtype, range, and HWC/CHW layout;
- apply declared fixed depth scale and shift;
- convert a declared ray depth to z-depth;
- convert declared world/OpenGL normals to camera/OpenCV normals;
- resize to training resolution and renormalize normals;
- construct masks and confidence using declared rules.

BlitzGS must not:

- parse raw MatrixCity or Mill-19 source metadata;
- guess semantics from dataset names, producer names, paths, extensions, or
  observed numeric ranges;
- fit depth scale/shift during training;
- silently ignore distortion, principal points, missing priors, or unsupported
  encodings;
- modify canonical files or estimate shared geometry independently on each
  distributed rank.

Source-specific interpretation, estimated alignment, undistortion, point-cloud
construction, expensive geometry processing, and persistent asset changes are
`dataset-toolkit` responsibilities. The full modality-by-modality contract is
defined in `TOOLKIT_BLITZGS_BOUNDARY.md`.
