"""Strict contract-v2 geometry reference loading for formal benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path


class GeometryContractError(RuntimeError):
    pass


@dataclass(frozen=True)
class GeometryReference:
    reference_id: str
    reference_type: str
    metadata_path: Path
    split: str | None = None
    prior_id: str | None = None
    prior_metadata_path: Path | None = None
    directory: Path | None = None
    extension: str | None = None
    decoder: str | None = None
    layout: str | None = None
    representation: str | None = None
    scale: float = 1.0
    shift: float = 0.0
    invalid: str = "non_finite_or_non_positive"
    valid_min: float = 0.0
    valid_max: float | None = None
    asset_path: Path | None = None
    asset_sha256: str | None = None


def _read_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise GeometryContractError(f"Cannot read geometry contract '{path}': {exc}") from exc
    if not isinstance(value, dict):
        raise GeometryContractError(f"Expected a JSON object in '{path}'")
    return value


def _safe_resolve(root: Path, relative: object, label: str) -> Path:
    if not isinstance(relative, str) or not relative:
        raise GeometryContractError(f"{label} must be a non-empty relative path")
    value = Path(relative)
    if value.is_absolute() or ".." in value.parts:
        raise GeometryContractError(f"{label} is unsafe: {relative!r}")
    resolved = (root / value).resolve()
    try:
        resolved.relative_to(root.resolve())
    except ValueError as exc:
        raise GeometryContractError(f"{label} resolves outside the scene: {relative!r}") from exc
    return resolved


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def files_fingerprint(paths) -> str:
    digest = hashlib.sha256()
    for path in sorted({Path(path).resolve() for path in paths}, key=str):
        digest.update(str(path).encode("utf-8"))
        digest.update(file_sha256(path).encode("ascii"))
    return digest.hexdigest()


def checkpoint_fingerprint(ply_path: Path) -> str:
    """Fingerprint every file that changes the loaded Gaussian/Octree state."""
    ply_path = Path(ply_path).resolve()
    paths = [ply_path]
    octree_path = ply_path.parent / "octree_state.pt"
    if octree_path.is_file():
        paths.append(octree_path)
    return files_fingerprint(paths)


def _require_v2_scene(scene_root: Path) -> tuple[dict, dict]:
    scene_root = scene_root.resolve()
    manifest = _read_json(scene_root / "dataset.json")
    report = _read_json(scene_root / "conversion_report.json")
    if manifest.get("schema_version") != 2 or report.get("schema_version") != 2:
        raise GeometryContractError(
            "Formal geometry benchmarking requires a contract-v2 dataset; reconvert the scene with dataset-toolkit 0.2+"
        )
    coordinates = manifest.get("coordinates")
    if not isinstance(coordinates, dict) or coordinates.get("name") != "canonical_scene" or coordinates.get("unit") != "scene_unit":
        raise GeometryContractError("Contract v2 geometry requires canonical_scene coordinates in scene_unit")
    validation = report.get("validation", {})
    if validation.get("contract_valid") is not True:
        raise GeometryContractError("Dataset conversion report does not declare contract_valid=true")
    return manifest, report


def discover_geometry_reference(scene_root, reference_id=None) -> tuple[GeometryReference, dict]:
    scene_root = Path(scene_root).resolve()
    manifest, _ = _require_v2_scene(scene_root)
    references = manifest.get("geometry_references")
    if not isinstance(references, dict):
        raise GeometryContractError("dataset.json has no geometry_references object")
    if reference_id is None:
        if len(references) != 1:
            raise GeometryContractError(
                f"Expected one geometry reference, found {sorted(references)}; use --reference-id"
            )
        reference_id = next(iter(references))
    if reference_id not in references:
        raise GeometryContractError(f"Unknown geometry reference {reference_id!r}; declared={sorted(references)}")
    metadata_path = _safe_resolve(scene_root, references[reference_id], "geometry reference metadata")
    metadata = _read_json(metadata_path)
    required = {
        "schema_version": 2, "reference_id": reference_id,
        "readiness": "geometry_ready", "coordinate_system": "canonical_scene", "unit": "scene_unit",
    }
    for key, expected in required.items():
        if metadata.get(key) != expected:
            raise GeometryContractError(f"Geometry reference {reference_id}/{key} must be {expected!r}")
    reference_type = metadata.get("type")
    if reference_type == "depth_sequence":
        source = metadata.get("source")
        if not isinstance(source, dict) or source.get("modality") != "depth":
            raise GeometryContractError(f"Depth reference {reference_id} has an invalid source")
        split, prior_id = source.get("split"), source.get("prior_id")
        splits = manifest.get("splits", {})
        if split not in splits or not isinstance(prior_id, str):
            raise GeometryContractError(f"Depth reference {reference_id} has an undeclared split or prior")
        split_root = _safe_resolve(scene_root, splits[split], f"split {split}")
        prior_path = split_root / "priors" / prior_id / "metadata.json"
        prior = _read_json(prior_path)
        depth = prior.get("depth")
        if prior.get("schema_version") != 2 or not isinstance(depth, dict) or depth.get("readiness") != "geometry_ready":
            raise GeometryContractError(f"Depth reference {reference_id} does not resolve to a v2 geometry-ready prior")
        expected_depth = {
            "representation": "z_depth", "unit": "scene_unit",
            "layout": "HW", "resolution_relation": "pixel_aligned_with_rgb",
        }
        for key, expected in expected_depth.items():
            if depth.get(key) != expected:
                raise GeometryContractError(f"Depth prior {prior_id}/{key} must be {expected!r}")
        try:
            scale, shift = float(depth["scale"]), float(depth["shift"])
            valid_min = float(depth["valid_range"]["min"])
            valid_max = float(depth["valid_range"]["max"])
        except (KeyError, TypeError, ValueError) as exc:
            raise GeometryContractError(f"Depth prior {prior_id} has invalid normalization metadata") from exc
        directory = _safe_resolve(prior_path.parent, depth.get("directory"), "depth directory")
        return GeometryReference(
            reference_id, reference_type, metadata_path, split=split, prior_id=prior_id,
            prior_metadata_path=prior_path, directory=directory,
            extension=depth.get("extension"), decoder=depth.get("decoder"), layout=depth.get("layout"),
            representation="z_depth", scale=scale, shift=shift, invalid=depth.get("invalid"),
            valid_min=valid_min, valid_max=valid_max,
        ), manifest
    if reference_type not in {"point_cloud", "mesh"}:
        raise GeometryContractError(f"Unsupported geometry reference type: {reference_type!r}")
    asset = metadata.get("asset")
    if not isinstance(asset, dict) or asset.get("format") != "ply":
        raise GeometryContractError(f"Geometry reference {reference_id} has an invalid PLY asset")
    asset_path = _safe_resolve(metadata_path.parent, asset.get("path"), "geometry asset")
    expected_hash = asset.get("sha256")
    if not isinstance(expected_hash, str) or file_sha256(asset_path) != expected_hash:
        raise GeometryContractError(f"Geometry reference {reference_id} asset hash mismatch")
    return GeometryReference(
        reference_id, reference_type, metadata_path,
        asset_path=asset_path, asset_sha256=expected_hash,
    ), manifest


def contract_fingerprint(scene_root: Path, reference: GeometryReference, manifest: dict) -> str:
    scene_root = Path(scene_root).resolve()
    paths = [scene_root / "dataset.json", scene_root / "conversion_report.json", reference.metadata_path]
    if reference.reference_type == "depth_sequence":
        split_root = _safe_resolve(scene_root, manifest["splits"][reference.split], f"split {reference.split}")
        frames_path = split_root / "frames.json"
        paths.extend([frames_path, reference.prior_metadata_path])
        frames = _read_json(frames_path).get("frames")
        if not isinstance(frames, list) or not frames:
            raise GeometryContractError(
                f"Depth reference {reference.reference_id} requires a non-empty frames array"
            )
        if not isinstance(reference.extension, str) or not reference.extension:
            raise GeometryContractError(
                f"Depth reference {reference.reference_id} has no file extension"
            )
        frame_ids = set()
        for index, frame in enumerate(frames):
            frame_id = frame.get("frame_id") if isinstance(frame, dict) else None
            if not isinstance(frame_id, str) or not frame_id or frame_id in frame_ids:
                raise GeometryContractError(
                    f"Depth reference {reference.reference_id} has an invalid or duplicate "
                    f"frame_id at index {index}: {frame_id!r}"
                )
            frame_ids.add(frame_id)
            depth_path = _safe_resolve(
                reference.directory,
                f"{frame_id}{reference.extension}",
                f"depth file for frame {frame_id}",
            )
            if not depth_path.is_file():
                raise GeometryContractError(
                    f"Missing depth file for frame {frame_id}: {depth_path}"
                )
            paths.append(depth_path)
        model_root = split_root / "sparse" / "0"
        for name in ("cameras.bin", "cameras.txt", "images.bin", "images.txt"):
            path = model_root / name
            if path.is_file():
                paths.append(path)
    else:
        paths.append(reference.asset_path)
    return files_fingerprint(paths)
