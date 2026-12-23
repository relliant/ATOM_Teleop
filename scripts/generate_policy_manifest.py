#!/usr/bin/env python3
import argparse
import os
import sys
from pathlib import Path
from typing import Optional

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from deployment.policy_runtime import inspect_onnx_model, sha256_file
from deployment.robot_specs import get_robot_spec


def _normalize_shape(shape):
    return [None if item in ("None", "batch_size") else item for item in shape]


def _final_dim(shape):
    normalized = _normalize_shape(shape)
    return normalized[-1]


def _dynamic_batch_shape(expected_last_dim: int):
    return [None, expected_last_dim]


def _output_shape_candidates(num_actions: int):
    return ([num_actions], [None, num_actions])


def _shape_matches(actual_shape, expected_shape) -> bool:
    actual = _normalize_shape(actual_shape)
    expected = _normalize_shape(expected_shape)
    if len(actual) != len(expected):
        return False
    return all(exp is None or act == exp for act, exp in zip(actual, expected))


def _maybe_validate_shape(label: str, actual_shape, expected_shapes) -> None:
    actual = _normalize_shape(actual_shape)
    if any(_shape_matches(actual, expected) for expected in expected_shapes):
        return
    raise ValueError(f"ONNX {label} shape mismatch: got {actual_shape}, expected one of {expected_shapes}")


def _maybe_validate_last_dim(label: str, actual_shape, expected_last_dim: int) -> None:
    last_dim = _final_dim(actual_shape)
    if last_dim is None:
        return
    if int(last_dim) != expected_last_dim:
        raise ValueError(
            f"ONNX {label} shape mismatch: expected last dim {expected_last_dim}, got {actual_shape}"
        )


def _resolve_version(policy_path: str, explicit_version: Optional[str]) -> str:
    if explicit_version:
        return explicit_version
    parent_name = Path(policy_path).parent.name
    if parent_name == "exported_policy":
        return Path(policy_path).stem
    return parent_name


def _resolve_manifest_path(policy_path: str, output_path: Optional[str]) -> str:
    if output_path:
        return output_path
    policy_file = Path(policy_path)
    if policy_file.parent.name == "exported_policy":
        bundle_dir = policy_file.parent / policy_file.stem
        bundle_dir.mkdir(parents=True, exist_ok=True)
        return str(bundle_dir / "policy_manifest.yaml")
    return str(policy_file.parent / "policy_manifest.yaml")


def _resolve_policy_entry(policy_path: str, manifest_path: str) -> str:
    return os.path.relpath(policy_path, os.path.dirname(manifest_path))


def _resolve_bundle_root(policy_path: str, manifest_path: str) -> str:
    policy_file = Path(policy_path).resolve()
    manifest_file = Path(manifest_path).resolve()
    common_root = os.path.commonpath([str(policy_file.parent), str(manifest_file.parent)])
    return os.path.relpath(common_root, manifest_file.parent)


def _base_manifest_fields(robot_name: str, policy_path: str, version: str, manifest_path: str) -> dict:
    spec = get_robot_spec(robot_name)
    onnx_info = inspect_onnx_model(policy_path)
    manifest = spec.to_manifest_dict()
    manifest.update(
        {
            "policy_format": "onnx",
            "bundle_root": _resolve_bundle_root(policy_path, manifest_path),
            "policy_path": _resolve_policy_entry(policy_path, manifest_path),
            "model_checksum_sha256": sha256_file(policy_path),
            "model_input_name": onnx_info["input_name"],
            "model_input_shape": onnx_info["input_shape"],
            "model_output_name": onnx_info["output_name"],
            "model_output_shape": onnx_info["output_shape"],
            "version": version,
        }
    )
    return manifest, onnx_info, spec


def _validate_manifest_shapes(spec, onnx_info) -> None:
    _maybe_validate_last_dim("input", onnx_info["input_shape"], spec.total_obs_size)
    _maybe_validate_last_dim("output", onnx_info["output_shape"], spec.num_actions)
    _maybe_validate_shape(
        "input",
        onnx_info["input_shape"],
        (_dynamic_batch_shape(spec.total_obs_size),),
    )
    _maybe_validate_shape(
        "output",
        onnx_info["output_shape"],
        _output_shape_candidates(spec.num_actions),
    )


def infer_robot_from_path(policy_path: str) -> str:
    normalized = policy_path.lower()
    if "walker" in normalized:
        return "walker"
    if "tienkung" in normalized:
        return "tienkung"
    if "g1" in normalized or "twist2" in normalized:
        return "unitree_g1"
    raise ValueError(
        "Could not infer robot from policy path. Please pass --robot explicitly."
    )


def build_manifest(policy_path: str, robot_name: str, version: Optional[str] = None, output_path: Optional[str] = None) -> dict:
    manifest_path = _resolve_manifest_path(policy_path, output_path)
    resolved_version = _resolve_version(policy_path, version)
    manifest, onnx_info, spec = _base_manifest_fields(robot_name, policy_path, resolved_version, manifest_path)
    _validate_manifest_shapes(spec, onnx_info)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate deployment manifest for an exported ONNX policy")
    parser.add_argument("--policy", required=True, help="Path to exported ONNX model")
    parser.add_argument("--robot", default=None, help="Robot name override")
    parser.add_argument("--output", default=None, help="Output manifest path")
    parser.add_argument("--version", default=None, help="Version string override")
    args = parser.parse_args()

    policy_path = os.path.abspath(args.policy)
    if not os.path.exists(policy_path):
        raise FileNotFoundError(f"Policy file does not exist: {policy_path}")

    robot_name = args.robot or infer_robot_from_path(policy_path)
    output_path = _resolve_manifest_path(policy_path, args.output)
    manifest = build_manifest(policy_path, robot_name, version=args.version, output_path=output_path)

    with open(output_path, "w", encoding="utf-8") as file:
        yaml.safe_dump(manifest, file, sort_keys=False)
    print(f"Policy manifest written to: {output_path}")


if __name__ == "__main__":
    main()
