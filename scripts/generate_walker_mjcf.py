#!/usr/bin/env python3
"""Generate a sim2sim-ready Walker MJCF from the training URDF."""

import argparse
import copy
import os
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_URDF = REPO_ROOT / "assets/walker/urdf/walker_tienkung_ei_nofinger_simple_collision.urdf"
DEFAULT_OUTPUT = REPO_ROOT / "assets/walker/urdf/walker_tienkung_ei_nofinger_aligned.xml"
ARMATURE_BY_JOINT = {
    "hip_roll_l_joint": 0.0103, "hip_pitch_l_joint": 0.0251, "hip_yaw_l_joint": 0.0103,
    "knee_pitch_l_joint": 0.0251, "ankle_pitch_l_joint": 0.003597, "ankle_roll_l_joint": 0.003597,
    "hip_roll_r_joint": 0.0103, "hip_pitch_r_joint": 0.0251, "hip_yaw_r_joint": 0.0103,
    "knee_pitch_r_joint": 0.0251, "ankle_pitch_r_joint": 0.003597, "ankle_roll_r_joint": 0.003597,
    "waist_yaw_joint": 0.0103,
}


def _build_floating_urdf(source: Path, output: Path) -> None:
    tree = ET.parse(source)
    robot = tree.getroot()

    robot.insert(0, ET.Element("link", {"name": "world"}))
    root_joint = ET.Element("joint", {"name": "root", "type": "floating"})
    ET.SubElement(root_joint, "parent", {"link": "world"})
    ET.SubElement(root_joint, "child", {"link": "pelvis"})
    ET.SubElement(root_joint, "origin", {"xyz": "0 0 1.0", "rpy": "0 0 0"})
    robot.insert(1, root_joint)

    mujoco_options = ET.SubElement(robot, "mujoco")
    ET.SubElement(
        mujoco_options,
        "compiler",
        {
            "discardvisual": "false",
            "meshdir": str(source.parent.resolve()),
        },
    )
    tree.write(output, encoding="utf-8", xml_declaration=True)


def _add_world_assets(root: ET.Element) -> ET.Element:
    asset = ET.SubElement(root, "asset")
    ET.SubElement(
        asset,
        "texture",
        {
            "type": "skybox",
            "builtin": "gradient",
            "rgb1": "0.3 0.5 0.7",
            "rgb2": "0 0 0",
            "width": "512",
            "height": "512",
        },
    )
    ET.SubElement(
        asset,
        "texture",
        {
            "name": "texplane",
            "type": "2d",
            "builtin": "checker",
            "rgb1": ".2 .3 .4",
            "rgb2": ".1 .15 .2",
            "width": "512",
            "height": "512",
            "mark": "cross",
            "markrgb": ".8 .8 .8",
        },
    )
    ET.SubElement(
        asset,
        "material",
        {
            "name": "matplane",
            "reflectance": "0.3",
            "texture": "texplane",
            "texrepeat": "1 1",
            "texuniform": "true",
        },
    )
    return asset


def _add_worldbody(root: ET.Element, pelvis: ET.Element) -> None:
    worldbody = ET.SubElement(root, "worldbody")
    ET.SubElement(
        worldbody,
        "light",
        {
            "directional": "true",
            "diffuse": ".4 .4 .4",
            "specular": ".1 .1 .1",
            "pos": "0 0 5",
            "dir": "0 0 -1",
            "castshadow": "false",
        },
    )
    ET.SubElement(
        worldbody,
        "light",
        {
            "directional": "true",
            "diffuse": ".6 .6 .6",
            "specular": ".2 .2 .2",
            "pos": "0 0 4",
            "dir": "0 0 -1",
        },
    )
    ET.SubElement(
        worldbody,
        "geom",
        {
            "name": "floor",
            "pos": "0 0 0",
            "size": "100 100 1",
            "type": "plane",
            "material": "matplane",
            "margin": "0.001",
            "contype": "1",
            "conaffinity": "15",
            "friction": "1.6",
            "condim": "3",
        },
    )

    site = ET.Element("site", {"name": "imu", "size": "0.01", "pos": "0 0 0"})
    children = list(pelvis)
    first_body = next((i for i, child in enumerate(children) if child.tag == "body"), len(children))
    pelvis.insert(first_body, site)
    worldbody.append(pelvis)


def _add_actuators_and_sensors(root: ET.Element, joint_names) -> None:
    actuator = ET.SubElement(root, "actuator")
    for name in joint_names:
        ET.SubElement(actuator, "motor", {"name": name, "joint": name})

    sensor = ET.SubElement(root, "sensor")
    for name in joint_names:
        ET.SubElement(sensor, "jointpos", {"joint": name, "user": "6"})
    for name in joint_names:
        ET.SubElement(sensor, "jointvel", {"joint": name, "user": "6"})

    ET.SubElement(
        sensor,
        "framequat",
        {"name": "orientation", "objtype": "site", "objname": "imu", "noise": "0.001"},
    )
    ET.SubElement(
        sensor,
        "framepos",
        {"name": "position", "objtype": "site", "objname": "imu", "noise": "0.001"},
    )
    ET.SubElement(
        sensor,
        "gyro",
        {"name": "angular-velocity", "site": "imu", "noise": "0.005", "cutoff": "34.9"},
    )
    ET.SubElement(
        sensor,
        "velocimeter",
        {"name": "linear-velocity", "site": "imu", "noise": "0.001", "cutoff": "30"},
    )


def generate(source: Path, output: Path) -> None:
    source = source.resolve()
    output = output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="walker_mjcf_") as temp_dir:
        temp_dir = Path(temp_dir)
        floating_urdf = temp_dir / "walker_floating.urdf"
        raw_mjcf = temp_dir / "walker_raw.xml"
        _build_floating_urdf(source, floating_urdf)

        raw_model = mujoco.MjModel.from_xml_path(str(floating_urdf))
        mujoco.mj_saveLastXML(str(raw_mjcf), raw_model)
        raw_root = ET.parse(raw_mjcf).getroot()

    result = ET.Element("mujoco", {"model": "walker_tienkung_ei_nofinger_aligned"})
    mesh_dir = os.path.relpath(source.parent / "meshes", output.parent)
    ET.SubElement(
        result,
        "compiler",
        {"angle": "radian", "meshdir": mesh_dir, "eulerseq": "zyx", "autolimits": "true"},
    )
    ET.SubElement(
        result,
        "option",
        {"gravity": "0 0 -9.81", "solver": "PGS", "timestep": "0.002", "integrator": "implicitfast"},
    )
    ET.SubElement(result, "size", {"njmax": "500", "nconmax": "100"})

    asset = _add_world_assets(result)
    for mesh in raw_root.findall("./asset/mesh"):
        mesh = copy.deepcopy(mesh)
        mesh.set("file", Path(mesh.attrib["file"]).name)
        asset.append(mesh)

    pelvis = raw_root.find("./worldbody/body[@name='pelvis']")
    if pelvis is None:
        raise RuntimeError("Converted URDF does not contain a floating pelvis body")
    pelvis = copy.deepcopy(pelvis)

    joint_names = [
        joint.attrib["name"]
        for joint in pelvis.iter("joint")
        if joint.attrib.get("name") != "root"
    ]
    if len(joint_names) != 30:
        raise RuntimeError(f"Expected 30 Walker joints, got {len(joint_names)}")

    for joint in pelvis.iter("joint"):
        name = joint.attrib.get("name")
        if name in ARMATURE_BY_JOINT:
            joint.set("armature", str(ARMATURE_BY_JOINT[name]))
        elif name and name.endswith("_joint"):
            joint.set("armature", "0.003597")

    _add_worldbody(result, pelvis)
    _add_actuators_and_sensors(result, joint_names)

    tree = ET.ElementTree(result)
    ET.indent(tree, space="  ")
    tree.write(output, encoding="utf-8", xml_declaration=False)

    model = mujoco.MjModel.from_xml_path(str(output))
    total_mass = float(model.body_mass.sum())
    if model.nu != 30 or model.nq != 37 or model.nv != 36:
        raise RuntimeError(
            f"Generated model dimensions are invalid: nq={model.nq}, nv={model.nv}, nu={model.nu}"
        )
    if abs(total_mass - 67.208464) > 1e-4:
        raise RuntimeError(f"Generated model mass is {total_mass}, expected 67.208464 kg")

    print(f"Generated {output}")
    print(
        f"nbody={model.nbody - 1}, nq={model.nq}, nv={model.nv}, "
        f"nu={model.nu}, mass={total_mass:.6f} kg"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    generate(args.urdf, args.output)


if __name__ == "__main__":
    main()
