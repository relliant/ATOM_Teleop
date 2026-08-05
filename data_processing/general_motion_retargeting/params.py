import pathlib

import yaml


HERE = pathlib.Path(__file__).parent
IK_CONFIG_ROOT = HERE / "ik_configs"
ASSET_ROOT = HERE / ".." / "assets"

with (HERE / "configs" / "retargeting.yaml").open("r", encoding="utf-8") as config_file:
    _CONFIG = yaml.safe_load(config_file)

ROBOT_XML_DICT = {
    robot: ASSET_ROOT / relative_path
    for robot, relative_path in _CONFIG["robot_xml"].items()
}

IK_CONFIG_DICT = {
    source: {
        robot: IK_CONFIG_ROOT / relative_path
        for robot, relative_path in robot_configs.items()
    }
    for source, robot_configs in _CONFIG["ik_configs"].items()
}

ROBOT_BASE_DICT = dict(_CONFIG["robot_base"])
VIEWER_CAM_DISTANCE_DICT = dict(_CONFIG["viewer_camera_distance"])
