"""Use the declared observation contract to avoid unnecessary camera capture."""

from juice.utils.mosaic import SINGLE_TOP, T_MOSAIC, source_camera_contract


ROBOTWIN_RGB = {"top": "head_camera", "left_wrist": "left_camera", "right_wrist": "right_camera"}


def named_rgb(observation, cameras):
    views = observation["observation"]
    if missing := [name for name in cameras if "rgb" not in views.get(ROBOTWIN_RGB[name], {})]:
        raise ValueError(f"RoboTwin is missing RGB camera slots: {missing}")
    return {name: views[ROBOTWIN_RGB[name]]["rgb"] for name in cameras}


def camera_input_contract(metadata, source=None):
    return source_camera_contract(metadata, source)


def selected_camera_metadata(metadata, source):
    if source not in metadata.get("source_camera_layouts", {}):
        return metadata
    layout, cameras = camera_input_contract(metadata, source)
    return {**metadata, "camera_layout": layout, "cameras": list(cameras),
            "camera_roles": ["main", *cameras[1:]], "image_count": len(cameras)}


def can_defer_observations(metadata):
    return (metadata.get("camera_layout") == T_MOSAIC
            or (metadata.get("camera_roles") == ["main"] and metadata.get("image_count") == 1))


def policy_camera_args(args, metadata):
    if metadata.get("camera_layout") != T_MOSAIC:
        return args
    return {**args,
            "camera": {**args.get("camera", {}), "collect_head_camera": True, "collect_wrist_camera": True},
            "data_type": {**args.get("data_type", {}), "rgb": True}}


def configure_camera_capture(camera, metadata, data_type):
    if (metadata.get("camera_layout") == T_MOSAIC or metadata.get("camera_roles") != ["main"]
            or metadata.get("image_count") != 1
            or any(data_type.get(name) for name in
                   ("third_view", "depth", "mesh_segmentation", "actor_segmentation", "pointcloud"))):
        return

    def main_only(method):
        def capture(*args, **kwargs):
            enabled = camera.collect_wrist_camera
            cameras, names = camera.static_camera_list, camera.static_camera_name
            camera.collect_wrist_camera = False
            selected = [(item, name) for item, name in zip(cameras, names) if name == "head_camera"]
            camera.static_camera_list = [item for item, _ in selected]
            camera.static_camera_name = [name for _, name in selected]
            try:
                return method(*args, **kwargs)
            finally:
                camera.collect_wrist_camera = enabled
                camera.static_camera_list, camera.static_camera_name = cameras, names
        return capture

    camera.update_picture = main_only(camera.update_picture)
    camera.get_rgba = main_only(camera.get_rgba)
