"""Use the declared observation contract to avoid unnecessary camera capture."""


def configure_camera_capture(camera, metadata, data_type):
    if (metadata.get("camera_roles") != ["main"] or metadata.get("image_count") != 1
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
