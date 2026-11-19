"""Place per-run robot configuration in writable local storage."""

from pathlib import Path


def local_embodiment(args, root):
    source = Path(args["left_robot_file"]).resolve()
    destination = root / "runtime" / source.name
    destination.mkdir(parents=True)
    for path in source.iterdir():
        target = destination / path.name
        if path.name.startswith("curobo") and path.suffix == ".yml":
            content = path.read_text()
            old_root = "/horizon-bucket/robot_lab/users/sen.wang-labs/starVLA/RoboTwin"
            target.write_text(content.replace(old_root, str(Path.cwd())))
        else:
            target.symlink_to(path)
    args.update(left_robot_file=str(destination), right_robot_file=str(destination))
