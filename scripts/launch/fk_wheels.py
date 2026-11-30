"""Filesystem boundary for offline FK packages."""

from pathlib import Path
import shutil
from zipfile import BadZipFile, ZipFile

from packaging.utils import InvalidWheelFilename, parse_wheel_filename


def offline_wheels(path):
    root = Path(path).expanduser()
    hint = "Use --fk-wheels with a pytorch_kinematics wheel or a directory of offline FK wheels."
    if not root.exists():
        raise FileNotFoundError(f"Offline FK wheel path does not exist: {root}. {hint}")
    try:
        wheels = sorted(file for file in root.iterdir() if file.suffix == ".whl") if root.is_dir() else [root]
    except OSError as error:
        raise ValueError(f"Cannot read offline FK wheel directory: {root}. {hint}") from error
    for wheel in wheels:
        try:
            if not wheel.is_file():
                raise ValueError(f"Offline wheel is not a regular file: {wheel}. {hint}")
            parse_wheel_filename(wheel.name)
            distribution, version = wheel.name.split("-")[:2]
            with ZipFile(wheel) as archive:
                archive.getinfo(f"{distribution}-{version}.dist-info/WHEEL")
        except (InvalidWheelFilename, BadZipFile, OSError, KeyError) as error:
            raise ValueError(f"Invalid or unreadable offline wheel: {wheel}. {hint}") from error
    if not any(wheel.name.startswith("pytorch_kinematics-") for wheel in wheels):
        raise ValueError(f"No pytorch_kinematics wheel in {root}. {hint}")
    return wheels


def package_wheels(destination, wheels):
    destination.mkdir()
    for wheel in wheels:
        shutil.copy2(wheel, destination / wheel.name)
