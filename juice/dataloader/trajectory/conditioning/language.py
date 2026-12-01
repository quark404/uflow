"""English text checks and optional camera-aware language conditioning."""

import unicodedata


def require_english_text(text, field, *, allow_numeric=False):
    if not isinstance(text, str) or not text.strip() or not any(
            character.isascii() and (character.isalpha() or (allow_numeric and character.isdigit()))
            for character in text):
        raise ValueError(f"{field} requires nonempty English text")
    if any(character.isalpha() and "LATIN" not in unicodedata.name(character, "") for character in text):
        raise ValueError(f"{field} violates the English-only task policy: non-Latin letters are not allowed")
    return text.strip()


def build_language_conditioning(instruction, *, camera=None, extras=None, mode="raw", formatter=None):
    if mode == "raw":
        return instruction
    if mode != "camera_params":
        raise ValueError("language mode must be raw or camera_params")
    if formatter is not None:
        return formatter(instruction, camera=camera, extras=extras)
    from juice.dataloader.trajectory.geometry.camera import camera_from_base, intrinsics_matrix

    entries = []
    for name, calibration in sorted((camera or {}).items()):
        intrinsics = intrinsics_matrix(calibration.intrinsics)
        extrinsics = camera_from_base(calibration)
        entries.append(f"Camera {name}: fx={intrinsics[0, 0]:g}, fy={intrinsics[1, 1]:g}, "
                       f"cx={intrinsics[0, 2]:g}, cy={intrinsics[1, 2]:g}; "
                       f"T_cam_base={extrinsics.tolist()}; convention={calibration.frame_convention}")
    if extras:
        entries.append(f"Extras: {extras}")
    return "\n".join([instruction, *entries])
