"""Shared named-camera RGB preprocessing without training or simulator dependencies."""

import numpy as np
from PIL import Image


SINGLE_TOP = "single_top"
T_MOSAIC = "t_mosaic_3view"
SINGLE_CAMERA = ("top",)
MOSAIC_CAMERAS = ("top", "left_wrist", "right_wrist")
MOSAIC_SIZE = 224
MOSAIC_SLOTS = {
    "top": (0, 0, 224, 140),
    "left_wrist": (0, 140, 112, 224),
    "right_wrist": (112, 140, 224, 224),
}


def camera_contract(layout=SINGLE_TOP, cameras=None):
    expected = {SINGLE_TOP: SINGLE_CAMERA, T_MOSAIC: MOSAIC_CAMERAS}.get(layout) if isinstance(layout, str) else None
    if expected is None or (cameras is not None and
                            (not isinstance(cameras, (list, tuple)) or tuple(cameras) != expected)):
        raise ValueError(f"invalid camera layout/order: {layout!r}, {cameras!r}; expected {expected}")
    return layout, expected


def t_mosaic(views):
    """Fill all three named RGB slots, aligned to the SigLIP2 14px grid."""
    if not isinstance(views, dict) or views.keys() != MOSAIC_SLOTS.keys():
        raise ValueError("mosaic requires top, left_wrist and right_wrist camera slots")
    with Image.new("RGB", (MOSAIC_SIZE, MOSAIC_SIZE)) as canvas:
        for name, (left, top, right, bottom) in MOSAIC_SLOTS.items():
            image = views[name]
            if isinstance(image, np.ndarray):
                if image.dtype != np.uint8 or image.ndim != 3 or image.shape[-1] != 3 or not image.size:
                    raise ValueError(f"{name}: mosaic requires nonempty uint8 RGB [H,W,3]")
            elif not isinstance(image, Image.Image) or image.mode != "RGB" or not all(image.size):
                raise ValueError(f"{name}: mosaic requires a nonempty RGB image")
            owned = isinstance(image, np.ndarray)
            rgb = Image.fromarray(image) if owned else image
            try:
                with rgb.resize((right - left, bottom - top), Image.Resampling.BICUBIC) as resized:
                    canvas.paste(resized, (left, top))
            finally:
                if owned:
                    rgb.close()
        return np.array(canvas)


def source_camera_contract(metadata, source):
    layout = (metadata.get("source_camera_layouts") or {}).get(source)
    if layout is not None:
        return camera_contract(layout)
    return camera_contract(metadata.get("camera_layout", SINGLE_TOP), metadata.get("cameras"))
