"""ALLaVA LAION image acceptance for full LMDB conversion."""

import io

from PIL import Image


def image_shape(payload):
    try:
        with Image.open(io.BytesIO(payload)) as image:
            image.load()
            return [image.height, image.width, 3]
    except OSError:
        return None
