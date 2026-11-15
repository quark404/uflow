from juice.dataloader.vqa.datasets.base import VQASource

SOURCE = VQASource(
    "pixelprose", "pixelprose", kinds=("caption",), label="PixelProse",
    raw_sources=("pixelprose_caption",), raw_reader="pixelprose")
