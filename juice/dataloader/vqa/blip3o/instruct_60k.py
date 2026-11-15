from juice.dataloader.vqa.datasets.base import VQASource

SOURCE = VQASource(
    "blip3o_60k", "blip3o_60k", kinds=("caption",), label="BLIP3o-60k (downloaded subsets)",
    raw_sources=("blip3o_60k_media",), raw_reader="tar_caption")
