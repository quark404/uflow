from juice.dataloader.vqa.datasets.base import VQASource

SOURCE = VQASource(
    "blip3o_short_caption", "blip3o_short_caption", kinds=("caption",), label="BLIP3o Short Caption",
    raw_sources=("BLIP3o-Pretrain-Short-Caption",), raw_reader="tar_caption")
