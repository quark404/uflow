from juice.dataloader.vqa.datasets.base import VQASource

SOURCE = VQASource(
    "blip3o_long_caption", "blip3o_long_caption", kinds=("caption",), label="BLIP3o Long Caption",
    raw_sources=("BLIP3o-Pretrain-Long-Caption",), raw_reader="tar_caption")
