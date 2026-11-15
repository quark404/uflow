from juice.dataloader.vqa.datasets.base import VQASource

SOURCE = VQASource(
    "journeydb", "journeydb", kinds=("caption",), label="BLIP3o JourneyDB",
    raw_sources=("BLIP3o-Pretrain-JourneyDB",), raw_reader="tar_caption")
