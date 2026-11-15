from juice.dataloader.vqa.datasets.base import VQASource


def normalize_row(row, position):
    image = row.pop("image")
    pairs = [("Describe the image.", row["synthetic_caption"] or row["caption"])]
    return str(position), image, pairs, row


SOURCE = VQASource(
    "dalle3", "dalle3", kinds=("caption", "vqa"), label="DALL-E 3",
    raw_sources=("dalle3",), raw_reader="parquet",
    columns=("image", "caption", "synthetic_caption", "image_hash", "message_id", "link"),
    normalize_row=normalize_row)
