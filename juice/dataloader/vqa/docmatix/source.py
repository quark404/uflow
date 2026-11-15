from juice.dataloader.vqa.datasets.base import VQASource


def normalize_row(row, position):
    images = row.pop("images")
    pairs = [(text["user"], text["assistant"]) for text in row["texts"]]
    return str(position), images, pairs, row


SOURCE = VQASource(
    "docmatix", "docmatix", label="Docmatix (selected train subset)",
    raw_sources=("docmatix_train_subset",), raw_reader="parquet",
    columns=("images", "texts"), normalize_row=normalize_row)
