from juice.dataloader.vqa.datasets.base import VQASource


def normalize_row(row, position):
    images = row.pop("images")
    return str(row.get("idx", position)), images, [(row["question"], row["answer"])], row


SOURCE = VQASource(
    "visualwebinstruct", "visualwebinstruct", label="VisualWebInstruct-verified",
    raw_sources=("visualwebinstruct_verified",), raw_reader="parquet",
    columns=("images", "idx", "question", "answer", "short_answer", "difficulty"),
    normalize_row=normalize_row)
