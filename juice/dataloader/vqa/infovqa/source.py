from juice.dataloader.vqa.datasets.base import VQASource


def normalize_row(row, position):
    image = row.pop("image")
    answers = row["answers"]
    pairs = [(row["question"], answers[0] if answers else "")]
    return str(row.get("questionId", position)), image, pairs, row


SOURCE = VQASource(
    "infovqa", "infovqa", label="InfographicVQA", raw_sources=("infovqa",), raw_reader="parquet",
    columns=("image", "questionId", "question", "answers", "image_url"), normalize_row=normalize_row)
