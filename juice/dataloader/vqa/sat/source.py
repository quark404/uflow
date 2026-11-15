from juice.dataloader.vqa.datasets.base import VQASource


def normalize_row(row, position):
    images = row.pop("images")
    question = row["question"]
    if row["answers"]:
        question += "\nOptions:\n" + "\n".join(str(option) for option in row["answers"])
    return str(position), images, [(question, row["correct_answer"])], row


SOURCE = VQASource(
    "sat", "sat", label="SAT-v2", raw_sources=("sat_spatial_train",), raw_reader="parquet",
    columns=("images", "question", "answers", "correct_answer", "question_type"), normalize_row=normalize_row)
