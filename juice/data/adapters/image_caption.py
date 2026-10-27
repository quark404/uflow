"""Plain image/caption records in JSON or JSONL."""


def image_caption(row: dict) -> tuple[str, str] | None:
    image, caption = row.get("image"), row.get("caption")
    if not isinstance(image, str) or not image.strip():
        return None
    if not isinstance(caption, str) or not caption.strip():
        return None
    return image.strip(), caption.strip()
