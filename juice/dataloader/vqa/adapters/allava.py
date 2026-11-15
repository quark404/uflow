"""ALLaVA Caption annotations; instruction prompts are not training captions."""

from juice.dataloader.vqa.adapters.image_caption import image_caption


def allava_caption(row: dict) -> tuple[str, str] | None:
    pair = image_caption(row)
    if pair is not None:
        return pair
    conversations = row.get("conversations")
    if not isinstance(conversations, list):
        return None
    answers = [turn.get("value") for turn in conversations
               if isinstance(turn, dict) and turn.get("from") == "gpt"]
    if len(answers) != 1:
        return None
    return image_caption({"image": row.get("image"), "caption": answers[0]})
