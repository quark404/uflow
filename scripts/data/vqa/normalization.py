"""Pure native InfoVQA/SAT text rules used when materializing physical stores."""

import hashlib
import json
import re


ORDER_DEPENDENT = re.compile(
    r"\b(?:first|second|third|fourth|fifth|last)\s+(?:option|choice|answer)\b"
    r"|\b(?:option|choice)\s+[A-E]\b|\b(?:all|none)\s+of\s+the\s+above\b", re.I)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def normalize(family, metadata, image_hashes):
    if family not in {"infovqa", "sat"}:
        raise ValueError("unsupported native VQA family")
    question = metadata.get("question")
    answers = metadata.get("answers")
    if (not isinstance(question, str) or not question.strip() or not isinstance(answers, list)
            or not answers or any(not isinstance(answer, str) or not answer.strip() for answer in answers)):
        raise ValueError("invalid native VQA question or answers")
    native_question, native_answers = question, answers
    question = question.strip()
    answers = [answer.strip() for answer in answers]
    if family == "infovqa":
        answer, options = answers[0], ()
        stored = (question, answer)
        alternatives = list(dict.fromkeys(answers))
    else:
        answer = metadata.get("correct_answer")
        if not isinstance(answer, str) or answer.strip() not in answers:
            raise ValueError("SAT correct answer is not an option value")
        answer = answer.strip()
        stored = ((native_question + "\nOptions:\n" + "\n".join(native_answers)).strip(), answer)
        options = tuple(sorted(set(answers)))
        alternatives = [answer]
    return {"key": digest([image_hashes, question, options]), "question": question, "answer": answer,
            "options": options, "acceptable_answers": alternatives}, stored
