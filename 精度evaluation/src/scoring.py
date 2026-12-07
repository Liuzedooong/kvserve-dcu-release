"""Scoring for the three frozen cohorts."""

from difflib import SequenceMatcher
import re


def mrcr_score(text, row):
    prefix = row["prefix"]
    if not text.startswith(prefix):
        return 0., None
    answer = text.removeprefix(prefix)
    return SequenceMatcher(None, answer, row["gold"].removeprefix(prefix)).ratio(), answer


def normalized_gold(scorer, gold):
    text = str(gold).strip()
    if scorer == "integer":
        if not re.fullmatch(r"[0-9]{1,3}", text):
            raise ValueError(f"Invalid integer gold {gold!r}")
        return int(text)
    if scorer == "choice":
        if not re.fullmatch(r"[A-Z]", text.upper()):
            raise ValueError(f"Invalid multiple-choice gold {gold!r}")
        return text.upper()
    if not text:
        raise ValueError("Empty answer")
    return " ".join(text.casefold().split())


def score_answer(text, scorer):
    final = text.rsplit("</think>", 1)[-1].strip()
    if "<think>" in final or not final:
        return None
    atom = r"[0-9]{1,3}" if scorer == "integer" else r"[A-Z]"
    if scorer == "exact":
        return normalized_gold(scorer, final)
    boxes = list(re.finditer(r"\\boxed\s*\{", final))
    if boxes:
        match = re.match(r"\s*(" + atom + r")\s*\}", final[boxes[-1].end():], re.I)
    else:
        match = re.fullmatch(r"(?:final\s+answer\s*[:=]\s*)?\$?\s*(" + atom +
                             r")\s*\$?\.?\s*", final, re.I)
    return normalized_gold(scorer, match.group(1)) if match else None


def score(text, row, scorer):
    if scorer == "mrcr":
        value, prediction = mrcr_score(text, row)
        return prediction, value
    prediction = score_answer(text, scorer)
    return prediction, prediction == normalized_gold(scorer, row["gold"])
