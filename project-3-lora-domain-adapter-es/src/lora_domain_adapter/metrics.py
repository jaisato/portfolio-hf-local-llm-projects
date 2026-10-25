from __future__ import annotations

import re

try:
    from rouge_score import rouge_scorer
except ImportError:
    rouge_scorer = None


def normalize(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"\s+", " ", text)
    return text


def exact_match(prediction: str, reference: str) -> float:
    return float(normalize(prediction) == normalize(reference))


def rouge_l(prediction: str, reference: str) -> float:
    if rouge_scorer is not None:
        scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
        return float(scorer.score(reference, prediction)["rougeL"].fmeasure)
    pred_tokens = re.findall(r"[a-z0-9]+", normalize(prediction))
    ref_tokens = re.findall(r"[a-z0-9]+", normalize(reference))
    if not pred_tokens or not ref_tokens:
        return 0.0
    dp = [0] * (len(ref_tokens) + 1)
    for p in pred_tokens:
        prev = 0
        for j, r in enumerate(ref_tokens, start=1):
            temp = dp[j]
            dp[j] = prev + 1 if p == r else max(dp[j], dp[j - 1])
            prev = temp
    lcs = dp[-1]
    if lcs == 0:
        return 0.0
    prec = lcs / len(pred_tokens)
    rec = lcs / len(ref_tokens)
    return float(2 * prec * rec / (prec + rec))
