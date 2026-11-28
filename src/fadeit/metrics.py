"""FadeIT span score: overlap-weighted precision and recall, separately per annotator."""

from collections.abc import Mapping

from .conll import Post, Span, extract_spans
from .labels import label_credit


def score_posts(
    posts: list[Post], predictions: Mapping[str, set[Span]], *, soft: bool = True
) -> dict[str, float]:
    if set(predictions) != {post.post_id for post in posts}:
        raise ValueError("prediction and gold post IDs differ")
    results: dict[str, float] = {}
    for annotator in ("a1", "a2"):
        precision_sum = recall_sum = 0.0
        predicted_count = gold_count = 0
        for post in posts:
            predicted = predictions[post.post_id]
            gold = extract_spans(post, annotator)
            predicted_count += len(predicted)
            gold_count += len(gold)
            for p in predicted:
                for g in gold:
                    overlap = max(0, min(p.end, g.end) - max(p.start, g.start) + 1)
                    if overlap:
                        credit = label_credit(p.label, g.label, soft)
                        precision_sum += credit * overlap / (p.end - p.start + 1)
                        recall_sum += credit * overlap / (g.end - g.start + 1)
        p = precision_sum / predicted_count if predicted_count else 0.0
        r = recall_sum / gold_count if gold_count else 0.0
        results[f"{annotator}_precision"] = p
        results[f"{annotator}_recall"] = r
        results[f"{annotator}_f1"] = 2 * p * r / (p + r) if p + r else 0.0
    for metric in ("precision", "recall", "f1"):
        results[metric] = (results[f"a1_{metric}"] + results[f"a2_{metric}"]) / 2
    return results
