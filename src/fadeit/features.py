"""Map pre-segmented CoNLL tokens to UmBERTo subwords and candidate spans."""

from __future__ import annotations

from dataclasses import dataclass

from .conll import Post, Span, extract_spans
from .labels import propagate


@dataclass
class Window:
    post_id: str
    input_ids: list[int]
    attention_mask: list[int]
    candidates: list[tuple[int, int]]  # post-level token indices
    endpoints: list[tuple[int, int, int]]  # first/last subword, token width
    targets: list[list[float]] | None
    loss_mask: list[bool] | None


def make_windows(
    post: Post,
    tokenizer,
    *,
    max_length: int = 512,
    max_span_width: int = 20,
    confidence_floor: float = 1.0,
    training: bool = False,
) -> list[Window]:
    if max_span_width < 1 or max_length <= tokenizer.num_special_tokens_to_add():
        raise ValueError("invalid max_length or max_span_width")
    words = [token.text for token in post.tokens]
    encoded = tokenizer(words, is_split_into_words=True, add_special_tokens=False,
                        truncation=False)
    ids = encoded["input_ids"]
    word_ids = encoded.word_ids()
    if len(ids) != len(word_ids):
        raise ValueError("tokenizer returned inconsistent word alignment")
    boundaries: list[tuple[int, int]] = []
    cursor = 0
    for index in range(len(words)):
        first = cursor
        while cursor < len(word_ids) and word_ids[cursor] == index:
            cursor += 1
        if first == cursor:
            raise ValueError(f"tokenizer produced no subwords for token {index + 1} of {post.post_id}")
        boundaries.append((first, cursor))
    if cursor != len(ids):
        raise ValueError("tokenizer word IDs are not contiguous")

    gold = extract_spans(post, "a1") | extract_spans(post, "a2") if training else set()
    budget = max_length - tokenizer.num_special_tokens_to_add()
    windows: list[Window] = []
    start = 0
    while start < len(words):
        end = start
        while end < len(words) and boundaries[end][1] - boundaries[start][0] <= budget:
            end += 1
        if end == start:
            raise ValueError(f"one token exceeds max_length in post {post.post_id}")
        first_piece, last_piece = boundaries[start][0], boundaries[end - 1][1]
        chunk = ids[first_piece:last_piece]
        input_ids = tokenizer.build_inputs_with_special_tokens(chunk)
        mask = tokenizer.get_special_tokens_mask(chunk, already_has_special_tokens=False)
        if len(input_ids) != len(mask) or sum(value == 0 for value in mask) != len(chunk):
            raise ValueError("tokenizer special-token alignment failed")
        positions = [index for index, value in enumerate(mask) if value == 0]
        candidates: list[tuple[int, int]] = []
        endpoints: list[tuple[int, int, int]] = []
        targets: list[list[float]] = []
        loss_mask: list[bool] = []
        for left in range(start, end):
            for right in range(left, min(end, left + max_span_width)):
                candidates.append((left, right))
                endpoints.append((positions[boundaries[left][0] - first_piece],
                                  positions[boundaries[right][1] - first_piece - 1],
                                  right - left + 1))
                if training:
                    labels = {span.label for span in gold if span.start == left and span.end == right}
                    targets.append(propagate(labels, confidence_floor))
                    # A long or clipped gold span must not become a negative example.
                    loss_mask.append(not any(
                        span.start <= right and left <= span.end
                        and (span.end - span.start + 1 > max_span_width
                             or span.start < start or span.end >= end)
                        for span in gold
                    ))
        windows.append(Window(post.post_id, input_ids, [1] * len(input_ids), candidates,
                              endpoints, targets if training else None,
                              loss_mask if training else None))
        if end == len(words):
            break
        start = max(start + 1, end - max_span_width + 1)
    return windows
