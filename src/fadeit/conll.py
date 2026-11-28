"""Lossless-enough handling of the four-column FadeIT Subtask B format."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import warnings

from .labels import LABEL_TO_ID


@dataclass(frozen=True)
class Token:
    text: str
    a1: str = "O"
    a2: str = "O"


@dataclass
class Post:
    post_id: str
    tokens: list[Token]
    metadata: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True, order=True)
class Span:
    start: int  # zero-based, inclusive
    end: int  # zero-based, inclusive
    label: str


def _validate_cell(cell: str, *, allow_empty: bool) -> None:
    if (cell == "" and allow_empty) or cell == "O":
        return
    tags = cell.split("|")
    if "O" in tags or len(tags) != len(set(tags)):
        raise ValueError(f"invalid BIO cell: {cell!r}")
    for tag in tags:
        if len(tag) < 3 or tag[0] not in "BI" or tag[1] != "-" or tag[2:] not in LABEL_TO_ID:
            raise ValueError(f"unknown BIO tag: {tag!r}")


def read_conll(path: str | Path, *, allow_empty: bool = False) -> list[Post]:
    posts: list[Post] = []
    metadata: dict[str, str] = {}
    tokens: list[Token] = []
    seen: set[str] = set()

    def finish() -> None:
        nonlocal metadata, tokens
        if not metadata and not tokens:
            return
        post_id = metadata.get("post_id")
        if not post_id or not tokens or post_id in seen:
            raise ValueError(f"missing/duplicate post_id or empty post: {post_id!r}")
        seen.add(post_id)
        posts.append(Post(post_id, tokens, metadata))
        metadata, tokens = {}, []

    with Path(path).open(encoding="utf-8-sig") as stream:
        for line_number, raw in enumerate(stream, 1):
            line = raw.rstrip("\r\n")
            if not line:
                finish()
            elif line.startswith("# "):
                if tokens:
                    raise ValueError(f"metadata after tokens at line {line_number}")
                if " = " not in line:
                    raise ValueError(f"invalid metadata at line {line_number}")
                key, value = line[2:].split(" = ", 1)
                metadata[key] = value
            else:
                columns = line.split("\t")
                if len(columns) != 4 and len(line.split()) == 4:
                    warnings.warn(f"whitespace-delimited token row at line {line_number}; "
                                  "normalizing to four columns", stacklevel=2)
                    columns = line.split()
                if len(columns) != 4 or columns[0] != str(len(tokens) + 1) or not columns[1]:
                    raise ValueError(f"invalid token row at line {line_number}")
                _validate_cell(columns[2], allow_empty=allow_empty)
                _validate_cell(columns[3], allow_empty=allow_empty)
                tokens.append(Token(*columns[1:]))
    finish()
    return posts


def write_conll(posts: list[Post], path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="\n") as stream:
        for post in posts:
            metadata = {"post_id": post.post_id,
                        **{key: value for key, value in post.metadata.items()
                           if key != "post_id"}}
            for key, value in metadata.items():
                if "\n" in value or "\r" in value:
                    raise ValueError(f"newline in metadata {key}")
                stream.write(f"# {key} = {value}\n")
            for index, token in enumerate(post.tokens, 1):
                if any("\t" in part or "\n" in part for part in (token.text, token.a1, token.a2)):
                    raise ValueError("tabs/newlines are not allowed within token fields")
                stream.write(f"{index}\t{token.text}\t{token.a1}\t{token.a2}\n")
            stream.write("\n")


def extract_spans(post: Post, annotator: str) -> set[Span]:
    if annotator not in ("a1", "a2"):
        raise ValueError("annotator must be a1 or a2")
    spans: set[Span] = set()
    active: dict[str, int] = {}
    for index, token in enumerate(post.tokens):
        cell = getattr(token, annotator)
        _validate_cell(cell, allow_empty=True)
        tags = {} if cell in ("", "O") else {tag[2:]: tag[0] for tag in cell.split("|")}
        for label, start in list(active.items()):
            if tags.get(label) != "I":
                spans.add(Span(start, index - 1, label))
                del active[label]
        for label, prefix in tags.items():
            if prefix == "B":
                active[label] = index
            elif label not in active:
                raise ValueError(f"orphan I-{label} in post {post.post_id}, token {index + 1}")
    for label, start in active.items():
        spans.add(Span(start, len(post.tokens) - 1, label))
    return spans


def spans_to_bio(length: int, spans: set[Span]) -> list[str]:
    cells = [set() for _ in range(length)]
    for span in spans:
        if span.label not in LABEL_TO_ID or not 0 <= span.start <= span.end < length:
            raise ValueError(f"invalid span: {span}")
        for index in range(span.start, span.end + 1):
            tag = ("B-" if index == span.start else "I-") + span.label
            if any(old.endswith("-" + span.label) for old in cells[index]):
                raise ValueError("overlapping spans of the same label cannot be encoded in BIO")
            cells[index].add(tag)
    return ["|".join(sorted(tags, key=lambda tag: tag[2:])) if tags else "O" for tags in cells]


def select_non_overlapping(scored: dict[Span, float]) -> set[Span]:
    """Greedy decode per label so selected spans can be encoded in BIO."""
    selected: set[Span] = set()
    for span, _ in sorted(scored.items(), key=lambda item: (-item[1], item[0])):
        if not any(other.label == span.label and other.start <= span.end
                   and span.start <= other.end for other in selected):
            selected.add(span)
    return selected
