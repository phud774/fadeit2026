"""Strict contextual enrichment; both annotators' fallacy spans are immutable."""

from __future__ import annotations

import json
import os
import random
from pathlib import Path

from .conll import Post, Token, extract_spans, read_conll, write_conll


def _cell(token: Token) -> str:
    tags = set()
    for cell in (token.a1, token.a2):
        if cell not in ("", "O"):
            tags.update(cell.split("|"))
    return "|".join(sorted(tags)) if tags else "O"


def prompt_tokens(post: Post) -> list[dict[str, str]]:
    return [{"token": token.text, "label": _cell(token)} for token in post.tokens]


EXAMPLES = [
    ([{"token": "Secondo", "label": "O"}, {"token": "me", "label": "O"},
      {"token": "tutti", "label": "B-Hasty-generalization"},
      {"token": "mentono", "label": "I-Hasty-generalization"}],
     [{"token": "A", "label": "O"}, {"token": "mio", "label": "O"},
      {"token": "avviso", "label": "O"},
      {"token": "tutti", "label": "B-Hasty-generalization"},
      {"token": "mentono", "label": "I-Hasty-generalization"}]),
    ([{"token": "Tu", "label": "O"}, {"token": "sei", "label": "O"},
      {"token": "un", "label": "O"},
      {"token": "idiota", "label": "B-Ad-hominem"},
      {"token": "perché", "label": "O"}, {"token": "dissenti", "label": "O"}],
     [{"token": "Sinceramente", "label": "O"},
      {"token": "sembri", "label": "O"}, {"token": "un", "label": "O"},
      {"token": "idiota", "label": "B-Ad-hominem"},
      {"token": "visto", "label": "O"}, {"token": "come", "label": "O"},
      {"token": "rispondi", "label": "O"}]),
]


def make_prompt(post: Post, examples=EXAMPLES) -> str:
    if len(examples) != 2:
        raise ValueError("strict few-shot augmentation requires exactly two examples")
    demonstration = "\n".join(
        f"Example input: {json.dumps(before, ensure_ascii=False)}\n"
        f"Example output: {json.dumps(after, ensure_ascii=False)}"
        for before, after in examples)
    return (
        "You are an expert text augmenter. Increase the contextual diversity of "
        "this Italian post while preserving its meaning and all fallacious spans. "
        "The input is a JSON list of tokens and BIO labels. Rewrite only tokens "
        "labeled O using paraphrase, syntactic changes, and mild lexical variation. "
        "Every non-O token and its complete label cell must remain byte-for-byte "
        "unchanged and in order. Do not add new fallacy labels. Output only a JSON "
        "list of objects with token and label fields.\n"
        f"{demonstration}\n"
        f"Target input: {json.dumps(prompt_tokens(post), ensure_ascii=False)}"
    )


def validate_rewrite(source: Post, response: object, new_id: str) -> Post:
    """Reconstruct trusted A/B cells from source instead of accepting model-generated labels."""
    if not isinstance(response, list) or not response:
        raise ValueError("response must be a non-empty token list")
    protected = [token for token in source.tokens if _cell(token) != "O"]
    protected_index = 0
    output: list[Token] = []
    for item in response:
        if not isinstance(item, dict) or set(item) != {"token", "label"}:
            raise ValueError("each output item needs exactly token and label")
        word, label = item["token"], item["label"]
        if not isinstance(word, str) or not word or any(ch in word for ch in "\t\r\n"):
            raise ValueError("invalid output token")
        if label == "O":
            output.append(Token(word))
        else:
            if protected_index >= len(protected):
                raise ValueError("extra labeled token")
            original = protected[protected_index]
            if word != original.text or label != _cell(original):
                raise ValueError("a protected token or its label was changed")
            output.append(original)
            protected_index += 1
    if protected_index != len(protected):
        raise ValueError("a protected token was omitted")
    if [t.text for t in output] == [t.text for t in source.tokens]:
        raise ValueError("context was not changed")
    metadata = {**source.metadata, "source_post_id": source.post_id,
                "post_text": " ".join(t.text for t in output)}
    augmented = Post(new_id, output, metadata)
    # Catch illegal BIO transitions caused by moving context into a span.
    extract_spans(augmented, "a1")
    extract_spans(augmented, "a2")
    return augmented


def augment_file(
    input_path: str | Path,
    output_path: str | Path,
    *,
    count: int = 800,
    seed: int = 42,
    model: str = "gemini-2.5-flash",
    examples_path: str | Path | None = None,
    exclude_path: str | Path | None = None,
) -> tuple[int, int]:
    if count < 1:
        raise ValueError("count must be positive")
    if Path(input_path).resolve() == Path(output_path).resolve():
        raise ValueError("input and output must be different files")
    try:
        from google import genai
    except ImportError as exc:
        raise RuntimeError("install the augment extra: pip install -e '.[augment]'") from exc
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY is required")
    posts = read_conll(input_path)
    excluded = {post.post_id for post in read_conll(exclude_path)} if exclude_path else set()
    candidates = [post for post in posts if post.post_id not in excluded
                  and any(_cell(token) != "O" for token in post.tokens)
                  and any(_cell(token) == "O" for token in post.tokens)]
    rng = random.Random(seed)
    rng.shuffle(candidates)
    if examples_path:
        pairs = [json.loads(line) for line in Path(examples_path).read_text(encoding="utf-8").splitlines()
                 if line.strip()]
        if len(pairs) < 2:
            raise ValueError("examples file must contain at least two input/output pairs")
        examples = [(pair["input"], pair["output"]) for pair in rng.sample(pairs, 2)]
        for before, after in examples:
            if not isinstance(before, list) or not isinstance(after, list):
                raise ValueError("example input/output must be token lists")
            original = Post("example", [Token(item["token"], item["label"])
                                        for item in before])
            validate_rewrite(original, after, "example-aug")
    else:
        examples = EXAMPLES
    output = Path(output_path)
    accepted: list[Post] = read_conll(output) if output.exists() and output.stat().st_size else []
    candidate_ids = {post.post_id for post in candidates}
    if any(post.metadata.get("source_post_id") not in candidate_ids or
           post.post_id != f"aug-{post.metadata.get('source_post_id')}" for post in accepted):
        raise ValueError("existing augmentation output does not match eligible source posts")
    completed_ids = {post.metadata["source_post_id"] for post in accepted}
    client = genai.Client(api_key=api_key)
    rejected = 0
    try:
        for source in candidates:
            if len(accepted) >= count:
                break
            if source.post_id in completed_ids:
                continue
            response = client.models.generate_content(
                model=model, contents=make_prompt(source, examples),
                config={"response_mime_type": "application/json"})
            try:
                rewritten = json.loads(response.text)
                accepted.append(validate_rewrite(source, rewritten, f"aug-{source.post_id}"))
            except (ValueError, TypeError) as exc:
                rejected += 1
                print(f"rejected post {source.post_id}: {exc}")
    finally:
        # Keep successful work if a later API request fails.
        write_conll(accepted, output)
    return len(accepted), rejected
