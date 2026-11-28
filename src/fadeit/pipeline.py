"""Training, checkpointing, validation, and CoNLL inference."""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from .conll import Post, Span, Token, read_conll, select_non_overlapping, spans_to_bio, write_conll
from .features import Window, make_windows
from .labels import LABELS
from .metrics import score_posts
from .model import SpanClassifier, focal_loss


DEFAULT_BACKBONE = "Musixmatch/umberto-commoncrawl-cased-v1"


@dataclass
class Settings:
    backbone: str = DEFAULT_BACKBONE
    max_length: int = 512
    max_span_width: int = 20
    width_dim: int = 64
    confidence_floor: float = 1.0
    gamma: float = 2.0
    alpha: float | None = None
    learning_rate: float = 2e-5
    batch_size: int = 4
    epochs: int = 3
    seed: int = 42
    threshold: float = 0.5

    def validate(self) -> None:
        if not 0 < self.threshold < 1 or not 0 <= self.confidence_floor <= 1:
            raise ValueError("invalid threshold or confidence_floor")
        if self.max_span_width < 1 or self.batch_size < 1 or self.epochs < 1:
            raise ValueError("max_span_width, batch_size, and epochs must be positive")


def _collate(windows: list[Window], pad_id: int) -> dict[str, torch.Tensor]:
    batch = len(windows)
    max_tokens = max(len(window.input_ids) for window in windows)
    max_spans = max(len(window.candidates) for window in windows)
    ids = torch.full((batch, max_tokens), pad_id, dtype=torch.long)
    attention = torch.zeros((batch, max_tokens), dtype=torch.long)
    endpoints = torch.zeros((batch, max_spans, 3), dtype=torch.long)
    valid = torch.zeros((batch, max_spans), dtype=torch.bool)
    targets = torch.zeros((batch, max_spans, len(LABELS)), dtype=torch.float)
    for index, window in enumerate(windows):
        n, s = len(window.input_ids), len(window.candidates)
        ids[index, :n] = torch.tensor(window.input_ids)
        attention[index, :n] = 1
        endpoints[index, :s] = torch.tensor(window.endpoints)
        valid[index, :s] = (torch.tensor(window.loss_mask, dtype=torch.bool)
                            if window.loss_mask is not None else True)
        if window.targets is not None:
            targets[index, :s] = torch.tensor(window.targets)
    return {"input_ids": ids, "attention_mask": attention, "endpoints": endpoints,
            "valid": valid, "targets": targets}


def _windows(posts: list[Post], tokenizer, settings: Settings, training: bool) -> list[Window]:
    return [window for post in posts for window in make_windows(
        post, tokenizer, max_length=settings.max_length,
        max_span_width=settings.max_span_width,
        confidence_floor=settings.confidence_floor, training=training)]


@torch.no_grad()
def predict_spans(model, tokenizer, posts: list[Post], settings: Settings,
                  device: torch.device) -> dict[str, set[Span]]:
    model.eval()
    scored: dict[str, dict[Span, float]] = {post.post_id: {} for post in posts}
    windows = _windows(posts, tokenizer, settings, training=False)
    loader = DataLoader(windows, batch_size=settings.batch_size, shuffle=False,
                        collate_fn=lambda items: _collate(items, tokenizer.pad_token_id))
    offset = 0
    for batch in loader:
        size = batch["input_ids"].shape[0]
        logits = model(batch["input_ids"].to(device),
                       batch["attention_mask"].to(device),
                       batch["endpoints"].to(device))
        probabilities = torch.sigmoid(logits).cpu()
        for row, window in enumerate(windows[offset:offset + size]):
            for candidate, scores in zip(window.candidates, probabilities[row]):
                for label_id in (scores >= settings.threshold).nonzero().flatten().tolist():
                    span = Span(*candidate, LABELS[label_id])
                    scored[window.post_id][span] = max(
                        scored[window.post_id].get(span, 0.0), scores[label_id].item())
        offset += size
    return {post_id: select_non_overlapping(candidates)
            for post_id, candidates in scored.items()}


def save_checkpoint(model, tokenizer, settings: Settings, directory: str | Path) -> None:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), directory / "model.pt")
    tokenizer.save_pretrained(directory / "tokenizer")
    model.encoder.config.save_pretrained(directory / "encoder_config")
    (directory / "settings.json").write_text(json.dumps(asdict(settings), indent=2) + "\n",
                                              encoding="utf-8")


def load_checkpoint(directory: str | Path, device: torch.device):
    directory = Path(directory)
    settings = Settings(**json.loads((directory / "settings.json").read_text(encoding="utf-8")))
    settings.validate()
    tokenizer = AutoTokenizer.from_pretrained(directory / "tokenizer", use_fast=True)
    if not tokenizer.is_fast or tokenizer.pad_token_id is None:
        raise ValueError("checkpoint tokenizer must be fast and have a pad token")
    model = SpanClassifier(str(directory / "encoder_config"), settings.max_span_width,
                           settings.width_dim, pretrained=False)
    model.load_state_dict(torch.load(directory / "model.pt", map_location="cpu", weights_only=True))
    return model.to(device), tokenizer, settings


def train(
    data_path: str | Path,
    output_dir: str | Path,
    settings: Settings,
    *,
    dev_path: str | Path | None = None,
    augmentation_path: str | Path | None = None,
    dev_fraction: float = 0.1,
) -> list[dict[str, float]]:
    settings.validate()
    random.seed(settings.seed)
    torch.manual_seed(settings.seed)
    posts = read_conll(data_path)
    if dev_path:
        train_posts = posts
        dev_posts = read_conll(dev_path)
        if {p.post_id for p in train_posts} & {p.post_id for p in dev_posts}:
            raise ValueError("train and dev post IDs overlap")
    else:
        if not 0 < dev_fraction < 1 or len(posts) < 2:
            raise ValueError("need at least two posts and 0 < dev_fraction < 1")
        shuffled = posts.copy()
        random.shuffle(shuffled)
        split = max(1, min(len(posts) - 1, round(len(posts) * dev_fraction)))
        dev_posts, train_posts = shuffled[:split], shuffled[split:]
    if augmentation_path:
        original_ids = {post.post_id for post in train_posts}
        dev_ids = {post.post_id for post in dev_posts}
        augmented = read_conll(augmentation_path)
        if {post.post_id for post in augmented} & (original_ids | dev_ids):
            raise ValueError("augmented post IDs overlap original post IDs")
        for post in augmented:
            source = post.metadata.get("source_post_id")
            if not source or source in dev_ids or source not in original_ids:
                raise ValueError(f"augmented post {post.post_id} has invalid training provenance")
        train_posts += augmented

    tokenizer = AutoTokenizer.from_pretrained(settings.backbone, use_fast=True)
    if not tokenizer.is_fast or tokenizer.pad_token_id is None:
        raise ValueError("a fast tokenizer with a pad token is required")
    if settings.max_length > tokenizer.model_max_length:
        raise ValueError("max_length exceeds the backbone tokenizer limit")
    train_windows = _windows(train_posts, tokenizer, settings, training=True)
    loader = DataLoader(train_windows, batch_size=settings.batch_size, shuffle=True,
                        collate_fn=lambda items: _collate(items, tokenizer.pad_token_id))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = SpanClassifier(settings.backbone, settings.max_span_width, settings.width_dim).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings.learning_rate)
    steps = len(loader) * settings.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(steps * 0.1), steps)
    history: list[dict[str, float]] = []
    best = -1.0
    for epoch in range(1, settings.epochs + 1):
        model.train()
        total_loss = 0.0
        for batch in loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(batch["input_ids"].to(device),
                           batch["attention_mask"].to(device),
                           batch["endpoints"].to(device))
            loss = focal_loss(logits, batch["targets"].to(device),
                              batch["valid"].to(device), settings.gamma, settings.alpha)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()
        predictions = predict_spans(model, tokenizer, dev_posts, settings, device)
        scores = score_posts(dev_posts, predictions, soft=True)
        record = {"epoch": epoch, "loss": total_loss / len(loader), **scores}
        history.append(record)
        print(f"epoch {epoch}: loss={record['loss']:.4f} soft_f1={scores['f1']:.4f}")
        if scores["f1"] > best:
            best = scores["f1"]
            save_checkpoint(model, tokenizer, settings, output_dir)
    output = Path(output_dir)
    (output / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
    (output / "split.json").write_text(json.dumps({
        "train_ids": [p.post_id for p in train_posts if "source_post_id" not in p.metadata],
        "dev_ids": [p.post_id for p in dev_posts],
        "augmented_count": sum("source_post_id" in p.metadata for p in train_posts),
    }, indent=2) + "\n", encoding="utf-8")
    return history


def predict_file(checkpoint: str | Path, input_path: str | Path,
                 output_path: str | Path, *, threshold: float | None = None) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer, settings = load_checkpoint(checkpoint, device)
    if threshold is not None:
        settings.threshold = threshold
        settings.validate()
    posts = read_conll(input_path, allow_empty=True)
    predictions = predict_spans(model, tokenizer, posts, settings, device)
    output: list[Post] = []
    for post in posts:
        bio = spans_to_bio(len(post.tokens), predictions[post.post_id])
        output.append(Post(post.post_id, [Token(token.text, tag, tag)
                                          for token, tag in zip(post.tokens, bio)], post.metadata))
    write_conll(output, output_path)
