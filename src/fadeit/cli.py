"""Command-line entry points for the paper pipeline."""

import argparse
import json
import random

from .augment import augment_file
from .conll import extract_spans, read_conll, write_conll
from .metrics import score_posts


def main() -> None:
    parser = argparse.ArgumentParser(prog="fadeit")
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="train and validate the span classifier")
    train.add_argument("--data", required=True)
    train.add_argument("--dev")
    train.add_argument("--augmentation")
    train.add_argument("--output", required=True)
    train.add_argument("--backbone", default="Musixmatch/umberto-commoncrawl-cased-v1")
    train.add_argument("--epochs", type=int, default=3)
    train.add_argument("--batch-size", type=int, default=4)
    train.add_argument("--learning-rate", type=float, default=2e-5)
    train.add_argument("--max-length", type=int, default=512)
    train.add_argument("--max-span-width", type=int, default=20)
    train.add_argument("--confidence-floor", type=float, default=1.0)
    train.add_argument("--gamma", type=float, default=2.0)
    train.add_argument("--alpha", type=float)
    train.add_argument("--threshold", type=float, default=0.5)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--dev-fraction", type=float, default=0.1)
    predict = commands.add_parser("predict", help="write a four-column CoNLL submission")
    predict.add_argument("--checkpoint", required=True)
    predict.add_argument("--input", required=True)
    predict.add_argument("--output", required=True)
    predict.add_argument("--threshold", type=float)
    augment = commands.add_parser("augment", help="generate validated contextual enrichment")
    augment.add_argument("--input", required=True)
    augment.add_argument("--output", required=True)
    augment.add_argument("--exclude", help="dev CoNLL; these post IDs cannot be augmented")
    augment.add_argument("--examples", help="JSONL with input/output demonstration pairs")
    augment.add_argument("--count", type=int, default=800)
    augment.add_argument("--model", default="gemini-2.5-flash")
    augment.add_argument("--seed", type=int, default=42)
    inspect = commands.add_parser("inspect", help="check a CoNLL file and count posts")
    inspect.add_argument("--input", required=True)
    score = commands.add_parser("score", help="score predictions against gold CoNLL")
    score.add_argument("--gold", required=True)
    score.add_argument("--pred", required=True)
    score.add_argument("--strict", action="store_true")
    split = commands.add_parser("split", help="make a deterministic post-level train/dev split")
    split.add_argument("--input", required=True)
    split.add_argument("--train", required=True)
    split.add_argument("--dev", required=True)
    split.add_argument("--fraction", type=float, default=0.1)
    split.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.command == "train":
        from .pipeline import Settings, train as run_train
        settings = Settings(backbone=args.backbone, epochs=args.epochs,
                            batch_size=args.batch_size, learning_rate=args.learning_rate,
                            max_length=args.max_length, max_span_width=args.max_span_width,
                            confidence_floor=args.confidence_floor, gamma=args.gamma,
                            alpha=args.alpha, threshold=args.threshold, seed=args.seed)
        run_train(args.data, args.output, settings, dev_path=args.dev,
                  augmentation_path=args.augmentation, dev_fraction=args.dev_fraction)
    elif args.command == "predict":
        from .pipeline import predict_file
        predict_file(args.checkpoint, args.input, args.output, threshold=args.threshold)
    elif args.command == "augment":
        accepted, rejected = augment_file(args.input, args.output, count=args.count,
                                           model=args.model, seed=args.seed,
                                           examples_path=args.examples, exclude_path=args.exclude)
        print(json.dumps({"accepted": accepted, "rejected": rejected}))
    elif args.command == "split":
        posts = read_conll(args.input)
        if len(posts) < 2 or not 0 < args.fraction < 1:
            parser.error("split needs at least two posts and 0 < fraction < 1")
        random.Random(args.seed).shuffle(posts)
        n_dev = max(1, min(len(posts) - 1, round(len(posts) * args.fraction)))
        write_conll(posts[n_dev:], args.train)
        write_conll(posts[:n_dev], args.dev)
        print(json.dumps({"train": len(posts) - n_dev, "dev": n_dev}))
    elif args.command == "score":
        gold = read_conll(args.gold)
        predicted_posts = read_conll(args.pred)
        predicted = {post.post_id: extract_spans(post, "a1") for post in predicted_posts}
        if any(extract_spans(post, "a2") != predicted[post.post_id]
               for post in predicted_posts):
            parser.error("score expects identical predictions in a1 and a2")
        print(json.dumps(score_posts(gold, predicted, soft=not args.strict), indent=2))
    else:
        posts = read_conll(args.input, allow_empty=True)
        print(json.dumps({"posts": len(posts), "tokens": sum(len(p.tokens) for p in posts)}))


if __name__ == "__main__":
    main()
