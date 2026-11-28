from pathlib import Path

import pytest

from fadeit.augment import prompt_tokens, validate_rewrite
from fadeit.conll import (Post, Span, Token, extract_spans, read_conll,
                          select_non_overlapping, spans_to_bio, write_conll)
from fadeit.features import make_windows
from fadeit.labels import LABEL_TO_ID, propagate
from fadeit.metrics import score_posts


class FakeEncoding(dict):
    def __init__(self, ids, word_ids):
        super().__init__(input_ids=ids)
        self._word_ids = word_ids

    def word_ids(self):
        return self._word_ids


class FakeTokenizer:
    def num_special_tokens_to_add(self):
        return 2

    def __call__(self, words, **kwargs):
        ids, word_ids = [], []
        for i, word in enumerate(words):
            pieces = 2 if word == "long" else 1
            ids.extend([i + 10] * pieces)
            word_ids.extend([i] * pieces)
        return FakeEncoding(ids, word_ids)

    def build_inputs_with_special_tokens(self, ids):
        return [1, *ids, 2]

    def get_special_tokens_mask(self, ids, already_has_special_tokens=False):
        return [1, *([0] * len(ids)), 1]


def sample_post():
    return Post("1", [Token("foo"), Token("long", "B-Ad-hominem", "O"),
                      Token("bar", "I-Ad-hominem", "B-Doubt"),
                      Token("baz", "O", "I-Doubt"), Token("end")],
                {"post_id": "1", "post_text": "foo long bar baz end"})


def test_conll_roundtrip_and_overlapping_annotators(tmp_path: Path):
    post = sample_post()
    path = tmp_path / "test.conll"
    write_conll([post], path)
    loaded = read_conll(path)[0]
    assert loaded == post
    assert extract_spans(loaded, "a1") == {Span(1, 2, "Ad-hominem")}
    assert extract_spans(loaded, "a2") == {Span(2, 3, "Doubt")}
    assert spans_to_bio(4, {Span(0, 2, "Ad-hominem"), Span(1, 3, "Doubt")}) == [
        "B-Ad-hominem", "I-Ad-hominem|B-Doubt", "I-Ad-hominem|I-Doubt", "I-Doubt"]


def test_parent_floor_and_soft_score():
    target = propagate({"Doubt"}, 0.75)
    assert target[LABEL_TO_ID["Doubt"]] == 1
    assert target[LABEL_TO_ID["Ad-hominem"]] == 0.75
    assert target[LABEL_TO_ID["Red-herring"]] == 0  # direct parent only
    post = Post("1", [Token("x", "B-Doubt", "B-Doubt")], {"post_id": "1"})
    score = score_posts([post], {"1": {Span(0, 0, "Ad-hominem")}})
    assert score["f1"] == 0.5


def test_subword_alignment_and_window_coverage():
    post = sample_post()
    windows = make_windows(post, FakeTokenizer(), max_length=6,
                           max_span_width=2, training=True)
    assert len(windows) > 1
    pairs = {candidate for window in windows for candidate in window.candidates}
    assert (1, 2) in pairs
    assert (2, 3) in pairs
    first = windows[0]
    assert first.endpoints[1] == (1, 3, 2)  # foo + two subwords for long
    assert any(window.targets[i][LABEL_TO_ID["Ad-hominem"]] == 1
               for window in windows for i, pair in enumerate(window.candidates)
               if pair == (1, 2))


def test_augmentation_preserves_both_annotators():
    source = sample_post()
    rewrite = [dict(token="changed", label="O"), *prompt_tokens(source)[1:4],
               dict(token="finish", label="O")]
    augmented = validate_rewrite(source, rewrite, "aug-1")
    assert augmented.metadata["source_post_id"] == "1"
    assert extract_spans(augmented, "a1") == extract_spans(source, "a1")
    assert extract_spans(augmented, "a2") == extract_spans(source, "a2")
    rewrite[1]["token"] = "tampered"
    with pytest.raises(ValueError, match="protected"):
        validate_rewrite(source, rewrite, "aug-1")


def test_conll_rejects_invalid_bio(tmp_path: Path):
    post = Post("1", [Token("x", "I-Doubt", "O")], {"post_id": "1"})
    with pytest.raises(ValueError, match="orphan"):
        extract_spans(post, "a1")
    with pytest.raises(ValueError, match="overlapping"):
        spans_to_bio(2, {Span(0, 1, "Doubt"), Span(1, 1, "Doubt")})


def test_long_gold_span_is_not_trained_as_negative():
    post = Post("long", [Token(f"w{i}", "B-Doubt" if i == 0 else "I-Doubt")
                         for i in range(4)], {"post_id": "long"})
    window = make_windows(post, FakeTokenizer(), max_length=10,
                          max_span_width=2, training=True)[0]
    assert all(not kept for kept in window.loss_mask)


def test_known_whitespace_row_can_be_read(tmp_path: Path):
    path = tmp_path / "imperfect.conll"
    path.write_text("# post_id = 1\n1  parola B-Doubt\tO\n\n", encoding="utf-8")
    with pytest.warns(UserWarning, match="whitespace-delimited"):
        post = read_conll(path)[0]
    assert extract_spans(post, "a1") == {Span(0, 0, "Doubt")}


def test_decoder_keeps_cross_label_overlap_but_resolves_same_label():
    scored = {Span(0, 2, "Doubt"): 0.9, Span(1, 2, "Doubt"): 0.8,
              Span(1, 2, "Ad-hominem"): 0.7}
    selected = select_non_overlapping(scored)
    assert selected == {Span(0, 2, "Doubt"), Span(1, 2, "Ad-hominem")}
    assert spans_to_bio(3, selected) == [
        "B-Doubt", "B-Ad-hominem|I-Doubt", "I-Ad-hominem|I-Doubt"]
