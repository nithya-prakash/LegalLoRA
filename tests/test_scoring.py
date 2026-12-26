"""Tests for the scoring code. Standard library only: no model, no GPU."""

import json
from pathlib import Path

import pytest

from common import COARSE, bio_to_entities, messages, parse_prediction
from evaluate import f1
from stats import counts, micro, percentile

ROOT = Path(__file__).resolve().parent.parent


def test_bio_to_entities_joins_tokens_and_splits_on_new_b_tag():
    tokens = ["Nach", "§", "823", "BGB", "und", "Art.", "1", "GG", "entschied", "der", "BGH"]
    tags = ["O", "B-NRM", "I-NRM", "I-NRM", "O", "B-NRM", "I-NRM", "I-NRM", "O", "O", "B-ORG"]
    assert bio_to_entities(tokens, tags) == [
        {"text": "§ 823 BGB", "type": "NRM"},
        {"text": "Art. 1 GG", "type": "NRM"},
        {"text": "BGH", "type": "ORG"},
    ]


def test_bio_to_entities_starts_a_new_entity_when_the_type_changes():
    # An I- tag of another type (a tagging error) starts a new entity instead of extending.
    assert bio_to_entities(["a", "b", "c"], ["B-PER", "I-PER", "I-LOC"]) == [
        {"text": "a b", "type": "PER"},
        {"text": "c", "type": "LOC"},
    ]
    assert bio_to_entities(["x", "y"], ["B-PER", "B-PER"]) == [
        {"text": "x", "type": "PER"},
        {"text": "y", "type": "PER"},
    ]


def test_parse_prediction_accepts_an_array_with_text_around_it():
    raw = 'Here you go:\n[{"text": "BGH", "type": "ORG"}]\nDone.'
    assert parse_prediction(raw) == [{"text": "BGH", "type": "ORG"}]
    assert parse_prediction("[]") == []


@pytest.mark.parametrize(
    "raw",
    [
        "no array here",
        '[{"text": "BGH", "type": "ORG"',  # cut off
        '[{"text": "BGH", "type": "COURT"}]',  # type not allowed
        '[{"name": "BGH", "type": "ORG"}]',  # wrong key
        '["BGH"]',  # not an object
    ],
)
def test_parse_prediction_rejects_invalid_output(raw):
    assert parse_prediction(raw) is None


def test_messages_keep_german_characters_in_the_answer():
    msgs = messages("Das Gericht in München", [{"text": "München", "type": "LOC"}])
    assert [m["role"] for m in msgs] == ["system", "user", "assistant"]
    assert "München" in msgs[2]["content"]
    assert all(t in msgs[0]["content"] for t in COARSE)


def test_f1_handles_empty_counts_and_known_values():
    assert f1(0, 0, 0) == (0.0, 0.0, 0.0)
    p, r, f = f1(3, 1, 2)
    assert (p, r) == (0.75, 0.6)
    assert f == pytest.approx(2 * 0.75 * 0.6 / 1.35)


def test_counts_matches_exact_text_and_type_as_a_multiset():
    rec = {
        "gold": [{"text": "BGH", "type": "ORG"}, {"text": "BGH", "type": "ORG"}, {"text": "Kiel", "type": "LOC"}],
        "pred": [{"text": "BGH", "type": "ORG"}, {"text": "Kiel", "type": "ORG"}],
    }
    # One BGH matches, the second gold BGH is missed, Kiel has the wrong type.
    assert counts(rec) == (1, 1, 2)


def test_micro_sums_counts_before_dividing():
    p, r, f = micro([(1, 0, 0), (0, 1, 1)])
    assert (p, r) == (0.5, 0.5)
    assert f == pytest.approx(0.5)


def test_percentile_picks_the_nearest_rank():
    values = list(range(101))
    assert percentile(values, 0.025) == 2
    assert percentile(values, 0.975) == 98
    assert percentile([5], 0.5) == 5


# Each saved prediction file must reproduce the F1 that its results file reports.
RUNS = {
    "zeroshot": "base_zeroshot.json",
    "fewshot5": "base_fewshot5.json",
    "lora_step750": "tuned_resumed_step750.json",
    "bert_gbert_base_seed13": "bert_gbert_base_seed13.json",
    "bert_gbert_base_seed14": "bert_gbert_base_seed14.json",
    "bert_gbert_base_seed15": "bert_gbert_base_seed15.json",
}


@pytest.mark.parametrize("run,result_file", RUNS.items())
def test_saved_predictions_reproduce_the_reported_f1(run, result_file):
    lines = (ROOT / "results" / "predictions" / f"{run}.jsonl").read_text(encoding="utf-8").splitlines()
    recs = [json.loads(line) for line in lines]
    assert len(recs) == 500
    p, r, f = micro([counts(rec) for rec in recs])
    reported = json.loads((ROOT / "results" / result_file).read_text())["micro"]
    assert f == pytest.approx(reported["f1"], abs=1e-6)
    assert p == pytest.approx(reported["precision"], abs=1e-6)
    assert r == pytest.approx(reported["recall"], abs=1e-6)
