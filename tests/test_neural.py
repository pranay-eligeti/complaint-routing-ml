import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from complaints import neural  # noqa: E402

TEXTS = ["mortgage escrow house", "credit card charge", "student loan school"] * 40
LABELS = np.array([0, 1, 2] * 40)


def test_vocabulary_keeps_frequent_words_and_maps_the_rest_to_unknown():
    vocabulary = neural.build_vocabulary(["a a a b b c"], min_count=2, size=10)

    assert set(vocabulary) == {"a", "b"}
    assert neural.encode("a c zzz", vocabulary) == [vocabulary["a"], 0, 0]


def test_the_small_network_learns_a_separable_problem():
    torch.manual_seed(0)
    model, vocabulary = neural.train_bag(TEXTS, LABELS, TEXTS, LABELS, epochs=8, min_count=1,
                                         device="cpu")

    logits = neural.bag_logits(model, vocabulary, TEXTS, device="cpu")

    assert (logits.argmax(axis=1) == LABELS).mean() == 1.0


class FakeTokenizer:
    """Stands in for the pretrained one: one number per word, starting at 100. 0 is padding."""

    name_or_path, vocab_size = "fake", 30_522

    def __init__(self):
        self.calls = []

    def __call__(self, texts, truncation, max_length, padding):
        self.calls.append(len(texts))
        return {"input_ids": [[100 + i for i in range(len(t.split()))][:max_length] for t in texts]}


def test_tokens_go_to_disk_in_small_chunks_truncated_and_padded(tmp_path):
    tokenizer = FakeTokenizer()

    ids = neural.token_file(tokenizer, ["a b c d e", "a", "a b"], tmp_path / "t.npy", max_length=3, chunk=2)

    assert ids.dtype == np.uint16 and ids.tolist() == [[100, 101, 102], [100, 0, 0], [100, 101, 0]]
    assert tokenizer.calls == [2, 1]


def test_a_finished_token_file_is_reused_only_for_the_same_texts(tmp_path):
    path, tokenizer = tmp_path / "t.npy", FakeTokenizer()
    neural.token_file(tokenizer, ["a b"], path, max_length=4)

    neural.token_file(tokenizer, ["a b"], path, max_length=4)
    assert tokenizer.calls == [1]

    assert neural.token_file(tokenizer, ["a b c"], path, max_length=4).tolist() == [[100, 101, 102, 0]]
    assert tokenizer.calls == [1, 1]


def test_a_batch_is_only_as_wide_as_its_longest_text():
    ids = np.array([[5, 6, 0, 0], [7, 0, 0, 0], [8, 9, 9, 9]], dtype=np.uint16)

    block, mask = neural.batch_tensors(ids, [0, 1])

    assert block.tolist() == [[5, 6], [7, 0]] and mask.tolist() == [[1, 1], [1, 0]]
    assert block.dtype == torch.int64


def test_an_epoch_uses_every_row_once_and_groups_similar_lengths():
    rng = np.random.default_rng(0)
    lengths = rng.integers(1, 256, 1000)

    batches = neural.epoch_batches(lengths, 16, np.random.default_rng(1))

    assert sorted(np.concatenate(batches).tolist()) == list(range(1000))
    padded = sum(lengths[b].max() * len(b) for b in batches)
    assert padded < 1.15 * lengths.sum()  # random batches would pad to nearly twice the real length


def test_a_trained_transformer_is_saved_with_what_the_service_needs(tmp_path):
    neural.write_serving(tmp_path, "distilbert", {"threshold": 0.9, "temperature": 1.4, "macro_f1": 0.8})

    assert json.loads((tmp_path / "serving.json").read_text(encoding="utf-8")) == {
        "kind": "transformer", "version": "distilbert", "threshold": 0.9, "temperature": 1.4}
