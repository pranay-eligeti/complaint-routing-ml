"""Two neural models: a small bag-of-words network, then a fine-tuned DistilBERT.

    python -m complaints.neural bag
    python -m complaints.neural distilbert
    python -m complaints.neural minilm
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from complaints import evaluate, report
from complaints.baseline import clean

TRANSFORMERS = {
    "distilbert": "distilbert-base-uncased",
    # About a third the size, for a machine that cannot hold DistilBERT while training.
    "minilm": "sentence-transformers/all-MiniLM-L6-v2",
}
MAX_TOKENS = 256


def build_vocabulary(texts, min_count: int = 5, size: int = 30_000) -> dict[str, int]:
    """Words from the training set only. Number 0 is kept for unknown words."""
    counts = collections.Counter(word for text in texts for word in clean(text).split())
    frequent = [w for w, n in counts.most_common(size) if n >= min_count]
    return {word: number for number, word in enumerate(frequent, start=1)}


def encode(text: str, vocabulary: dict[str, int]) -> list[int]:
    return [vocabulary.get(word, 0) for word in clean(text).split()] or [0]


class BagNet(nn.Module):
    def __init__(self, words: int, classes: int):
        super().__init__()
        self.embedding = nn.EmbeddingBag(words, 128, mode="mean")
        self.head = nn.Sequential(nn.Linear(128, 256), nn.ReLU(), nn.Dropout(0.3), nn.Linear(256, classes))

    def forward(self, ids: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
        return self.head(self.embedding(ids, offsets))


def _bags(encoded: list[list[int]], device: str):
    offsets = np.cumsum([0] + [len(e) for e in encoded[:-1]])
    flat = [number for e in encoded for number in e]
    return torch.tensor(flat, device=device), torch.tensor(offsets, device=device)


@torch.no_grad()
def bag_logits(model: BagNet, vocabulary: dict, texts, device: str, batch: int = 512) -> np.ndarray:
    model.eval()
    encoded = [encode(t, vocabulary) for t in texts]
    parts = [model(*_bags(encoded[i:i + batch], device)).cpu().numpy()
             for i in range(0, len(encoded), batch)]
    return np.concatenate(parts)


def train_bag(texts, labels, validation_texts, validation_labels, epochs: int = 6, min_count: int = 5,
              device: str = "cuda", batch: int = 128) -> tuple[BagNet, dict[str, int]]:
    """Keeps the epoch that does best on validation macro-F1."""
    vocabulary = build_vocabulary(texts, min_count)
    encoded = [encode(t, vocabulary) for t in texts]
    labels = np.asarray(labels)
    model = BagNet(len(vocabulary) + 1, int(labels.max()) + 1).to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=0.01)
    rng = np.random.default_rng(0)
    best_score, best_state = -1.0, None
    for epoch in range(epochs):
        model.train()
        order = rng.permutation(len(encoded))
        for start in range(0, len(order), batch):
            pick = order[start:start + batch]
            optimiser.zero_grad()
            output = model(*_bags([encoded[i] for i in pick], device))
            nn.functional.cross_entropy(output, torch.tensor(labels[pick], device=device)).backward()
            optimiser.step()
        found = evaluate.macro_f1(
            validation_labels, bag_logits(model, vocabulary, validation_texts, device).argmax(axis=1))
        print(f"epoch {epoch + 1}: validation macro-F1 {found:.4f}", flush=True)
        if found > best_score:
            best_score, best_state = found, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model, vocabulary


def token_file(tokenizer, texts, path: Path, max_length: int = MAX_TOKENS,
               chunk: int = 1000) -> np.ndarray:
    """Token numbers written to disk a chunk at a time, so memory use does not grow with the data.

    0 is padding. A finished file is reused when it was made from the same texts and settings.
    """
    assert tokenizer.vocab_size < 2**16, "token numbers are stored in 16 bits"
    texts = list(texts)
    digest = hashlib.sha256()
    for text in texts:
        digest.update(text.encode("utf-8", "replace") + b"\0")
    stamp = {"rows": len(texts), "max_length": max_length, "tokenizer": tokenizer.name_or_path,
             "texts_sha256": digest.hexdigest()}
    note = path.with_suffix(".json")
    if path.exists() and note.exists() and json.loads(note.read_text(encoding="utf-8")) == stamp:
        return np.load(path, mmap_mode="r")

    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.stem + ".part.npy")
    ids = np.lib.format.open_memmap(part, mode="w+", dtype=np.uint16, shape=(len(texts), max_length))
    for start in range(0, len(texts), chunk):
        encoded = tokenizer([clean(t) for t in texts[start:start + chunk]], truncation=True,
                            max_length=max_length, padding=False)["input_ids"]
        for offset, row in enumerate(encoded):
            ids[start + offset, :len(row)] = row
    ids.flush()
    del ids  # Windows will not rename a file that is still mapped
    part.replace(path)
    note.write_text(json.dumps(stamp), encoding="utf-8")
    return np.load(path, mmap_mode="r")


def batch_tensors(ids: np.ndarray, rows) -> tuple[torch.Tensor, torch.Tensor]:
    """The chosen rows, cut to the longest of them, with the matching attention mask."""
    block = torch.from_numpy(np.asarray(ids[rows], dtype=np.int64))
    block = block[:, :int((block != 0).sum(dim=1).max())]
    return block, (block != 0).long()


def epoch_batches(lengths: np.ndarray, batch: int, rng: np.random.Generator) -> list[np.ndarray]:
    """Every row once, in random order, with texts of similar length together to avoid padding."""
    order = rng.permutation(len(lengths))
    pool = batch * 50
    batches = []
    for start in range(0, len(order), pool):
        part = order[start:start + pool]
        part = part[np.argsort(lengths[part], kind="stable")]
        batches += [part[i:i + batch] for i in range(0, len(part), batch)]
    return [batches[i] for i in rng.permutation(len(batches))]


def token_lengths(ids: np.ndarray, chunk: int = 20_000) -> np.ndarray:
    return np.concatenate([(ids[i:i + chunk] != 0).sum(axis=1) for i in range(0, len(ids), chunk)])


@torch.no_grad()
def transformer_logits(model, ids: np.ndarray, device: str, batch: int = 32) -> np.ndarray:
    """Scores for every row, in the original order. Shortest texts are read together."""
    model.eval()
    order = np.argsort(token_lengths(ids), kind="stable")
    output = None
    for start in range(0, len(order), batch):
        rows = order[start:start + batch]
        block, mask = batch_tensors(ids, rows)
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=device == "cuda"):
            logits = model(input_ids=block.to(device), attention_mask=mask.to(device)).logits
        if output is None:
            output = np.zeros((len(order), logits.shape[1]), dtype=np.float32)
        output[rows] = logits.float().cpu().numpy()
    return output


def train_transformer(splits, truth, classes, epochs: int, folder: Path, batch: int = 16,
                      cache: Path = Path("data/processed/tokens"),
                      pretrained: str = TRANSFORMERS["distilbert"]) -> tuple[list[np.ndarray], dict]:
    """Fine-tune, keep the best epoch by validation macro-F1 on disk, score validation and test once."""
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_scheduler

    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    tokenizer = AutoTokenizer.from_pretrained(pretrained)
    ids = {}
    for name, part in splits.items():
        ids[name] = token_file(tokenizer, part["text"], cache / f"{name}_{len(part)}_{MAX_TOKENS}.npy")
        print(f"tokens ready: {name} {ids[name].shape}", flush=True)
    splits.clear()  # the raw text is no longer needed in memory

    model = AutoModelForSequenceClassification.from_pretrained(
        pretrained, use_safetensors=True, id2label=dict(enumerate(classes)),
        label2id={name: number for number, name in enumerate(classes)}).to("cuda")
    labels = torch.tensor(truth["train"])
    lengths = token_lengths(ids["train"])
    steps = epochs * math.ceil(len(labels) / batch)
    optimiser = torch.optim.AdamW(model.parameters(), lr=3e-5, weight_decay=0.01, foreach=False)
    schedule = get_scheduler("linear", optimiser, num_warmup_steps=steps // 10, num_training_steps=steps)
    scaler = torch.amp.GradScaler("cuda")
    best_score, history = -1.0, []
    for epoch in range(epochs):
        model.train()
        started = time.time()
        for step, rows in enumerate(epoch_batches(lengths, batch, rng)):
            block, mask = batch_tensors(ids["train"], rows)
            optimiser.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                loss = model(input_ids=block.cuda(), attention_mask=mask.cuda(),
                             labels=labels[rows].cuda()).loss
            scaler.scale(loss).backward()
            scaler.step(optimiser)
            scaler.update()
            schedule.step()
            if step % 250 == 0:
                print(f"epoch {epoch + 1} step {step} loss {loss.item():.3f} "
                      f"{time.time() - started:.0f}s", flush=True)
        found = evaluate.macro_f1(
            truth["validation"], transformer_logits(model, ids["validation"], "cuda").argmax(axis=1))
        history.append(round(found, 4))
        print(f"epoch {epoch + 1}: validation macro-F1 {found:.4f}", flush=True)
        if found > best_score:
            best_score = found
            model.save_pretrained(folder)
            tokenizer.save_pretrained(folder)

    model = AutoModelForSequenceClassification.from_pretrained(folder, local_files_only=True).to("cuda")
    logits = [transformer_logits(model, ids[name], "cuda") for name in ("validation", "test")]
    facts = {"batch": batch, "validation_macro_f1_by_epoch": history,
             "peak_gpu_memory_mb": round(torch.cuda.max_memory_allocated() / 2**20)}
    return logits, facts


def write_serving(folder: Path, name: str, result: dict) -> None:
    """With this beside the weights, MODEL_DIR can point the service at the folder."""
    (folder / "serving.json").write_text(json.dumps({
        "kind": "transformer", "version": name, "threshold": result["threshold"],
        "temperature": result["temperature"]}, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["bag", *TRANSFORMERS])
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch", type=int, default=16, help="smaller needs less memory (transformers)")
    parser.add_argument("--limit", type=int, help="trial run on the first rows only; records nothing")
    args = parser.parse_args()

    splits = report.load_splits()
    classes = sorted(splits["train"]["product"].unique())
    if args.limit:
        splits = {name: part.head(args.limit) for name, part in splits.items()}
    index = {name: number for number, name in enumerate(classes)}
    truth = {k: v["product"].map(index).to_numpy() for k, v in splits.items()}
    started = time.time()

    if args.model == "bag":
        torch.manual_seed(0)
        epochs = args.epochs or 6
        model, vocabulary = train_bag(splits["train"]["text"], truth["train"],
                                      splits["validation"]["text"], truth["validation"], epochs)
        logits = [bag_logits(model, vocabulary, splits[n]["text"], "cuda") for n in ("validation", "test")]
        name, parameters = "bag_network", {"epochs": epochs, "vocabulary": len(vocabulary)}
    else:
        epochs = args.epochs or 2
        folder = Path("models/smoke" if args.limit else f"models/{args.model}")
        logits, facts = train_transformer(splits, truth, classes, epochs, folder, batch=args.batch,
                                          cache=Path("data/processed/tokens") / args.model,
                                          pretrained=TRANSFORMERS[args.model])
        name = args.model
        parameters = {"epochs": epochs, "max_tokens": MAX_TOKENS,
                      "pretrained": TRANSFORMERS[args.model], **facts}

    parameters["training_minutes"] = round((time.time() - started) / 60, 1)
    if args.limit:
        print("trial run finished:", parameters, [part.shape for part in logits])
        return
    result, predicted = report.score(classes, logits[0], truth["validation"], logits[1], truth["test"])
    report.record(name, result, parameters, predicted)
    if args.model in TRANSFORMERS:
        write_serving(folder, name, result)
    print({k: v for k, v in result.items() if k != "f1_by_class"})


if __name__ == "__main__":
    main()
