"""Calibration data: the only place any stage opens a corpus.

Candidate generation and the allocation search both read the C4 train shard
below; WikiText-2 is evaluated on only, and only its test split. The shard is
the same one OWQ's loader uses, so all stages calibrate on the same
distribution.
"""

import glob
import os

C4_TRAIN_SHARD = "en/c4-train.00000-of-01024.json.gz"


def load_c4_train():
    """The C4 en train shard 0 as a datasets.Dataset, with an offline-cache fallback."""
    from datasets import Dataset, load_dataset

    try:
        return load_dataset(
            "allenai/c4",
            "en",
            data_files={"train": C4_TRAIN_SHARD},
            split="train",
            verification_mode="no_checks",
        )
    except ValueError:
        root = os.environ.get(
            "HF_DATASETS_CACHE", os.path.expanduser("~/.cache/huggingface/datasets")
        )
        hits = sorted(
            glob.glob(os.path.join(root, "allenai___c4", "*", "*", "*", "c4-train*.arrow"))
        )
        if not hits:
            raise
        return Dataset.from_file(hits[0])


def get_c4_windows(tokenizer, seqlen, nsamples, seed=0):
    """nsamples random seqlen-token windows of C4 train, deterministic in seed."""
    import random

    rng = random.Random(seed)
    ds = load_c4_train()
    parts = []
    for _ in range(nsamples):
        while True:
            i = rng.randint(0, len(ds) - 1)
            enc = tokenizer(ds[i]["text"], return_tensors="pt")
            if enc.input_ids.shape[1] > seqlen:
                break
        j = rng.randint(0, enc.input_ids.shape[1] - seqlen - 1)
        parts.append(enc.input_ids[:, j : j + seqlen])
    return parts


def _get_wikitext2_train_windows(tokenizer, seqlen, nsamples, seed=0):
    """WikiText-2 train windows, used only to match baselines that calibrate on it."""
    import random
    from datasets import load_dataset

    rng = random.Random(seed)
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    enc = tokenizer("\n\n".join(ds["text"]), return_tensors="pt")
    parts = []
    for _ in range(nsamples):
        j = rng.randint(0, enc.input_ids.shape[1] - seqlen - 1)
        parts.append(enc.input_ids[:, j : j + seqlen])
    return parts


# corpora selectable through --calib, keys are "corpus:split"
CORPORA = {
    "c4:train": get_c4_windows,
    "wikitext2:train": _get_wikitext2_train_windows,
}


def get_windows(tokenizer, seqlen, nsamples, seed=0, calib="c4:train"):
    """Calibration windows for the selected corpus. `calib` is "corpus:split"."""
    if calib not in CORPORA:
        raise ValueError(f"unknown calibration corpus {calib!r}; one of {sorted(CORPORA)}")
    return CORPORA[calib](tokenizer, seqlen, nsamples, seed)


def provenance(nsamples, seqlen, seed, calib="c4:train"):
    """Calibration provenance block, written into every output JSON."""
    if calib == "c4:train":
        corpus, config, split, shard = "allenai/c4", "en", "train", C4_TRAIN_SHARD
    elif calib == "wikitext2:train":
        corpus, config, split, shard = "wikitext", "wikitext-2-raw-v1", "train", None
    else:
        raise ValueError(f"unknown calibration corpus {calib!r}")
    return {
        "corpus": corpus,
        "config": config,
        "split": split,
        "shard": shard,
        "nsamples": nsamples,
        "seqlen": seqlen,
        "seed": seed,
        "eval_corpus": "wikitext2 test (evaluation only, never calibrated on)",
    }
