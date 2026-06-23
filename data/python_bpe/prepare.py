import pickle
from pathlib import Path

import numpy as np
from tokenizers import ByteLevelBPETokenizer, Tokenizer


ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(__file__).resolve().parent
SOURCE_FILE = ROOT / "data" / "python_char" / "input.txt"
TOKENIZER_FILE = DATA_DIR / "tokenizer.json"
VOCAB_SIZE = 4096


def train_tokenizer():
    tokenizer = ByteLevelBPETokenizer()
    tokenizer.train(
        files=[str(SOURCE_FILE)],
        vocab_size=VOCAB_SIZE,
        min_frequency=2,
        special_tokens=["<pad>", "<unk>"],
    )
    tokenizer.save(str(TOKENIZER_FILE))


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not SOURCE_FILE.exists():
        raise FileNotFoundError(f"missing source corpus: {SOURCE_FILE}")

    train_tokenizer()
    tokenizer = Tokenizer.from_file(str(TOKENIZER_FILE))

    text = SOURCE_FILE.read_text(encoding="utf-8")
    ids = tokenizer.encode(text).ids
    ids = np.array(ids, dtype=np.uint16)

    split = int(len(ids) * 0.9)
    train_ids = ids[:split]
    val_ids = ids[split:]

    train_ids.tofile(DATA_DIR / "train.bin")
    val_ids.tofile(DATA_DIR / "val.bin")

    meta = {
        "vocab_size": tokenizer.get_vocab_size(),
        "tokenizer": "byte-level-bpe",
        "tokenizer_file": str(TOKENIZER_FILE),
        "dtype": "uint16",
    }
    with open(DATA_DIR / "meta.pkl", "wb") as f:
        pickle.dump(meta, f)

    print(f"Length of dataset in BPE tokens: {len(ids):,}")
    print(f"Vocabulary size: {meta['vocab_size']:,}")
    print(f"train has {len(train_ids):,} tokens")
    print(f"val has {len(val_ids):,} tokens")


if __name__ == "__main__":
    main()
