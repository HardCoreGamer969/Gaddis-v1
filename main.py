import argparse
import pickle
import runpy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.nn import functional as F
from tokenizers import Tokenizer


ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = ROOT / "data" / "python_char"
DEFAULT_OUT_DIR = ROOT / "out"


@dataclass
class ModelConfig:
    vocab_size: int
    block_size: int = 64
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    dropout: float = 0.1


class CausalSelfAttention(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        if config.n_embd % config.n_head != 0:
            raise ValueError("n_embd must divide evenly by n_head")

        self.n_head = config.n_head
        self.head_size = config.n_embd // config.n_head
        self.key = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.query = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.value = nn.Linear(config.n_embd, config.n_embd, bias=False)
        self.proj = nn.Linear(config.n_embd, config.n_embd)
        self.dropout = nn.Dropout(config.dropout)
        mask = torch.tril(torch.ones(config.block_size, config.block_size))
        self.register_buffer("mask", mask.view(1, 1, config.block_size, config.block_size))

    def forward(self, x):
        batch, seq_len, channels = x.shape
        k = self.key(x).view(batch, seq_len, self.n_head, self.head_size).transpose(1, 2)
        q = self.query(x).view(batch, seq_len, self.n_head, self.head_size).transpose(1, 2)
        v = self.value(x).view(batch, seq_len, self.n_head, self.head_size).transpose(1, 2)

        weights = q @ k.transpose(-2, -1) * (self.head_size ** -0.5)
        weights = weights.masked_fill(self.mask[:, :, :seq_len, :seq_len] == 0, float("-inf"))
        weights = F.softmax(weights, dim=-1)
        weights = self.dropout(weights)

        out = weights @ v
        out = out.transpose(1, 2).contiguous().view(batch, seq_len, channels)
        return self.proj(out)


class FeedForward(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(config.n_embd, 4 * config.n_embd),
            nn.GELU(),
            nn.Linear(4 * config.n_embd, config.n_embd),
            nn.Dropout(config.dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln2 = nn.LayerNorm(config.n_embd)
        self.ffwd = FeedForward(config)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


class TinyGPT(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.n_embd)
        self.position_embedding = nn.Embedding(config.block_size, config.n_embd)
        self.blocks = nn.Sequential(*[Block(config) for _ in range(config.n_layer)])
        self.ln_f = nn.LayerNorm(config.n_embd)
        self.head = nn.Linear(config.n_embd, config.vocab_size)

    def forward(self, idx, targets=None):
        batch, seq_len = idx.shape
        if seq_len > self.config.block_size:
            raise ValueError("sequence is longer than block_size")

        pos = torch.arange(seq_len, device=idx.device)
        x = self.token_embedding(idx) + self.position_embedding(pos)
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(batch * seq_len, -1), targets.view(batch * seq_len))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=0.8, top_k=20, repetition_penalty=1.0, repeat_window=128):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.config.block_size :]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / max(temperature, 1e-6)
            if repetition_penalty > 1.0:
                recent_ids = idx[:, -repeat_window:].unique()
                logits[:, recent_ids] /= repetition_penalty
            if top_k is not None:
                values, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < values[:, [-1]]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_id), dim=1)
        return idx


def maybe_prepare_data(data_dir: Path):
    train_bin = data_dir / "train.bin"
    val_bin = data_dir / "val.bin"
    meta_file = data_dir / "meta.pkl"
    needs_prep = not train_bin.exists() or not val_bin.exists() or not meta_file.exists()
    needs_prep = needs_prep or train_bin.stat().st_size == 0 or val_bin.stat().st_size == 0

    if needs_prep:
        prepare_script = data_dir / "prepare.py"
        if not prepare_script.exists():
            raise FileNotFoundError(f"missing prepared data and no prepare.py found in {data_dir}")
        runpy.run_path(str(prepare_script))


def load_dataset(data_dir: Path):
    maybe_prepare_data(data_dir)
    with open(data_dir / "meta.pkl", "rb") as f:
        meta = pickle.load(f)

    train_data = np.memmap(data_dir / "train.bin", dtype=np.uint16, mode="r")
    val_data = np.memmap(data_dir / "val.bin", dtype=np.uint16, mode="r")
    return train_data, val_data, meta


def get_batch(split, train_data, val_data, block_size, batch_size, device):
    data = train_data if split == "train" else val_data
    if len(data) <= block_size:
        raise ValueError(f"{split} split is too small for block_size={block_size}")

    starts = torch.randint(len(data) - block_size, (batch_size,))
    x = np.stack([data[i : i + block_size] for i in starts])
    y = np.stack([data[i + 1 : i + block_size + 1] for i in starts])
    x = torch.from_numpy(x.astype(np.int64)).to(device)
    y = torch.from_numpy(y.astype(np.int64)).to(device)
    return x, y


@torch.no_grad()
def estimate_loss(model, train_data, val_data, args, device):
    model.eval()
    losses = {}
    for split in ("train", "val"):
        split_losses = torch.zeros(args.eval_iters)
        for i in range(args.eval_iters):
            x, y = get_batch(split, train_data, val_data, args.block_size, args.batch_size, device)
            _, loss = model(x, y)
            split_losses[i] = loss.item()
        losses[split] = split_losses.mean().item()
    model.train()
    return losses


def get_tokenizer(meta):
    tokenizer_file = meta.get("tokenizer_file")
    if not tokenizer_file:
        return None
    return Tokenizer.from_file(tokenizer_file)


def encode(text, meta):
    tokenizer = get_tokenizer(meta)
    if tokenizer is not None:
        return tokenizer.encode(text).ids
    return [meta["stoi"][ch] for ch in text if ch in meta["stoi"]]


def decode(ids, meta):
    tokenizer = get_tokenizer(meta)
    if tokenizer is not None:
        return tokenizer.decode([int(i) for i in ids])
    return "".join(meta["itos"][int(i)] for i in ids)


def train(args):
    torch.manual_seed(args.seed)
    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_data, val_data, meta = load_dataset(data_dir)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    config = ModelConfig(
        vocab_size=meta["vocab_size"],
        block_size=args.block_size,
        n_layer=args.n_layer,
        n_head=args.n_head,
        n_embd=args.n_embd,
        dropout=args.dropout,
    )
    model = TinyGPT(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)

    print(f"device: {device}")
    if device == "cuda":
        print(f"gpu: {torch.cuda.get_device_name(0)}")
    print(f"tokens: train={len(train_data):,}, val={len(val_data):,}, vocab={config.vocab_size}")
    print(f"params: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    for step in range(args.max_iters + 1):
        if step % args.eval_interval == 0 or step == args.max_iters:
            losses = estimate_loss(model, train_data, val_data, args, device)
            print(f"step {step}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}")

        if step == args.max_iters:
            break

        x, y = get_batch("train", train_data, val_data, args.block_size, args.batch_size, device)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        optimizer.step()

    checkpoint = {
        "model": model.state_dict(),
        "config": config.__dict__,
        "meta": meta,
    }
    checkpoint_path = out_dir / "gaddis_char.pt"
    torch.save(checkpoint, checkpoint_path)
    print(f"saved: {checkpoint_path}")

    print()
    print(sample_text(model, meta, args.prompt, args.sample_tokens, args.temperature, args.top_k, 1.0, 128, device))


def sample_text(model, meta, prompt, max_new_tokens, temperature, top_k, repetition_penalty, repeat_window, device):
    model.eval()
    ids = encode(prompt, meta)
    if not ids:
        ids = [0]
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    out = model.generate(
        idx,
        max_new_tokens,
        temperature=temperature,
        top_k=top_k,
        repetition_penalty=repetition_penalty,
        repeat_window=repeat_window,
    )
    return decode(out[0].tolist(), meta)


def sample(args):
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    config = ModelConfig(**checkpoint["config"])
    model = TinyGPT(config)
    model.load_state_dict(checkpoint["model"])

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    print(
        sample_text(
            model,
            checkpoint["meta"],
            args.prompt,
            args.sample_tokens,
            args.temperature,
            args.top_k,
            args.repetition_penalty,
            args.repeat_window,
            device,
        )
    )


def parse_args():
    parser = argparse.ArgumentParser(description="Train or sample a tiny Python-code character model.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    train_parser = subparsers.add_parser("train")
    train_parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    train_parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    train_parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    train_parser.add_argument("--seed", type=int, default=1337)
    train_parser.add_argument("--block-size", type=int, default=64)
    train_parser.add_argument("--batch-size", type=int, default=32)
    train_parser.add_argument("--max-iters", type=int, default=500)
    train_parser.add_argument("--eval-interval", type=int, default=100)
    train_parser.add_argument("--eval-iters", type=int, default=20)
    train_parser.add_argument("--learning-rate", type=float, default=3e-4)
    train_parser.add_argument("--weight-decay", type=float, default=0.1)
    train_parser.add_argument("--grad-clip", type=float, default=1.0)
    train_parser.add_argument("--n-layer", type=int, default=4)
    train_parser.add_argument("--n-head", type=int, default=4)
    train_parser.add_argument("--n-embd", type=int, default=128)
    train_parser.add_argument("--dropout", type=float, default=0.1)
    train_parser.add_argument("--prompt", default="def ")
    train_parser.add_argument("--sample-tokens", type=int, default=300)
    train_parser.add_argument("--temperature", type=float, default=0.8)
    train_parser.add_argument("--top-k", type=int, default=20)
    train_parser.set_defaults(func=train)

    sample_parser = subparsers.add_parser("sample")
    sample_parser.add_argument("--checkpoint", default=str(DEFAULT_OUT_DIR / "gaddis_char.pt"))
    sample_parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    sample_parser.add_argument("--prompt", default="def ")
    sample_parser.add_argument("--sample-tokens", type=int, default=300)
    sample_parser.add_argument("--temperature", type=float, default=0.8)
    sample_parser.add_argument("--top-k", type=int, default=20)
    sample_parser.add_argument("--repetition-penalty", type=float, default=1.0)
    sample_parser.add_argument("--repeat-window", type=int, default=128)
    sample_parser.set_defaults(func=sample)

    return parser.parse_args()


def main():
    args = parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
