# Gaddis-v1

A small transformer language model trained on Python code.

## Setup

This project uses `uv` for the Python environment.

```powershell
uv sync
```

## Data

Import a Python corpus from Hugging Face:

```powershell
uv run huggingface-cli login
uv run python scripts\import_tiny_codes.py --dataset nomic-ai/cornstack-python-v1 --limit 10000
uv run python scripts\clean_python_corpus.py --input data\python_char\input.txt --output data\python_char\input.txt --min-chars 160
```

Optional mixed-source import:

```powershell
uv run python scripts\import_tiny_codes.py --limit 5000
uv run python scripts\import_tiny_codes.py --dataset codeparrot/github-code-clean --name Python-mit --limit 5000 --append
uv run python scripts\import_tiny_codes.py --dataset nomic-ai/cornstack-python-v1 --limit 5000 --append
```

Prepare character-level training files:

```powershell
uv run python data\python_char\prepare.py
```

Prepare BPE-tokenized training files:

```powershell
uv run python data\python_bpe\prepare.py
```

## Training

Character model:

```powershell
uv run python main.py train --device cuda --max-iters 5000 --eval-interval 1000 --eval-iters 20 --batch-size 64 --block-size 128 --n-layer 6 --n-head 6 --n-embd 192
```

BPE model:

```powershell
uv run python main.py train --data-dir data\python_bpe --out-dir out\bpe --device cuda --max-iters 3000 --eval-interval 600 --eval-iters 20 --batch-size 48 --block-size 256 --n-layer 6 --n-head 6 --n-embd 192 --dropout 0.2 --learning-rate 2e-4
```

Use `--device cpu` if CUDA is not available.

## Sampling

Character checkpoint:

```powershell
uv run python main.py sample --device cuda --prompt "def main():`n    " --temperature 0.45 --top-k 12 --repetition-penalty 1.25 --repeat-window 160 --sample-tokens 500
```

BPE checkpoint:

```powershell
uv run python main.py sample --checkpoint out\bpe\gaddis_char.pt --device cuda --prompt "def " --temperature 0.6 --top-k 25 --repetition-penalty 1.15 --repeat-window 128
```

## Notes

Downloaded corpora, prepared binary files, tokenizers, and checkpoints are treated as local artifacts and are not committed. Rebuild them with the commands above.
