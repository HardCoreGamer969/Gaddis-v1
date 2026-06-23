import argparse
import re
from pathlib import Path

from datasets import load_dataset


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "data" / "python_char" / "input.txt"
DEFAULT_DATASET = "nampdn-ai/tiny-codes"

PYTHON_FENCE_RE = re.compile(r"```(?:python|py)\s*(.*?)```", re.IGNORECASE | re.DOTALL)
ANY_FENCE_RE = re.compile(r"```\w*\s*(.*?)```", re.DOTALL)
PYTHON_HINT_RE = re.compile(
    r"\b(def|class|import|from|return|elif|except|lambda|with|yield|self)\b|if __name__ == [\"']__main__[\"']"
)


def row_language(row):
    for key in ("language", "programming_language", "programming lang", "lang"):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip().lower()
    return ""


def row_text(row):
    parts = []
    for key in (
        "code",
        "document",
        "content",
        "text",
        "response",
        "completion",
        "output",
        "answer",
        "prompt",
        "query",
        "instruction",
    ):
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            parts.append(value.strip())
    if parts:
        return "\n\n".join(parts)

    fallback = [value.strip() for value in row.values() if isinstance(value, str) and value.strip()]
    return "\n\n".join(fallback)


def extract_python(text):
    python_blocks = [block.strip() for block in PYTHON_FENCE_RE.findall(text)]
    if python_blocks:
        return "\n\n".join(python_blocks)

    generic_blocks = [block.strip() for block in ANY_FENCE_RE.findall(text)]
    pythonish_blocks = [block for block in generic_blocks if PYTHON_HINT_RE.search(block)]
    if pythonish_blocks:
        return "\n\n".join(pythonish_blocks)

    if PYTHON_HINT_RE.search(text):
        return text.strip()

    return ""


def keep_row(row):
    language = row_language(row)
    if language:
        return "python" in language
    return True


def load_source(args):
    load_kwargs = {
        "path": args.dataset,
        "split": args.split,
        "streaming": True,
        "token": args.token,
    }
    if args.name:
        load_kwargs["name"] = args.name
    return load_dataset(**load_kwargs)


def import_dataset(args):
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    ds = load_source(args)

    written = 0
    seen = 0
    mode = "a" if args.append else "w"
    with open(output_path, mode, encoding="utf-8") as f:
        for row in ds:
            seen += 1
            if args.max_rows and seen > args.max_rows:
                break
            if not keep_row(row):
                continue

            text = extract_python(row_text(row))
            if len(text) < args.min_chars:
                continue

            f.write(text)
            f.write("\n\n")
            written += 1

            if written >= args.limit:
                break

    print(f"scanned rows: {seen:,}")
    print(f"wrote snippets: {written:,}")
    print(f"dataset: {args.dataset}" + (f" / {args.name}" if args.name else ""))
    print(f"output: {output_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Import Python-looking rows from a Hugging Face dataset.")
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--name", default=None, help="Optional dataset config/subset name.")
    parser.add_argument("--split", default="train")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--limit", type=int, default=5000)
    parser.add_argument("--max-rows", type=int, default=0)
    parser.add_argument("--min-chars", type=int, default=80)
    parser.add_argument("--append", action="store_true")
    parser.add_argument(
        "--token",
        default=None,
        help="Optional Hugging Face token. Usually huggingface-cli login is easier.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    import_dataset(args)


if __name__ == "__main__":
    main()
