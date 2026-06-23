import argparse
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "data" / "python_char" / "input.txt"

START_RE = re.compile(r"(?m)^(?:def |class |from |import |@|async def |if __name__ ==)")
TRIPLE_QUOTE_RE = re.compile(r'(?s)(?:"""|\'\'\').*?(?:"""|\'\'\')')
BAD_TEXT_RE = re.compile(
    r"\b("
    r"answer|choose|describe|explain|instruction|mouth|option|please|prompt|question|task|"
    r"user|provided|write a|you are|your"
    r")\b",
    re.IGNORECASE,
)
TOY_CLI_RE = re.compile(
    r"("
    r"enter|invalid selection|thank you for using|try again|your|provided|choose|option|menu|"
    r"mouth|sneeze|cough|etiquette|beginner|intermediate"
    r")",
    re.IGNORECASE,
)
CODE_HINT_RE = re.compile(
    r"\b(def|class|return|import|from|for|while|if|elif|else|try|except|with|yield|lambda|self|async|await)\b"
)
TOP_LEVEL_RE = re.compile(
    r"^(def |class |from |import |@|async def |if __name__ ==|[A-Za-z_][A-Za-z0-9_]*\s*=)"
)


def ascii_clean(text):
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.encode("ascii", errors="ignore").decode("ascii")
    return text


def split_snippets(text):
    starts = [match.start() for match in START_RE.finditer(text)]
    if not starts:
        return [text]

    snippets = []
    for i, start in enumerate(starts):
        end = starts[i + 1] if i + 1 < len(starts) else len(text)
        chunk = text[start:end].strip()
        if chunk:
            snippets.append(chunk)
    return snippets


def remove_docstrings(text):
    return TRIPLE_QUOTE_RE.sub("", text)


def clean_lines(text, keep_comments):
    cleaned = []
    blank_count = 0
    for raw_line in text.splitlines():
        line = raw_line.rstrip()
        stripped = line.strip()

        if not stripped:
            blank_count += 1
            if blank_count <= 1:
                cleaned.append("")
            continue
        blank_count = 0

        if stripped.startswith("```"):
            continue
        if stripped.startswith("#") and not keep_comments:
            continue
        if "#" in line and not keep_comments:
            line = line.split("#", 1)[0].rstrip()
            stripped = line.strip()
            if not stripped:
                continue
        if stripped.startswith("#") and BAD_TEXT_RE.search(stripped):
            continue
        if line == stripped and not TOP_LEVEL_RE.match(stripped):
            continue
        if any(ord(ch) < 32 and ch not in "\t" for ch in line):
            continue

        cleaned.append(line)

    return "\n".join(cleaned).strip()


def looks_like_code(text, min_chars):
    if len(text) < min_chars:
        return False
    if not CODE_HINT_RE.search(text):
        return False

    lines = [line for line in text.splitlines() if line.strip()]
    if not lines:
        return False

    prose_hits = sum(1 for line in lines if BAD_TEXT_RE.search(line))
    if prose_hits / len(lines) > 0.08:
        return False

    toy_hits = sum(1 for line in lines if TOY_CLI_RE.search(line))
    if toy_hits:
        return False

    code_lines = sum(1 for line in lines if CODE_HINT_RE.search(line) or line.lstrip().startswith((")", "]", "}", ".", ",")))
    if code_lines / len(lines) < 0.18:
        return False

    long_plain_lines = 0
    for line in lines:
        stripped = line.strip()
        if len(stripped) > 100 and not any(mark in stripped for mark in ("=", "(", ")", ".", ":", ",", "[", "]", "{", "}")):
            long_plain_lines += 1
    if long_plain_lines:
        return False

    return True


def clean_corpus(args):
    input_path = Path(args.input)
    backup_path = input_path.with_suffix(".raw.txt")

    raw = ascii_clean(input_path.read_text(encoding="utf-8", errors="ignore"))
    snippets = split_snippets(raw)

    kept = []
    seen = set()
    for snippet in snippets:
        snippet = remove_docstrings(snippet)
        snippet = clean_lines(snippet, keep_comments=args.keep_comments)
        if not looks_like_code(snippet, args.min_chars):
            continue

        key = re.sub(r"\s+", " ", snippet).strip()
        if key in seen:
            continue
        seen.add(key)
        kept.append(snippet)

    cleaned = "\n\n".join(kept).strip() + "\n"

    if args.in_place:
        if not backup_path.exists():
            backup_path.write_text(raw, encoding="utf-8", newline="\n")
        input_path.write_text(cleaned, encoding="utf-8", newline="\n")
        output_path = input_path
    else:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(cleaned, encoding="utf-8", newline="\n")

    print(f"raw chars: {len(raw):,}")
    print(f"raw snippets: {len(snippets):,}")
    print(f"kept snippets: {len(kept):,}")
    print(f"clean chars: {len(cleaned):,}")
    if args.in_place:
        print(f"backup: {backup_path}")
    print(f"output: {output_path}")


def parse_args():
    parser = argparse.ArgumentParser(description="Clean the Python character corpus before training.")
    parser.add_argument("--input", default=str(DEFAULT_INPUT))
    parser.add_argument("--output", default=str(ROOT / "data" / "python_char" / "input.clean.txt"))
    parser.add_argument("--min-chars", type=int, default=120)
    parser.add_argument("--keep-comments", action="store_true")
    parser.add_argument("--in-place", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    clean_corpus(args)


if __name__ == "__main__":
    main()
