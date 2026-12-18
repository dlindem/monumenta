import csv
import json
import os
import re
import time
from pathlib import Path

from regolo import RegoloClient
import config_private  # config_private.regolo_key must exist

# ---------- Configuration ----------
INPUT_FILE = Path("source/San_Agustin_Eguneko_Sermoia.txt")
OUTPUT_CSV = Path("output/token_annotations.csv")
MODEL = "deepseek-v4.1-flash"
API_KEY = config_private.regolo_key
MAX_RETRIES = 3
RETRY_DELAY = 5      # seconds
THROTTLE = 0.5       # seconds between successful calls
# -----------------------------------

COLUMNS = [
    "run_id",           # running number (1..N), same for split/merged groups
    "source_mapping",   # original token(s) mapped to this standardized token
    "source_token",     # token as it appears in the source
    "standard_basque",  # contemporary Standard Basque variant
    "lemma",
    "ud_tag",
    "reasoning",
]

SENTENCE_IDX_COL = "_sentence_idx"


def strip_footnote_definitions(text: str) -> str:
    """
    Remove <ref>...</ref> blocks (footnote contents) but leave the
    surrounding text intact. Footnote markers inside the text are
    preserved because they are part of the running text and help the
    model make decisions.
    """
    text = re.sub(r"<ref[^>]*>.*?</ref>", "", text, flags=re.DOTALL)
    text = re.sub(r"<ref[^>]*/>", "", text)
    return text


SENTENCE_END = ".?!:"
CLOSERS = "\"')]}»”’"


def split_sentences(text: str) -> list[str]:
    """
    Split into sentences without losing any character.

    - Split after a run of sentence-final punctuation (. ? ! :), optionally
      followed by closing quotes/brackets.
    - Then detach any trailing punctuation run from the sentence body so
      that punctuation is sent to the model as standalone tokens.
    - Every character of the input appears in exactly one output sentence.
    """
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []

    sentences = []
    buf = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        buf.append(ch)
        if ch in SENTENCE_END:
            # consume any run of sentence-final punctuation
            j = i + 1
            while j < n and text[j] in SENTENCE_END:
                buf.append(text[j])
                j += 1
            # consume closing quotes/brackets
            while j < n and text[j] in CLOSERS:
                buf.append(text[j])
                j += 1
            # if followed by whitespace or end, close the sentence
            if j == n or text[j].isspace():
                sentences.append("".join(buf).strip())
                buf = []
                i = j
                while i < n and text[i].isspace():
                    i += 1
                continue
            i = j
            continue
        i += 1

    if buf:
        sentences.append("".join(buf).strip())

    # Detach trailing punctuation so it is a standalone token for the model
    result = []
    for s in sentences:
        m = re.search(r"([.?!:]+[" + re.escape(CLOSERS) + r"]*)$", s)
        if m and m.start() > 0:
            body = s[: m.start()].rstrip()
            punct = m.group(1)
            if body:
                result.append(body)
            # split the punctuation run into individual PUNCT tokens
            result.extend(list(punct))
        else:
            result.append(s)
    return [r for r in result if r]


def build_prompt(sentence: str) -> str:
    """
    Build the instruction prompt for the model.
    Request a JSON array of objects with the new columns, including
    split/merge handling via source_mapping and run_id.
    """
    return f"""You are a meticulous expert Basque philologist annotating an 18th-century Basque Catholic sermon by Manuel Larramendi.

For the following sentence, tokenize it into words and punctuation marks. For EACH token, provide exactly one object with these fields:

1. "source_token": the token exactly as it appears in the sentence (word or punctuation sign).
2. "standard_basque": a contemporary Standard Basque spelling variant of the token (keep inflected forms; normalize orthography only, e.g. argui→argi, qu→k, c→z before front vowels, ch→ts, ill→il).
3. "lemma": the dictionary headword (Standard Basque). Verbs → participle/root; auxiliaries → ukan/izan/edun; nouns/adjectives → absolutive singular; proper names → standard form. Latin quotation tokens → Latin dictionary form.
4. "ud_tag": one of ADJ, ADP, ADV, AUX, CCONJ, DET, INTJ, NOUN, NUM, PART, PRON, PROPN, PUNCT, SCONJ, SYM, VERB, X.
5. "reasoning": a short summary (max 15 words) explaining the decisions for columns 2–4.
6. "run_id": a running integer number for the annotation group. Start at 1 for the first token and increment by 1 for each new source token. If a single source token is split into multiple standard tokens, repeat the SAME run_id in all resulting rows. If two or more source tokens are merged into one standard token, use the SAME run_id for the merged row and set "source_mapping" to the original tokens joined by a space.
7. "source_mapping": the original source token(s) that map to this standardized token. For a normal one-to-one token, this equals "source_token". For a split token, each resulting row repeats the same original token. For a merged token, list the original tokens separated by a space (e.g. "honez gero").

Rules:
- Include punctuation marks as separate tokens with ud_tag PUNCT.
- Do NOT include footnote contents; footnotes have been removed. Footnote markers in the text are part of the sentence and should be tokenized as they appear.
- Latin quotations: lemmatize to Latin dictionary forms and tag by Latin function; keep the source token as-is.
- Split/merge examples: "eztakit" → standard "ez dakit" gives two rows with the same run_id and source_mapping "eztakit"; "honez gero" → standard "honezkero" gives one row with run_id covering both source tokens and source_mapping "honez gero".
- Return ONLY a valid JSON array. No markdown, no commentary.

Sentence:
{sentence}"""


def call_regolo(sentence: str, client: RegoloClient) -> list[dict]:
    """
    Call the Regolo API and parse the JSON array.
    Retries on failure.
    """
    prompt = build_prompt(sentence)
    last_error = None
    for attempt in range(MAX_RETRIES):
        try:
            response = client.run_chat(user_prompt=prompt, max_tokens=8192)
            content = response if isinstance(response, str) else response[1]
            content = content.strip()
            if content.startswith("```"):
                content = re.sub(r"^```(?:json)?\s*", "", content)
                content = re.sub(r"\s*```$", "", content)
            data = json.loads(content)
            if not isinstance(data, list):
                raise ValueError("Response is not a JSON array")
            for item in data:
                for col in COLUMNS:
                    if col not in item:
                        raise ValueError(f"Missing column {col} in item")
            return data
        except Exception as e:
            last_error = e
            time.sleep(RETRY_DELAY * (attempt + 1))
    raise RuntimeError(f"Failed after {MAX_RETRIES} retries: {last_error}")


def load_processed_indices(csv_path: Path) -> set[int]:
    if not csv_path.exists():
        return set()
    processed = set()
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                processed.add(int(row[SENTENCE_IDX_COL]))
            except (KeyError, ValueError):
                pass
    return processed


def next_run_id(csv_path: Path) -> int:
    """
    Return the next available run_id so numbering is continuous across
    sentences and across resumed runs.
    """
    if not csv_path.exists():
        return 1
    max_id = 0
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                max_id = max(max_id, int(row["run_id"]))
            except (KeyError, ValueError):
                pass
    return max_id + 1


def append_rows(csv_path: Path, sentence_idx: int, rows: list[dict], start_run_id: int) -> int:
    """
    Append rows to CSV. Write header if file does not exist.
    Reassign run_id sequentially starting at start_run_id, preserving
    split/merge groups (rows sharing a model-provided run_id keep the
    same new run_id).
    Returns the next free run_id.
    """
    file_exists = csv_path.exists()
    # Map model-provided run_id → global run_id
    model_to_global = {}
    current = start_run_id
    for row in rows:
        key = row.get("run_id")
        if key not in model_to_global:
            model_to_global[key] = current
            current += 1
        row["run_id"] = model_to_global[key]
        row[SENTENCE_IDX_COL] = sentence_idx
    with csv_path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=COLUMNS + [SENTENCE_IDX_COL], extrasaction="ignore"
        )
        if not file_exists:
            writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return current


PUNCT_ONLY = set(SENTENCE_END) | set(CLOSERS)

def is_punct_only(s: str) -> bool:
    return all(ch in PUNCT_ONLY for ch in s)


def main():
    text = INPUT_FILE.read_text(encoding="utf-8")
    text = strip_footnote_definitions(text)
    sentences = split_sentences(text)
    print(f"Found {len(sentences)} segments")

    processed = load_processed_indices(OUTPUT_CSV)
    print(f"Already processed: {len(processed)} segments")

    client = RegoloClient(api_key=API_KEY, chat_model=MODEL)
    run_id_cursor = next_run_id(OUTPUT_CSV)

    for idx, sentence in enumerate(sentences):
        if idx in processed:
            print(f"Skipping segment {idx} (already processed)")
            continue

        if is_punct_only(sentence):
            # Deterministic annotation, no API call needed
            rows = [
                {
                    "source_token": ch,
                    "standard_basque": ch,
                    "lemma": ch,
                    "ud_tag": "PUNCT",
                    "reasoning": "Punctuation mark",
                    "run_id": idx + 1,
                    "source_mapping": ch,
                }
                for ch in sentence
            ]
            run_id_cursor = append_rows(OUTPUT_CSV, idx, rows, run_id_cursor)
            print(f"Segment {idx}: punctuation-only, appended {len(rows)} rows")
            continue

        print(f"Processing segment {idx}/{len(sentences)}: {sentence[:80]}...")
        try:
            rows = call_regolo(sentence, client)
            run_id_cursor = append_rows(OUTPUT_CSV, idx, rows, run_id_cursor)
            print(f"  Appended {len(rows)} tokens")
        except Exception as e:
            print(f"  ERROR on segment {idx}: {e}")
            with OUTPUT_CSV.with_suffix(".failed").open("a", encoding="utf-8") as f:
                f.write(f"{idx}\t{sentence}\n")
        time.sleep(THROTTLE)

    print("Done.")


if __name__ == "__main__":
    main()