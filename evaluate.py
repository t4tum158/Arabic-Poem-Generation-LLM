"""Evaluation of baseline vs. fine-tuned poems (script version of the
evaluation part of notebooks/04_generate_eval_app.ipynb).

Sub-commands:
    adherence  automatic check (base, fine-tuned and, if present, the
               retrieval baseline of baseline_retrieval.py): a poem respects the requested length when its
               number of non-empty lines equals the requested verses (one verse
               per line) or twice that number (one hemistich per line)
    make-sheet blind human-evaluation sheet: the 10 odd test ids (1, 3, ..., 19)
               for both models, shuffled with seed 7, anonymous codes S01..S20,
               and a separate key file
    score      join the rated sheet with the key and print mean scores per model

Usage:
    python src/evaluate.py adherence
    python src/evaluate.py make-sheet
    python src/evaluate.py score --sheet rated_sheet.csv
"""

import argparse
import os
import random

import pandas as pd

import config

BASELINE_CSV = os.path.join(config.BASELINE_DIR, "baseline_poems.csv")
FINETUNED_CSV = os.path.join(config.RESULTS_DIR, "finetuned_poems.csv")
RETRIEVAL_CSV = os.path.join(config.RESULTS_DIR, "retrieval_baseline_poems.csv")
SHEET_CSV = os.path.join(config.RESULTS_DIR, "evaluation_sheet.csv")
KEY_CSV = os.path.join(config.RESULTS_DIR, "evaluation_key.csv")

RATING_COLS = ["quality_1_5", "theme_1_5", "grammar_1_5", "rhyme_ok_0_1", "meter_ok_0_1"]


def verse_count_ok(df):
    """Boolean Series: num_lines equals the requested verses or twice that number."""
    return (df["num_lines"] == df["verses"]) | (df["num_lines"] == 2 * df["verses"])


def cmd_adherence(_args):
    """Print the automatic summary table for every system whose CSV exists."""
    rows = []
    for name, path in [("retrieval baseline (B2)", RETRIEVAL_CSV),
                       ("base (before training)", BASELINE_CSV), ("fine-tuned", FINETUNED_CSV)]:
        if not os.path.exists(path):
            print(f"{name}: {path} not found")
            continue
        d = pd.read_csv(path)
        ok = verse_count_ok(d)
        rows.append({"model": name, "verse_count_ok": f"{int(ok.sum())}/{len(d)}",
                     "verse_count_ok_%": round(ok.mean() * 100, 1),
                     "latin_letters_%": round(d["has_latin"].mean() * 100, 1),
                     "mean_lines": round(d["num_lines"].mean(), 1)})
    print(pd.DataFrame(rows).to_string(index=False))


def cmd_make_sheet(_args):
    """Build the blind sheet and the hidden key exactly as notebook 04 does."""
    base = pd.read_csv(BASELINE_CSV)
    ft = pd.read_csv(FINETUNED_CSV)
    ids = list(range(1, 21, 2))
    rows, key = [], []
    for model_name, d in [("base", base), ("finetuned", ft)]:
        for _, r in d[d["id"].isin(ids)].iterrows():
            rows.append({"theme": r["theme"], "meter": r["meter"], "verses": r["verses"], "poem": r["poem"]})
            key.append({"id": r["id"], "model": model_name})
    order = list(range(len(rows)))
    random.Random(7).shuffle(order)
    sheet = pd.DataFrame([rows[i] for i in order])
    keydf = pd.DataFrame([key[i] for i in order])
    codes = [f"S{k + 1:02d}" for k in range(len(sheet))]
    sheet.insert(0, "sample_code", codes)
    keydf.insert(0, "sample_code", codes)
    for c in RATING_COLS + ["notes"]:
        sheet[c] = ""
    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    sheet.to_csv(SHEET_CSV, index=False, encoding="utf-8-sig")
    keydf.to_csv(KEY_CSV, index=False, encoding="utf-8-sig")
    print(len(sheet), "samples ->", SHEET_CSV, "| key (do not show raters):", KEY_CSV)


def cmd_score(args):
    """Merge the rated sheet with the key and print per-model means."""
    rated = pd.read_csv(args.sheet).merge(pd.read_csv(args.key), on="sample_code")
    for c in RATING_COLS:
        rated[c] = pd.to_numeric(rated[c], errors="coerce")
    print(rated.groupby("model")[RATING_COLS].mean().round(2).to_string())


def main():
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("adherence")
    sub.add_parser("make-sheet")
    p = sub.add_parser("score")
    p.add_argument("--sheet", default=SHEET_CSV)
    p.add_argument("--key", default=KEY_CSV)
    args = ap.parse_args()
    {"adherence": cmd_adherence, "make-sheet": cmd_make_sheet, "score": cmd_score}[args.cmd](args)


if __name__ == "__main__":
    main()
