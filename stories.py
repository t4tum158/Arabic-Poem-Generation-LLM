"""Story mode helpers that need no GPU: test cases and automatic checks.

The project brief allows Arabic poems or short stories. Poems are the main
task; this module adds the story side with the same idea as for poems:
fixed test cases, a prompt per case (prompts.build_story_prompt) and simple
automatic checks. Generation itself is in generate.py (--run-story-tests)
and in notebooks/05_story_generation.ipynb.

Automatic checks per story:
    word_count      number of Arabic words in the body (title excluded)
    length_ok       word_count within +/- 35 % of the requested length
    paragraphs      number of non-empty paragraphs in the body
    has_title       the first line is short (<= 10 words), as requested
    has_latin       any Latin letter (a sign of drifting into English)

Usage:
    python src/stories.py --csv results/stories_base.csv
"""

import argparse
import random
import re

import pandas as pd

import config
from prompts import STORY_LENGTHS, STORY_STYLES, THEMES

ARABIC_WORD = re.compile(r"[ء-ي٠-٩]+")
LENGTH_TOLERANCE = 0.35


def make_story_cases(seed=config.SEED, n=10):
    """Return n fixed story test cases (theme cycles, style alternates, length cycles)."""
    rng = random.Random(seed)
    lengths = list(STORY_LENGTHS.values())
    themes = THEMES[:]
    rng.shuffle(themes)
    return [{"id": i + 1,
             "theme": themes[i % len(themes)],
             "style": STORY_STYLES[i % len(STORY_STYLES)],
             "target_words": lengths[i % len(lengths)]} for i in range(n)]


def split_title(story):
    """Split a generated story into (title, body); the title is the first short line."""
    lines = [l.strip() for l in str(story).strip().split("\n")]
    lines = [l for l in lines if l]
    if lines and len(ARABIC_WORD.findall(lines[0])) <= 10 and len(lines) > 1:
        return lines[0].strip("#*: "), "\n".join(lines[1:])
    return "", "\n".join(lines)


def story_stats(story, target_words):
    """Automatic checks for one story (see the module docstring)."""
    title, body = split_title(story)
    words = len(ARABIC_WORD.findall(body))
    paragraphs = len([p for p in re.split(r"\n\s*\n|\n", body) if p.strip()])
    return {"title": title, "word_count": words,
            "length_ok": abs(words - target_words) <= LENGTH_TOLERANCE * target_words,
            "paragraphs": paragraphs, "has_title": bool(title),
            "has_latin": bool(re.search(r"[A-Za-z]", str(story)))}


def summary(df):
    """Aggregate the automatic checks of a stories CSV into one row."""
    return pd.Series({
        "stories": len(df),
        "length_ok_%": round(df["length_ok"].mean() * 100, 1),
        "mean_words": round(df["word_count"].mean(), 1),
        "mean_ratio_to_target": round((df["word_count"] / df["target_words"]).mean(), 2),
        "has_title_%": round(df["has_title"].mean() * 100, 1),
        "mean_paragraphs": round(df["paragraphs"].mean(), 1),
        "latin_letters_%": round(df["has_latin"].mean() * 100, 1),
    })


def main():
    """Print the automatic summary of one or more stories CSV files."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", nargs="+", required=True, help="stories CSV(s) from generate.py --run-story-tests")
    args = ap.parse_args()
    for path in args.csv:
        df = pd.read_csv(path)
        stats = df.apply(lambda r: pd.Series(story_stats(r["story"], r["target_words"])), axis=1)
        df = pd.concat([df.drop(columns=[c for c in stats.columns if c in df.columns]), stats], axis=1)
        print(f"== {path}")
        print(summary(df).to_string())


if __name__ == "__main__":
    main()
