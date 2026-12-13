"""Second baseline: corpus retrieval (no language model, runs on CPU).

For each of the 20 test cases this baseline does not generate anything. It
assembles a "poem" from real human-written verses taken from the APCD2
corpus (Arabic Poem Comprehensive Dataset, about 1.65 million verses, each
labelled with its meter):

    1. keep only verses whose meter label equals the requested meter;
    2. score every verse with the same theme keywords used in data_prep.py;
    3. group the verses by their rhyme letter (rawi) and keep the rhyme group
       that has the most on-theme verses;
    4. take the requested number of verses from that group, best theme score
       first, ties broken at random with the project seed.

By construction the result has the requested length, the requested meter and
one rhyme letter, but the verses come from different poems, so the text is
not a coherent poem and nothing new is written. It is a reference point for
what the language models are compared against: form without generation.

Usage:
    python src/baseline_retrieval.py --corpus APCD_plus_porse_all.csv
    python src/baseline_retrieval.py --corpus APCD_plus_porse_all.csv --metrics

The corpus is the file APCD_plus_porse_all.csv inside APCD_plus_porse_all.zip
from https://github.com/Gheith-Abandah/classify-arabic-poetry (see
05_DATASETS/dataset_links.md).
"""

import argparse
import os
import random
import re
from collections import Counter

import pandas as pd

import config
from prompts import METERS, THEMES, VERSE_COUNTS, build_prompt

OUT_CSV = os.path.join(config.RESULTS_DIR, "retrieval_baseline_poems.csv")

DIAC = re.compile(r"[ً-ْٰـ]")
THEME_KEYWORDS = {
    "الغزل والحب": ["حب", "حبيب", "حبي", "عشق", "عاشق", "هوي", "غرام", "هيام", "صبابه", "وصال", "هجر", "شوق", "فراق", "لحظ", "محبوب"],
    "المدح": ["مجد", "جود", "كريم", "همام", "امير", "شجاع", "سماحه", "ممدوح"],
    "الرثاء": ["موت", "منيه", "ردي", "فقيد", "بكي", "دمع", "دموع", "حزن", "قبر", "رحيل", "نعي", "مصاب", "ميت", "ماتم"],
    "الدين": ["الله", "نبي", "رسول", "محمد", "قران", "جنه", "ايمان", "توبه", "دعاء", "صلاه", "مصطفي", "غفران", "عفو"],
    "الوطن": ["وطن", "بلاد", "شعب", "حريه", "جهاد", "عرب", "عروبه", "امه", "استقلال", "فلسطين", "مصر", "شام", "عراق", "جيش", "حرب", "ثوره"],
    "الحكمة": ["حكمه", "دهر", "زمان", "دنيا", "عقل", "صبر", "ايام", "جاهل", "عاقل", "حياه", "نصح"],
    "الطبيعة": ["ورد", "زهر", "ربيع", "روض", "نهر", "سماء", "قمر", "نجم", "شمس", "صباح", "طير", "غصن", "سحاب", "مطر", "نسيم", "جبل"],
}


def normalize(text):
    """Remove diacritics and tatweel and unify alef, ya and ta marbuta forms."""
    text = DIAC.sub("", str(text))
    text = re.sub("[إأآ]", "ا", text)
    return text.replace("ى", "ي").replace("ة", "ه")


THEME_SETS = {t: {normalize(w) for w in ws} for t, ws in THEME_KEYWORDS.items()}


def theme_score(verse, theme):
    """Number of theme keywords in a verse (the article "ال" is stripped)."""
    words = normalize(verse).split()
    words = [w[2:] if w.startswith("ال") and len(w) > 4 else w for w in words]
    return sum(w in THEME_SETS[theme] for w in words)


def rawi(verse):
    """Approximate rhyme letter: last letter, skipping a final vowel-lengthening
    alef, waw or ya and a final ha/ta marbuta after them."""
    letters = re.sub(r"[^ء-ي]", "", normalize(verse))
    while len(letters) > 1 and letters[-1] in "اوي":
        letters = letters[:-1]
    return letters[-1] if letters else ""


def make_test_cases(seed=config.SEED, n=20):
    """The 20 fixed test cases, identical to generate.make_test_cases."""
    rng = random.Random(seed)
    return [{"id": i + 1,
             "theme": THEMES[i % len(THEMES)],
             "meter": rng.choice(METERS),
             "verses": VERSE_COUNTS[i % 3]} for i in range(n)]


def load_corpus(path):
    """Load APCD2 (two columns: verse, meter) and keep the four test meters."""
    df = pd.read_csv(path, header=None, names=["verse", "meter"], dtype=str)
    df = df.dropna()
    df["verse"] = df["verse"].str.split().str.join(" ")
    df = df[df["meter"].isin(METERS) & (df["verse"].str.len() > 15)]
    return df.drop_duplicates("verse").reset_index(drop=True)


def retrieve(corpus, case, seed=config.SEED):
    """Assemble one retrieval 'poem' for a test case (see module docstring)."""
    pool = corpus[corpus["meter"] == case["meter"]].copy()
    pool["score"] = pool["verse"].map(lambda v: theme_score(v, case["theme"]))
    pool = pool[pool["score"] > 0]
    pool["rawi"] = pool["verse"].map(rawi)
    best_rawi = Counter(pool["rawi"]).most_common(1)[0][0]
    group = pool[pool["rawi"] == best_rawi]
    group = group.sample(frac=1.0, random_state=seed + case["id"])
    group = group.sort_values("score", ascending=False, kind="stable")
    return group.head(case["verses"])["verse"].tolist()


def metrics(df):
    """Automatic metrics that need no model: length, rhyme and theme."""
    def rhyme_share(poem):
        """Share of the lines that end with the most frequent rhyme letter."""
        letters = [rawi(l) for l in poem.split("\n") if l.strip()]
        return Counter(letters).most_common(1)[0][1] / len(letters) if letters else 0

    def on_theme(row):
        """Share of the lines that contain at least one theme keyword."""
        lines = [l for l in row["poem"].split("\n") if l.strip()]
        return sum(theme_score(l, row["theme"]) > 0 for l in lines) / len(lines)

    ok = (df["num_lines"] == df["verses"]) | (df["num_lines"] == 2 * df["verses"])
    return pd.Series({
        "verse_count_ok_%": round(ok.mean() * 100, 1),
        "single_rhyme_letter_%": round((df["poem"].map(rhyme_share) == 1).mean() * 100, 1),
        "verses_with_theme_keyword_%": round(df.apply(on_theme, axis=1).mean() * 100, 1),
        "mean_lines": round(df["num_lines"].mean(), 1),
    })


def main():
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", required=True, help="path to APCD_plus_porse_all.csv")
    ap.add_argument("--out", default=OUT_CSV)
    ap.add_argument("--metrics", action="store_true", help="also print the automatic metrics")
    args = ap.parse_args()

    corpus = load_corpus(args.corpus)
    print(f"{len(corpus):,} verses in the four test meters")
    rows = []
    for case in make_test_cases():
        verses = retrieve(corpus, case)
        poem = "\n".join(verses)
        rows.append({**case, "prompt": build_prompt(case["theme"], case["meter"], case["verses"]),
                     "poem": poem, "num_lines": len(verses),
                     "has_latin": bool(re.search(r"[A-Za-z]", poem))})
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df.to_csv(args.out, index=False, encoding="utf-8-sig")
    print("Saved", args.out)
    if args.metrics:
        print(metrics(df).to_string())


if __name__ == "__main__":
    main()
