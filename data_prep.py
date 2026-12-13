"""Data preparation (script version of notebooks/01_data.ipynb).

Steps:
    1. Stream 6,000 shuffled poems from the Ashaar dataset.
    2. Keep classical (فصيح) metered poems, drop prose and duplicates.
    3. Sample 5,000 poems and repair broken hamza (a lone kasra at a word start).
    4. Label each poem with a theme using a keyword classifier.
    5. Turn each poem into an instruction/response chat example (4, 8 or 12 verses).
    6. Split 90/10 into train/validation and save to disk.

Usage:
    python src/data_prep.py
"""

import os
import random
import re
import shutil
from collections import Counter

import pandas as pd
from datasets import Dataset, DatasetDict, load_dataset

import config
from prompts import SYSTEM_PROMPT, VERSE_COUNTS, build_prompt

N_COLLECT = 6000
N_FINAL = 5000

DIAC = re.compile(r"[ؗ-ًؚ-ْـ]")
BROKEN_HAMZA = re.compile(r"(?<!\S)ِ")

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
    text = DIAC.sub("", text)
    text = re.sub("[إأآ]", "ا", text)
    return text.replace("ى", "ي").replace("ة", "ه")


THEME_SETS = {t: {normalize(w) for w in ws} for t, ws in THEME_KEYWORDS.items()}


def detect_theme(poem_text, min_score=2):
    """Return the theme with the most keyword hits, or "عامة" if fewer than min_score."""
    words = normalize(poem_text).split()
    words = [w[2:] if w.startswith("ال") and len(w) > 4 else w for w in words]
    scores = Counter({t: sum(w in kw for w in words) for t, kw in THEME_SETS.items()})
    best, score = scores.most_common(1)[0]
    return best if score >= min_score else "عامة"


def load_raw(n=N_COLLECT, seed=config.SEED):
    """Stream and shuffle Ashaar, returning a DataFrame of n raw poems."""
    stream = load_dataset(config.DATASET_NAME, split="train", streaming=True)
    meter_names = stream.features["poem_meter"].names
    raw = list(stream.shuffle(seed=seed, buffer_size=50_000).take(n))
    rows = []
    for ex in raw:
        mid = ex["poem_meter"]
        lines = [" ".join(l.strip().split()) for l in (ex["poem_verses"] or [])
                 if isinstance(l, str) and l.strip()]
        rows.append({
            "poet": ex["poet_name"],
            "meter": meter_names[mid] if mid is not None else None,
            "era": ex["poet_era"],
            "language_type": ex["poem_language_type"],
            "num_lines": len(lines),
            "poem_text": "\n".join(lines),
        })
    return pd.DataFrame(rows)


def clean(df):
    """Keep classical metered poems with text, and drop duplicate poems."""
    out = df[
        (df["language_type"].isna() | (df["language_type"] == "فصيح"))
        & df["meter"].notna()
        & (df["meter"] != "النثر")
        & (df["poem_text"].str.strip() != "")
    ].drop_duplicates(subset="poem_text").copy()
    out["era"] = out["era"].fillna("غير محدد")
    return out.reset_index(drop=True)


def to_examples(final_df, seed=config.SEED):
    """Convert poems into chat examples; each output line is one verse "a ... b"."""
    rng = random.Random(seed)
    s = lambda v: v if isinstance(v, str) else ""
    examples = []
    for _, row in final_df.iterrows():
        lines = [l for l in row["poem_text"].split("\n") if l.strip()]
        pairs = [(lines[i], lines[i + 1]) for i in range(0, len(lines) - 1, 2)]
        if not pairs:
            continue
        possible = [n for n in VERSE_COUNTS if n <= len(pairs)]
        n = rng.choice(possible) if possible else len(pairs)
        poem = "\n".join(f"{a} ... {b}" for a, b in pairs[:n])
        # Same short-circuit order as the notebook, so the random draws match.
        poet, era = s(row["poet"]), s(row["era"])
        use_poet = bool(poet) and rng.random() < 0.5
        use_era = bool(era) and era != "غير محدد" and rng.random() < 0.5
        user = build_prompt(s(row["theme"]), s(row["meter"]), n,
                            poet=poet if use_poet else None, era=era if use_era else None)
        examples.append({"messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
            {"role": "assistant", "content": poem},
        ]})
    return examples


def main():
    """Run the full preparation pipeline and save the CSV and the HF dataset."""
    df = load_raw()
    clean_df = clean(df)
    print("Collected:", len(df), "-> clean:", len(clean_df))

    final_df = clean_df.sample(n=min(N_FINAL, len(clean_df)), random_state=config.SEED).reset_index(drop=True)
    print("Repaired hamza in", final_df["poem_text"].str.contains(BROKEN_HAMZA).sum(), "poems")
    final_df["poem_text"] = final_df["poem_text"].apply(lambda t: BROKEN_HAMZA.sub("إ", t))
    final_df["theme"] = final_df["poem_text"].apply(detect_theme)
    print(final_df["theme"].value_counts())

    split = Dataset.from_list(to_examples(final_df)).train_test_split(test_size=0.10, seed=config.SEED)
    dd = DatasetDict({"train": split["train"], "validation": split["test"]})
    print(dd)

    os.makedirs(config.DATA_DIR, exist_ok=True)
    final_df.to_csv(os.path.join(config.DATA_DIR, "final_poems.csv"), index=False, encoding="utf-8-sig")
    if os.path.exists(config.DATASET_DIR):
        shutil.rmtree(config.DATASET_DIR)
    dd.save_to_disk(config.DATASET_DIR)
    print("Saved to", config.DATASET_DIR)


if __name__ == "__main__":
    main()
