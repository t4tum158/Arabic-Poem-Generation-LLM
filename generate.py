"""Poem generation with the base model and the LoRA fine-tuned model.

Script version of notebooks/02_baseline.ipynb, extended to the fine-tuned model.

Usage:
    # one poem
    python src/generate.py --theme "الحكمة" --meter "الطويل" --verses 4 [--finetuned]
    # the 20 fixed test cases, saved as CSV
    python src/generate.py --run-tests [--finetuned]
    # story mode: one short story, or the 10 fixed story cases
    python src/generate.py --story --theme "الوطن" --style "حديث" --words 300
    python src/generate.py --run-story-tests [--finetuned]
"""

import argparse
import os
import random
import re

import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

import config
from prompts import (METERS, STORY_SYSTEM_PROMPT, THEMES, VERSE_COUNTS, build_messages,
                     build_prompt, build_story_prompt)
from stories import make_story_cases, story_stats


def load_base():
    """Load the 4-bit Llama 3 8B Instruct model and its tokenizer."""
    bnb = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(config.MODEL_ID, quantization_config=bnb, device_map="auto")
    return model, tokenizer


def attach_adapter(base_model, adapter_dir=config.ADAPTER_DIR):
    """Wrap the base model with the trained LoRA adapter (weights stay in 4 bits)."""
    from peft import PeftModel
    return PeftModel.from_pretrained(base_model, adapter_dir)


def generate_poem(user_prompt, model, tokenizer, max_new_tokens=config.MAX_NEW_TOKENS,
                  temperature=config.TEMPERATURE, top_p=config.TOP_P, system_prompt=None):
    """Generate one text (a poem by default) for a user instruction and return the decoded text."""
    messages = build_messages(user_prompt) if system_prompt is None else build_messages(user_prompt, system_prompt)
    inputs = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt", return_dict=True,
    ).to(next(model.parameters()).device)
    out = model.generate(
        **inputs, max_new_tokens=max_new_tokens, do_sample=True,
        temperature=temperature, top_p=top_p,
        eos_token_id=[tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|eot_id|>")],
        pad_token_id=tokenizer.eos_token_id,
    )
    return tokenizer.decode(out[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True).strip()


def make_test_cases(seed=config.SEED, n=20):
    """Return the 20 fixed test cases (theme cycles, meter random, verses cycle 4/8/12)."""
    rng = random.Random(seed)
    return [{"id": i + 1,
             "theme": THEMES[i % len(THEMES)],
             "meter": rng.choice(METERS),
             "verses": VERSE_COUNTS[i % 3]} for i in range(n)]


def run_cases(test_cases, model, tokenizer):
    """Generate a poem for every test case and return a DataFrame of results."""
    rows = []
    for case in test_cases:
        prompt = build_prompt(case["theme"], case["meter"], case["verses"])
        poem = generate_poem(prompt, model, tokenizer)
        lines = [l for l in poem.split("\n") if l.strip()]
        rows.append({**case, "prompt": prompt, "poem": poem, "num_lines": len(lines),
                     "has_latin": bool(re.search(r"[A-Za-z]", poem))})
        print(f"Done {case['id']}/{len(test_cases)}")
    return pd.DataFrame(rows)


def story_max_tokens(words):
    """Token budget for a story: Llama 3 uses roughly 2.5 tokens per Arabic word."""
    return int(min(1600, max(500, words * 3)))


def generate_story(theme, style, words, model, tokenizer, temperature=config.TEMPERATURE):
    """Generate one short story; return (prompt, story text)."""
    prompt = build_story_prompt(theme, style, words)
    story = generate_poem(prompt, model, tokenizer, max_new_tokens=story_max_tokens(words),
                          temperature=temperature, system_prompt=STORY_SYSTEM_PROMPT)
    return prompt, story


def run_story_cases(cases, model, tokenizer):
    """Generate a story for every story case and return a DataFrame with the automatic checks."""
    rows = []
    for case in cases:
        prompt, story = generate_story(case["theme"], case["style"], case["target_words"], model, tokenizer)
        rows.append({**case, "prompt": prompt, "story": story, **story_stats(story, case["target_words"])})
        print(f"Story {case['id']}/{len(cases)}")
    return pd.DataFrame(rows)


def main():
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--theme", default=THEMES[0])
    ap.add_argument("--meter", default=METERS[0])
    ap.add_argument("--verses", type=int, default=4)
    ap.add_argument("--finetuned", action="store_true", help="use the LoRA adapter")
    ap.add_argument("--run-tests", action="store_true", help="generate the 20 test cases")
    ap.add_argument("--story", action="store_true", help="write one short story instead of a poem")
    ap.add_argument("--style", default="حديث", help="story style: كلاسيكي or حديث")
    ap.add_argument("--words", type=int, default=300, help="story length in words (150, 300, 500)")
    ap.add_argument("--run-story-tests", action="store_true", help="generate the 10 story test cases")
    args = ap.parse_args()

    random.seed(config.SEED)
    torch.manual_seed(config.SEED)
    model, tokenizer = load_base()
    if args.finetuned:
        model = attach_adapter(model)

    if args.run_story_tests:
        df = run_story_cases(make_story_cases(), model, tokenizer)
        os.makedirs(config.RESULTS_DIR, exist_ok=True)
        path = os.path.join(config.RESULTS_DIR, "stories_finetuned.csv" if args.finetuned else "stories_base.csv")
        df.to_csv(path, index=False, encoding="utf-8-sig")
        print("Saved", path)
    elif args.story:
        print(generate_story(args.theme, args.style, args.words, model, tokenizer)[1])
    elif args.run_tests:
        cases = make_test_cases()
        df = run_cases(cases, model, tokenizer)
        out_dir = config.RESULTS_DIR if args.finetuned else config.BASELINE_DIR
        os.makedirs(out_dir, exist_ok=True)
        name = "finetuned_poems.csv" if args.finetuned else "baseline_poems.csv"
        df.to_csv(os.path.join(out_dir, name), index=False, encoding="utf-8-sig")
        pd.DataFrame(cases).to_csv(os.path.join(out_dir, "test_cases.csv"), index=False, encoding="utf-8-sig")
        print("Saved", os.path.join(out_dir, name))
    else:
        print(generate_poem(build_prompt(args.theme, args.meter, args.verses), model, tokenizer))


if __name__ == "__main__":
    main()
