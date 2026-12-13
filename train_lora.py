"""QLoRA fine-tuning of Llama 3 8B Instruct (script version of notebooks/03_training.ipynb).

The base weights stay frozen in 4 bits; only rank-16 LoRA adapters on the
attention and feed-forward projections are trained (about 41.9M parameters).
The loss is computed on the poem only, not on the instruction.

Usage:
    python src/train_lora.py [--train-size 500] [--epochs 1] [--max-len 256]
"""

import argparse
import glob
import os

import numpy as np
from datasets import load_from_disk
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import DataCollatorForSeq2Seq, Trainer, TrainingArguments

import config
from generate import load_base


def tokenize_example(ex, tokenizer):
    """Tokenize one chat example and mask the prompt tokens with -100."""
    msgs = ex["messages"]
    prompt = tokenizer.apply_chat_template(msgs[:2], add_generation_prompt=True, tokenize=False)
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    answer_ids = tokenizer(msgs[2]["content"] + "<|eot_id|>", add_special_tokens=False)["input_ids"]
    ids = prompt_ids + answer_ids
    return {"input_ids": ids, "attention_mask": [1] * len(ids),
            "labels": [-100] * len(prompt_ids) + answer_ids}


def prepare(ds, tokenizer, max_len):
    """Tokenize a split and drop examples longer than max_len tokens."""
    ds = ds.map(lambda ex: tokenize_example(ex, tokenizer), remove_columns=ds.column_names)
    lens = np.array([len(x) for x in ds["input_ids"]])
    print("token length: mean", int(lens.mean()), "| 95%:", int(np.percentile(lens, 95)), "| max:", int(lens.max()))
    ds = ds.filter(lambda x: len(x["input_ids"]) <= max_len)
    print("kept", len(ds), "examples")
    return ds


def main():
    """Load data and model, add LoRA, train and save the adapter."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-size", type=int, default=500)
    ap.add_argument("--val-size", type=int, default=100)
    ap.add_argument("--epochs", type=float, default=1)
    ap.add_argument("--max-len", type=int, default=256)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    args = ap.parse_args()

    dd = load_from_disk(config.DATASET_DIR)
    base, tokenizer = load_base()

    model = prepare_model_for_kbit_training(
        base, use_gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    ))
    model.config.use_cache = False
    model.print_trainable_parameters()

    train_raw = dd["train"].select(range(min(args.train_size, len(dd["train"]))))
    val_raw = dd["validation"].select(range(min(args.val_size, len(dd["validation"]))))
    train_ds = prepare(train_raw, tokenizer, args.max_len)
    val_ds = prepare(val_raw, tokenizer, args.max_len)

    targs = TrainingArguments(
        output_dir=config.CKPT_DIR,
        per_device_train_batch_size=args.batch, gradient_accumulation_steps=args.accum,
        num_train_epochs=args.epochs, learning_rate=args.lr,
        lr_scheduler_type="cosine", warmup_steps=10, fp16=True,
        logging_steps=5, eval_strategy="steps", eval_steps=50,
        save_steps=50, save_total_limit=2, optim="paged_adamw_8bit",
        remove_unused_columns=False, report_to="none", seed=config.SEED,
    )
    trainer = Trainer(
        model=model, args=targs, train_dataset=train_ds, eval_dataset=val_ds,
        data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True, label_pad_token_id=-100, pad_to_multiple_of=8),
    )
    resume = bool(glob.glob(os.path.join(config.CKPT_DIR, "checkpoint-*")))
    trainer.train(resume_from_checkpoint=True if resume else None)
    print("Final validation:", trainer.evaluate())

    model.save_pretrained(config.ADAPTER_DIR)
    tokenizer.save_pretrained(config.ADAPTER_DIR)
    print("Adapter saved to", config.ADAPTER_DIR)


if __name__ == "__main__":
    main()
