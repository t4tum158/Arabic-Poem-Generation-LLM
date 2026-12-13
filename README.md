# Arabic Poem Generation with Llama 3 and LoRA (Project 9)

**Module:** Generative AI, Ferhat Abbas University Sétif 1, 2026–2027
**Group 2:** Laib Nour el Houda, Sadki Asma
**Supervisor:** Prof. A. Moussaoui

A system that writes Arabic poems from a requested **theme**, **meter (بحر)** and **number of verses (4, 8 or 12)**.
We compare two baselines with a fine-tuned model:

- **B1, prompted base model:** `unsloth/llama-3-8b-Instruct-bnb-4bit` with the same prompt, no training;
- **B2, corpus retrieval:** no language model; real verses of the requested meter and theme, with one
  rhyme letter, taken from the APCD2 corpus (`src/baseline_retrieval.py`);
- **Fine-tuned:** the same Llama 3 model after QLoRA fine-tuning on poems from the Ashaar dataset.

The Gradio app serves the base and the fine-tuned model side by side.

**Story mode.** The brief allows Arabic poems *or* short stories. Poems are the main task; the project also
writes short Arabic stories (theme, classical or modern style, about 150 / 300 / 500 words) with the base
model, from a second prompt template, in a second tab of the app and in `notebooks/05_story_generation.ipynb`.

| Story checks (10 fixed cases, notebook 05 run on a Colab T4) | Base model | Poem-trained LoRA |
|---|---|---|
| Length within ±35% of the requested words | 50% | 10% |
| Mean words (requested 150 / 300 / 500) | 157.7 | 149.4 |
| Mean ratio to the requested length | 0.59 | 0.58 |
| Title on the first line | 100% | 60% |
| Mean number of paragraphs | 5.5 | 9.7 |
| Stories containing Latin letters | 60% | 0% |

Stories were not rated by humans. Both models write shorter than asked; the base model sometimes slips
English or other foreign-script words into Arabic sentences, and the poem-trained adapter breaks the text into
many short lines. Raw numbers: `results/stories_summary.csv`; two stories are in `demo/sample_stories.json`.

## Results in one table

| Metric (same 20 test prompts) | B2 retrieval | B1 base model | Fine-tuned (LoRA) |
|---|---|---|---|
| Requested verse count respected* | 100% (20/20) | 45% (9/20) | 80% (16/20) |
| Mean number of lines | 7.8 | 15.6 | 7.6 |
| Quality, 1–5 (blind, 10 poems) | not rated | **1.8** | 1.1 |
| Theme relevance, 1–5 | not rated | **3.1** | 2.2 |
| Grammar, 1–5 | not rated | **1.9** | 1.2 |
| Rhyme success | 100%† | 0% | 10% |
| Meter success | 100%† | 0% | 0% |
| Writes new text | no | yes | yes |

\* A poem counts as correct when its number of non-empty lines equals the requested verses or twice that (one hemistich per line), as in notebook 04.
† By construction (corpus meter labels, automatic rhyme-letter check), not from the human raters. B2 is a
reference for the form only: its verses come from different poems, so the text is not a coherent poem.

Training: 245 train / 48 validation examples, 1 epoch (31 steps), final train loss 3.8162, validation loss 3.7700.

## Project layout

```
03_CODE/
├── README.md
├── requirements.txt
├── results/retrieval_baseline_poems.csv   # B2 output for the 20 test prompts
├── results/stories_summary.csv         # automatic story checks (notebook 05)
├── demo/sample_outputs.json   # recorded poems for app.py --demo (no GPU)
├── demo/sample_stories.json   # recorded stories for the story tab in --demo
├── notebooks/                 # the notebooks we actually ran on Google Colab (T4 GPU)
│   ├── 01_data.ipynb          # Ashaar → cleaning → themes → train/validation dataset
│   ├── 02_baseline.ipynb      # 20 fixed test prompts with the base model
│   ├── 03_training.ipynb      # QLoRA fine-tuning, saves lora_adapter/
│   ├── 04_generate_eval_app.ipynb  # fine-tuned generation, evaluation, blind sheet, Gradio
│   └── 05_story_generation.ipynb   # 10 short stories, automatic checks, blind story sheet
└── src/                       # the same pipeline as plain Python scripts
    ├── config.py              # paths, model id, seed, generation settings
    ├── prompts.py             # system prompt + prompt template (shared everywhere)
    ├── data_prep.py           # = notebook 01
    ├── generate.py            # = notebook 02, also for the fine-tuned model
    ├── train_lora.py          # = notebook 03
    ├── baseline_retrieval.py  # second baseline B2 (CPU only, no model)
    ├── stories.py             # story test cases and automatic checks (length, title, paragraphs)
    ├── evaluate.py            # = evaluation part of notebook 04
    └── app.py                 # Gradio interface: poem tab (base vs. fine-tuned) and story tab
```

## Installation

A CUDA GPU with at least 15 GB of memory is required for generation and training (we used a free Google Colab T4).
The Gradio app also runs without a GPU in demo mode (`python src/app.py --demo`).

requirements.txt pins the versions that `pip install -U` installed in our Colab notebooks on 12 December 2026.

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

All outputs go to `outputs/` by default. To use another folder (for example Google Drive on Colab):

```bash
export ARABIC_POETRY_ROOT=/content/drive/MyDrive/arabic_poetry
```

## How to run

```bash
cd src
python data_prep.py                       # 1. build data/final_poems.csv and the train/validation dataset
python generate.py --run-tests            # 2. baseline poems for the 20 test cases
python train_lora.py                      # 3. QLoRA fine-tuning (~3 min on a T4) -> lora_adapter/
python generate.py --run-tests --finetuned   # 4. fine-tuned poems for the same 20 cases
python baseline_retrieval.py --corpus APCD_plus_porse_all.csv --metrics   # 4b. second baseline (CPU, ~1 min)
python evaluate.py adherence              # 5a. automatic verse-count check (B1, B2, fine-tuned)
python evaluate.py make-sheet            # 5b. blind sheet (odd ids, seed 7) + hidden key
python evaluate.py score                  # 5c. after the raters fill the sheet
python generate.py --run-story-tests      # 5d. story mode: 10 short stories -> results/stories_base.csv
python stories.py --csv ../outputs/results/stories_base.csv   #     automatic story checks
python app.py --share                     # 6. Gradio app on a GPU (public link)
python app.py --demo                      #    or: no GPU, replays the recorded outputs
```

Single poem or story from the command line:

```bash
python generate.py --theme "الحكمة" --meter "الطويل" --verses 4 --finetuned
python generate.py --story --theme "الوطن" --style "حديث" --words 300
```

To use our trained adapter without retraining, download the `lora_adapter/` folder (see
`05_DATASETS/dataset_links.md`) and point to it:

```bash
export ARABIC_POETRY_ADAPTER=/path/to/lora_adapter
python app.py
```

## Key settings

| Setting | Value |
|---|---|
| Base model | `unsloth/llama-3-8b-Instruct-bnb-4bit` (NF4, double quantization, fp16 compute) |
| LoRA | r = 16, alpha = 32, dropout = 0.05, q/k/v/o/gate/up/down projections (41.9M params, 0.52%) |
| Training | lr 2e-4 cosine, 10 warm-up steps, batch 1 × grad. accumulation 8, max length 256 tokens, paged AdamW 8-bit |
| Loss | on the poem tokens only (prompt tokens masked with -100) |
| Generation | temperature 0.8, top-p 0.9, max 600 new tokens, seed 42 |

## Dependencies

See `requirements.txt`: PyTorch, Transformers, PEFT, bitsandbytes, Accelerate, Datasets, pandas, Gradio.

## Dataset

Ashaar (`arbml/Ashaar_dataset` on Hugging Face) for training and testing, and APCD2
(`APCD_plus_porse_all.zip` from github.com/Gheith-Abandah/classify-arabic-poetry) for the retrieval
baseline. Only the small B2 result file is stored here; the scripts download or read the data.
See `05_DATASETS/dataset_links.md`.
