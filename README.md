# SQLoRA: does LoRA fine-tuning beat prompting and retrieval for text-to-SQL?

![Python](https://img.shields.io/badge/Python-3.13-blue) ![QLoRA](https://img.shields.io/badge/QLoRA-PEFT%20%2B%20TRL-orange) ![Spider dev](https://img.shields.io/badge/Spider%20dev-74.6%25%20exec%20acc-brightgreen) ![License: MIT](https://img.shields.io/badge/License-MIT-lightgrey)

I fine-tuned a small open model (Qwen2.5-1.5B-Instruct) with 4-bit QLoRA on Spider and tested it on databases it never saw in training.

**Result: execution accuracy on the full Spider dev set (1,034 questions) rose from 45.2% to 74.6%** (95% CI 71.8–77.1%, McNemar p ≈ 4×10⁻⁶³).

![Ablation results](results/ablation.png)

## What each change was worth

All runs use the same 200 dev questions (20 databases, none in training). Accuracy ignores row and column order. Strict scores are in [`results/results.md`](results/results.md).

| Setup | Accuracy | vs base (fixed / broke) |
|---|---|---|
| Base model, plain schema prompt | 45.5% | |
| Base + rich prompt (foreign keys + 2 sample rows per table) | 46.5% | +18 / −16, p = 0.9 |
| Base + schema retrieval (top-4 tables by BM25 + join partners) | 42.5% | +1 / −7 |
| **LoRA v1** (plain prompt, r = 16, 1 epoch) | 65.5% | +50 / −10, p = 2×10⁻⁷ |
| LoRA v1 + self-consistency (vote over 5 candidates) | 70.0% | +57 / −8 |
| **LoRA v2** (trained on rich prompt, r = 32, 1 epoch) | 69.5% | +53 / −5 |
| LoRA v2 + self-correction (one retry with the SQLite error) | 73.0% | +58 / −3 |
| **LoRA v2 + self-consistency** | **74.0%** | +59 / −2, p = 2×10⁻¹⁵ |
| **Same, full dev set (1,034)** | **74.6%** | +340 / −36 vs base 45.2% |

## What I learned

1. **Fine-tuning mattered far more than prompting.** The base model could not use richer schema context (+1 point). Once trained on that format, it could (+4 over LoRA v1).
2. **Schema retrieval hurt on Spider** (−1.5 to −3 points for every model). Spider schemas are small enough to fit whole, so dropping tables mostly removes ones the query needs. In my [DataLens](https://github.com/VishwasPrabhakara/datalens) project, on a 208-table schema, the full schema also beat retrieval (84.4% vs 74.0% for the top 5 tables), so retrieval has to earn its place by measurement.
3. **Inference tricks stack on top of fine-tuning.** Self-correction and self-consistency added up to +4.5 points with no extra training.
4. **Caveat:** LoRA v2 changed both the prompt and the rank, so its +4 cannot be split between them.

## Method

- **Model:** Qwen2.5-1.5B-Instruct, NF4 4-bit (bitsandbytes), fp16 compute, one T4 GPU on Kaggle.
- **Training:** 7,000 Spider train examples, prompt-completion format (loss only on the SQL), LoRA on all attention and MLP projections, lr 2e-4 cosine, effective batch 16, 1 epoch (v1 ~1.7 h, v2 ~3.3 h). Hugging Face PEFT + TRL `SFTTrainer`.
- **Scoring:** execution accuracy. Run predicted and gold SQL on the real SQLite database (read-only, 5 s timeout) and compare results as multisets.
- **Checks:** no eval database appears in training, and only 1 of 200 eval questions matches a training question. Wilson 95% confidence intervals, and McNemar's test on paired predictions.
- **Tracking:** MLflow (SQLite backend). Every prediction is saved in [`results/preds/`](results/preds/).

## Error analysis (LoRA v1, 200 questions)

The largest failure group was a **wrong column** (28 of 70 failures in notebook 01), followed by **runs but returns wrong values** (20). Some "wrong values" are genuine Spider label quirks, such as a gold query comparing `Population = "80000"` as a string, or a lower-case literal where the model kept the original casing. Training v2 on a prompt with foreign keys and sample rows targeted the wrong-column errors and cut broken answers from 10 to 5.

## Repository layout

```
sqlora/
├── notebooks/
│   ├── 01_baseline_and_first_qlora.ipynb   # baseline, QLoRA v1, leakage check, CIs, error analysis (with outputs)
│   └── 02_ablations_and_lora_v2.ipynb      # prompts, retrieval, LoRA v2, self-correction, self-consistency, full dev (with outputs)
├── results/
│   ├── results.md / results.json           # every number in this README
│   ├── ablation.png
│   └── preds/*.jsonl                       # every prediction: question, gold SQL, predicted SQL, correct?
├── requirements.txt
└── LICENSE
```

The numbers in this README come from the notebook 02 run. It reloads the LoRA v1 adapter trained in notebook 01 (whose own output shows 65.0% strict and 67.0% ignoring column order on the same 200 questions; generation batching changes a few answers).

## Reproduce

1. Import a notebook into [Kaggle](https://www.kaggle.com/), then set **Accelerator: GPU T4 x2** (one is used) and **Internet: On**.
2. **Run All**, or use **Save Version → Save & Run All** to run it in the background. The Spider databases download automatically and are verified by SHA-256.
3. Notebook 02 takes about 4–5 h with the v1 adapter attached as input (**Add Input → your notebook 01 output**), or about 7 h if it has to retrain v1.

The adapters are not stored here because of their size.

## Limitations

- One base model and one seed, with each LoRA trained for a single epoch.
- Spider dev only. BIRD and Spider 2.0 are harder and more realistic.
- The scorer that ignores column order sorts the values inside each row. In rare cases it could accept an answer with values swapped between columns, so strict scores are reported alongside.

## License

MIT. Spider is by Yu et al. (2018) and is used under its own license.
