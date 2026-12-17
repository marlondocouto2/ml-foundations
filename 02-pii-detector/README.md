# 02 · PII detector

A step-by-step project for the [Hugging Face LLM Course](https://huggingface.co/learn/llm-course).
The question: **can a model spot personal data (PII) in a message before it's logged, shared or sent
to an AI tool?**

Missing PII is the costly mistake (it leaks), so every model is tuned to catch **99% of sentences
with PII** and is judged on how many **false alarms** it raises on clean sentences to get there.

Data: [ai4privacy/pii-masking-200k](https://huggingface.co/datasets/ai4privacy/pii-masking-200k),
public and synthetic, English only for now (43,501 messages, 56 PII types).

## Stage 1 · Simple baselines

**The data catch.** Every message in the dataset contains PII, so a model trained on whole
messages would learn to always say "yes". Splitting messages into sentences gives natural clean
examples in the same writing style (about 18% of sentences), so the model can't cheat by spotting
a different source. Whole messages go to train (70%), validation (15%) or test (15%), so no test
sentence has neighbours the model has seen.

| Model | PII caught | False alarms on clean sentences |
|---|---|---|
| Flag everything | 100% | 100% |
| Regex rules | 61.0% | 0.2% |
| TF-IDF, words + logistic regression | 99.0% | 56.2% |
| **TF-IDF, characters + logistic regression** | **99.1%** | **11.5%** |

Test set: 14,184 sentences from 6,631 messages. The threshold for each TF-IDF model is chosen on
the validation set to catch 99% of PII, then frozen for the test set.

**What it shows**

- **Rules are precise but blind to anything that is just a word.** They catch 98% of online and
  device data (IPs, user agents) and 97% of contact details, but only 29% of job details and 27% of
  personal traits: a name, city or job title has no fixed shape.
- **Word features need a lot of false alarms to reach 99%.** They know the words *around* PII
  ("Dear", "password") but not the PII itself, so they flag every sentence that sounds like one.
- **Character features learn the shape of values.** Chunks like `@gm`, `0x1f` or `-55` let the
  model recognise emails, keys and numbers it has never seen, which cuts false alarms by 5×.
- **What still slips through:** currency names ("Bhutanese Ngultrum"), job areas that look like
  ordinary words ("Program"), and a password used like a noun ("modifying your 0pCLOYf0mLfv").
- **The labels aren't perfect either.** Some "clean" sentences contain an email or a time the
  dataset didn't mark, so part of every model's false alarms are really label gaps.

Next (course chapter 3): fine-tune a small transformer on the same split and see if it beats
11.5% false alarms at 99% recall.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q
python scripts/run_baselines.py      # downloads the dataset once (cached), about 20 seconds after that
```

`reports/results.json` has every number, by PII family and type; `reports/examples.json` has
missed sentences and false alarms for each model.
