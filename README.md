# lane-lens — which lane does this job posting belong in?

A classifier that reads an Indian job posting (title + company + location) and says which lane it belongs in: Marketing, Software-IT, Support-IT, or Other.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![scikit-learn 1.9.1](https://img.shields.io/badge/scikit--learn-1.9.1-orange.svg)](https://scikit-learn.org/)

```text
$ python scripts/predict.py "Digital Marketing Executive" --company Practo --location Bengaluru
Predicted lane: Marketing  (confidence 99.6%)
```

## What it is

A fresher's job feed is a mixed pile of marketing roles, software roles, support roles and everything else, and sorting it by hand is slow. This model does the sorting. It is trained on a dataset nobody else has: my own real job hunt. Between November and December 2026 I applied to thousands of jobs as a fresher and kept every application in a tracker. In December 2026 I switched my whole hunt to marketing-only — which is when I realised a small classifier could do the sorting for me.

The data is 2,613 real postings I actually applied to — not scraped, not a tutorial dataset.

## How the labels work (please read this — honesty matters)

The lane labels do **not** come from a human reading each job description. They come from a written keyword rule applied to the role title, defined in `scripts/build_dataset.py`:

- **Marketing** — digital marketing, social media, SEO, content, influencer, performance marketing, brand, growth, email marketing, copywriter, community, creative, advertising, campaign…
- **Software-IT** — software engineer, developer, DevOps, data analyst/engineer/scientist, QA/tester, cloud, backend, frontend, full stack, AI/ML, SDE, programmer, Java, Python, system/network engineer, cyber security…
- **Support-IT** — support, service desk, technical support, helpdesk, desktop support, IT support… (checked first, so "Support Engineer" does not become Software-IT)
- **Other** — everything else that matched no keyword.

So the model **learns the wording patterns of the rule** — it does not discover some hidden truth about jobs. The 95% accuracy below is accuracy at reproducing the rule from title wording (see Limits).

## Quick start

```bash
pip install -r requirements.txt
python scripts/train.py           # trains and evaluates, saves model.joblib
python scripts/predict.py "Digital Marketing Executive" --company Practo --location Bengaluru
```

Run `python scripts/predict.py --interactive` to keep typing titles until you type `quit`. Python 3.12; dependencies are pinned in `requirements.txt`. The trained `model.joblib` is not committed to git — `scripts/train.py` regenerates it from the committed `data/job_lanes.csv`. Rebuilding the dataset itself (`scripts/build_dataset.py`) needs the raw tracker export, which stays local and uncommitted; on a fresh clone it explains that and exits cleanly.

## Features

| Feature | What it does |
|---|---|
| Keyword lane rule | Transparent labelling in `build_dataset.py` — Support-IT checked before Software-IT, so "Support Engineer" is not mislabelled |
| TF-IDF on title + company + location | Words and word pairs that appear in many postings count less; rare distinctive words count more |
| Logistic regression, balanced classes | Stops the small Support-IT class (104 rows) from being ignored |
| Rebuildable dataset | `build_dataset.py` turns the raw tracker export into the labelled CSV, deduplicated |
| Ranked probabilities | `predict.py` shows every lane's score, not just the winner, so a close call is visible |
| CLI + interactive mode | One title from the command line, or a typing loop |

## Example output

Real predictions from the trained model (verified by running it):

| Title | Predicted lane | Confidence |
|---|---|---|
| Digital Marketing Executive (Practo, Bengaluru) | Marketing | 99.6% |
| Junior DevOps Engineer | Software-IT | 96.9% |
| Customer Support Associate | Support-IT | 95.6% |
| Influencer Marketing Manager | Marketing | 95.0% |
| Workday Integration Consultant | Other | 74.4% |
| Product Manager | Other | 43.9% (Marketing close behind at 37.8%) |

## Results (measured, 14 Dec 2026)

Stratified 80/20 train/test split (`random_state=42`): 2,090 train rows, 523 test rows.

**Overall accuracy on the held-out test set: 0.9484 (94.8%).** Remember what that means: ~95% at reproducing the keyword rule, not at judging real jobs.

| Lane | Precision | Recall | F1 | Test rows |
|---|---|---|---|---|
| Marketing | 0.981 | 0.969 | 0.975 | 162 |
| Software-IT | 0.960 | 0.957 | 0.958 | 253 |
| Support-IT | 1.000 | 1.000 | 1.000 | 21 |
| Other | 0.844 | 0.874 | 0.859 | 87 |
| Macro avg | 0.947 | 0.950 | 0.948 | 523 |

Confusion matrix (rows = true lane, columns = predicted; order Marketing, Software-IT, Support-IT, Other):

```text
[[157   2   0   3]
 [  0 242   0  11]
 [  0   0  21   0]
 [  3   8   0  76]]
```

11 real Software-IT postings were called "Other", and 8 real "Other" postings were called Software-IT — the boundary between those two is the weakest. Support-IT was perfect on the test set, but that is only 21 rows, so do not over-trust it.

## Data

`data/job_lanes.csv` — 2,613 rows: `title, company, location, lane`. Source: my Google Sheets job-application tracker, tab "Applications" (3,476 rows read in December 2026). 659 were blank rows, 202 were exact duplicate postings, and 2 mentor/coaching titles are excluded by policy, leaving 2,613 unique postings. **Privacy:** only company, role title, location, platform and date were used. No emails, phone numbers or personal data. The raw tracker export (`data/raw_chunks/`, JSON fetched via the Sheets API) stays local and is gitignored — only the derived CSV above is committed.

| Lane | Rows |
|---|---|
| Software-IT | 1,264 |
| Marketing | 808 |
| Other | 437 |
| Support-IT | 104 |

## Tech stack

| Layer | Technology | Why |
|---|---|---|
| Features | TF-IDF (1–2 grams) | Job titles are short with a small repeated vocabulary |
| Model | Logistic regression | Explainable, CPU-only, enough for this task |
| Data | pandas | Cleaning and dedup of the tracker export |

## Project structure

```text
lane-lens/
├── scripts/
│   ├── build_dataset.py   # keyword rule, reads raw_chunks, writes job_lanes.csv
│   ├── train.py           # TF-IDF + logistic regression, 80/20 split, evaluation
│   └── predict.py         # CLI / interactive prediction with ranked probabilities
├── data/
│   └── job_lanes.csv      # 2,613 labelled postings (raw export stays local, gitignored)
└── README.md
```

`model.joblib` is not committed — it is regenerated by `scripts/train.py`.

## Testing

There are no automated tests in this repo. Results are verified by re-running `scripts/train.py`, which prints the accuracy, the per-class report and the confusion matrix — the numbers in this README come from that run.

## Limits

- **The labels come from a keyword rule, not from human judgement.** If the rule mislabels a title, the model learns the mistake. "Open Source Community & Developer Advocate" is labelled Marketing by the rule (because of "community") even though it is really a developer role.
- **Titles are short text.** The model sees the title, company and location only — never the job description. Two roles with the same title but very different actual work look identical to it.
- **New role titles may confuse it.** Titles and buzzwords change fast. A title with words the model never saw gets a low-confidence guess.
- **The data is one person's hunt.** Biased toward what I applied to in Nov–Dec 2026 — mostly fresher roles, mostly Bengaluru, mostly from Naukri and Wellfound. Not a picture of the whole Indian job market.
- **Support-IT rests on 21 test rows.** The perfect 1.000 score should be read as "good on a tiny sample", not "perfect in general".
- Runs locally only; not deployed anywhere.

## What I learned

- **A simple model can be enough.** TF-IDF plus logistic regression — the most basic text-classification setup — got 95% on this task, because job titles are short and use a small, repeated vocabulary. I did not need a neural network.
- **The label rule is the real model.** The classifier can only be as good as the keyword rule that made the labels. Most of my time went into the rule (which keywords, which order to check them in), not the machine learning.
- **Order matters in rules.** "Support Engineer" contains the word "engineer", so Support-IT has to be checked before Software-IT, or every support role gets mislabelled.
- **Class imbalance is real.** Support-IT had only 104 rows against 1,265 Software-IT rows. Without `class_weight="balanced"` the model would have happily ignored the small class.
- **"Other" is the hard class.** It is not a real category, it is "everything the rule did not catch". Its precision (0.849) is the lowest, and that is expected.
- **Short text is both easy and fragile.** Titles are 2–6 words, so there is little to get confused by — but one unseen word can flip a prediction.

## Contributing

Personal learning project by Vinod Guruswamy. Issues and suggestions are welcome.

## License

MIT — see [LICENSE](LICENSE). Built 3 Dec 2026.
