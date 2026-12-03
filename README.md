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

The data is 2,615 real postings I actually applied to — not scraped, not a tutorial dataset.

## How the labels work (please read this — honesty matters)

The lane labels do **not** come from a human reading each job description. They come from a written keyword rule applied to the role title, defined in `scripts/build_dataset.py`:

- **Marketing** — digital marketing, social media, SEO, content, influencer, performance marketing, brand, growth, email marketing, copywriter, community, creative, advertising, campaign…
- **Software-IT** — software engineer, developer, DevOps, data analyst/engineer/scientist, QA/tester, cloud, backend, frontend, full stack, AI/ML, SDE, programmer, Java, Python, system/network engineer, cyber security…
- **Support-IT** — support, service desk, technical support, helpdesk, desktop support, IT support… (checked first, so "Support Engineer" does not become Software-IT)
- **Other** — everything else that matched no keyword.

So the model **learns the wording patterns of the rule** — it does not discover some hidden truth about jobs. The 95% accuracy below is accuracy at reproducing the rule from title wording (see Limits).

## Quick start

```bash
python scripts/build_dataset.py   # rebuilds data/job_lanes.csv from the raw export
python scripts/train.py           # trains and evaluates, saves model.joblib
python scripts/predict.py "Digital Marketing Executive" --company Practo --location Bengaluru
```

Run `python scripts/predict.py --interactive` to keep typing titles until you type `quit`. Python 3.12 with scikit-learn 1.9.1, pandas, numpy. No extra packages needed.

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
| Junior DevOps Engineer | Software-IT | 97.0% |
| Customer Support Associate | Support-IT | 95.6% |
| Influencer Marketing Manager | Marketing | 95.0% |
| Workday Integration Consultant | Other | 74.4% |
| Product Manager | Other | 43.9% (Marketing close behind at 37.8%) |

## Results (measured, 3 Dec 2026)

Stratified 80/20 train/test split (`random_state=42`): 2,092 train rows, 523 test rows.

**Overall accuracy on the held-out test set: 0.9522 (95.2%).** Remember what that means: 95% at reproducing the keyword rule, not at judging real jobs.

| Lane | Precision | Recall | F1 | Test rows |
|---|---|---|---|---|
| Marketing | 0.987 | 0.963 | 0.975 | 161 |
| Software-IT | 0.964 | 0.960 | 0.962 | 253 |
| Support-IT | 1.000 | 1.000 | 1.000 | 21 |
| Other | 0.849 | 0.898 | 0.873 | 88 |
| Macro avg | 0.950 | 0.955 | 0.953 | 523 |

Confusion matrix (rows = true lane, columns = predicted; order Marketing, Software-IT, Support-IT, Other):

```text
[[155   2   0   4]
 [  0 243   0  10]
 [  0   0  21   0]
 [  2   7   0  79]]
```

10 real Software-IT postings were called "Other", and 7 real "Other" postings were called Software-IT — the boundary between those two is the weakest. Support-IT was perfect on the test set, but that is only 21 rows, so do not over-trust it.

## Data

`data/job_lanes.csv` — 2,615 rows: `title, company, location, lane`. Source: my Google Sheets job-application tracker, tab "Applications" (3,476 rows read in December 2026). 659 were blank rows, 202 were exact duplicate postings, leaving 2,615 unique postings. **Privacy:** only company, role title, location, platform and date were used. No emails, phone numbers or personal data. The raw tracker export is kept in `data/raw_chunks/` (JSON, fetched via the Sheets API).

| Lane | Rows |
|---|---|
| Software-IT | 1,265 |
| Marketing | 807 |
| Other | 439 |
| Support-IT | 104 |
