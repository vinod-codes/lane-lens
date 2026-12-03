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
