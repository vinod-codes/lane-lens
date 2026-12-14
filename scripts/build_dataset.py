"""
Build the derived dataset for lane-lens from Vinod's job-application tracker.

Source: Google Sheet (tracker), tab "Applications", columns A:F
(Date, Company, Role, Location, Platform, Job link).

Privacy: only company, role title, location, platform and date are used.
No emails, phone numbers or other personal data are copied anywhere.
The output file keeps only title, company, location and the lane label.

Labelling rule (keyword rule on the role title — documented honestly):
  Marketing   = digital marketing, social media, SEO, content, influencer,
                performance marketing, brand, growth marketing, email marketing
  Software-IT = software engineer, developer, DevOps, data analyst/engineer,
                QA/tester, cloud, backend, frontend, full stack, AI/ML,
                data scientist, SDE, programmer
  Support-IT  = support, service desk, technical support, helpdesk, desktop support
  Other       = everything else (no keyword matched)

The labels come from this title rule, not from a human reading each posting.
The model is evaluated on held-out titles: it learns wording patterns,
it does not discover hidden truth. See README.md for the honest limits.
"""

import json
import re
import pandas as pd
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE.parent / "data"
RAW_DIR = DATA_DIR / "raw_chunks"
OUT_PATH = DATA_DIR / "job_lanes.csv"

# Keyword lists for the title rule. Order matters: check Support-IT before
# Software-IT? No — "support engineer" contains "engineer", so Support-IT
# is checked first. Marketing is checked before Software-IT too, because
# e.g. "Performance Marketing Manager" should not fall into "Other" and
# "Content Developer" style titles are rare enough to accept the miss.
MARKETING = [
    "digital marketing", "social media", "seo", "content", "influencer",
    "performance marketing", "brand", "growth marketing", "email marketing",
    "marketing", "copywriter", "copy writer", "content writer",
    "social media manager", "community", "creative", "graphic design",
    "video editor", "content creator", "public relations", "pr executive",
    "advertising", "campaign", "growth hacker", "growth",
]
SUPPORT_IT = [
    "support", "service desk", "technical support", "helpdesk", "help desk",
    "desktop support", "customer support", "it support", "tech support",
]
SOFTWARE_IT = [
    "software engineer", "software developer", "developer", "devops",
    "data analyst", "data engineer", "data scientist", "qa", "tester",
    "testing", "cloud", "backend", "back end", "frontend", "front end",
    "full stack", "fullstack", "ai", "machine learning", "ml engineer",
    "sde", "programmer", "software", "web developer", "android", "ios",
    "java", "python", "node", "react", "angular", "sql", "database",
    "system engineer", "systems engineer", "network engineer",
    "cyber security", "security engineer", "site reliability",
    "sre", "platform engineer", "automation", "embedded",
]


def label_title(title: str) -> str:
    """Return the lane for a role title using the keyword rule above."""
    t = " " + re.sub(r"[^a-z0-9]+", " ", title.lower()).strip() + " "

    def matches(words):
        return any(f" {w} " in t for w in words)

    if matches(SUPPORT_IT):
        return "Support-IT"
    if matches(MARKETING):
        return "Marketing"
    if matches(SOFTWARE_IT):
        return "Software-IT"
    return "Other"


def main():
    chunks = sorted(RAW_DIR.glob("chunk_*.json"))
    if not chunks:
        # Fresh clone: the raw tracker exports are private working
        # files and are not committed. The derived dataset
        # (data/job_lanes.csv) IS committed, so training works
        # without this step; rebuilding needs a fresh export of the
        # tracker sheet saved as data/raw_chunks/chunk_*.json.
        print(f"No raw chunks found in {RAW_DIR}.")
        print("Nothing to rebuild — data/job_lanes.csv is committed and")
        print("scripts/train.py works from it directly. To rebuild the")
        print("dataset, export the tracker sheet (Applications tab,")
        print("columns A:F) as JSON chunks into data/raw_chunks/ first.")
        return

    frames = []
    for chunk in chunks:
        payload = json.loads(chunk.read_text())
        rows = payload.get("values", [])
        # Rows are ragged (a missing job link shortens the row) — pad to 6 cols.
        rows = [list(r) + [""] * (6 - len(r)) for r in rows]
        df = pd.DataFrame(
            rows,
            columns=["date", "company", "role", "location", "platform", "job_link"],
        ).astype(str)
        frames.append(df)
    raw = pd.concat(frames, ignore_index=True)
    print(f"Raw rows read from chunks: {len(raw)}")

    # Clean: drop rows with no role title, drop exact duplicate postings.
    raw = raw[raw["role"].str.strip() != ""]
    raw = raw[raw["role"] != "nan"].copy()
    raw["role"] = raw["role"].str.strip()
    raw["company"] = raw["company"].str.strip()
    raw["location"] = raw["location"].str.strip()
    before = len(raw)
    raw = raw.drop_duplicates(subset=["company", "role", "location"])
    print(f"Dropped {before - len(raw)} exact duplicate (company, role, location) rows")

    # Mentor/coaching titles are excluded from the dataset by policy:
    # they describe teaching roles, not the job lanes this tool sorts.
    before = len(raw)
    raw = raw[~raw["role"].str.contains(r"\bmentor\b", case=False, regex=True)]
    print(f"Dropped {before - len(raw)} mentor/coaching titles (excluded by policy)")

    raw["lane"] = raw["role"].apply(label_title)

    out = raw[["role", "company", "location", "lane"]].rename(
        columns={"role": "title"}
    )
    out.to_csv(OUT_PATH, index=False)
    print(f"Wrote {len(out)} rows to {OUT_PATH}")
    print("\nLane counts:")
    print(out["lane"].value_counts().to_string())
    print("\nSample per lane:")
    for lane in ["Marketing", "Software-IT", "Support-IT", "Other"]:
        sample = out[out["lane"] == lane]["title"].head(5).tolist()
        print(f"  {lane}: {sample}")


if __name__ == "__main__":
    main()
