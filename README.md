# ResumeRanker

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Dependencies](https://img.shields.io/badge/dependencies-none-brightgreen)
![Tests](https://img.shields.io/badge/tests-6%20passing-brightgreen)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

Resume-to-job matching: TF-IDF cosine similarity plus an explicit skill-gap
report, ranking multiple job descriptions against one resume.
Built by [Shreyash Bhatt](https://github.com/shreyashbhatt4644-sketch).

## Problem

Job seekers apply blindly and recruiters skim. A transparent matcher should
rank roles by fit *and* say exactly which required skills are present and
which are missing — not just emit an unexplained score.

## How it works

```
resume + job descriptions
  -> TF-IDF vectors (sparse dicts, log-TF, smoothed IDF, L2-normalised)
  -> cosine similarity per job
  -> skill extraction against a 42-skill list (word-boundary matching,
     so "java" does not match inside "javascript")
  -> combined score = 0.6 * cosine + 0.4 * skill-match fraction
  -> ranked list with matched skills and missing-skill gaps
```

## Features

- TF-IDF + cosine implemented from scratch (no ML libraries)
- Skill extraction/gap report per job (matched vs missing)
- Ranks any number of jobs; CLI accepts your own resume file
- Small web UI with a ranking table and `/api/rank` JSON endpoint

## Run it

```bash
python3 app.py rank                    # sample resume vs 5 sample jobs
python3 app.py rank my_resume.txt      # your own resume vs sample jobs
python3 app.py skills "Python SQL React"
python3 app.py                         # web UI at http://localhost:8005
```

## Sample output (actual run)

Synthetic sample resume (24 skills extracted) vs 5 synthetic jobs:

```
1. Software Developer        combined 0.6113, cosine 0.3522, skills 100.0%, gaps: none
2. Data Analyst              combined 0.4994, cosine 0.3137, skills 77.8%,  gaps: power bi, tableau
3. Frontend Developer        combined 0.4372, cosine 0.1573, skills 85.7%,  gaps: typescript
4. Machine Learning Engineer combined 0.3844, cosine 0.1960, skills 66.7%,  gaps: aws, docker, fastapi
5. Data Engineer             combined 0.3344, cosine 0.1866, skills 55.6%,  gaps: aws, ci/cd, data engineering, docker
```

Full captured output: [`docs/output-example.txt`](docs/output-example.txt).
The sample resume and jobs are synthetic and labelled as such.

## Tests

```bash
python3 -m unittest discover -s tests -v   # 6 tests
```

Tests cover tokenisation, skill extraction, word-boundary correctness
(java ≠ javascript), cosine behaviour, ranking order, and gap reporting.

## Tech stack

Python 3 standard library only · TF-IDF · cosine similarity · `http.server`

## Limitations

- Keyword matching, not meaning: synonyms and paraphrases can miss.
  Embeddings are the natural upgrade and slot into the same interface.
- The skill list is fixed at 42 skills; production use needs a maintained
  taxonomy and alias handling (e.g. "JS" = "JavaScript").
- Scores compare jobs against each other; they are not a hiring decision.

## Author

Shreyash Bhatt — BTech IT 2026 · Python, SQL, React, LLM/RAG ·
[Portfolio](https://delightful-pasca-c817c2.netlify.app) ·
[LinkedIn](https://www.linkedin.com/in/shreyash-bhatt-60360b368)
