# Swiggy Care Copilot — starter implementation
## Overview
Synthetic food delivery care prototype. Not affiliated with Swiggy. Not submission-ready.
## Setup
Use Python 3.11, create a virtual environment and install `pip install -r requirements.txt`.
## How to reproduce
From repository root, replace src/generate_data.py with the exact assignment generator, then run:
```sh
python src/generate_data.py
python -m src.prepare
python -m src.train
python -m src.text
python -m src.rag
uvicorn app:app --host 127.0.0.1 --port 8000
```
## Repository layout
src: reusable code; data/raw: generator outputs; data/processed: derived data; models: trained artifacts; docs: reports; prompts: mock prompt.
## Versions used
Requirements are proposed pins, not verified in a training run. Record actual Python and package versions locally.
## Results summary
Pending execution; no metrics claimed.
## Model card
Synthetic prototype only. Actual delivery duration is known only after delivery; this is not a pre-delivery risk model. Human review required for high-risk decisions. Fairness evaluation pending.
## Monitoring and retraining
Proposed triggers: refund rate changes by 3 percentage points; median delay shifts by 5 minutes; any ticket category share shifts by 10 percentage points versus baseline. Investigate before retraining.
## Versioning
Track code, reports and configuration in Git; larger datasets and model binaries can use DVC in production. Preserve data versions and dependencies alongside code. For this assignment commit required artifacts directly.
## Responsible AI checklist
| Item | Status |
|---|---|
| Representativeness | Not met: synthetic only |
| Missing data/outliers | Implemented, unverified |
| Bias | Not met: evaluation pending |
| Stability | CV implemented, unverified |
| Explainability | Not met: importance pending |
| Privacy | Synthetic design; generator pending |
| Human oversight | Documented, not enforced by workflow |
| Monitoring | Proposed, not operational |
## Remaining work
See TODO.md. Do not submit this starter as a completed project.
