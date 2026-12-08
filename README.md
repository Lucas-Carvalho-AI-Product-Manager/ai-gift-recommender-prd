# AI Gift Recommender for a Fast Fashion App

> Prototype that goes with my **PRD for an AI-powered gift recommendation MVP**, built during the Udacity AI Product Manager Nanodegree.
> The brand and catalog are fictional sample data.

## The problem

Buying a fashion gift is risky. People don't know the recipient's size or style and get lost in thousands of products. The result: abandoned sessions, generic gifts and costly returns.

**Product goal:** help buyers find a gift they feel confident about in under a minute, and cut size-related returns.

## How it works

```mermaid
flowchart LR
    A[Buyer answers a short quiz<br/>budget, occasion, style, interests] --> B[Filter<br/>stock + budget]
    B --> C[Score<br/>transparent weighted signals]
    C --> D[Diversify<br/>max 2 per category]
    D --> E{LLM available?}
    E -- yes --> F[LLM re-ranks shortlist<br/>and writes the 'why']
    E -- no --> G[Rule-based reasons]
    F --> H[Guardrail<br/>drop unknown IDs, fallback on errors]
    H --> I[Top 5 gifts + reasons]
    G --> I
```

| Stage | Product decision behind it |
|---|---|
| **Hard filters** | Never show what's out of stock or over budget: it breaks trust right away. |
| **Transparent scoring** | Named weights (style, interests, occasion, budget fit) that the business can tune and explain. |
| **Size-risk penalty** | Items that need a size are ranked lower when the buyer doesn't know it, because wrong size is the main driver of gift returns. |
| **Diversity cap** | Five near-identical bags make a worse experience than a varied shortlist. |
| **LLM only re-ranks** | The LLM adds personalization and a human-sounding "why", but it can only choose from a shortlist we control. No hallucinated products. |
| **Graceful fallback** | If the LLM times out or returns broken JSON, the user still gets rule-based results. |

## Quick start

Requires Python 3.10+.

```bash
# Rule-based mode, works offline with no API key
python -m gift_recommender.cli --budget-max 200 --occasion birthday \
    --styles minimalist --interests coffee,reading --no-llm

# LLM mode with Claude
pip install -r requirements.txt
cp .env.example .env   # add your ANTHROPIC_API_KEY, then export it
python -m gift_recommender.cli --budget-max 200 --occasion birthday --styles minimalist
```

Without `ANTHROPIC_API_KEY`, the LLM step uses a deterministic mock, so the full pipeline can be demoed anywhere.

## Tests

```bash
python -m unittest discover -s tests -t .
```

The tests cover budget and stock filters, size-risk penalty, diversity, removal of hallucinated IDs, and fallback on invalid JSON and on API failures.

## Success metrics (MVP targets)

These are targets for an MVP experiment, not measured results.

| Metric | Type |
|---|---|
| Gift-flow conversion rate | North Star |
| Click-through rate on recommendations | Engagement |
| Return rate of gifts bought through the flow vs. baseline | Guardrail |
| Share of recommendations served by the fallback path | Reliability |

## Project structure

```
gift_recommender/
  models.py       # Product, RecipientProfile, Recommendation
  scoring.py      # filters, weighted score, explanations, diversity
  recommender.py  # pipeline + LLM re-rank + guardrails
  llm.py          # Claude client + offline mock
  cli.py          # command-line demo
data/catalog.json # fictional sample catalog
tests/
```

## Next steps

- Add the full PRD to `docs/`
- A/B test design: quiz flow vs. standard search
- Feedback loop: use clicks and purchases to learn the scoring weights

---
Built by [Lucas Carvalho](https://www.linkedin.com/in/lucas-carvalho888), Data PM moving into AI Product Management.
