"""Hybrid recommender: deterministic retrieval + optional LLM re-ranking.

Pipeline
1. Filter   - hard constraints (stock, budget)
2. Score    - transparent content-based score
3. Diversify- cap items per category
4. Re-rank  - (optional) LLM re-orders the shortlist and writes the "why"
5. Guardrail- LLM output is validated: unknown IDs are dropped, broken JSON
              falls back to the rule-based ranking. The LLM can never
              recommend a product that is not in the shortlist.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from .llm import LLM
from .models import Product, Recommendation, RecipientProfile
from .scoring import diversify, explain, filter_candidates, score

log = logging.getLogger(__name__)

DEFAULT_CATALOG = Path(__file__).resolve().parent.parent / "data" / "catalog.json"

SYSTEM_PROMPT = (
    "You are a gift advisor for a fashion retailer. Re-rank the candidate products "
    "for the recipient and write one short, specific reason per product. "
    "Only use product IDs from the candidate list. "
    'Reply with JSON only: [{"id": "...", "reason": "..."}]'
)


def load_catalog(path: Path = DEFAULT_CATALOG) -> list[Product]:
    with open(path, encoding="utf-8") as f:
        return [Product.from_dict(item) for item in json.load(f)]


class GiftRecommender:
    def __init__(self, catalog: list[Product], llm: LLM | None = None, shortlist_size: int = 8) -> None:
        self.catalog = catalog
        self.llm = llm
        self.shortlist_size = shortlist_size

    def recommend(self, profile: RecipientProfile, top_k: int = 5) -> list[Recommendation]:
        candidates = filter_candidates(self.catalog, profile)
        scored = sorted(candidates, key=lambda p: score(p, profile), reverse=True)
        shortlist = diversify(scored)[: self.shortlist_size]

        recs = [Recommendation(p, score(p, profile), explain(p, profile)) for p in shortlist]
        if self.llm and recs:
            recs = self._rerank_with_llm(recs, profile)
        return recs[:top_k]

    def _rerank_with_llm(self, recs: list[Recommendation], profile: RecipientProfile) -> list[Recommendation]:
        by_id = {r.product.id: r for r in recs}
        prompt = json.dumps(
            {
                "recipient": {
                    "occasion": profile.occasion,
                    "styles": profile.styles,
                    "interests": profile.interests,
                    "budget": [profile.budget_min, profile.budget_max],
                },
                "candidates": [
                    {"id": r.product.id, "name": r.product.name, "category": r.product.category,
                     "price": r.product.price, "tags": list(r.product.tags)}
                    for r in recs
                ],
            },
            ensure_ascii=False,
        )
        try:
            raw = self.llm.complete(SYSTEM_PROMPT, prompt)
            ranking = json.loads(raw)
        except (json.JSONDecodeError, TypeError) as exc:
            log.warning("LLM returned invalid JSON, using rule-based ranking: %s", exc)
            return recs
        except Exception as exc:  # network / API errors must not break the experience
            log.warning("LLM call failed, using rule-based ranking: %s", exc)
            return recs

        reranked: list[Recommendation] = []
        for item in ranking if isinstance(ranking, list) else []:
            pid = item.get("id") if isinstance(item, dict) else None
            if pid in by_id and pid not in {r.product.id for r in reranked}:
                base = by_id[pid]
                reason = str(item.get("reason") or base.reason).strip()
                reranked.append(Recommendation(base.product, base.score, reason, source="llm"))
            elif pid is not None:
                log.warning("Dropped product ID not in shortlist: %s", pid)

        # Keep any shortlist items the LLM forgot, in rule-based order.
        seen = {r.product.id for r in reranked}
        reranked.extend(r for r in recs if r.product.id not in seen)
        return reranked
