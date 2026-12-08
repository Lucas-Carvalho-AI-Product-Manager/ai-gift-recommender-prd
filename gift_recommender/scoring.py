"""Candidate filtering and content-based scoring.

The scoring is intentionally transparent: every signal has a named weight so
product and business teams can reason about (and tune) why an item ranks high.
"""

from __future__ import annotations

from dataclasses import dataclass

from .models import Product, RecipientProfile


@dataclass(frozen=True)
class Weights:
    style: float = 0.35
    interest: float = 0.30
    occasion: float = 0.20
    budget_fit: float = 0.15
    size_risk_penalty: float = 0.25


DEFAULT_WEIGHTS = Weights()


def filter_candidates(catalog: list[Product], profile: RecipientProfile) -> list[Product]:
    """Hard constraints: in stock and inside the buyer's budget."""
    return [
        p
        for p in catalog
        if p.in_stock and profile.budget_min <= p.price <= profile.budget_max
    ]


def _overlap(a: tuple[str, ...] | list[str], b: tuple[str, ...] | list[str]) -> float:
    """Share of the profile's preferences matched by the product (0..1)."""
    if not a or not b:
        return 0.0
    return len(set(a) & set(b)) / len(set(b))


def budget_fit(price: float, profile: RecipientProfile) -> float:
    """Gift buyers tend to spend near the top of their budget: reward that zone."""
    span = profile.budget_max - profile.budget_min
    if span <= 0:
        return 1.0
    position = (price - profile.budget_min) / span
    return max(0.0, 1.0 - abs(position - 0.75) / 0.75)


def score(product: Product, profile: RecipientProfile, w: Weights = DEFAULT_WEIGHTS) -> float:
    s = (
        w.style * _overlap(product.styles, profile.styles)
        + w.interest * _overlap(product.tags, profile.interests)
        + w.occasion * (1.0 if profile.occasion and profile.occasion in product.occasions else 0.0)
        + w.budget_fit * budget_fit(product.price, profile)
    )
    # Size risk: a wrong size is the #1 driver of gift returns in fashion.
    if product.size_required and not profile.size_known:
        s -= w.size_risk_penalty
    return round(s, 4)


def explain(product: Product, profile: RecipientProfile) -> str:
    """Rule-based, human-readable reason for a recommendation."""
    parts: list[str] = []
    style_match = sorted(set(product.styles) & set(profile.styles))
    interest_match = sorted(set(product.tags) & set(profile.interests))
    if style_match:
        parts.append(f"matches their {', '.join(style_match)} style")
    if interest_match:
        parts.append(f"connects to their interest in {', '.join(interest_match)}")
    if profile.occasion and profile.occasion in product.occasions:
        parts.append(f"works well for a {profile.occasion}")
    if not product.size_required:
        parts.append("no size needed, so low risk of exchange")
    if not parts:
        parts.append("a versatile pick within your budget")
    return "; ".join(parts).capitalize() + "."


def diversify(ranked: list[Product], max_per_category: int = 2) -> list[Product]:
    """Avoid showing five near-identical items: cap items per category."""
    counts: dict[str, int] = {}
    result: list[Product] = []
    for p in ranked:
        if counts.get(p.category, 0) < max_per_category:
            result.append(p)
            counts[p.category] = counts.get(p.category, 0) + 1
    return result
