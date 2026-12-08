"""Command-line demo.

Example:
    python -m gift_recommender.cli --budget-max 200 --occasion birthday \
        --styles minimalist --interests coffee,reading
"""

from __future__ import annotations

import argparse

from .llm import get_llm
from .models import RecipientProfile
from .recommender import GiftRecommender, load_catalog


def _csv(value: str) -> list[str]:
    return [v for v in value.split(",") if v.strip()]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="AI gift recommender (prototype)")
    parser.add_argument("--budget-max", type=float, required=True)
    parser.add_argument("--budget-min", type=float, default=0.0)
    parser.add_argument("--occasion", help="birthday, anniversary, secret-santa, graduation, mothers-day, ...")
    parser.add_argument("--styles", type=_csv, default=[], help="comma-separated, e.g. minimalist,streetwear")
    parser.add_argument("--interests", type=_csv, default=[], help="comma-separated, e.g. coffee,travel")
    parser.add_argument("--size-known", action="store_true", help="buyer knows the recipient's size")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--no-llm", action="store_true", help="rule-based ranking only")
    args = parser.parse_args(argv)

    profile = RecipientProfile(
        budget_max=args.budget_max,
        budget_min=args.budget_min,
        occasion=args.occasion,
        styles=args.styles,
        interests=args.interests,
        size_known=args.size_known,
    )
    recommender = GiftRecommender(load_catalog(), llm=None if args.no_llm else get_llm())
    recs = recommender.recommend(profile, top_k=args.top_k)

    if not recs:
        print("No products match this budget. Try widening the price range.")
        return
    for i, r in enumerate(recs, 1):
        print(f"{i}. {r.product.name}  R$ {r.product.price:.2f}  [{r.product.category}]")
        print(f"   why: {r.reason}  (score {r.score:.2f}, {r.source})")


if __name__ == "__main__":
    main()
