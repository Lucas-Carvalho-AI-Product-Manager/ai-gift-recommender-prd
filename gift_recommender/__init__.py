"""AI gift recommender prototype for a fast fashion app."""

from .models import Product, Recommendation, RecipientProfile
from .recommender import GiftRecommender, load_catalog

__all__ = ["Product", "Recommendation", "RecipientProfile", "GiftRecommender", "load_catalog"]
