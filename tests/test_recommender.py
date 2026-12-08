import json
import unittest

from gift_recommender.llm import MockLLM
from gift_recommender.models import Product, RecipientProfile
from gift_recommender.recommender import GiftRecommender, load_catalog
from gift_recommender.scoring import diversify, filter_candidates, score


def product(pid, category="accessories", price=100.0, **kw):
    return Product(id=pid, name=pid, category=category, price=price, **kw)


class StubLLM:
    def __init__(self, reply):
        self.reply = reply

    def complete(self, system, prompt):
        return self.reply


class FailingLLM:
    def complete(self, system, prompt):
        raise TimeoutError("API timeout")


class ProfileTests(unittest.TestCase):
    def test_invalid_budget_rejected(self):
        with self.assertRaises(ValueError):
            RecipientProfile(budget_max=50, budget_min=100)


class ScoringTests(unittest.TestCase):
    def test_filter_respects_budget_and_stock(self):
        catalog = [
            product("cheap", price=40),
            product("ok", price=90),
            product("expensive", price=400),
            product("sold-out", price=90, in_stock=False),
        ]
        profile = RecipientProfile(budget_min=50, budget_max=150)
        self.assertEqual([p.id for p in filter_candidates(catalog, profile)], ["ok"])

    def test_size_risk_penalised_when_size_unknown(self):
        sized = product("sized", size_required=True, styles=("minimalist",))
        free = product("free", styles=("minimalist",))
        profile = RecipientProfile(budget_max=150, styles=["minimalist"])
        self.assertGreater(score(free, profile), score(sized, profile))

    def test_no_size_penalty_when_size_known(self):
        sized = product("sized", size_required=True)
        free = product("free")
        profile = RecipientProfile(budget_max=150, size_known=True)
        self.assertEqual(score(free, profile), score(sized, profile))

    def test_diversify_caps_category(self):
        items = [product(f"b{i}", category="bags") for i in range(4)] + [product("j1", category="jewelry")]
        self.assertEqual([p.id for p in diversify(items, max_per_category=2)], ["b0", "b1", "j1"])


class RecommenderTests(unittest.TestCase):
    def setUp(self):
        self.catalog = load_catalog()
        self.profile = RecipientProfile(
            budget_max=200, occasion="birthday", styles=["minimalist"], interests=["coffee", "reading"]
        )

    def test_rule_based_recommendations_are_in_budget(self):
        recs = GiftRecommender(self.catalog).recommend(self.profile, top_k=5)
        self.assertTrue(recs)
        self.assertTrue(all(r.product.price <= 200 for r in recs))
        self.assertTrue(all(r.source == "rules" for r in recs))

    def test_mock_llm_rerank_keeps_shortlist(self):
        recs = GiftRecommender(self.catalog, llm=MockLLM()).recommend(self.profile, top_k=5)
        self.assertTrue(all(r.source == "llm" for r in recs))

    def test_hallucinated_product_is_dropped(self):
        catalog = [product("A", tags=("coffee",)), product("B")]
        reply = json.dumps([{"id": "FAKE-999", "reason": "made up"}, {"id": "B", "reason": "great"}])
        recs = GiftRecommender(catalog, llm=StubLLM(reply)).recommend(RecipientProfile(budget_max=200))
        ids = [r.product.id for r in recs]
        self.assertNotIn("FAKE-999", ids)
        self.assertEqual(ids[0], "B")
        self.assertIn("A", ids)  # forgotten items are kept

    def test_invalid_json_falls_back_to_rules(self):
        recs = GiftRecommender(self.catalog, llm=StubLLM("not json")).recommend(self.profile)
        self.assertTrue(recs)
        self.assertTrue(all(r.source == "rules" for r in recs))

    def test_api_failure_falls_back_to_rules(self):
        recs = GiftRecommender(self.catalog, llm=FailingLLM()).recommend(self.profile)
        self.assertTrue(all(r.source == "rules" for r in recs))

    def test_empty_when_nothing_fits_budget(self):
        self.assertEqual(GiftRecommender(self.catalog).recommend(RecipientProfile(budget_max=10)), [])


if __name__ == "__main__":
    unittest.main()
