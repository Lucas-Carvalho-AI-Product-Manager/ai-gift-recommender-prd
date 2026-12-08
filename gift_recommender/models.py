"""Domain models for the gift recommender."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Product:
    id: str
    name: str
    category: str
    price: float
    tags: tuple[str, ...] = ()
    styles: tuple[str, ...] = ()
    occasions: tuple[str, ...] = ()
    size_required: bool = False
    in_stock: bool = True

    @classmethod
    def from_dict(cls, data: dict) -> "Product":
        return cls(
            id=data["id"],
            name=data["name"],
            category=data["category"],
            price=float(data["price"]),
            tags=tuple(t.lower() for t in data.get("tags", [])),
            styles=tuple(s.lower() for s in data.get("styles", [])),
            occasions=tuple(o.lower() for o in data.get("occasions", [])),
            size_required=bool(data.get("size_required", False)),
            in_stock=bool(data.get("in_stock", True)),
        )


@dataclass
class RecipientProfile:
    """What the gift buyer tells us about the person receiving the gift."""

    budget_max: float
    budget_min: float = 0.0
    occasion: str | None = None
    styles: list[str] = field(default_factory=list)
    interests: list[str] = field(default_factory=list)
    size_known: bool = False

    def __post_init__(self) -> None:
        if self.budget_max <= 0:
            raise ValueError("budget_max must be positive")
        if self.budget_min > self.budget_max:
            raise ValueError("budget_min cannot be greater than budget_max")
        self.styles = [s.lower().strip() for s in self.styles if s.strip()]
        self.interests = [i.lower().strip() for i in self.interests if i.strip()]
        self.occasion = self.occasion.lower().strip() if self.occasion else None


@dataclass
class Recommendation:
    product: Product
    score: float
    reason: str
    source: str = "rules"  # "rules" or "llm"
