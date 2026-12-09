from __future__ import annotations

from typing import Any


def save_review(review: dict[str, Any]) -> None:
    """Save a review to Firestore after Firebase configuration is added."""
    raise NotImplementedError("Firebase Authentication과 Firestore 연결이 필요합니다.")


def load_reviews(case_id: str) -> list[dict[str, Any]]:
    """Load reviews for one case after Firebase configuration is added."""
    raise NotImplementedError("Firebase Authentication과 Firestore 연결이 필요합니다.")

