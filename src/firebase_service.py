from __future__ import annotations

import json
import os
from typing import Any

try:
    from dotenv import load_dotenv
except ModuleNotFoundError:  # Keep the viewer usable before optional env setup.
    def load_dotenv() -> bool:
        return False


load_dotenv(".env.local")
load_dotenv(".env")


def _env(name: str, default: str = "") -> str:
    """Read Python names and Vite-style names used in the course examples."""
    return os.getenv(name) or os.getenv(f"VITE_{name}") or default

def is_configured() -> bool:
    """Return whether server-side Firebase credentials are available."""
    return bool(
        os.getenv("FIREBASE_SERVICE_ACCOUNT_JSON")
        or os.getenv("FIREBASE_SERVICE_ACCOUNT_PATH")
    )


def _firestore_client():
    if not is_configured():
        return None

    import firebase_admin
    from firebase_admin import credentials, firestore

    if not firebase_admin._apps:
        raw_json = os.getenv("FIREBASE_SERVICE_ACCOUNT_JSON")
        if raw_json:
            credential = credentials.Certificate(json.loads(raw_json))
        else:
            credential = credentials.Certificate(os.environ["FIREBASE_SERVICE_ACCOUNT_PATH"])
        options = {}
        if _env("FIREBASE_PROJECT_ID"):
            options["projectId"] = _env("FIREBASE_PROJECT_ID")
        firebase_admin.initialize_app(credential, options=options or None)
    return firestore.client()


def save_review(review: dict[str, Any]) -> bool:
    """Save one review to Firestore when Firebase credentials are configured."""
    client = _firestore_client()
    if client is None:
        return False
    collection = os.getenv("FIREBASE_REVIEW_COLLECTION", "reviews")
    client.collection(collection).add(review)
    return True


def load_reviews(case_id: str) -> list[dict[str, Any]]:
    """Load reviews for one case from Firestore, newest first when available."""
    client = _firestore_client()
    if client is None:
        return []
    collection = os.getenv("FIREBASE_REVIEW_COLLECTION", "reviews")
    documents = client.collection(collection).where("case_id", "==", case_id).stream()
    reviews = []
    for document in documents:
        item = document.to_dict()
        item["id"] = document.id
        reviews.append(item)
    return sorted(reviews, key=lambda item: str(item.get("created_at", "")), reverse=True)

