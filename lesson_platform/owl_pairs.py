"""Data for Owl Pairs. Reads local catalog files only.

No database, no logging, and no calls to other services. Fact wording lives
in data/pairs_facts.json so it can be reviewed on its own.
"""

import json
from pathlib import Path

from lesson_platform.library import PUBLISH_ALL_HOLD


ROOT = Path(__file__).resolve().parents[1]
QUEUE_PATH = ROOT / "assets" / "editorial" / "lesson-queue.json"
FACTS_PATH = ROOT / "data" / "pairs_facts.json"
FALLBACK_IMAGE = "/static/brand/owl-cutout.png"


def catalog_lessons() -> list[dict]:
    """The 30 free library lessons, in catalog order."""
    queue = json.loads(QUEUE_PATH.read_text(encoding="utf-8"))
    if not isinstance(queue, list):
        raise ValueError("Library catalog must be a list")
    lessons = []
    seen = set()
    for entry in queue:
        if not isinstance(entry, dict):
            raise ValueError("Library catalog entries must be objects")
        slug = entry.get("slug")
        title = entry.get("title")
        category = entry.get("category")
        if not isinstance(slug, str) or not slug.strip():
            raise ValueError("Library catalog entry needs a slug")
        if not isinstance(title, str) or not title.strip():
            raise ValueError(f"{slug} needs a title")
        if not isinstance(category, str) or not category.strip():
            raise ValueError(f"{slug} needs a category")
        if slug in seen:
            raise ValueError(f"Duplicate library slug: {slug}")
        seen.add(slug)
        lessons.append({
            "slug": slug,
            "title": title.strip(),
            "category": category.strip(),
        })
    if len(lessons) != 30:
        raise ValueError(f"Library catalog has {len(lessons)} lessons, expected 30")
    return lessons


def load_facts() -> dict:
    facts = json.loads(FACTS_PATH.read_text(encoding="utf-8"))
    if not isinstance(facts, dict):
        raise ValueError("Pairs facts must be an object keyed by lesson slug")
    return facts


def pairs_page() -> dict:
    """Cards for the browser. Progress is not stored on the server."""
    catalog = catalog_lessons()
    facts = load_facts()
    expected = {lesson["slug"] for lesson in catalog}
    if set(facts) != expected:
        missing = sorted(expected - set(facts))
        extra = sorted(set(facts) - expected)
        raise ValueError(f"Pairs facts do not match the library. missing={missing} extra={extra}")
    lessons = []
    categories = []
    for lesson in catalog:
        record = facts[lesson["slug"]]
        if not isinstance(record, dict):
            raise ValueError(f"{lesson['slug']} fact entry must be an object")
        fact = record.get("fact")
        link = record.get("lesson_url")
        if not isinstance(fact, str) or not fact.strip():
            raise ValueError(f"{lesson['slug']} needs fact text")
        if link != "/explore/" + lesson["slug"]:
            raise ValueError(f"{lesson['slug']} lesson link must be /explore/{lesson['slug']}")
        if lesson["category"] not in categories:
            categories.append(lesson["category"])
        lessons.append({
            "slug": lesson["slug"],
            "title": lesson["title"],
            "category": lesson["category"],
            "fact": fact.strip(),
            "lesson_url": link,
            "thumbnail_url": "/explore/" + lesson["slug"] + "/thumbnail.webp",
            "image_alt": "Illustration for " + lesson["title"],
        })
    # Held lessons stay in the facts file for review, but they are not published.
    lessons = [lesson for lesson in lessons if lesson["slug"] not in PUBLISH_ALL_HOLD]
    categories = []
    for lesson in lessons:
        if lesson["category"] not in categories:
            categories.append(lesson["category"])
    return {
        "lessons": lessons,
        "categories": categories,
        "fallback_image": FALLBACK_IMAGE,
    }
