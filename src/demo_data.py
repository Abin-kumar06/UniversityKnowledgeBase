"""
demo_data.py — Demo seeding helpers for University KB.

Wraps existing ingestion pipeline to load sample documents from data/.
Safe to call multiple times — skips files already in the KB.
Called from app.py Admin Panel only; no side effects on core modules.
"""
from __future__ import annotations
from pathlib import Path
from loguru import logger

# Root of the project (one level above src/)
_PROJECT_ROOT = Path(__file__).parent.parent

# Tag used to identify demo-seeded documents
DEMO_CONTRIBUTOR_ID = "demo_seed"

DEMO_FILES: list[dict] = [
    {
        "rel_path": "data/circular_exam_rules_2023.pdf",
        "metadata": {
            "doc_type": "circular",
            "topic": "exam_rules",
            "year": 2023,
            "department": "GENERAL",
            "access": "public",
            "version": "1.0",
            "section": "Examinations",
            "status": "active",
            "verification_status": "verified",
            "priority": "high",
            "contributor_id": DEMO_CONTRIBUTOR_ID,
        },
    },
    {
        "rel_path": "data/circular_exam_rules_2022.pdf",
        "metadata": {
            "doc_type": "circular",
            "topic": "exam_rules",
            "year": 2022,
            "department": "GENERAL",
            "access": "public",
            "version": "1.0",
            "section": "Examinations",
            "status": "archived",
            "verification_status": "verified",
            "priority": "medium",
            "contributor_id": DEMO_CONTRIBUTOR_ID,
        },
    },
    {
        "rel_path": "data/handbook_2024.pdf",
        "metadata": {
            "doc_type": "handbook",
            "topic": "student_handbook",
            "year": 2024,
            "department": "GENERAL",
            "access": "public",
            "version": "1.0",
            "section": "General",
            "status": "active",
            "verification_status": "verified",
            "priority": "medium",
            "contributor_id": DEMO_CONTRIBUTOR_ID,
        },
    },
]


def seed_demo_kb(store) -> str:
    """
    Ingest demo documents that exist in data/ and aren't already loaded.
    Returns a human-readable summary string.
    """
    from src.ingestion import chunk_document
    from src.schemas import DocMetadata

    existing_sources: set[str] = set()
    try:
        for m in store.get_all_metadata():
            existing_sources.add(m.get("source_file", ""))
    except Exception:
        pass

    seeded, skipped, failed = [], [], []

    for item in DEMO_FILES:
        abs_path = _PROJECT_ROOT / item["rel_path"]
        filename = abs_path.name

        if not abs_path.exists():
            failed.append(f"{filename} (file not found)")
            continue

        if filename in existing_sources:
            skipped.append(filename)
            continue

        try:
            meta_dict = {**item["metadata"], "source_file": filename}
            metadata = DocMetadata(**meta_dict)
            chunks = chunk_document(str(abs_path), metadata)
            if chunks:
                n = store.upsert_chunks(chunks)
                seeded.append(f"{filename} ({n} chunks)")
                logger.info(f"Demo seed: {filename} → {n} chunks")
            else:
                failed.append(f"{filename} (no text extracted)")
        except Exception as e:
            failed.append(f"{filename} ({e})")
            logger.error(f"Demo seed error — {filename}: {e}")

    parts = []
    if seeded:
        parts.append(f"✅ Seeded: {', '.join(seeded)}")
    if skipped:
        parts.append(f"⏭️ Already present: {', '.join(skipped)}")
    if failed:
        parts.append(f"❌ Failed: {', '.join(failed)}")

    return "\n".join(parts) if parts else "No demo files available."


def reset_demo_kb(store) -> str:
    """
    Delete all chunks contributed by the demo seeder.
    Returns a summary string.
    """
    from src.schemas import SearchFilter

    try:
        # ChromaDB where clause: contributor_id == demo_seed
        result = store._collection.get(
            where={"contributor_id": {"$eq": DEMO_CONTRIBUTOR_ID}},
            include=[],
        )
        ids = result.get("ids", [])
        if not ids:
            return "No demo data found to remove."
        store.delete_chunks(ids)
        return f"🗑️ Removed {len(ids)} demo chunks from the knowledge base."
    except Exception as e:
        logger.error(f"Demo reset error: {e}")
        return f"❌ Reset failed: {e}"
