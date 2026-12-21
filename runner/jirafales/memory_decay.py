"""Smart Active Forgetting: half-life TTL exponential decay and contradiction eviction."""
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any


def parse_iso(ts: str) -> datetime:
    if ts.endswith("Z"):
        ts = ts[:-1] + "+00:00"
    dt = datetime.fromisoformat(ts)
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def decay_memories(
    entries: list[dict[str, Any]],
    *,
    now: datetime | None = None,
    eviction_threshold: float = 0.15,
    contradiction_limit: int = 2,
) -> dict[str, Any]:
    ref = now or datetime.now(timezone.utc)
    kept: list[dict[str, Any]] = []
    evicted: list[dict[str, Any]] = []

    for e in entries:
        conf = float(e.get("confidence", 0.6))
        ttl = max(1.0, float(e.get("ttl_days", 30.0)))
        contra = int(e.get("contra", 0))
        last_ts = parse_iso(str(e.get("last_reinforced_at", ref.isoformat())))
        age_days = max(0.0, (ref - last_ts).total_seconds() / 86400.0)
        effective = round(conf * (0.5 ** (age_days / ttl)), 4)
        enriched = {**e, "age_days": round(age_days, 1), "effective_confidence": effective}

        if contra >= contradiction_limit:
            evicted.append({**enriched, "eviction_reason": "contradicted"})
        elif effective < eviction_threshold:
            evicted.append({**enriched, "eviction_reason": "decayed"})
        else:
            kept.append(enriched)

    return {
        "evaluated_at": ref.isoformat(),
        "eviction_threshold": eviction_threshold,
        "contradiction_limit": contradiction_limit,
        "kept_count": len(kept),
        "evicted_count": len(evicted),
        "kept": kept,
        "evicted": evicted,
    }
