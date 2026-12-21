"""Jirafales Drive Async Bus Protocol.

Makes Google Drive the sole zero-server communication bus between Jirafales and
the local skill auto-modifier:
1. Heartbeat lease (`jirafales-heartbeat.json`): defer to Jirafales when active
   and fresh; automatically fall back to trusting local self when missing,
   paused, or stale.
2. Hash-locked inbox/outbox proposals (`base_sha256` conflict protection) with
   trust-but-verify local gating and receipts.
"""
from __future__ import annotations

import hashlib
import json
import os
import urllib.error
import urllib.parse
import urllib.request
import pathlib
import uuid
from datetime import datetime, timedelta, timezone
from dataclasses import dataclass
from typing import Any, Callable, Callable

from . import research_primitives as rp


HEARTBEAT_FILENAME = "jirafales-heartbeat.json"


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _parse_iso(ts: str) -> datetime:
    if ts.endswith("Z"):
        ts = ts[:-1] + "+00:00"
    dt = datetime.fromisoformat(ts)
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


# ---------------------------------------------------------------------------
# 1. Heartbeat Lease: Defer to Jirafales vs. Trust Local Self
# ---------------------------------------------------------------------------
def write_heartbeat(
    bus_dir: pathlib.Path,
    *,
    mode: str = "active",
    lease_ttl_sec: int = 21600,
    host: str = "local",
    version: str = "jirafales-v2.1",
    now: datetime | None = None,
) -> dict[str, Any]:
    """Write Jirafales presence lease so the local auto-modifier knows whether to defer."""
    if mode not in ("active", "paused"):
        raise ValueError("mode must be 'active' or 'paused'")
    ref = now or datetime.now(timezone.utc)
    payload = {
        "schema": "jirafales.heartbeat.v1",
        "mode": mode,
        "last_seen_utc": ref.isoformat(),
        "lease_ttl_sec": int(lease_ttl_sec),
        "host": host,
        "version": version,
    }
    bus_dir.mkdir(parents=True, exist_ok=True)
    hb_path = bus_dir / HEARTBEAT_FILENAME
    hb_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def check_authority(bus_dir: pathlib.Path, *, now: datetime | None = None) -> dict[str, Any]:
    """Determine whether the local auto-modifier should DEFER to Jirafales or TRUST ITSELF."""
    ref = now or datetime.now(timezone.utc)
    hb_path = bus_dir / HEARTBEAT_FILENAME
    if not hb_path.exists():
        return {
            "authority": "local-self",
            "defer_to_jirafales": False,
            "reason": "missing_heartbeat",
            "age_sec": None,
        }
    try:
        hb = json.loads(hb_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {
            "authority": "local-self",
            "defer_to_jirafales": False,
            "reason": "corrupt_heartbeat",
            "age_sec": None,
        }

    mode = str(hb.get("mode") or "paused").lower()
    ttl = int(hb.get("lease_ttl_sec") or 21600)
    if mode != "active":
        return {
            "authority": "local-self",
            "defer_to_jirafales": False,
            "reason": f"jirafales_mode_{mode}",
            "age_sec": None,
            "heartbeat": hb,
        }

    last_seen = _parse_iso(str(hb.get("last_seen_utc") or ref.isoformat()))
    age_sec = max(0.0, (ref - last_seen).total_seconds())
    if age_sec <= ttl:
        return {
            "authority": "jirafales",
            "defer_to_jirafales": True,
            "reason": "fresh_active_lease",
            "age_sec": round(age_sec, 1),
            "lease_ttl_sec": ttl,
            "heartbeat": hb,
        }
    return {
        "authority": "local-self",
        "defer_to_jirafales": False,
        "reason": "stale_lease_fallback",
        "age_sec": round(age_sec, 1),
        "lease_ttl_sec": ttl,
        "heartbeat": hb,
    }


# ---------------------------------------------------------------------------
# 2. Async Inbox/Outbox Proposals with base_sha256 Conflict Protection
# ---------------------------------------------------------------------------
def emit_proposal(
    bus_dir: pathlib.Path,
    *,
    target_relpath: str,
    base_text: str,
    proposed_text: str,
    contract: dict[str, Any],
    operator: str,
    metrics: dict[str, Any] | None = None,
    origin: str = "jirafales",
) -> dict[str, Any]:
    """Write a hash-locked optimization proposal into `bus/inbox/optimizations/`."""
    chk = rp.validate_ahe_contract(contract)
    if not chk["ok"]:
        raise ValueError(f"Invalid AHE contract; missing {chk['missing_fields']}")

    proposal_id = f"prop-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:6]}"
    proposal = {
        "schema": "jirafales.proposal.v1",
        "proposal_id": proposal_id,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "origin": origin,
        "operator": operator,
        "target_relpath": target_relpath,
        "base_sha256": sha256_text(base_text),
        "proposed_sha256": sha256_text(proposed_text),
        "contract": {k: contract[k] for k in rp.AHE_REQUIRED_FIELDS},
        "metrics": metrics or {},
        "proposed_text": proposed_text,
    }
    inbox = bus_dir / "inbox" / "optimizations"
    inbox.mkdir(parents=True, exist_ok=True)
    out_file = inbox / f"{proposal_id}.json"
    out_file.write_text(json.dumps(proposal, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {**proposal, "path": str(out_file)}


def consume_proposals(
    bus_dir: pathlib.Path,
    *,
    target_root: pathlib.Path,
    local_gate_fn: Callable[[str], bool],
) -> dict[str, Any]:
    """Consume proposals from `bus/inbox/optimizations/`, run trust-but-verify local gate, write receipts."""
    inbox = bus_dir / "inbox" / "optimizations"
    outbox = bus_dir / "outbox" / "receipts"
    processed_dir = inbox / "processed"
    outbox.mkdir(parents=True, exist_ok=True)

    if not inbox.exists():
        return {"processed": 0, "receipts": []}

    receipts: list[dict[str, Any]] = []
    for pfile in sorted(inbox.glob("*.json")):
        prop = json.loads(pfile.read_text(encoding="utf-8"))
        pid = prop.get("proposal_id", pfile.stem)
        rel = str(prop["target_relpath"])
        target_path = target_root / rel
        proposed_text = str(prop["proposed_text"])

        if not target_path.exists():
            status = "MISSING_TARGET"
            reason = f"Target '{rel}' not found under {target_root}"
        else:
            cur_text = target_path.read_text(encoding="utf-8")
            if sha256_text(cur_text) != prop.get("base_sha256"):
                status = "STALE_CONFLICT"
                reason = "Target file changed since proposal was created (base_sha256 mismatch)."
            elif not local_gate_fn(proposed_text):
                status = "REJECTED_LOCAL_GATE"
                reason = "Proposal failed local trust-but-verify safety/eval gate."
            else:
                target_path.write_text(proposed_text, encoding="utf-8")
                status = "APPLIED"
                reason = f"Verified and applied cleanly to {rel}."

        receipt = {
            "schema": "jirafales.receipt.v1",
            "proposal_id": pid,
            "processed_utc": datetime.now(timezone.utc).isoformat(),
            "target_relpath": rel,
            "status": status,
            "reason": reason,
        }
        (outbox / f"{pid}.receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        processed_dir.mkdir(parents=True, exist_ok=True)
        pfile.rename(processed_dir / pfile.name)
        receipts.append(receipt)

    return {"processed": len(receipts), "receipts": receipts}
# ---------------------------------------------------------------------------
# Zero-Dependency Google Drive REST API v3 Bridge (AI Studio / Cloud Run)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DriveRestConfig:
    """Stateless Google Drive REST v3 credentials for container/AI Studio deploys."""

    access_token: str
    bus_folder_id: str
    api_base: str = "https://www.googleapis.com/drive/v3"
    upload_base: str = "https://www.googleapis.com/upload/drive/v3"
    timeout_s: float = 20.0

    @classmethod
    def from_env(cls) -> "DriveRestConfig":
        token = os.environ.get("GOOGLE_DRIVE_ACCESS_TOKEN", "").strip()
        folder = os.environ.get("JIRAFALES_DRIVE_BUS_FOLDER_ID", "").strip()
        if not token:
            raise ValueError("Missing GOOGLE_DRIVE_ACCESS_TOKEN for Drive REST bridge.")
        if not folder:
            raise ValueError("Missing JIRAFALES_DRIVE_BUS_FOLDER_ID for Drive REST bridge.")
        return cls(access_token=token, bus_folder_id=folder)


def _default_drive_transport(
    method: str,
    url: str,
    headers: dict[str, str],
    body: bytes | None,
    timeout_s: float,
) -> tuple[int, bytes]:
    req = urllib.request.Request(url=url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            return int(resp.status), resp.read()
    except urllib.error.HTTPError as exc:
        return int(exc.code), exc.read()


def drive_rest_list_files(
    config: DriveRestConfig,
    *,
    folder_id: str | None = None,
    name: str | None = None,
    transport_fn: Callable[..., tuple[int, bytes]] | None = None,
) -> list[dict[str, Any]]:
    """List non-trashed files inside a Google Drive folder using REST API v3."""
    transport = transport_fn or _default_drive_transport
    parent = folder_id or config.bus_folder_id
    clauses = [f"'{parent}' in parents", "trashed = false"]
    if name:
        safe_name = name.replace("'", "\\'")
        clauses.append(f"name = '{safe_name}'")
    params = urllib.parse.urlencode({
        "q": " and ".join(clauses),
        "fields": "files(id,name,mimeType,modifiedTime)",
        "pageSize": 50,
    })
    url = f"{config.api_base}/files?{params}"
    headers = {"Authorization": f"Bearer {config.access_token}"}
    status, raw = transport("GET", url, headers, None, config.timeout_s)
    if status >= 400:
        raise RuntimeError(f"Drive REST list failed ({status}): {raw.decode('utf-8', errors='replace')[:240]}")
    data = json.loads(raw.decode("utf-8"))
    return list(data.get("files") or [])


def drive_rest_read_json(
    config: DriveRestConfig,
    file_id: str,
    *,
    transport_fn: Callable[..., tuple[int, bytes]] | None = None,
) -> dict[str, Any]:
    """Download and parse a native JSON file from Google Drive REST API v3."""
    transport = transport_fn or _default_drive_transport
    url = f"{config.api_base}/files/{urllib.parse.quote(file_id, safe='')}?alt=media"
    headers = {"Authorization": f"Bearer {config.access_token}"}
    status, raw = transport("GET", url, headers, None, config.timeout_s)
    if status >= 400:
        raise RuntimeError(f"Drive REST read failed ({status}): {raw.decode('utf-8', errors='replace')[:240]}")
    return json.loads(raw.decode("utf-8"))


def drive_rest_upsert_json(
    config: DriveRestConfig,
    *,
    folder_id: str,
    filename: str,
    payload: dict[str, Any],
    transport_fn: Callable[..., tuple[int, bytes]] | None = None,
) -> dict[str, Any]:
    """Create or update a plain UTF-8 JSON file in Drive (never auto-converted to Google Docs)."""
    transport = transport_fn or _default_drive_transport
    existing = drive_rest_list_files(config, folder_id=folder_id, name=filename, transport_fn=transport)
    body_bytes = (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8")

    if existing:
        file_id = existing[0]["id"]
        url = f"{config.upload_base}/files/{urllib.parse.quote(file_id, safe='')}?uploadType=media&fields=id,name,mimeType,modifiedTime"
        headers = {
            "Authorization": f"Bearer {config.access_token}",
            "Content-Type": "application/json; charset=UTF-8",
        }
        status, raw = transport("PATCH", url, headers, body_bytes, config.timeout_s)
        action = "updated"
    else:
        boundary = "jirafales_v3_multipart_boundary"
        meta = json.dumps({"name": filename, "parents": [folder_id], "mimeType": "application/json"}).encode("utf-8")
        crlf = "\r\n"
        multipart = (
            f"--{boundary}{crlf}"
            f"Content-Type: application/json; charset=UTF-8{crlf}{crlf}"
        ).encode("utf-8") + meta + (
            f"{crlf}--{boundary}{crlf}"
            f"Content-Type: application/json; charset=UTF-8{crlf}{crlf}"
        ).encode("utf-8") + body_bytes + f"{crlf}--{boundary}--{crlf}".encode("utf-8")
        url = f"{config.upload_base}/files?uploadType=multipart&fields=id,name,mimeType,modifiedTime"
        headers = {
            "Authorization": f"Bearer {config.access_token}",
            "Content-Type": f"multipart/related; boundary={boundary}",
        }
        status, raw = transport("POST", url, headers, multipart, config.timeout_s)
        action = "created"

    if status >= 400:
        raise RuntimeError(f"Drive REST upsert failed ({status}): {raw.decode('utf-8', errors='replace')[:240]}")
    res = json.loads(raw.decode("utf-8"))
    return {"ok": True, "action": action, "file": res}


def sync_heartbeat_to_drive_rest(
    config: DriveRestConfig,
    *,
    status: str = "active",
    lease_hours: int = 24,
    runner_id: str = "jirafales-ai-studio",
    transport_fn: Callable[..., tuple[int, bytes]] | None = None,
) -> dict[str, Any]:
    """Write/refresh `jirafales-heartbeat.json` directly into Drive via REST API v3."""
    now = datetime.now(timezone.utc)
    payload = {
        "schema": "jirafales.heartbeat.v1",
        "status": status,
        "runner_id": runner_id,
        "updated_utc": now.isoformat(),
        "lease_expires_utc": (now + timedelta(hours=lease_hours)).isoformat(),
        "transport": "drive_rest_v3",
    }
    res = drive_rest_upsert_json(
        config,
        folder_id=config.bus_folder_id,
        filename=HEARTBEAT_FILENAME,
        payload=payload,
        transport_fn=transport_fn,
    )
    return {"heartbeat": payload, "drive_sync": res}


def emit_proposal_to_drive_rest(
    config: DriveRestConfig,
    *,
    target_relpath: str,
    base_text: str,
    proposed_text: str,
    contract: dict[str, Any],
    operator: str = "jirafales-rest",
    metrics: dict[str, Any] | None = None,
    inbox_folder_id: str | None = None,
    transport_fn: Callable[..., tuple[int, bytes]] | None = None,
) -> dict[str, Any]:
    """Upload a hash-locked optimization proposal JSON directly to Drive via REST API v3."""
    now = datetime.now(timezone.utc)
    pid = f"prop-{now.strftime('%Y%m%dT%H%M%SZ')}-{sha256_text(proposed_text)[:8]}"
    payload = {
        "schema": "jirafales.proposal.v1",
        "proposal_id": pid,
        "created_utc": now.isoformat(),
        "operator": operator,
        "target_relpath": target_relpath,
        "base_sha256": sha256_text(base_text),
        "proposed_sha256": sha256_text(proposed_text),
        "contract": contract,
        "metrics": metrics or {},
        "proposed_text": proposed_text,
    }
    res = drive_rest_upsert_json(
        config,
        folder_id=inbox_folder_id or config.bus_folder_id,
        filename=f"{pid}.json",
        payload=payload,
        transport_fn=transport_fn,
    )
    return {"proposal_id": pid, "payload": payload, "drive_sync": res}
