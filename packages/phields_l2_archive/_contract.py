"""Machine-checkable contract evidence for the offline L2 comparison.

This module deliberately has no provider registration or database write path.
It can validate a proposed CSV delivery and emit evidence that the replayed
``active_buy_amount`` value has an explicit unit and admission status.
"""

from __future__ import annotations

import csv
import json
import zlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ._review import _DAY, _FIELDS, _REVISION, _SCOPE, _REFERENCE, _delivery, _markets


def check_delivery_contract(path: Path, *, require_full_universe: bool = False) -> dict[str, Any]:
    """Check a proposed delivery without admitting it to production.

    The parser rejects a missing or null ``active_buy_amount`` column/value,
    non-yuan precision, negative active buys, invalid symbols, and unexpected
    dates. ``require_full_universe`` adds the frozen 5,216-stock scope check.
    Errors are returned as evidence so an automated job can retain the result
    without treating a candidate as formal data.
    """

    result: dict[str, Any] = {
        "contract": "qr792-money-flow-delivery-v1",
        "trade_date": _DAY,
        "fields": list(_FIELDS),
        "active_buy_amount_required": True,
        "active_buy_amount_unit": "yuan",
        "active_buy_amount_precision": "exact cents",
        "formal_admission": False,
        "production_write": False,
        "source_approval": False,
        "formal_active_buy_amount_policy": "preserve NULL until an approved source contract exists",
        "delivery": str(path),
        "contract_satisfied": False,
    }
    try:
        claim, digest = _delivery(path)
        if require_full_universe:
            _markets(claim)
        result.update(
            {
                "contract_satisfied": True,
                "delivery_sha256": digest,
                "rows": len(claim),
                "full_universe_verified": require_full_universe,
                "active_buy_amount_null_rows": 0,
            }
        )
    except (OSError, UnicodeError, ValueError, EOFError, OverflowError, csv.Error, zlib.error) as exc:
        result["error"] = str(exc)
        message = str(exc)
        result["rejection"] = (
            "active_buy_amount is missing, null, or invalid"
            if "active_buy_amount" in message or "expected symbol" in message
            else "delivery contract rejected"
        )
    return result


def contract_evidence(*, generated_at: datetime | None = None) -> dict[str, Any]:
    """Return replay and admission facts suitable for a JSON evidence file."""

    stamp = generated_at or datetime.now(timezone.utc)
    if stamp.tzinfo is None:
        raise ValueError("generated_at must be timezone-aware")
    return {
        "evidence_type": "qr792-active-buy-contract-v1",
        "generated_at_utc": stamp.astimezone(timezone.utc).isoformat().replace("+00:00", "Z"),
        "scope": {
            "trade_date": _DAY,
            "stock_universe": "沪深普通A股",
            "stock_universe_sha256": _SCOPE,
            "excluded": ["北交所", "港股", "沪深B股"],
        },
        "replay": {
            "source": "phields/a-share-l2-trades",
            "revision": _REVISION,
            "reference_calculation_sha256": _REFERENCE,
            "algorithm": "adjacent-active-order-board-thresholds-v1",
            "active_buy_amount_definition": (
                "sum of all executions whose archive side is B, including auction prints"
            ),
            "amount_formula": "(price_x10000 // 100) * volume",
            "amount_unit": "yuan",
            "amount_representation": "integer cents, serialized with exact two-decimal yuan precision",
        },
        "contract": {
            "required_fields": list(_FIELDS),
            "active_buy_amount_required": True,
            "missing_or_null_policy": "reject proposed formal delivery",
            "formal_admission": False,
            "production_write": False,
            "source_approval": False,
            "formal_active_buy_amount": None,
            "formal_active_buy_amount_policy": "preserve NULL until an approved source contract exists",
            "status": "unresolved",
            "reason": "No approved non-Tushare source contract is available for QR792 formal input",
        },
    }


def write_contract_evidence(path: Path, *, generated_at: datetime | None = None) -> dict[str, Any]:
    """Write local machine evidence and return the exact object written."""

    evidence = contract_evidence(generated_at=generated_at)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return evidence

