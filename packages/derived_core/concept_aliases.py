"""Pure, capability-owned derivation for canonical concept aliases."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import date
from difflib import SequenceMatcher
from hashlib import sha256
from typing import Any

from .._stock_scope import a_stock_market_for_code

_DEFAULT_START_DATE = "20000101"
_HIGH_CONFIDENCE = 0.70
_REVIEW_CONFIDENCE = 0.62
_CONCEPT_ID = re.compile(r"C[1-9][0-9]*")
_MANUAL_CONFIRMED_PAIRS = frozenset(
    {
        (("crawler_provider", "em", "BK1156"), ("crawler_provider", "ths", "309105")),
        (("crawler_provider", "em", "BK0843"), ("crawler_provider", "em", "BK1649")),
        (("crawler_provider", "em", "BK0581"), ("crawler_provider", "em", "BK1647")),
        (("crawler_provider", "em", "BK1050"), ("crawler_provider", "em", "BK1630")),
        (("crawler_provider", "em", "BK0816"), ("crawler_provider", "em", "BK1051")),
    }
)


@dataclass(frozen=True)
class _Snapshot:
    provider: str
    board_type: str
    board_code: str
    url_id: str
    board_name: str
    category: str
    member_stock_codes: frozenset[str]
    trade_date: str
    start_date: str
    end_date: str


@dataclass(frozen=True)
class _Group:
    concept_id: str
    canonical_name: str
    start_date: str
    end_date: str
    members: tuple[dict[str, str], ...]


class _UnionFind:
    def __init__(self, values: list[int]) -> None:
        self.parent = {value: value for value in values}

    def find(self, value: int) -> int:
        parent = self.parent[value]
        if parent != value:
            self.parent[value] = self.find(parent)
        return self.parent[value]

    def union(self, left: int, right: int) -> None:
        if left in self.parent and right in self.parent:
            left_root = self.find(left)
            right_root = self.find(right)
            if left_root != right_root:
                self.parent[right_root] = left_root

    def component(self, value: int) -> set[int]:
        root = self.find(value)
        return {member for member in self.parent if self.find(member) == root}

    def groups(self) -> list[list[int]]:
        result: dict[int, list[int]] = {}
        for value in self.parent:
            result.setdefault(self.find(value), []).append(value)
        return list(result.values())


def derive_concept_alias_asset(
    trade_date: str,
    snapshots: list[dict[str, Any]],
    manual_decisions: list[dict[str, Any]],
    registry_state: dict[str, Any],
) -> dict[str, Any]:
    """Return alias groups, review candidates, and the updated stable-ID registry.

    The handler consumes normalized provider snapshots. It performs no provider,
    QuoteMux API, network, or storage calls.
    """
    if not isinstance(snapshots, (list, tuple)):
        raise TypeError("concept snapshots must be a sequence")
    if not isinstance(manual_decisions, (list, tuple)):
        raise TypeError("manual alias decisions must be a sequence")
    if not isinstance(registry_state, dict):
        raise TypeError("concept registry state must be a mapping")
    if any(not isinstance(item, dict) for item in snapshots):
        raise TypeError("concept snapshots must be mappings")
    if any(not isinstance(item, dict) for item in manual_decisions):
        raise TypeError("manual alias decisions must be mappings")
    input_receipt = _input_receipt(
        trade_date, snapshots, manual_decisions, registry_state
    )
    actual_date = _date(trade_date) if isinstance(trade_date, str) else ""
    if not actual_date:
        raise ValueError("concept alias trade date must be YYYYMMDD")
    parsed = tuple(sorted((_parse_snapshot(item, actual_date) for item in snapshots), key=_key))
    keys = [_key(item) for item in parsed]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate provider concept snapshot")
    parsed = tuple(item for item in parsed if item.member_stock_codes)
    decisions = tuple(_parse_decision(item) for item in manual_decisions)
    next_id, signature_to_id = _parse_registry(registry_state)

    manual_groups, rejected_pairs = _manual_groups(parsed, decisions)
    for group in manual_groups:
        signature = _signature(group)
        existing_id = signature_to_id.get(signature)
        if existing_id and existing_id != group.concept_id:
            raise ValueError("manual concept ID conflicts with the registry")
        history = [frozenset(old.splitlines()) for old, value in signature_to_id.items() if value == group.concept_id]
        keys = frozenset(signature.splitlines())
        if history and (
            any(old.isdisjoint(keys) for old in history)
            or not any(old <= keys or keys <= old for old in history)
        ):
            raise ValueError("manual concept ID is already assigned to another registry signature")
        signature_to_id[signature] = group.concept_id
    automatic_groups, candidates = _automatic_groups(parsed, manual_groups, rejected_pairs)
    groups, next_id, signature_to_id = _assign_ids(
        [*manual_groups, *automatic_groups], next_id, signature_to_id
    )
    candidates.sort(
        key=lambda item: (
            item["left_provider"], item["left_board_type"], item["left_board_code"],
            item["right_provider"], item["right_board_type"], item["right_board_code"],
        )
    )
    return {
        "groups": [
            {
                "concept_id": group.concept_id,
                "canonical_name": group.canonical_name,
                "start_date": group.start_date,
                "end_date": group.end_date,
                "members": list(group.members),
            }
            for group in groups
        ],
        "candidates": candidates,
        "registry_state": {"next_id": next_id, "signature_to_id": dict(sorted(signature_to_id.items()))},
        "input_receipt": input_receipt,
    }


def _input_receipt(
    trade_date: str,
    snapshots: list[dict[str, Any]] | tuple[dict[str, Any], ...],
    manual_decisions: list[dict[str, Any]] | tuple[dict[str, Any], ...],
    registry_state: dict[str, Any],
) -> dict[str, Any]:
    canonical_snapshots = []
    for item in snapshots:
        snapshot = dict(item)
        member_codes = snapshot.get("member_stock_codes")
        if isinstance(member_codes, (list, tuple, set, frozenset)):
            snapshot["member_stock_codes"] = sorted(
                member_codes, key=lambda value: (type(value).__name__, repr(value))
            )
        canonical_snapshots.append(snapshot)
    canonical_snapshots.sort(
        key=lambda item: tuple(
            (type(item.get(field)).__name__, repr(item.get(field)))
            for field in ("provider", "board_type", "board_code")
        )
    )
    canonical_decisions = sorted(
        (dict(item) for item in manual_decisions),
        key=lambda item: tuple(
            (type(item.get(field)).__name__, repr(item.get(field)))
            for field in ("provider", "board_type", "board_code", "concept_id", "decision")
        ),
    )
    payload = {
        "trade_date": trade_date,
        "snapshots": canonical_snapshots,
        "manual_decisions": canonical_decisions,
        "registry_state": registry_state,
    }

    def encode_supported_collections(value: object) -> object:
        if isinstance(value, (set, frozenset)):
            return sorted(value)
        raise TypeError(f"unsupported concept alias receipt input type: {type(value).__name__}")

    canonical = json.dumps(
        payload,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
        default=encode_supported_collections,
    ).encode("utf-8")
    return {"snapshot_count": len(snapshots), "sha256": sha256(canonical).hexdigest()}


def _parse_snapshot(item: dict[str, Any], trade_date: str) -> _Snapshot:
    required = ("provider", "board_type", "board_code", "board_name", "member_stock_codes")
    if any(not isinstance(item.get(key), str) for key in required[:-1]):
        raise ValueError("concept snapshot identity and name must be strings")
    raw_member_codes = item.get("member_stock_codes")
    if not isinstance(raw_member_codes, (list, tuple, set, frozenset)):
        raise TypeError("concept snapshot members must be a sequence")
    if any(not isinstance(code, str) for code in raw_member_codes):
        raise TypeError("concept snapshot member codes must be strings")
    provider = item["provider"].strip()
    board_type = item["board_type"].strip()
    board_code = item["board_code"].strip()
    board_name = item["board_name"].strip()
    if not provider or not board_type or not board_code or not board_name:
        raise ValueError("concept snapshot identity and name must be non-empty")
    if any("|" in value or _has_record_separator(value) for value in (provider, board_type, board_code)):
        raise ValueError("concept snapshot identity contains a registry separator")
    raw_category = item.get("category", "concept")
    if not isinstance(raw_category, str):
        raise TypeError("concept snapshot category must be a string")
    category = raw_category.strip()
    if category != "concept":
        raise ValueError("concept alias input contains a non-concept catalog row")
    supplied_date = item.get("trade_date", trade_date)
    if not isinstance(supplied_date, str) or _date(supplied_date) != trade_date:
        raise ValueError("concept snapshot trade date does not match request")
    member_markets = item.get("member_markets", {})
    if not isinstance(member_markets, dict):
        raise TypeError("concept snapshot member markets must be a mapping")
    if any(not isinstance(code, str) or not isinstance(market, str) for code, market in member_markets.items()):
        raise TypeError("concept snapshot member markets must map string codes to string venues")
    if any(code not in raw_member_codes for code in member_markets):
        raise ValueError("concept snapshot member venue has no matching member code")
    scoped_codes = [_ordinary_a_code(code, member_markets.get(code, "")) for code in raw_member_codes]
    member_codes = frozenset(code for code in scoped_codes if code)
    start_date = _optional_date(_optional_text(item, "start_date"))
    end_date = _optional_date(_optional_text(item, "end_date"))
    url_id = _optional_text(item, "url_id")
    return _Snapshot(
        provider=provider,
        board_type=board_type,
        board_code=board_code,
        url_id=url_id,
        board_name=board_name,
        category=category,
        member_stock_codes=member_codes,
        trade_date=trade_date,
        start_date=start_date,
        end_date=end_date,
    )


def _parse_decision(item: dict[str, Any]) -> dict[str, str]:
    fields = ("provider", "board_type", "board_code", "concept_id", "canonical_name", "decision")
    if any(not isinstance(item.get(field), str) for field in fields):
        raise ValueError("manual alias decision is malformed")
    decision = {field: item[field].strip() for field in fields}
    if any(not decision[field] for field in ("provider", "board_type", "board_code")):
        raise ValueError("manual alias decision identity must be non-empty")
    if any("|" in decision[field] or _has_record_separator(decision[field]) for field in ("provider", "board_type", "board_code")):
        raise ValueError("manual alias decision identity contains a registry separator")
    if decision["decision"] not in {"confirmed", "rejected"}:
        raise ValueError("manual alias decision must be confirmed or rejected")
    if decision["decision"] == "confirmed":
        if not _CONCEPT_ID.fullmatch(decision["concept_id"]):
            raise ValueError("manual confirmed decision requires a valid concept ID")
        if not decision["canonical_name"]:
            raise ValueError("manual confirmed decision requires a canonical name")
    elif decision["concept_id"] or decision["canonical_name"]:
        raise ValueError("manual rejected decision must not assign a concept ID or canonical name")
    return decision


def _parse_registry(state: dict[str, Any]) -> tuple[int, dict[str, str]]:
    raw_next = state.get("next_id", 1)
    raw_map = state.get("signature_to_id", {})
    if isinstance(raw_next, bool) or not isinstance(raw_next, int) or raw_next < 1:
        raise ValueError("concept registry next_id must be a positive integer")
    if not isinstance(raw_map, dict) or any(
        not isinstance(signature, str)
        or not isinstance(concept_id, str)
        or not _CONCEPT_ID.fullmatch(concept_id)
        for signature, concept_id in raw_map.items()
    ):
        raise ValueError("concept registry signature map is malformed")
    if any(not _valid_signature(signature) for signature in raw_map):
        raise ValueError("concept registry contains a malformed signature")
    # Growth and contraction retain prior signatures. Each ID must form a
    # connected history under the same subset relation used by _assign_ids.
    histories: dict[str, list[frozenset[str]]] = {}
    for signature, concept_id in raw_map.items():
        histories.setdefault(concept_id, []).append(frozenset(signature.splitlines()))
    for history in histories.values():
        # Disjoint signatures can become active simultaneously after a split.
        # They must never share a permanent ID, even via a larger bridge group.
        if any(left.isdisjoint(right) for i, left in enumerate(history) for right in history[i + 1:]):
            raise ValueError("concept registry contains conflicting IDs")
        pending = [history.pop()]
        while pending and history:
            current = pending.pop()
            remaining = []
            for keys in history:
                if current <= keys or keys <= current:
                    pending.append(keys)
                else:
                    remaining.append(keys)
            history = remaining
        if history:
            raise ValueError("concept registry contains conflicting IDs")
    minimum = max((_id_number(value) for value in raw_map.values()), default=0) + 1
    return max(raw_next, minimum), dict(raw_map)


def _manual_groups(
    snapshots: tuple[_Snapshot, ...], decisions: tuple[dict[str, str], ...]
) -> tuple[list[_Group], set[tuple[tuple[str, str, str], tuple[str, str, str]]]]:
    by_key = {_key(item): item for item in snapshots}
    decisions_by_key: dict[tuple[str, str, str], dict[str, str]] = {}
    grouped: dict[str, list[_Snapshot]] = {}
    names: dict[str, str] = {}
    rejected: set[tuple[tuple[str, str, str], tuple[str, str, str]]] = set()
    for decision in sorted(
        decisions,
        key=lambda item: (item["provider"], item["board_type"], item["board_code"]),
    ):
        key = (decision["provider"], decision["board_type"], decision["board_code"])
        snapshot = by_key.get(key)
        if snapshot is None:
            raise ValueError("manual alias decision references an unknown or out-of-scope snapshot")
        if key in decisions_by_key:
            raise ValueError("duplicate or conflicting manual alias decision")
        decisions_by_key[key] = decision
        if decision["decision"] == "rejected":
            rejected.update(tuple(sorted((key, other_key))) for other_key in by_key if other_key != key)
            continue
        concept_id = decision["concept_id"]
        if concept_id in names and names[concept_id] != decision["canonical_name"]:
            raise ValueError("manual concept ID has conflicting canonical names")
        grouped.setdefault(concept_id, []).append(snapshot)
        names[concept_id] = decision["canonical_name"]
    return [_group(concept_id, names[concept_id], members) for concept_id, members in grouped.items()], rejected


def _automatic_groups(
    snapshots: tuple[_Snapshot, ...],
    manual_groups: list[_Group],
    rejected_pairs: set[tuple[tuple[str, str, str], tuple[str, str, str]]],
) -> tuple[list[_Group], list[dict[str, Any]]]:
    assigned = {
        (member["provider"], member["provider_concept_type"], member["provider_concept_code"])
        for group in manual_groups
        for member in group.members
    }
    union = _UnionFind([index for index, item in enumerate(snapshots) if _key(item) not in assigned])
    candidates: list[dict[str, Any]] = []
    for left_index, left in enumerate(snapshots):
        if _key(left) in assigned:
            continue
        for right_index in range(left_index + 1, len(snapshots)):
            right = snapshots[right_index]
            if _key(right) in assigned or _key(left) == _key(right):
                continue
            direct = _direct_alias(left, right)
            name_score = _name_similarity(left.board_name, right.board_name)
            confidence = _confidence(left, right)
            if direct:
                confidence = 1.0
            if confidence < _HIGH_CONFIDENCE and name_score == 1.0:
                confidence = _HIGH_CONFIDENCE
            pair = tuple(sorted((_key(left), _key(right))))
            manual = pair in _MANUAL_CONFIRMED_PAIRS
            rejected = pair in rejected_pairs
            status = "rejected" if rejected else "confirmed" if confidence >= _HIGH_CONFIDENCE or manual or direct else "review" if confidence >= _REVIEW_CONFIDENCE else "ignored"
            if status == "confirmed":
                left_component = union.component(left_index)
                right_component = union.component(right_index)
                crosses_rejection = any(
                    tuple(sorted((_key(snapshots[left_member]), _key(snapshots[right_member])))) in rejected_pairs
                    for left_member in left_component
                    for right_member in right_component
                )
                if crosses_rejection:
                    status = "review"
            if status != "ignored":
                candidates.append(
                    {
                        "left_provider": left.provider,
                        "left_board_type": left.board_type,
                        "left_board_code": left.board_code,
                        "right_provider": right.provider,
                        "right_board_type": right.board_type,
                        "right_board_code": right.board_code,
                        "confidence": confidence,
                        "status": status,
                    }
                )
            if status == "confirmed":
                union.union(left_index, right_index)
    groups = [
        _group("", "", [snapshots[index] for index in indexes])
        for indexes in union.groups()
    ]
    return groups, candidates


def _group(concept_id: str, canonical_name: str, snapshots: list[_Snapshot]) -> _Group:
    names = [item.board_name for item in snapshots if item.board_name]
    actual_name = canonical_name or min(names, key=lambda value: (len(_normalize_name(value)), value))
    members = [
        {
            "provider": item.provider,
            "provider_concept_type": item.board_type,
            "provider_concept_code": item.board_code,
            "provider_concept_name": item.board_name,
            "start_date": item.start_date,
            "end_date": item.end_date,
        }
        for item in sorted(snapshots, key=lambda value: _key(value))
    ]
    actual_start = _group_start(members) or _name_start(actual_name)
    if not actual_start:
        actual_start = next((_name_start(item["provider_concept_name"]) for item in members if _name_start(item["provider_concept_name"])), "")
    actual_start = actual_start or _DEFAULT_START_DATE
    for member in members:
        if not member["start_date"]:
            member["start_date"] = actual_start
    end_values = [item["end_date"] for item in members]
    actual_end = "" if any(not value for value in end_values) else max(end_values, default="")
    return _Group(concept_id, actual_name, actual_start, actual_end, tuple(members))


def _assign_ids(groups: list[_Group], next_id: int, signature_to_id: dict[str, str]) -> tuple[list[_Group], int, dict[str, str]]:
    old = dict(signature_to_id)
    old_keys = {signature: frozenset(signature.splitlines()) for signature in old}
    histories: dict[str, list[frozenset[str]]] = {}
    for signature, value in old.items():
        histories.setdefault(value, []).append(old_keys[signature])
    ordered = sorted(groups, key=lambda group: (group.start_date or "99999999", _normalize_name(group.canonical_name), _signature(group)))
    used: set[str] = set()
    reserved = set(old.values())
    # A split must not let a new subset take the ID of an exact match
    # that happens to sort later. Historical bindings are immutable.
    exact_ids = [old[_signature(group)] for group in ordered if _signature(group) in old]
    if len(set(exact_ids)) != len(exact_ids):
        raise ValueError("active concept signatures have conflicting IDs")
    claimed = set(exact_ids)
    result: list[_Group] = []
    for group in ordered:
        signature = _signature(group)
        concept_id = old.get(signature, "")
        if not concept_id:
            keys = frozenset(signature.splitlines())
            choices: list[tuple[int, int, str]] = []
            for previous, previous_id in old.items():
                if previous_id in used or previous_id in claimed:
                    continue
                previous_keys = old_keys[previous]
                if any(keys.isdisjoint(prior) for prior in histories[previous_id]):
                    continue
                if previous_keys and previous_keys.issubset(keys):
                    choices.append((0, -len(previous_keys), previous_id))
                elif keys and keys.issubset(previous_keys):
                    choices.append((1, -len(keys), previous_id))
            concept_id = min(choices, key=lambda value: (value[0], value[1], _id_number(value[2])))[2] if choices else ""
        if not concept_id:
            while f"C{next_id}" in used | reserved:
                next_id += 1
            concept_id = f"C{next_id}"
            next_id += 1
        used.add(concept_id)
        signature_to_id[signature] = concept_id
        result.append(_Group(concept_id, group.canonical_name, group.start_date, group.end_date, group.members))
    next_id = max(next_id, max((_id_number(value) for value in signature_to_id.values()), default=0) + 1)
    return result, next_id, signature_to_id


def _signature(group: _Group) -> str:
    values = sorted(f"{item['provider']}|{item['provider_concept_type']}|{item['provider_concept_code']}" for item in group.members)
    return "\n".join(values)


def _confidence(left: _Snapshot, right: _Snapshot) -> float:
    if left.member_stock_codes and right.member_stock_codes:
        member_score = len(left.member_stock_codes & right.member_stock_codes) / len(left.member_stock_codes | right.member_stock_codes)
    else:
        member_score = 0.0
    name_score = _name_similarity(left.board_name, right.board_name)
    if member_score == 1.0:
        return 1.0
    return round(member_score * 0.8 + name_score * 0.2, 6)


def _direct_alias(left: _Snapshot, right: _Snapshot) -> bool:
    if left.provider == right.provider or left.board_type != right.board_type:
        return False
    left_keys = {value for value in (left.board_code, left.url_id) if value}
    right_keys = {value for value in (right.board_code, right.url_id) if value}
    return bool(left_keys & right_keys)


def _name_similarity(left: str, right: str) -> float:
    left_name = _normalize_name(left)
    right_name = _normalize_name(right)
    if not left_name or not right_name:
        return 0.0
    if left_name == right_name:
        return 1.0
    if left_name in right_name or right_name in left_name:
        return 0.86
    return SequenceMatcher(None, left_name, right_name).ratio()


def _normalize_name(value: str) -> str:
    normalized = re.sub(r"[\s·・（）()\[\]【】\-_/]+", "", value.upper())
    for suffix in ("概念", "板块", "行业"):
        normalized = normalized.removesuffix(suffix)
    return normalized


def _ordinary_a_code(value: Any, supplied_market: str = "") -> str:
    if not isinstance(value, str):
        raise TypeError("concept member code must be a string")
    code = value.strip()
    if not re.fullmatch(r"[0-9]{1,6}", code):
        raise ValueError("concept member code is malformed")
    code = code.zfill(6)
    market = a_stock_market_for_code(code)
    if market is None:
        return ""
    supplied_market = supplied_market.strip().upper()
    venues = {"SH": "SHSE", "SHSE": "SHSE", "SSE": "SHSE", "SZ": "SZSE", "SZSE": "SZSE", "XSHE": "SZSE", "XSHG": "SHSE"}
    venue = venues.get(supplied_market, "")
    if supplied_market and not venue:
        raise ValueError("concept member venue is invalid")
    if venue and venue != market:
        return ""
    return code


def _group_start(members: list[dict[str, str]]) -> str:
    values = [member["start_date"] for member in members if member["start_date"]]
    if not values:
        return ""
    real = [value for value in values if value != _DEFAULT_START_DATE]
    return max(real) if real else min(values)


def _name_start(value: str) -> str:
    match = re.search(r"(20[0-9]{2}).*?(年报|四季报|一季报|中报|二季报|三季报)", value)
    if match is None:
        return ""
    year = int(match.group(1))
    return {
        "年报": f"{year + 1}0101",
        "四季报": f"{year + 1}0101",
        "一季报": f"{year}0401",
        "中报": f"{year}0701",
        "二季报": f"{year}0701",
        "三季报": f"{year}1001",
    }[match.group(2)]


def _date(value: str) -> str:
    text = value.strip()
    if re.fullmatch(r"[0-9]{8}", text):
        iso_text = f"{text[:4]}-{text[4:6]}-{text[6:8]}"
    elif re.fullmatch(r"[0-9]{4}-[0-9]{2}-[0-9]{2}", text):
        iso_text = text
    else:
        return ""
    try:
        return date.fromisoformat(iso_text).strftime("%Y%m%d")
    except ValueError:
        return ""


def _optional_date(value: str) -> str:
    if not value:
        return ""
    result = _date(value)
    if not result:
        raise ValueError("concept snapshot dates must be YYYYMMDD")
    return result


def _id_number(value: str) -> int:
    return int(value[1:]) if _CONCEPT_ID.fullmatch(value) else 0


def _key(item: _Snapshot) -> tuple[str, str, str]:
    return item.provider, item.board_type, item.board_code


def _valid_signature(value: str) -> bool:
    if any(char in value for char in "\r\v\f\x1c\x1d\x1e\x85\u2028\u2029"):
        return False
    parts = value.split("\n")
    if not parts:
        return False
    for part in parts:
        fields = part.split("|")
        if len(fields) != 3 or any(not field or field.strip() != field for field in fields):
            return False
    return parts == sorted(set(parts))


def _has_record_separator(value: str) -> bool:
    return any(char in value for char in "\n\r\v\f\x1c\x1d\x1e\x85\u2028\u2029")


def _optional_text(item: dict[str, Any], key: str) -> str:
    value = item.get(key, "")
    if not isinstance(value, str):
        raise TypeError(f"concept snapshot {key} must be a string")
    return value.strip()


def _text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""
