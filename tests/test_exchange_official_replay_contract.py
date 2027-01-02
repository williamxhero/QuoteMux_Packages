import inspect
import json
from pathlib import Path
from typing import get_type_hints

import pytest

from quotemux_packages.exchange_official import (
    ExchangeCaptureError,
    StockCatalogAuthorityReplayRequest,
    replay_stock_catalog_authority,
)


def test_package_manifest_declares_typed_replay_capability() -> None:
    manifest_path = Path(__file__).resolve().parents[1] / "packages/exchange_official/quotemux_package.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    capability = next(item for item in manifest["capabilities"] if item["capability_id"] == "stocks.catalog.authority.replay")

    assert capability["handler_name"] == "replay_stock_catalog_authority"
    assert manifest["handler_targets"][capability["handler_name"]] == (
        "quotemux_packages.exchange_official:replay_stock_catalog_authority"
    )
    parameters = tuple(inspect.signature(replay_stock_catalog_authority).parameters.values())
    assert tuple(parameter.name for parameter in parameters) == (
        "manifest_path", "evidence_root", "capture_sha256", "package_version",
        "contract_version", "exchanges",
    )
    hints = get_type_hints(replay_stock_catalog_authority)
    assert hints["manifest_path"] is Path
    assert hints["capture_sha256"] is str
    assert hints["exchanges"] == tuple[str, ...]


@pytest.mark.parametrize(
    "field,value",
    [("package_version", "9.9.9"), ("contract_version", "wrong-contract")],
)
def test_replay_rejects_version_binding_mismatch(tmp_path: Path, field: str, value: str) -> None:
    values = {
        "manifest_path": tmp_path / "manifest.json",
        "evidence_root": tmp_path,
        "capture_sha256": "0" * 64,
        "package_version": "0.1.0",
        "contract_version": "exchange-official-lifecycle-v1",
        "exchanges": ("SHSE", "SZSE"),
    }
    values[field] = value

    with pytest.raises(ExchangeCaptureError, match="version"):
        replay_stock_catalog_authority(**{
            "manifest_path": values["manifest_path"], "evidence_root": values["evidence_root"],
            "capture_sha256": values["capture_sha256"], "package_version": values["package_version"],
            "contract_version": values["contract_version"], "exchanges": values["exchanges"],
        })


def test_replay_rejects_manifest_redirect_and_scope_mismatch(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({
        "provider": "exchange_official",
        "contract_version": "exchange-official-lifecycle-v1",
        "format_version": "exchange-official-stock-authority-capture-v1",
        "scope": {"exchanges": ["SHSE", "SZSE"], "security_type": "A_SHARE", "lifecycle": ["L", "P", "D"]},
    }), encoding="utf-8")
    request = StockCatalogAuthorityReplayRequest(
        manifest, tmp_path, "0" * 64, "0.1.0", "exchange-official-lifecycle-v1", ("SHSE",),
    )
    with pytest.raises(ExchangeCaptureError, match="scope"):
        replay_stock_catalog_authority(request.manifest_path, request.evidence_root, request.capture_sha256,
                                       request.package_version, request.contract_version, request.exchanges)

    linked_root = tmp_path / "linked-root"
    linked_root.symlink_to(tmp_path, target_is_directory=True)
    linked_request = StockCatalogAuthorityReplayRequest(
        linked_root / "manifest.json", linked_root, "0" * 64, "0.1.0",
        "exchange-official-lifecycle-v1", ("SHSE", "SZSE"),
    )
    with pytest.raises(ExchangeCaptureError, match="symlinks"):
        replay_stock_catalog_authority(linked_request.manifest_path, linked_request.evidence_root,
                                       linked_request.capture_sha256, linked_request.package_version,
                                       linked_request.contract_version, linked_request.exchanges)
