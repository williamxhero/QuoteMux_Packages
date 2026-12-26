"""Offline comparison of the pinned 2026-11-19 phields L2 archive.

No runtime provider, network access, production writes or source approval.
"""

from ._review import review
from ._contract import check_delivery_contract, contract_evidence, write_contract_evidence

__all__ = ["check_delivery_contract", "contract_evidence", "review", "write_contract_evidence"]
