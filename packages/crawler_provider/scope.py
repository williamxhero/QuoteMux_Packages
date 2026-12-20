from __future__ import annotations

import re


# Ordinary Shanghai and Shenzhen A-share prefixes.  B shares, Beijing shares,
# Hong Kong codes, indices and other products are outside this provider's scope.
PUBLIC_A_SHARE_CODE_PATTERN = re.compile(
    r"(?:000|001|002|003|300|301|302|600|601|603|605|688)\d{3}"
)


def is_in_scope_a_share(code: object) -> bool:
    return bool(PUBLIC_A_SHARE_CODE_PATTERN.fullmatch(str(code).strip()))
