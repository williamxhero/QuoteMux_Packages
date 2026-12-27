"""Public ordinary A-share scope predicate for crawler providers.

Keep this package-level entry point aligned with QuoteMux's shared stock scope.
It deliberately exposes only the boolean predicate used by crawler readers and
does not infer an exchange for an out-of-scope code.
"""

from quotemux.stock_scope import stock_in_scope


def is_in_scope_a_share(code: object) -> bool:
    """Return whether *code* is a six-digit Shanghai/Shenzhen ordinary A share."""

    return stock_in_scope(code)
