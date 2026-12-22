# Historical partial candidate provider

This package reads an explicitly configured archive of partial daily quote candidates. It exposes `stocks.quotes.daily_candidate_partial` and does not provide the formal `stocks.quotes.daily` capability.

Set `QUOTEMUX_HISTORICAL_PARTIAL_DAILY_CANDIDATE_ROOT` to one or more absolute batch directories. Each directory must contain `rows.json` and `manifest.json`. The manifest must keep `formal_admission=false` and `production_write=false`. Missing numeric fields remain `None`. Zero-volume placeholder rows are filtered unless `QUOTEMUX_HISTORICAL_PARTIAL_INCLUDE_ZERO_VOLUME=1` is set.
