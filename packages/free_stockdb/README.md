# free-stockdb source package

This package is deliberately bounded to `stocks.quotes.daily` with explicit
ordinary Shanghai/Shenzhen A-share codes and one exact historical date. B
shares, Hong Kong stocks, and Beijing Stock Exchange stocks are rejected
before the local HTTP endpoint is called:

`GET http://HOST:PORT/?cmd=get&t=日k:CODE:YYYYMMDD`

The response is decoded as MessagePack. The default endpoint is
`127.0.0.1:7899`; QuoteMux source-instance `host` and `port` values override it.
The provider does not import free-stockdb's native `.so`/SDK and does not
perform range or latest-date queries. Volume and amount retain the source units
(shares and yuan).

Set `FREE_STOCKDB_EVIDENCE_ROOT` to record a diagnostic manifest for a failed or empty request. It identifies the stock and date. Failure records include the exception class. Response bodies, headers and exception messages stay out of the manifest.
