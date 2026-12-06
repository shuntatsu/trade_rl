# Public Hyperliquid metadata conformance fixture

- Source: public read-only `POST https://api.hyperliquid.xyz/info`, request JSON `{"type":"meta"}` (standard mainnet DEX).
- Retrieved 2026-12-04 JST; no credentials, account address, orders, or trading request.
- Exact response: `mainnet-meta-20261204.json`, 17,693 bytes.
- SHA-256: `8dbe94dff7c1b7c03f589a191d89f254cd82fd472612c4105f546d45be17075f`.
- API specification: [Perpetuals](https://hyperliquid.gitbook.io/hyperliquid-docs/for-developers/api/info-endpoint/perpetuals.md), retrieved Markdown SHA-256 `7005067fade13f2b1b1d2a3364ccae6e32c1edf46565f652b2bc3afd915ac1a7`.

The response contains 235 universe entries and seven margin tables. Preserve the raw response bytes; do not normalize, reorder or refresh it implicitly. The tests admit five selected assets and check their exact lot sizes, table boundaries and independently integrated maintenance rates. The validity window and notionals used in tests are synthetic; the fixture does not establish historical availability, price data, trade execution or economic authority. The documentation's illustrative meta example omits some table references; missing references are still refused. The metadata parser can admit mixed-case venue names, but the native account identifier and selected leverage constraints remain more restrictive. Source SHA-256 pins identify content, not signed venue attestations.
