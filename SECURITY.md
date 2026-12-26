# Security

onprem-ai-kit is a local planning calculator. It does not serve models, open network ports, or store credentials.

## What it does not protect against

- A plan that is treated as a purchase order without a hardware measurement
- Catalog data that drifts from a vendor datasheet
- Secrets pasted into scenario files or issue reports

## Reporting a vulnerability

Email the maintainer through the GitHub security advisory form for this repository, or open a private report if GitHub advisories are enabled.

Please include:

- The version or commit
- The command or scenario file, with secrets removed
- Whether the issue is a crash, a path traversal in `plan --output`, or a supply-chain concern

Do not include real client data.

## Supported versions

| Version | Supported |
| --- | --- |
| 0.1.x | Yes |
