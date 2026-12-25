# Security Policy

## Supported Versions

| Version | Supported |
| ------- | --------- |
| 0.1.x   | Yes       |

## Reporting a Vulnerability

If you discover a security vulnerability in `inference-cache-shield` (such as a tenant-isolation bypass, canary verification flaw, or side-channel detection blind spot), please report it responsibly:

1. **Do not** open a public issue with exploit details before a fix is available.
2. Submit a private security advisory through the repository's Security tab or contact the maintainers directly with:
   - Affected component (`domain`, `application`, `infrastructure`, or `interfaces`)
   - Minimal reproduction script or failing `pytest` case
   - Impact assessment and suggested remediation if available
3. We aim to acknowledge reports within 48 hours and publish a patched release with regression tests once verified.

## Security Design Guarantees

- All cache namespace derivation and canary verification use `hmac.new(..., hashlib.sha256)` and `hmac.compare_digest`.
- Production deployments should always supply a high-entropy `master_secret` via environment/KMS configuration and never rely on default development keys.
