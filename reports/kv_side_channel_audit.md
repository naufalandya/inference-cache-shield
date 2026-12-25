# KV-Cache Prefix Timing Side-Channel Verification Audit

- **Generated**: 2026-12-25 19:26:14 UTC
- **Methodology**: Interleaved victim-matching vs. control prefix probes measured via high-resolution `time.perf_counter()` across real NumPy KV-projection blocks; evaluated with two-sided Welch's t-test and Mann-Whitney ROC-AUC.

| KV Pool Mode | Samples / Class | Target Mean (ms) | Control Mean (ms) | Delta (ms) | Welch's t | p-value | ROC-AUC | Verdict | Mitigation Verified |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `shared_vulnerable` | 60 | 0.0014 | 0.4050 | 0.4036 | 20.11 | 4.323e-28 | 1.0000 | **LEAKY** | NO |
| `tenant_isolated` | 60 | 0.4296 | 0.4964 | 0.0668 | 1.24 | 2.181e-01 | 0.5596 | **SAFE** | YES |
| `constant_time_padded` | 60 | 1.1050 | 1.1046 | -0.0004 | -1.16 | 2.510e-01 | 0.4897 | **SAFE** | YES |

## Audit Findings

- **`shared_vulnerable`** (LEAKY): Statistically significant timing channel detected: attacker can distinguish victim-cached prefixes from uncached prefixes.
- **`tenant_isolated`** (SAFE): No statistically significant cross-tenant prefix timing leakage detected; hit/miss probe distributions overlap.
- **`constant_time_padded`** (SAFE): No statistically significant cross-tenant prefix timing leakage detected; hit/miss probe distributions overlap.
