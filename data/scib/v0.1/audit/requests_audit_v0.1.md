# Requests SCIB audit pack (v0.1)

**Label policy reminder:** T3/T4 in this slice are **bronze static proxies**, not observed test failures. Audit for schema/plausibility and proxy quality; do not treat accept rates as gold behavioral ground truth.

| # | sample_id | changed_files | T1+# | T2+# | T3+# (proxy) | T4+# (proxy) | T3 plausible? | Notes | Decision |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | `psf/requests::0e28c8f1::16b418b4` | 1 (requests/models.py) | 648 | 9 | 7 | 216 |  |  | pending |
| 2 | `psf/requests::147c8511::6e5b15d5` | 2 (requests/sessions.py, tests/test_requests.py) | 654 | 106 | 7 | 216 |  |  | pending |
| 3 | `psf/requests::16b418b4::4d394574` | 1 (requests/__version__.py) | 592 | 57 | 0 | 1 |  |  | pending |
| 4 | `psf/requests::1dcf3b71::da9996fe` | 1 (requests/__version__.py) | 592 | 57 | 0 | 1 |  |  | pending |
| 5 | `psf/requests::2c193bda::8112fcc7` | 6 (requests/adapters.py, requests/auth.py, requests/models.py (+3)) | 654 | 210 | 29 | 260 |  |  | pending |
| 6 | `psf/requests::2d551768::2a6f290b` | 31 (requests/__init__.py, requests/__version__.py, requests/_internal_utils.py (+28)) | 679 | 0 | 55 | 273 |  |  | pending |
| 7 | `psf/requests::2ecdb685::dfe46c1b` | 1 (requests/utils.py) | 626 | 355 | 22 | 115 |  |  | pending |
| 8 | `psf/requests::30222533::74ea7cf7` | 2 (requests/sessions.py, tests/test_requests.py) | 653 | 10 | 7 | 216 |  |  | pending |
| 9 | `psf/requests::4d394574::bda7f017` | 1 (requests/models.py) | 648 | 8 | 7 | 216 |  |  | pending |
| 10 | `psf/requests::51716c4e::87d63de8` | 1 (requests/__version__.py) | 593 | 28 | 0 | 1 |  |  | pending |
| 11 | `psf/requests::60865f21::e36f3459` | 3 (requests/_internal_utils.py, requests/utils.py, tests/test_requests.py) | 651 | 58 | 22 | 114 |  |  | pending |
| 12 | `psf/requests::61c324da::16a17a3c` | 1 (setup.py) | 5 | 289 | 0 | 5 |  |  | pending |
| 13 | `psf/requests::678fca84::e9fa2e2d` | 1 (setup.py) | 5 | 603 | 0 | 5 |  |  | pending |
| 14 | `psf/requests::6e5b15d5::22db55a8` | 1 (requests/api.py) | 479 | 128 | 0 | 9 |  |  | pending |
| 15 | `psf/requests::7104ad4b::c57f1f0c` | 2 (requests/__init__.py, setup.py) | 655 | 1 | 49 | 271 |  |  | pending |
| 16 | `psf/requests::73793ce4::0e28c8f1` | 1 (setup.py) | 5 | 50 | 0 | 5 |  |  | pending |
| 17 | `psf/requests::74ea7cf7::147c8511` | 1 (requests/__version__.py) | 594 | 329 | 0 | 1 |  |  | pending |
| 18 | `psf/requests::7f694b79::26bea1e4` | 1 (requests/adapters.py) | 629 | 1 | 7 | 216 |  |  | pending |
| 19 | `psf/requests::87d63de8::f2629e9e` | 1 (requests/adapters.py) | 629 | 274 | 7 | 216 |  |  | pending |
| 20 | `psf/requests::a5e7169e::210095fd` | 2 (requests/utils.py, tests/test_utils.py) | 643 | 249 | 21 | 114 |  |  | pending |
| 21 | `psf/requests::cb233a10::79f2ec3a` | 1 (requests/utils.py) | 622 | 84 | 21 | 114 |  |  | pending |
| 22 | `psf/requests::cdbc2e27::fecf3dc4` | 1 (requests/sessions.py) | 650 | 97 | 0 | 31 |  |  | pending |
| 23 | `psf/requests::d3d50443::b639e66c` | 1 (setup.py) | 5 | 275 | 0 | 5 |  |  | pending |
| 24 | `psf/requests::da9996fe::73793ce4` | 2 (requests/__init__.py, setup.py) | 655 | 50 | 0 | 8 |  |  | pending |
| 25 | `psf/requests::e90852d2::7f694b79` | 3 (requests/_internal_utils.py, requests/utils.py, tests/test_requests.py) | 652 | 21 | 0 | 272 |  |  | pending |

## Automated sanity notes

- Samples in pack: 25
- Manifest: `data/scib/v0.1/requests/manifest.json`
- Fill Decision with `accept` / `reject` / `ambiguous` after review.
- Real-repo exit for *behavioral* claims still requires gold/silver T3.

