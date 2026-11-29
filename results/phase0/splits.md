# Splits (small = longest side <= 40px on 1920x1080)

| split | cameras | images | objects | small objects | small ratio |
|---|---:|---:|---:|---:|---:|
| original train | 70 | 145419 | 1662327 | 493708 | 0.297 |
| original val | 45 | 18155 | 225327 | 79292 | 0.352 |
| subset train (1/5) | 70 | 29249 | 333959 | 98846 | 0.296 |
| holdout train | 56 | 111107 | 1260842 | 363694 | 0.288 |
| holdout val | 33 | 12654 | 156859 | 51603 | 0.329 |
| holdout test (unseen cameras) | 14 | 39813 | 469953 | 157703 | 0.336 |
| tune train (S-tune) | 70 | 24313 | 278686 | 82294 | 0.295 |
| tune val (S-tune, held-out dates) | 68 | 4936 | 55273 | 16552 | 0.299 |

hold-out cameras (14): BC1000901, BC1001101, BC2000103, BC2000104, BC2000301, SC0001201, SC0001202, SC0004002, SC0004602, SC0013304, SC5798501, SC5801404, SC5863302, SC5863304
