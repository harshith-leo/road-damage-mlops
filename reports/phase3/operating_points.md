# Operating points

Balanced maximizes F1 per class; review maximizes F2 at confidence no higher than balanced. IoU 0.50.

Test numbers are descriptive and use saved records, without additional inference.

## val

| Point | Class | Instances | Threshold | Precision | Recall | F1 | False positives/image |
|---|---|---:|---:|---:|---:|---:|---:|
| balanced | D00 | 228 | 0.1502 | 0.3255 | 0.3026 | 0.3136 | 0.1237 |
| balanced | D10 (insufficient data, do not compare models on it) | 8 | 0.0111 | 0.0380 | 0.3750 | 0.0690 | 0.0657 |
| balanced | D20 | 262 | 0.2430 | 0.6126 | 0.5191 | 0.5620 | 0.0744 |
| balanced | D40 | 306 | 0.1814 | 0.4797 | 0.3856 | 0.4275 | 0.1107 |
| review | D00 | 228 | 0.0621 | 0.1891 | 0.4737 | 0.2703 | 0.4005 |
| review | D10 (insufficient data, do not compare models on it) | 8 | 0.0111 | 0.0380 | 0.3750 | 0.0690 | 0.0657 |
| review | D20 | 262 | 0.1857 | 0.5307 | 0.5611 | 0.5455 | 0.1125 |
| review | D40 | 306 | 0.0589 | 0.2418 | 0.5752 | 0.3404 | 0.4775 |

## test

| Point | Class | Instances | Threshold | Precision | Recall | F1 | False positives/image |
|---|---|---:|---:|---:|---:|---:|---:|
| balanced | D00 | 173 | 0.1502 | 0.3277 | 0.3353 | 0.3314 | 0.1029 |
| balanced | D10 (insufficient data, do not compare models on it) | 9 | 0.0111 | 0.0286 | 0.4444 | 0.0537 | 0.1176 |
| balanced | D20 | 275 | 0.2430 | 0.6434 | 0.6036 | 0.6229 | 0.0796 |
| balanced | D40 | 239 | 0.1814 | 0.4554 | 0.3849 | 0.4172 | 0.0952 |
| review | D00 | 173 | 0.0621 | 0.1647 | 0.4798 | 0.2452 | 0.3642 |
| review | D10 (insufficient data, do not compare models on it) | 9 | 0.0111 | 0.0286 | 0.4444 | 0.0537 | 0.1176 |
| review | D20 | 275 | 0.1857 | 0.5517 | 0.6400 | 0.5926 | 0.1237 |
| review | D40 | 239 | 0.0589 | 0.2202 | 0.5649 | 0.3169 | 0.4135 |
