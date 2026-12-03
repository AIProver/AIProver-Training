# Semantic correctness (step2c-style, judge = gpt-5.6-sol, K=1)

FL-FL: candidate vs Mizar/informal gold (full/partial/no). NL-NL: candidate informalized vs the informal spec (yes/no). sem-strict = FL full AND NL yes. end-to-end = compiled AND sem-strict.

## gauss

| domain | n | FL full | FL partial | FL no | NL yes | sem-strict | type ok | end-to-end |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| algebraic_structures | 200 | 51/200 (25.5%) | 0 | 149 | 104/200 (52.0%) | 47/200 (23.5%) | 185/200 (92.5%) | 44/200 (22.0%) |
| foundations_logic | 471 | 104/471 (22.1%) | 1 | 366 | 138/471 (29.3%) | 76/471 (16.1%) | 454/471 (96.4%) | 74/471 (15.7%) |
| number_theory | 100 | 35/100 (35.0%) | 0 | 65 | 62/100 (62.0%) | 33/100 (33.0%) | 90/100 (90.0%) | 33/100 (33.0%) |
| ALL | 771 | 190/771 (24.6%) | 1 | 580 | 304/771 (39.4%) | 156/771 (20.2%) | 729/771 (94.6%) | 151/771 (19.6%) |

## numina

| domain | n | FL full | FL partial | FL no | NL yes | sem-strict | type ok | end-to-end |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| algebraic_structures | 200 | 64/200 (32.0%) | 0 | 136 | 145/200 (72.5%) | 60/200 (30.0%) | 200/200 (100.0%) | 60/200 (30.0%) |
| foundations_logic | 471 | 128/471 (27.2%) | 0 | 343 | 207/471 (43.9%) | 97/471 (20.6%) | 471/471 (100.0%) | 97/471 (20.6%) |
| number_theory | 100 | 38/100 (38.0%) | 0 | 62 | 70/100 (70.0%) | 35/100 (35.0%) | 100/100 (100.0%) | 35/100 (35.0%) |
| ALL | 771 | 230/771 (29.8%) | 0 | 541 | 422/771 (54.7%) | 192/771 (24.9%) | 771/771 (100.0%) | 192/771 (24.9%) |
