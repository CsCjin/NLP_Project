# v5_quality_summary

## Overall

| version | correctness | faithfulness | completeness | citation | refusal | language | conciseness | composite |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| v4 | 0.5000 | 0.9915 | 0.4831 | 0.9831 | 0.7288 | 1.0000 | 0.9576 | **0.8063** |
| v5.1 | 0.5000 | 0.9915 | 0.4831 | 0.9831 | 0.7203 | 1.0000 | 0.9746 | **0.8075** |
| v5.2 | 0.5254 | 1.0000 | 0.5085 | 0.9831 | 0.7203 | 1.0000 | 0.9576 | **0.8136** |
| v5.3 | 0.6186 | 0.9915 | 0.6017 | 0.9407 | 0.8136 | 1.0000 | 0.9322 | **0.8426** |

## Stage deltas

| stage | composite | correctness | completeness | citation | refusal |
|---|---:|---:|---:|---:|---:|
| v5.1_vs_v4 | +0.0012 | +0.0000 | +0.0000 | +0.0000 | -0.0085 |
| v5.2_vs_v5.1 | +0.0061 | +0.0254 | +0.0254 | +0.0000 | +0.0000 |
| v5.3_vs_v5.2 | +0.0291 | +0.0932 | +0.0932 | -0.0424 | +0.0932 |

## Rule metrics

| version | citation_present | citation_valid | language_ok | refusal_detected | must_keep | retry_rate |
|---|---:|---:|---:|---:|---:|---:|
| v4 | 0.9915 | 0.9915 | 1.0000 | 0.3390 | 0.7121 | 0.0000 |
| v5.1 | 0.9915 | 0.9915 | 1.0000 | 0.3559 | 0.7111 | 0.0000 |
| v5.2 | 0.9746 | 0.9746 | 1.0000 | 0.3475 | 0.7145 | 0.0000 |
| v5.3 | 0.9831 | 0.9831 | 1.0000 | 0.3475 | 0.7343 | 0.6610 |

## Stage details

### v5.1 vs v4

- Improved: q012, q013, q021, q042, q064, q066, q067, q099, q101, q112
- Degraded: q016, q019, q023, q045, q068, q079, q082, q089
- Cases: 118 → 118

### v5.2 vs v5.1

- Improved: q014, q016, q019, q023, q027, q044, q045, q053, q068, q073, q089, q103, q105
- Degraded: q013, q041, q042, q064, q065, q067, q070, q099, q101, q110, q111
- Cases: 118 → 118

### v5.3 vs v5.2

- Improved: q003, q005, q010, q013, q016, q022, q025, q038, q041, q044, q053, q064, q065, q067, q068, q071, q074, q095, q108, q110
- Degraded: q006, q023, q040, q069, q073, q075, q078, q094, q103, q105, q112
- Cases: 118 → 118

## Settings

- `v4`: one-pass generation (use_critic=False)
- `v5.1`: critic on, trigger=always, max_rounds=1, no selector, no retry
- `v5.2`: critic + draft/revised selector, no retry
- `v5.3`: critic + selector + evidence-aware retrieval retry

## Interpretation

- v5.1 adds the bounded critic loop and is effectively neutral on the
  primary dimensions; it is the infrastructure stage.
- v5.2 adds draft/revised selection and improves correctness and
  completeness by about 2.5 points each.
- v5.3 adds evidence-aware retrieval retry and improves correctness,
  completeness and refusal by about 9.3 points each. Citation accuracy
  and conciseness decline, so this is an accuracy-oriented trade-off.
- The composite score improves at every stage; no stage is reverted.
