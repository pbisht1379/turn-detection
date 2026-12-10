# Dataset recon

**270,946 rows**


## Label balance

- complete (endpoint_bool=True): 49.6%
- synthetic: 82.4%
- midfiller: 52.2%   endfiller: 33.5%   _(of the 215,065 rows that carry filler annotation)_

## Filler annotation coverage

55,881 of 270,946 rows (20.6%) have `midfiller`/`endfiller` = NULL. That is missing annotation, not `False`: whole source corpora never carried the field. Such rows are counted as `unannotated` below and never folded into `=False`.

| dataset | unannotated | of which real audio |
|---|---:|---:|
| liva_1 | 30,922 | 30,922 |
| midcentury_1 | 8,489 | 8,489 |
| mundo_1 | 3,986 | 3,986 |
| human_5 | 3,527 | 3,527 |
| rime_2 | 3,505 | 0 |
| orpheus_endfiller_1 | 1,661 | 0 |
| orpheus_grammar_1 | 1,570 | 0 |
| orpheus_midfiller_1 | 1,542 | 0 |
| human_convcollector_1 | 679 | 679 |

**47,603 of 47,603 real-audio rows (100%) are unannotated** -- so every filler-conditioned slice below describes synthetic audio only.

## The money slice: label rate conditioned on fillers

| slice | n | P(complete) |
|---|---:|---:|
| all | 270,946 | 49.6% |
| endfiller=True | 72,052 | 0.0% |
| endfiller=False | 143,013 | 74.6% |
| endfiller unannotated | 55,881 | 49.4% |
| midfiller=True | 112,195 | 48.1% |
| midfiller=False | 102,870 | 51.3% |
| real audio only | 47,603 | 49.7% |
| hin | 12,006 | 49.3% |
| hin & endfiller | 4,146 | 0.0% |
| hin & real | 0 | - |

## Rows per language

| lang | n | %complete | %synthetic |
|---|---:|---:|---:|
| eng | 65,802 | 49.3% | 33.7% |
| spa | 16,033 | 49.6% | 75.1% |
| rus | 12,966 | 49.3% | 100.0% |
| por | 12,792 | 49.2% | 100.0% |
| nld | 12,518 | 49.9% | 100.0% |
| deu | 12,058 | 49.6% | 100.0% |
| hin | 12,006 | 49.3% | 100.0% |
| fra | 11,511 | 49.4% | 100.0% |
| pol | 8,497 | 49.1% | 100.0% |
| tur | 8,213 | 50.0% | 100.0% |
| kor | 8,164 | 49.9% | 100.0% |
| zho | 8,159 | 49.7% | 100.0% |
| ind | 8,089 | 50.0% | 100.0% |
| ben | 8,006 | 50.1% | 100.0% |
| vie | 7,991 | 49.9% | 100.0% |
| nor | 7,972 | 49.6% | 100.0% |
| fin | 7,939 | 50.1% | 100.0% |
| ara | 7,396 | 50.0% | 100.0% |
| jpn | 7,389 | 50.0% | 100.0% |
| ukr | 7,280 | 50.6% | 100.0% |
| ita | 7,192 | 49.0% | 100.0% |
| dan | 6,558 | 49.6% | 100.0% |
| mar | 6,415 | 49.3% | 100.0% |

## Rows per source dataset

| dataset | n | %complete | %synthetic | langs |
|---|---:|---:|---:|---:|
| chirp3_1 | 146,627 | 49.5% | 100.0% | 14 |
| chirp3_2 | 67,646 | 49.9% | 100.0% | 9 |
| liva_1 | 30,922 | 49.8% | 0.0% | 1 |
| midcentury_1 | 8,489 | 48.3% | 0.0% | 1 |
| mundo_1 | 3,986 | 49.9% | 0.0% | 1 |
| human_5 | 3,527 | 51.6% | 0.0% | 1 |
| rime_2 | 3,505 | 45.7% | 100.0% | 1 |
| orpheus_endfiller_1 | 1,661 | 48.4% | 100.0% | 1 |
| orpheus_grammar_1 | 1,570 | 51.7% | 100.0% | 1 |
| orpheus_midfiller_1 | 1,542 | 49.7% | 100.0% | 1 |
| chirp3_3_short | 792 | 42.8% | 100.0% | 1 |
| human_convcollector_1 | 679 | 47.6% | 0.0% | 1 |

## Sources containing Hindi

| dataset | n | %complete | %synthetic |
|---|---:|---:|---:|
| chirp3_1 | 12,006 | 49.3% | 100.0% |