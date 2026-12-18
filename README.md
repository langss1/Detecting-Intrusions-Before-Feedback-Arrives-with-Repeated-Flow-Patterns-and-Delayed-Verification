# Detecting Intrusions Before Feedback Arrives with Repeated Flow Patterns and Delayed Verification

**Faisal Ihsan Santoso and Gilang Wasis Wicaksono**

This repository archives a delayed-label intrusion detection study. The reanalysis measures which attacks are detected before the first model update using their attack family. A verified label can arrive before that update. The detector processes blocks of 100 consecutive flows and requests labels for two randomly selected flows per block. On the CIC datasets, verification takes 300 seconds plus a 60-second guard interval. Once issued, each decision remains fixed.

## Main results

| Evaluation | Recall | False positive rate |
|---|---:|---:|
| Five development days (A), final policy | 94.64% | 0.096% |
| Five additional days (B), first locked test | 82.60% | 1.587% |
| Five additional days (B), revised policy | 80.59% | 0.262% |
| All ten CSE-CIC-IDS2018 days, revised policy | 90.59% | 0.221% |

The first locked test on B exceeded the 1% false positive target. Subsequent revisions used B, so the pooled results are exploratory. **Mean daily recall was 63.34%**. Infiltration and web attacks remained difficult to detect. The reserved SSDP file contained one time window with 763 benign flows and five false alarms. Its results are descriptive.

[Summary](output/validasi_R7/hasil/summary10.csv) · [Daily results](output/validasi_R7/hasil/day10.csv) · [Attack families](output/validasi_R7/hasil/family10.csv) · [Intervals](output/validasi_R7/hasil/ci10.csv) · [Sensitivity analysis](output/validasi_R7/hasil/loo10.csv)

## Reproduce the paper's reanalysis

Run [reanalysis.py](reanalysis.py) from the repository root with Python 3.11 or later. It uses the standard library and the five archived CSV files linked above. No downloads or model training are required.

```sh
python3 reanalysis.py
```

- **RQ1.** R5 was fixed before evaluation on B. R10 was revised after inspecting B. The table reports recall, false positive rate and false alarm counts for both policies and the earlier R3 comparator.
- **RQ2.** A pre-fit attack occurs before the first model update using its family, including families never used in training. Other feedback may already be available. R10 detected 768,751 of 886,069 such attacks. Of these hits, 767,694 disappear when the repetition signal is excluded from the saved decisions. February 16 and 21 account for 91.34% of those repetition-only hits.
- **RQ3.** On B, R10 exceeds R3 in pooled recall (80.59% vs. 74.22%). Equal weighting of days reverses the ordering (45.19% vs. 45.62%). The script checks all five leave-one-day-out differences against the archive and reads the existing paired bootstrap interval for the pooled difference.

In the CSV files, `R6`, `R7` and `p10` denote R3, R5 and R10. To export daily counts and policy comparisons, run `python3 reanalysis.py --output-dir ../ids-tables` with a new directory. This produces `ids_prefit.csv` and `ids_weights.csv` without modifying the archive. For the original replay and audits, see the instructions below.

## Reproduce the results offline

Use a Python 3.11 virtual environment. Run these commands from the repository root.

```sh
python -m pip install -r requirements.txt
python verifikasi.py
python verifikasi.py --ulang
```

After installation, both checks run offline. The first verifies the SHA-256 checksums of the numerical files and runs the audits in a temporary directory. The `--ulang` option also regenerates the main tables and compares them with the archived results. Use a separate working copy when running individual experiment scripts directly, as they can overwrite outputs.

The round 10 audit covers 34,654,600 flows across 23 evaluation units, including earlier development and test data. The ten-day results above cover 16,232,300 flows. The extended check runs [akhir10.py](output/validasi_R7/akhir10.py) with the `transfer` argument and compares all five main CSV files. [cek10.py](output/validasi_R7/cek10.py) independently reconstructs each flow decision from stored components.

## Study design

| Stage | Purpose |
|---|---|
| [Initial study](output/paper_3/) and [baseline training](output/lanjutan/README.md) | Prepare UNSW-NB15 and CICIDS2017 and train the baseline models. |
| [R3](output/validasi_R3/), [R4](output/validasi_R4/), [R5](output/validasi_R5/) | Evaluate ordering, costs, and service times. |
| [R6](output/validasi_R6/) | Simulate delayed labels and compare two delays on the first five days. |
| [R7 replication guide](output/validasi_R7/BACA.md) | Map evaluation groups, policy identifiers, ablations, and 5,000 bootstrap draws per interval. |
| [Rounds 4–10](output/validasi_R7/putaran/) | Review the original plans, failures, and revisions recorded in Indonesian. |

In the directory name, R7 refers to the manuscript revision. In the CSV files, `R7` denotes the round 5 policy and `p10` denotes the round 10 policy. See the [codebook](output/validasi_R7/BACA.md) for the other identifiers. Cost per 1,000 flows is `1000 × (3 FN + FP) / n`.

## Optional retraining

The offline checks use saved predictions, decision indicators, and derived statistics. To retrain, follow the [baseline setup](output/lanjutan/README.md) and [processing guide](output/validasi_R7/BACA.md). This requires the original datasets and a locally trained baseline model. Check the [source file hashes](output/validasi_R7/sumber.txt) before processing. Optional download scripts need network access. Create the `raw` and `input` directories for each stage that requires them. Only load models from trusted sources.

## License

Copyright (c) 2026 Faisal Ihsan Santoso and Gilang Wasis Wicaksono

The [MIT License](LICENSE) covers the original code and documentation. Third-party datasets, models, and software retain their own terms. This repository excludes raw datasets and serialized models.
