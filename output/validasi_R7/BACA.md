# Intrusion detection replication guide

Start with the [repository verification commands](../../README.md). The reference environment used Python 3.11.7, pandas 2.1.3, scikit-learn 1.9.1, NumPy, and joblib. The [requirements file](../../requirements.txt) lists package versions. Run the commands below from `output/validasi_R7` in a separate working copy to preserve the archived outputs.

## Offline checks

1. Run `python akhir10.py transfer` to reconstruct `day10.csv`, `summary10.csv`, `family10.csv`, `loo10.csv`, and `ci10.csv` under `hasil`. These tables compare policies on the same data using stored decisions and time windows. This step requires no model training.
2. Run `python cek10.py` to reconstruct individual flow decisions independently and validate error counts and aggregates. Timing measurements depend on the local machine.

The files in [hasil/bukti](hasil/bukti/) without a round suffix contain labels (`y`), numeric family identifiers (`ids`), baseline predictions (`base`), high-threshold forest alerts (`early`), standalone forest predictions (`et`), port dispersion (`u`), frequency (`b`), prior relevant training status (`post`), and a window index per 100 flows (`window`). Suffixes `_6` through `_10` identify additional components by round. The archive excludes network addresses, absolute timestamps, and raw traffic tables.

## Evaluation groups

| Dataset or group | File codes | Interpretation |
|---|---|---|
| UNSW-NB15 and CICIDS2017 | N, C | Historical tests. The suffix d denotes development. The Friday data in C were reviewed repeatedly. |
| CSE-CIC-IDS2018 A | E2, F2, G2, H2, I2 | February 14, February 16, February 21, March 2, February 22, respectively. |
| CSE-CIC-IDS2018 B | J7, K7, L7, M7, N7 | February 20, February 15, February 23, February 28, March 1, respectively. |
| CICDDoS2019 | P9/Q9, R9/S9 | SYN and UDPLag, respectively. Each pair covers the 01-12 and 03-11 directories in that order. |
| CICDDoS2019 | T9, U9 | Portmap and LDAP from 03-11. |
| CICDDoS2019 | V9, W9, X9 | DrDoS_NTP from 01-12, NetBIOS from 03-11, and DrDoS_SSDP from 01-12. |

Memory resets at the start of each file. Dates can recur across files, and multiple files may share network infrastructure.

## Policies and metrics

The directory name R7 refers to the manuscript revision. In the tables, `R6`, `R7`, `full`, `final`, `best`, `p9`, and `p10` correspond to rounds 3, 5, 6, 7, 8, 9, and 10. The files [round4.csv](hasil/round4.csv) and [round5.csv](hasil/round5.csv) record candidate screening.

- Each of `ns10`, `nf10`, `nd10`, `nh10`, and `nu10` removes one branch. The `p9` policy omits the normalized UDP channel.
- The `carry10` policy restores the transferred frozen vote. The `nlocal10` policy disables the local exception. The `ncheck10` policy disables branch verification.
- The suffix `vsR6` denotes a difference relative to round 3.

Recall is `100 × TP / (TP + FN)`. The false positive rate is `100 × FP / (FP + TN)`. Cost per 1,000 flows is `1000 × (3 FN + FP) / n`. The macro average gives each file equal weight. Precision is blank when there are no alerts.

Percentile intervals use 5,000 paired bootstrap draws over populated 15-minute windows within each file, with seed 73. Estimates with zero denominators are excluded. These conditional intervals do not account for model selection, dependence between windows, or multiple comparisons. SSDP has only one window. Its identical bootstrap percentiles provide no estimate of uncertainty.

## Rebuilding from original data

This separate workflow requires the original datasets, the local baseline model `output/lanjutan/raw/C_model2.joblib`, and historical inputs and scores from `output/validasi_R6`. See [baseline training](../lanjutan/README.md) and the [source checksums](sumber.txt). Only load trusted model files.

1. Prepare `hasil`, `input`, and `raw` in a working copy of this directory. Use a fresh `hasil/bukti` directory to rebuild the decision components. Place CSV files J through N and P through X in `raw` according to the table above. Verify the source category mappings.
2. For group A and the historical tests, use the round 3 inputs and scores. Run the following processing steps for the additional files.

```sh
python pra.py JKLMN
python uji9.py P9 Q9
python replayrs.py R9 S9
python replaytu.py T9 U9
python replayvw.py V9 W9
python replayx.py X9
```

3. To reproduce candidate screening, run `python deteksi.py` and `python persist.py`. Rebuild the components and calculate the round 10 results with the following commands.

```sh
python konfirmasi.py N C Cd Nd E2 F2 G2 H2 I2 J7 K7 L7 M7 N7
python normalisasi.py N C Cd Nd E2 F2 G2 H2 I2 J7 K7 L7 M7 N7 P9 Q9 R9 S9 T9 U9 V9 W9 X9
python akhir10.py transfer
python cek10.py
```

The [round records](putaran/) document workload, policy selection, and negative results in Indonesian. The [round 9 hashes](lock9.sha256) cover components through round 9. The [round 10 hashes](lock10.sha256) predate the correction for zero denominators in comparator metrics. Use [day10.csv](hasil/day10.csv) for file sizes in flows.
