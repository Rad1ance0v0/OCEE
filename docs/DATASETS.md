# Datasets and input preparation

Follow the original providers' attribution and usage terms; this repository does not relicense their data.

| Dataset | Official acquisition source | Use in this paper |
|---|---|---|
| Paderborn University / KAt Bearing DataCenter | [Dataset overview and terms](https://mb.uni-paderborn.de/en/kat/research/bearing-datacenter), [data sets and download](https://mb.uni-paderborn.de/en/kat/research/bearing-datacenter/data-sets-and-download), [provider-hosted archives](https://groups.uni-paderborn.de/kat/BearingDataCenter/) | Primary Artificial18 entity/condition benchmark; source data for external transfer |
| HUST bearing, **Hanoi University of Science and Technology** | [Official Mendeley Data record, version 3](https://data.mendeley.com/datasets/cbv7jyx4p9/3), DOI [10.17632/cbv7jyx4p9.3](https://doi.org/10.17632/cbv7jyx4p9.3) | Descriptive cross-system check on 45 selected recordings |
| Case Western Reserve University Bearing Data Center | [Official download index](https://engineering.case.edu/bearingdatacenter/download-data-file), [normal baseline](https://engineering.case.edu/bearingdatacenter/normal-baseline-data), [12 kHz drive-end faults](https://engineering.case.edu/bearingdatacenter/12k-drive-end-bearing-fault-data), [12 kHz fan-end faults](https://engineering.case.edu/bearingdatacenter/12k-fan-end-bearing-fault-data) | Descriptive two-band check on separate FE6203 and DE6205 branches |

Paderborn's official overview specifies **CC BY-NC 4.0**, requests source attribution and directs commercial-use inquiries to the provider. The HUST version-3 record specifies **CC BY 4.0**. CWRU's linked download pages do not state an explicit redistribution license; acquire its files directly and consult the provider for permissions beyond the documented use. Cite the original dataset publications/providers in addition to this study.

## 1. Paderborn: the exact primary subset

Download and extract the archives for these 18 bearings, preserving the original `.mat` filenames:

| Class | Label | Bearing IDs |
|---|---:|---|
| Healthy (H) | 0 | K001, K002, K003, K004, K005, K006 |
| Inner-race fault (IR) | 1 | KI01, KI03, KI05, KI07, KI08 |
| Outer-race fault (OR) | 2 | KA01, KA03, KA05, KA06, KA07, KA08, KA09 |

This study-specific Artificial18 subset contains the six healthy and twelve artificially damaged bearings. It does not use all 32 bearings in the provider's complete collection.

| Condition | Filename prefix | Shaft rate used |
|---|---|---:|
| P0 | `N15_M07_F10` | 25 Hz |
| P1 | `N09_M07_F10` | 15 Hz |
| P2 | `N15_M01_F10` | 25 Hz |
| P3 | `N15_M07_F04` | 25 Hz |

For example, `N15_M07_F10_K001_1.mat` is repetition 1 for K001 under P0. Repetition **2 is excluded globally** by the evaluation protocol; the runner requires repetitions 1 and 3–20, giving 18 × 4 × 19 = **1,368 recordings**. It searches recursively, so intermediate extraction-folder names can vary. Duplicate or incomplete grids fail explicitly.

The primary runner reads the structured MATLAB vibration channel `Y[0,6].Data`, uses the central **196,608 samples at 64 kHz (3.072 s)**, and uses characteristic orders BPFI = 4.9456 and BPFO = 3.054. It does not infer the sampling rate or automatically resample arbitrary primary inputs.

Keep downloads outside the Git repository. For example:

```text
research-data/
  paderborn/
    K001/N15_M07_F10_K001_1.mat
    ...
  hust-hanoi/
    N400.mat
    ...
  cwru-fe/
    Normal_0.mat
    IR007_0.mat
    ...
  cwru-de/
    Normal_0.mat
    IR007_0.mat
    ...
OCEE/
  scripts/
  artifacts/
  ...
```


The raw-data commands are listed in the [README](../README.md). For HUST and CWRU, the released probabilities reproduce the external evaluations in Table 3.
