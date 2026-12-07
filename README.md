# Order-Canonicalized Envelope Evidence

This package accompanies *Order-Canonicalized Envelope Evidence for Kinematics-Assisted Bearing Diagnosis under Entity and Condition Shifts* by Haocheng Zhang, Jiashu Wang, and Zhen Li. It reproduces the paper tables and the additional paired, selection, sensitivity, natural-fault, and neural comparisons.

OCEE uses shaft rate and characteristic bearing orders to locate harmonics and sidebands in a vibration envelope spectrum. The five-feature representation combines harmonic strength, sideband evidence, and variation across carrier bands. A logistic classifier learns from source-condition recordings. Evaluation holds out a physical bearing across all conditions and averages recording probabilities before assigning its class.

## Run from the released measurements

Use Python 3.10. From the repository root, create and activate a virtual environment, then run the commands below. The pinned CPU packages were used with Python 3.10.11. These commands read numerical descriptors and prediction probabilities included under `artifacts/`.

```sh
python -m pip install -r requirements-verified.txt
python scripts/reproduce_tables.py
python scripts/reproduce_coordinate.py
python scripts/paired_evidence.py
python scripts/nested_orders.py
python scripts/carrier_grid.py --reuse-feature-cache
python scripts/natural_faults.py
python scripts/neural_scores.py
```

| Command | What to look for |
|---|---|
| `reproduce_tables.py` | 132 displayed values in Tables 1–3 agree with the saved paper values. |
| `reproduce_coordinate.py` | On the 100-split coordinate probe, true-order, fixed-Hz and offset-order macro-AUROC are 94.01%, 62.67% and 56.35%. This probe scores recordings. |
| `paired_evidence.py` | On Artificial18 the fixed five features improve mean entity macro-F1 over the harmonic core by 7.85 percentage points (paired 95% CI 0.21 to 18.02). |
| `nested_orders.py` | An inner source-only selector over order-based candidates chooses the harmonic core in 17 of 18 folds. |
| `carrier_grid.py` | Across seven band sets and 450, 600 and 800 Hz cutoffs, median OCEE macro-F1 is 86.95% (79.58% to 88.44%). The 300 Hz control is reported separately. |
| `natural_faults.py` | Using full-recording descriptors on Natural17, OCEE scores 74.12% and the harmonic core 74.42%. Six healthy bearings overlap with Artificial18. |
| `neural_scores.py` | Recomputes seed-level scores and six paired comparisons with OCEE, the harmonic core and PCR-OIPN from saved probabilities. |

Table and coordinate outputs go to `outputs/tables/` and `outputs/coordinate_probe/`. The other commands write to `outputs/experiments/`. Set `OCEE_OUTPUT_DIR` to choose another directory for those experiments.

## Neural results on Artificial18

| Protocol-matched method | P0 | P1 | P2 | P3 | Mean ± seed SD (%) | Mean 95% CI (%) |
|---|---:|---:|---:|---:|---:|---:|
| SES-CNN | 73.94 | 32.73 | 35.60 | 36.13 | 44.60 ± 1.61 | 28.95 to 57.54 |
| Order-spectrum correction (OSC-SDG) | 78.61 | 38.18 | 62.90 | 51.18 | 57.72 ± 1.80 | 40.07 to 71.18 |

Each cell measures three-class entity-level macro-F1. Mean averages the four conditions equally. SD is the sample standard deviation across three training seeds. Intervals use 10,000 bearing-cluster bootstrap draws, retaining each bearing's four conditions and using the same draws for paired methods. The training log contains 108 method/seed/bearing records. The prediction table contains 432 method/seed/bearing/condition rows.

## Refit from raw Paderborn recordings

Obtain the Artificial18 recordings and preserve their original filenames. Replace `PATH_TO_PADERBORN` below with the extracted dataset directory. For neural training, install a CUDA-compatible PyTorch build. The reported run used PyTorch 2.11.0+cu128, an NVIDIA RTX 5070 Laptop GPU, batch size 64, and seeds 42, 2024 and 2026. [Dataset sources and recording IDs](docs/DATASETS.md)

```sh
python scripts/run_ocee.py --paderborn-root PATH_TO_PADERBORN --output-dir outputs/raw_fixed
python scripts/carrier_grid.py --data-root PATH_TO_PADERBORN
python scripts/neural_baselines.py --data-root PATH_TO_PADERBORN --method all --precompute-only
python scripts/neural_baselines.py --method all --device cuda --batch-size 64 --seeds 42 2024 2026
```

The neural runner builds two deterministic input caches from 1,368 recordings. Each model fits on P0 recordings from 17 source bearings, selects its checkpoint on separate source recordings, and scores all four conditions of the held bearing. An entity score averages window probabilities within each recording and gives each of the 19 recordings equal weight. For an interrupted neural run, add `--resume` to the final command and use the same output directory, code, caches and environment.

The included scripts implement protocol-matched SES-CNN and order-spectrum correction (OSC-SDG) adaptations. The PCR-OIPN statistical comparison reads saved probabilities. Attribution and provider conditions apply to the derived features and evaluation data. [Third-party notices](THIRD_PARTY_NOTICES.md)
