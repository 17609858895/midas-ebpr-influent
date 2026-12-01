# Microbial signatures of biological phosphorus removal in influent and activated sludge

This repository contains the analytical code for a comparison of phosphorus-removal configurations using paired V1–V3 and V4 measurements from MiDAS 4 and a separate Danish influent and activated-sludge survey. The prediction target is a recorded plant configuration. The principal internal statistic compares opposite-design plants in the same country under all four choices of assay.

## Data and installation

Download and extract the original [MiDAS 4 archive](https://doi.org/10.6084/m9.figshare.16566408.v1). Set the environment variable `MIDAS4_DATA` to the extracted directory containing `DataS1_210413.txt`, the sequencing metadata, the two abundance tables and the MiDAS taxonomy. Install the tested scientific Python packages with `python -m pip install -r requirements.txt`. The external scripts retrieve the Danish sample and plant metadata, abundance table, taxonomy and published growth categories from the [authors' deposit](https://github.com/SofieZacho/mfd-wwtp-microbiota) and the [published supplements](https://doi.org/10.1186/s40793-024-00604-2).

## Reproduce the analysis

Run from the repository root, in the order shown. The 99-permutation evaluation refits the model for every permutation. The four score-allocation models use fixed coefficients estimated on the non-Danish training plants.

```text
python scripts/prepare_process.py
python scripts/process_models.py --set core
python scripts/process_models.py --set zoo
python scripts/process_models.py --set sensitivity --scheme Country
python scripts/process_models.py --set sensitivity --scheme Continent
python scripts/process_models.py --set sensitivity --depth 5000
python scripts/diagnostics.py
python scripts/diagnostics.py --null 99
python scripts/process_models.py --set contrast
python scripts/process_models.py --set contrast --scheme Country
python scripts/process_models.py --set contrast --scheme Continent
python scripts/process_models.py --set contrast --depth 5000
python scripts/external_denmark.py --rebuild
python scripts/external_comparisons.py
python scripts/frozen_scores.py
python scripts/verify.py
python scripts/ecology_partition.py
python scripts/fate_reference.py
python scripts/figure_evidence.py
```

The main outputs are the within-country benchmark (`results/all_models.csv`), Danish plant-level discrimination (`results/external_scores.csv`), paired differences between media and models (`results/figure_evidence/region_and_simultaneous_interactions.csv`), and the observed and fixed-composition allocations (`results/figure_evidence/fate_within_genus_reference.csv`). The verification script checks training-country exclusions, unique test plants and repeated-observation grouping. Ecological allocation is checked against the original frozen score on each matched plant-day.
