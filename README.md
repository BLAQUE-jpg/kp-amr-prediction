# kp-amr-prediction
# Predicting antibiotic resistance in *Klebsiella pneumoniae* from genomic features

**Author:** [Aliyu] · **Language:** Python [3.15.2] (pandas, scikit-learn, DuckDB, matplotlib)

Machine-learning models that predict **meropenem** and **ciprofloxacin** resistance in *K. pneumoniae* from resistance genes and mutations, benchmarked against curated gene-based rules and validated with a time-based split and a geographic hold-out.

> **Research prototype only. This is not a diagnostic tool.** Very major error rates (resistant isolates predicted susceptible) are far above clinical standards.

## Why this project

Antimicrobial resistance (AMR) is a major global health threat, and carbapenem- and fluoroquinolone-resistant *K. pneumoniae* are of particular concern. Genome-based prediction could speed up resistance detection, but it is only useful if it is validated honestly. This project asks:

1. How well can resistance be predicted from known genes and mutations on *future* isolates?
2. Do ML models add anything over a simple, expert-curated gene rule?
3. Where does genotype fail to explain phenotype?

## Data

- **Source:** EBI AMR Portal, release 2026-07 (phenotype and genotype tables, parquet files read with DuckDB).
- **Labels:** laboratory antimicrobial susceptibility results (resistant vs susceptible) from literature datasets curated by the CABBAGE project (Imperial College London) and harmonised by EMBL-EBI; intermediate and missing labels excluded.
- **Features:** binary presence/absence of 557 AMR genes and point mutations per genome, taken from the portal's genotype annotation. The portal annotated genomes with mettannotator and called AMR genes and point mutations with AMRFinderPlus (v4.0.23, database 4.0 2025-07-16.1, per the portal's Methods page); STRESS and VIRULENCE records are excluded by the portal. [Confirm the per-genome annotation tool version and mode in the release 2026-07 data.]
- **Cohort after cleaning:**

| Drug | Genomes | Resistant | Train (≤2016) | Test (>2016) |
|---|---|---|---|---|
| Meropenem | 3,763 | 31% | 2,789 (33% R) | 690 (24% R) |
| Ciprofloxacin | 3,879 | 68% | 2,937 (72% R) | 672 (55% R) |

Genomes with conflicting repeat labels were removed. Genomes without gene data were dropped. Genomes without a collection year are excluded from the time-based split.

## Methods

- **Baselines:** (a) generic rule: "resistant if the genome carries any gene/mutation annotated for this drug class" (near-universal genes excluded); (b) expert-informed rules built after exploring genotype groups.
- **Models:** L1-regularised logistic regression and random forest (class-balanced), features seen in fewer than 5 training genomes removed.
- **Validation:** train on isolates collected up to 2016, test on later ones; separately, train without African isolates and test on African isolates (n ≈ 126 per drug; exploratory).
- **Metrics:** balanced accuracy, MCC, AUROC, sensitivity/specificity, **very major errors** (resistant called susceptible) and **major errors** (susceptible called resistant). 95% CIs from 1,000 bootstrap resamples of the test set.

## Results (post-2016 test set)

Values are point estimates; confidence intervals are in `results_test_set.csv`.

| Drug | Method | Balanced acc. | MCC | Very major errors | Major errors |
|---|---|---|---|---|---|
| Meropenem | Generic rule | 0.92 | 0.80 | 10% | 7% |
| | Expert rule (carbapenemases only) | 0.93 | 0.87 | 11% | 2.5% |
| | Logistic regression | 0.92 | 0.86 | 14% | 2% |
| | Random forest | 0.90 | 0.84 | 17% | 2% |
| Ciprofloxacin | Generic rule (= target mutations + qnr) | 0.91 | 0.83 | 3% | 16% |
| | Logistic regression | 0.89 | 0.77 | 13% | 10% |
| | Random forest | 0.89 | 0.77 | 10% | 13% |

AUROC: logistic regression 0.95 (meropenem) and 0.96 (ciprofloxacin); random forest 0.95 and 0.96.

**Key findings**

- Models **matched but did not clearly exceed** curated gene-based rules. Where mechanisms are well characterised, a curated rule is a strong baseline.
- Top model features agree with known biology: KPC, NDM and OXA-48-like carbapenemases and *ompK36* porin mutations (meropenem); *gyrA*/*parC* mutations and qnr genes (ciprofloxacin). The logistic regression weighted porin mutations well below carbapenemases without being told to, matching the expert rule.
- Errors concentrate in ambiguous genotype groups (resistance rate in parentheses): meropenem porin-only (9%), OXA-48-like (65%); ciprofloxacin qnr-only (75%), single target mutation (63%).
- Resistant isolates with no recognised determinant exist for both drugs (3–5% of "none known" genomes), which sets a ceiling for gene-based prediction.
- **Geographic hold-out (Africa, exploratory):** meropenem balanced accuracy 0.86 (21.5% major errors); ciprofloxacin balanced accuracy 0.98 (4.2% very major errors, 0% major errors).
- Re-tuning the decision threshold on training data did not transfer to the later test period.
- **Genotype mix shifted over time, but genotype-phenotype relationships did not.** Within genotype groups, resistance rates were stable between the training and test periods (e.g. ciprofloxacin qnr-only 75% in both; "none known" 3-4%). What changed was the mix: qnr-only genomes rose from 13% to 24% of ciprofloxacin genomes, and resistant genomes without a *gyrA*/*parC* mutation rose from about 15% to 35%, making the test period harder for models trained on older data and favouring a fixed rule that treats any qnr gene as resistant. For meropenem, KPC genomes fell from 26% to 7% of genomes while NDM rose from 3% to 13%. "None known" genomes (96-97% susceptible) became more common, which accounts for part of the fall in resistance prevalence between periods.
- **Error floor.** The carbapenemase-only rule's 11% very major errors correspond to resistant genomes with no carbapenemase gene (16 with no known determinant and 2 with porin mutations only, out of 163 resistant test genomes), which is a limit of gene-based features rather than of the model.

Figures: `roc_comparison.png`, `fig_meropenem_groups.png`, `fig_cipro_groups.png`, `fig_meropenem_features.png`, `fig_cipro_features.png`.

## Limitations

- No sequence-type or lineage information, so closely related isolates may sit on both sides of a random split. The time-based split reduces but does not remove this, and bootstrap CIs treat genomes as independent, so they are probably somewhat narrow.
- The portal is a collection of submitted genomes. Study mix, countries and labelling methods change over time, so the drop in resistance between the training and test periods may not reflect true trends.
- Laboratory methods and breakpoint standards are mixed.
- Only annotated genes and point mutations are used (no expression, copy number or gene context).
- Expert rules were designed after viewing group-level resistance rates, though training-only tables confirm the same patterns.
- The African subset is small (about 126 genomes per drug, mostly Tunisian and Nigerian) and results are indicative only.

## Reproduce

```
python -m venv .venv
.venv\Scripts\activate        # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
jupyter notebook              # requires `pip install notebook`; or simply open the notebook in VS Code, select the .venv kernel and choose Run All
```

The notebook downloads the data from the EBI AMR Portal on first run (an internet connection is required). `data/` is not included in this repository.

## Data source and acknowledgements

Data from the EBI AMR Portal (https://www.ebi.ac.uk/amr). Phenotype data were curated by the CABBAGE project (Imperial College London) and harmonised by EMBL-EBI; genotype annotation used mettannotator and AMRFinderPlus. [Add the portal's recommended citation and licence terms from its About/Terms pages, and cite the AMRFinderPlus publication.]

## Licence

MITuniversal genes excluded); (b) expert-informed rules built after exploring genotype groups.
- **Models:** L1-regularised logistic regression and random forest (class-balanced), features seen in fewer than 5 training genomes removed.
- **Validation:** train on isolates collected up to 2016, test on later ones; separately, train without African isolates and test on African isolates (n ≈ 126 per drug; exploratory).
- **Metrics:** balanced accuracy, MCC, AUROC, sensitivity/specificity, **very major errors** (resistant called susceptible) and **major errors** (susceptible called resistant). 95% CIs from 1,000 bootstrap resamples of the test set.

## Results (post-2016 test set)

Values are point estimates; confidence intervals are in `results_test_set.csv`.

| Drug | Method | Balanced acc. | MCC | Very major errors | Major errors |
|---|---|---|---|---|---|
| Meropenem | Generic rule | 0.92 | 0.80 | 10% | 7% |
| | Expert rule (carbapenemases only) | 0.93 | 0.87 | 11% | 2.5% |
| | Logistic regression | 0.92 | 0.86 | 14% | 2% |
| | Random forest | 0.90 | 0.84 | 17% | 2% |
| Ciprofloxacin | Generic rule (= target mutations + qnr) | 0.91 | 0.83 | 3% | 16% |
| | Logistic regression | 0.89 | 0.77 | 13% | 10% |
| | Random forest | 0.89 | 0.77 | 10% | 13% |

AUROC: logistic regression 0.95 (meropenem) and 0.96 (ciprofloxacin); random forest 0.95 and 0.96.

**Key findings**

- Models **matched but did not clearly exceed** curated gene-based rules. Where mechanisms are well characterised, a curated rule is a strong baseline.
- Top model features agree with known biology: KPC, NDM and OXA-48-like carbapenemases and *ompK36* porin mutations (meropenem); *gyrA*/*parC* mutations and qnr genes (ciprofloxacin). The logistic regression weighted porin mutations well below carbapenemases without being told to, matching the expert rule.
- Errors concentrate in ambiguous genotype groups (resistance rate in parentheses): meropenem porin-only (9%), OXA-48-like (65%); ciprofloxacin qnr-only (75%), single target mutation (63%).
- Resistant isolates with no recognised determinant exist for both drugs (3–5% of "none known" genomes), which sets a ceiling for gene-based prediction.
- **Geographic hold-out (Africa, exploratory):** meropenem balanced accuracy 0.86 (21.5% major errors); ciprofloxacin balanced accuracy 0.98 (4.2% very major errors, 0% major errors).
- Re-tuning the decision threshold on training data did not transfer to the later test period.
- **Genotype mix shifted over time, but genotype-phenotype relationships did not.** Within genotype groups, resistance rates were stable between the training and test periods (e.g. ciprofloxacin qnr-only 75% in both; "none known" 3-4%). What changed was the mix: qnr-only genomes rose from 13% to 24% of ciprofloxacin genomes, and resistant genomes without a *gyrA*/*parC* mutation rose from about 15% to 35%, making the test period harder for models trained on older data and favouring a fixed rule that treats any qnr gene as resistant. For meropenem, KPC genomes fell from 26% to 7% of genomes while NDM rose from 3% to 13%. "None known" genomes (96-97% susceptible) became more common, which accounts for part of the fall in resistance prevalence between periods.
- **Error floor.** The carbapenemase-only rule's 11% very major errors correspond to resistant genomes with no carbapenemase gene (16 with no known determinant and 2 with porin mutations only, out of 163 resistant test genomes), which is a limit of gene-based features rather than of the model.

Figures: `roc_comparison.png`, `fig_meropenem_groups.png`, `fig_cipro_groups.png`, `fig_meropenem_features.png`, `fig_cipro_features.png`.

## Limitations

- No sequence-type or lineage information, so closely related isolates may sit on both sides of a random split. The time-based split reduces but does not remove this, and bootstrap CIs treat genomes as independent, so they are probably somewhat narrow.
- The portal is a collection of submitted genomes. Study mix, countries and labelling methods change over time, so the drop in resistance between the training and test periods may not reflect true trends.
- Laboratory methods and breakpoint standards are mixed.
- Only annotated genes and point mutations are used (no expression, copy number or gene context).
- Expert rules were designed after viewing group-level resistance rates, though training-only tables confirm the same patterns.
- The African subset is small (about 126 genomes per drug, mostly Tunisian and Nigerian) and results are indicative only.

## Reproduce

```
python -m venv .venv
.venv\Scripts\activate        # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
jupyter notebook              # requires `pip install notebook`; or simply open the notebook in VS Code, select the .venv kernel and choose Run All
```

The notebook downloads the data from the EBI AMR Portal on first run (an internet connection is required). `data/` is not included in this repository.

## Data source and acknowledgements

Data from the EBI AMR Portal (https://www.ebi.ac.uk/amr). 
