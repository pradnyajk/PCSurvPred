# Data

The PCSurvPred model integrates three data modalities for pancreatic cancer survival prediction:

- Transcriptomic expression data
- Somatic mutation data
- Clinical data

The training pipeline expects the following input files in this directory:

```text
data/
├── expr_samples_x_genes.csv
├── mut_samples_x_genes.csv
├── survival_aligned.csv
└── clinical_tcga_paad_survival_full.csv
```

These patient-level datasets are not included in this repository.
