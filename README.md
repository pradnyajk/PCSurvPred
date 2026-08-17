# PCSurvPred

**PCSurvPred** is a multimodal deep learning framework for pancreatic cancer survival prediction using integrated transcriptomic, somatic mutation, and clinical data.

The framework uses a multimodal multilayer perceptron (MLP) to integrate heterogeneous molecular and clinical features and generate an individual patient-level survival risk score.

---

## Overview

Pancreatic ductal adenocarcinoma (PDAC) is characterized by aggressive disease progression and poor survival outcomes. Accurate survival risk prediction can support patient stratification and improve the identification of individuals at higher risk.

PCSurvPred integrates three complementary data modalities:

- **Transcriptomic expression data**
- **Somatic mutation data**
- **Clinical data**

The model processes these modalities through separate neural network branches followed by multimodal feature integration to generate a continuous survival risk score.

The inference pipeline uses the preprocessing parameters fitted during model development to ensure that new data are transformed consistently with the trained model.

---

## Model Architecture

PCSurvPred uses a multimodal multilayer perceptron (MLP) architecture consisting of separate neural network branches for each data modality, followed by multimodal feature integration.

The architecture comprises:

- **Expression branch:** fully connected layers
- **Mutation branch:** fully connected layer
- **Clinical branch:** fully connected layer
- **Merged branch:** fully connected layer
- **Output:** a single continuous survival risk score

The model uses Layer Normalization, ReLU activation, and dropout within the network branches.

The trained model contains **71,873 features**, comprising:

| Modality | Number of features |
|---|---:|
| Transcriptomic expression | 60,664 |
| Somatic mutation | 11,207 |
| Clinical | 2 |
| **Total** | **71,873** |

The model generates a continuous survival risk score for each patient.

---

## Repository Structure
````
PCSurvPred/
├── data/
│   └── README.md
│
├── model/
│   ├── pcsurvpred_model.pt
│   └── pcsurvpred_preprocessing.joblib
│
├── multimodal_fixed/
│   ├── final_summary.csv
│   └── run_meta.csv
│
├── prediction/
│   └── pcsurvpred_predict.py
│
├── pcsurvpred_multimodal_mlp.py
├── requirements.txt
├── .gitignore
└── .gitattributes
````
## Main Components
````
`pcsurvpred_multimodal_mlp.py` — Training pipeline for the PCSurvPred multimodal MLP model.
`prediction/pcsurvpred_predict.py` — Inference script for generating patient-level survival risk scores.
`model/pcsurvpred_model.pt` — Trained PCSurvPred model checkpoint.
`model/pcsurvpred_preprocessing.joblib` — Saved preprocessing artifacts used during inference.
`multimodal_fixed/final_summary.csv` — Summary of model results.
`multimodal_fixed/run_meta.csv` — Metadata associated with the model run.
````
---

## Data
PCSurvPred integrates three data modalities:

1. Transcriptomic expression data
2. Somatic mutation data
3. Clinical data

The training pipeline expects the following input files:
````
data/
├── expr_samples_x_genes.csv
├── mut_samples_x_genes.csv
├── survival_aligned.csv
└── clinical_tcga_paad_survival_full.csv
````
Patient-level datasets are not included in this repository.

Users must provide appropriately formatted input data before running the training or prediction pipeline.

See `data/README.md` for the expected input files and directory structure.

---

## Installation
Clone the repository:

```
git clone https://github.com/pradnyajk/PCSurvPred.git
cd PCSurvPred
```
Create a Python 3.10 environment:
```
conda create -n pcsurvpred python=3.10
conda activate pcsurvpred
```

Install the required dependencies:
`pip install -r requirements.txt`

For GPU-based inference, install a PyTorch version compatible with the available CUDA environment.

---

---

## Prediction

PCSurvPred provides a prediction script for generating patient-level survival risk scores from transcriptomic expression, somatic mutation, and clinical data.

The prediction pipeline uses the trained model and the corresponding preprocessing artifacts provided in the `model/` directory.

### Input Data

The prediction script requires three input files:

- Transcriptomic expression data
- Somatic mutation data
- Clinical data

The input data should contain the feature definitions required by the trained model.

### Running Prediction

From the repository root, run:

````
python prediction/pcsurvpred_predict.py \
    --expression /path/to/expr_samples_x_genes.csv \
    --mutation /path/to/mut_samples_x_genes.csv \
    --clinical /path/to/clinical_tcga_paad_survival_full.csv \
    --output predictions.csv
````

For example, if the input files are located in the `data/` directory:
````
python prediction/pcsurvpred_predict.py \
    --expression data/expr_samples_x_genes.csv \
    --mutation data/mut_samples_x_genes.csv \
    --clinical data/clinical_tcga_paad_survival_full.csv \
    --output predictions.csv
````

Prediction Output

The prediction script generates a CSV file containing the predicted survival risk score for each patient:
````
patient,risk_score

````
The output contains:

patient — Patient identifier.
risk_score — Continuous survival risk score predicted by PCSurvPred.

The prediction pipeline automatically:

1. Loads the trained PCSurvPred model.
2. Loads the saved preprocessing artifacts.
3. Prepares the three input modalities.
4. Matches patients across modalities.
5. Aligns the input features to the 71,873 features used during model development.
6. Applies the saved preprocessing parameters.
7. Generates the predicted survival risk scores.
8. Model and Preprocessing Files

The prediction pipeline uses:

---

## Performance

PCSurvPred demonstrated strong survival prediction performance on the evaluated pancreatic cancer cohort.

The model achieved an **IPCW-adjusted concordance index (C-index) of 0.80**, indicating good concordance between the predicted survival risk scores and observed survival outcomes.

The model performance and run metadata are provided in:

````
multimodal_fixed/
├── final_summary.csv
└── run_meta.csv
````
---

## Requirements

PCSurvPred was developed and evaluated using Python 3.10.

The main software dependencies include:

- Python 3.10
- NumPy
- pandas
- joblib
- PyTorch
- scikit-learn
- scikit-survival
- Matplotlib

The required packages can be installed using:


`pip install -r requirements.txt`
