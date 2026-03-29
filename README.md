## 1. Problem Description

For this assignment, a classification task in the domain of astrophysics has been selected. The dataset contains 
photometric observations from the Sloan Digital Sky Survey (SDSS DR17), where each object has been spectroscopically 
confirmed as one of three classes: Galaxy, Star, or Quasi-Stellar Object (QSO/Quasar). The objective is to train models 
that can correctly identify the type of source based on photometric band magnitudes (u, g, r, i, z), redshift, and sky 
coordinates (alpha, delta). 

Being able to automatically classify astrophysical sources is highly valuable in modern astronomy surveys like SDSS 
observe millions of objects and manual classification is infeasible. A reliable classifier allows astronomers to 
quickly filter and categorize sources, enabling downstream science such as large-scale structure studies, quasar 
catalogues, and stellar population analysis.

## 2. Dataset Description

**Dataset source:** [SDSS17 Stellar Classification – Kaggle](https://www.kaggle.com/datasets/fedesoriano/stellar-classification-dataset-sdss17)

The dataset originally contained 100,000 rows and 18 columns. After preprocessing, a single corrupted row (index 79543) 
was removed due to missing measurements across all photometric bands, and 9 metadata columns unrelated to the 
astrophysical source were dropped (obj_ID, run_ID, rerun_ID, cam_col, field_ID, spec_obj_ID, plate, MJD, fiber_ID), 
leaving 99,999 rows and 9 columns.

### Features
| Feature | Description |
|---------|-------------|
| `alpha` | Right ascension (RA), east-west sky coordinate in degrees |
| `delta` | Declination (Dec), north-south sky coordinate in degrees |
| `u` | Ultraviolet band magnitude (~355nm) |
| `g` | Green band magnitude (~477nm) |
| `r` | Red band magnitude (~623nm) |
| `i` | Near-infrared band magnitude (~763nm) |
| `z` | Infrared band magnitude (~913nm) |
| `redshift` | Spectroscopic redshift, measuring recession velocity relative to Earth |

### Target Variable
`class` — three categories: GALAXY (59,445), STAR (21,594), QSO (18,961). The dataset is moderately imbalanced 
with galaxies representing ~59% of observations, which motivated the use of stratified splitting.

## 3. Preprocessing Approach

**Missing values:** A single corrupted row (index 79543) was removed as it lacked 
any real measurement across all photometric bands. This amounts to 0.001% of the 
dataset and dropping it was preferred over imputation since no meaningful value 
could be inferred for an entirely missing observation. No other missing values were 
present in the dataset.

**Outlier treatment:** Outliers were detected using the IQR method (factor=1.5) 
and handled via Winsorization (capping) rather than removal, in order to preserve 
dataset size. All IQR bounds were computed on the training set only and then applied 
identically to the validation and test sets.

**Encoding:** The only categorical column is the target variable `class`. It was 
label-encoded (GALAXY→0, QSO→1, STAR→2) since it is a 3-class nominal variable 
with no inherent order. All feature columns are numerical and required no encoding.

**Scaling:** StandardScaler was applied to all numerical features, transforming them 
to zero mean and unit variance. This is the standard choice for continuous numerical 
features and is particularly important for the neural network. 
The scaler was fitted on the training set only and applied to all three splits.

## 4. Feature Engineering

Four new features were engineered from the existing photometric bands, all based on 
standard SDSS color indices used in real survey pipelines. These features were added 
alongside the original columns, bringing the total from 8 to 12 features.

| Feature | Formula | Description |
|---------|---------|-------------|
| `color_ug` | u − g | Measures the UV-to-green slope. Hot stars and quasars have small or negative values due to strong UV flux, while cooler stars and galaxies have larger values. Effective for separating quasars and hot stars from the general population. |
| `color_gr` | g − r | Captures the blue-red optical slope. Quasars show unusually blue g-r values due to their power-law continua and broad emission lines, while galaxies and stars are redder. Key discriminator between quasars and the other two classes. |
| `color_ri` | r − i | Probes the red optical region. Helps distinguish stellar temperatures and galaxy types. Early-type galaxies tend to have redder r-i values, while quasars remain relatively flat. Useful for separating galaxies from stars and identifying higher-redshift quasars. |
| `color_iz` | i − z | Extends into the near-infrared. Sensitive to very cool stars (e.g. M dwarfs) and redshifted quasar continua. Provides additional leverage where objects overlap in the bluer colour indices. |

All color indices were computed identically on all three splits — no statistics 
were fitted, as these are deterministic transformations.

## 5. PCA Insights

PCA was run on the scaled training set (12 features) for exploratory purposes only 
, dimensionality reduction was not applied to the modeling pipeline.

### Scree Plot
![Scree Plot](pca_scree.png)

The first 6 principal components explain 90% of the total variance, suggesting 
moderate redundancy among the 12 features.

### Loadings
![PCA Loadings](pca_loadings.png)

- **PC1** — dominated by all photometric bands (u, g, r, i, z) and redshift, 
representing overall brightness. Provides no discriminative power between classes.
- **PC2** — driven by the engineered color indices (color_ug, color_gr, color_ri, 
color_iz) loading positively against the redder bands and redshift loading negatively. 
This is the primary axis of class separation.
- **PC3** — entirely dominated by sky position (alpha, delta), confirming that 
spatial coordinates are independent of spectral properties.

### 2D Projection
![PCA Scatter](pca_scatter.png)

Clear vertical separation along PC2 between QSOs (negative) and galaxies (positive), 
while stars occupy the middle ground overlapping with both. This confirms that the 
engineered color indices are the primary drivers of class separability.

## 6. Model Comparison

| Metric | Random Forest | Neural Network |
|--------|--------------|----------------|
| Accuracy | 0.98 | 0.97 |
| GALAXY F1 | 0.98 | 0.98 |
| QSO F1 | 0.95 | 0.95 |
| STAR F1 | 0.99 | 0.98 |
| ROC-AUC | 0.9957 | 0.9946 |

![Confusion Matrices](confusion_matrices.png)

The Random Forest marginally outperforms the neural network across all metrics. 
The performance gap is small but consistent — Random Forest achieves 0.98 accuracy 
vs 0.97 for the neural network, and a higher ROC-AUC (0.9957 vs 0.9946). This is 
consistent with the well-established finding that tree-based models tend to match 
or outperform simple neural networks on tabular datasets of this size.

Both models struggled with the same classification boundary — QSOs being confused 
with galaxies. This is physically expected: at moderate redshifts, quasar spectra 
can resemble those of galaxies, and their photometric colour indices overlap. Stars 
were perfectly separated by both models, which is unsurprising given their 
near-zero redshift values.

The neural network's loss curves show healthy convergence with no signs of 
overfitting — validation loss remained below training loss throughout, thanks to 
dropout regularization. Early stopping triggered at epoch 66, suggesting the model 
extracted most available signal from the data. With 100,000 observations the 
network had more than sufficient data to learn from. 

LeakyReLU (negative slope=0.01) was tested as an alternative to ReLU. No meaningful difference in validation 
performance was observed (both achieve 0.97 accuracy), suggesting that dying ReLU neurons are not an issue for this 
dataset. ReLU was kept as the final activation.

## 7. Best Model Designation

The best model is the **Random Forest** classifier, saved as `models/best_model.pkl`.

It was selected based on superior performance across all test set metrics 
(Accuracy: 0.98, ROC-AUC: 0.9957) compared to the neural network 
(Accuracy: 0.97, ROC-AUC: 0.9946). Beyond raw performance, the Random Forest 
is also preferable for its lower complexity, faster inference, and interpretability 
— feature importances clearly show which spectral properties drive the classification, 
which is valuable in an astronomical context.

## 8. Installation & Execution

### Requirements
- Python 3.10+
- pip

### Setup
```bash
# Clone the repository
git clone <your-github-url>
cd hw1

# Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
.venv\Scripts\activate     # Windows

# Install dependencies
pip install -r requirements.txt
```

### Run the full pipeline
```bash
python main.py
```

This will:
1. Load and preprocess the dataset
2. Train the Random Forest classifier
3. Train the neural network
4. Evaluate both models on the test set
5. Save the best model to `models/best_model.pkl`
