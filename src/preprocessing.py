import pandas as pd
import os
import numpy as np
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA

# ======================================================================================================================
#                                                      THE DATA
# ======================================================================================================================
def load_data(path="data/dataset.csv"):
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    full_path = os.path.join(base, path)
    df = pd.read_csv(full_path)
    # We drop a row that was flagged for lacking a lot of parameters
    df = df.replace(-9999.0, np.nan)
    df = df.dropna()
    # We drop the columns that are not related to spectral features and are imaging/pipeline identifiers
    drop_cols = [
        "obj_ID", "run_ID", "rerun_ID", "cam_col",
        "field_ID", "spec_obj_ID", "plate", "MJD", "fiber_ID"
    ]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    print(f"[load] Shape after dropping metadata: {df.shape}")
    return df


def explore(df):
    """Print a quick summary of the dataset."""
    print("\n── Dataset info ──")
    print("Shape:", df.shape)
    print("\nDtypes:\n", df.dtypes)
    print("\nMissing values:\n", df.isnull().sum())
    print("\nTarget distribution:\n", df["class"].value_counts())
    print("\nNumerical statistics:\n", df.describe())

    # There are extreme negative values -9999 is some columns, I want to know how many and where
    print("\n-9999 count per column:\n", (df == -9999.0).sum())
    print("\nMin values per column:\n", df.min())
    print("\nMax values per column:\n", df.max())
    mask = (df == -9999.0)
    print("\nRows with -9999 values:")
    print(df[mask.any(axis=1)][["u", "g", "z"]])
    # These extreme values are only present in a single row. It should be dropped

    # Making sure nothing else is hiding with extreme values,
    num_cols = df.select_dtypes(include="number").columns
    print("\nValues below 0 per column:")
    for col in num_cols:
        count = (df[col] < 0).sum()
        if count > 0:
            print(f"  {col}: {count} values — mins: {df[col][df[col] < 0].unique()}")
    print(f"[load] Shape after dropping the problematic row: {df.shape}")


# ======================================================================================================================
#                                                       SPLIT
# ======================================================================================================================

def split_data(df, target_col="class", random_state=42):
    """
    Stratified 80 / 10 / 10 split.
    Returns X_train, X_val, X_test, y_train, y_val, y_test.
    """
    X = df.drop(columns=[target_col])
    y = df[target_col]

    # 10 % as test
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.10, random_state=random_state, stratify=y
    )
    # 10% as validation
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.111, random_state=random_state, stratify=y_temp
    )

    print(f"[split] Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
    print(f"Total: {len(X_train) + len(X_val) + len(X_test)}")
    return X_train, X_val, X_test, y_train, y_val, y_test

# ======================================================================================================================
#                                                MISSING VALUE TREATMENT
# ======================================================================================================================

# Imputation is not needed in this dataset since it doesn't contain empty cells anymore, but we are going to add it
# just in case we change our mind and want to impute that one row instead of discarding it
def handle_missing(X_train, X_val, X_test):
    """
    Imputing on X_train,.
    Numerical → median imputation.
    Categorical → only the label is categorical.
    """
    num_cols = X_train.select_dtypes(include="number").columns.tolist()

    num_imputer = SimpleImputer(strategy="median")

    if num_cols:
        X_train[num_cols] = num_imputer.fit_transform(X_train[num_cols])
        X_val[num_cols] = num_imputer.transform(X_val[num_cols])
        X_test[num_cols] = num_imputer.transform(X_test[num_cols])

    print(f"[missing] Imputed {len(num_cols)}")
    return X_train, X_val, X_test

# ======================================================================================================================
#                                                 OUTLIER TREATMENT
# ======================================================================================================================

def treat_outliers(X_train, X_val, X_test, factor=1.5):
    """
    Compute IQR bounds on X_train only, then Winsorize all three splits.
    We Winsorize (cap) rather than remove to preserve dataset size.
    """
    num_cols = X_train.select_dtypes(include="number").columns.tolist()
    bounds = {}

    for col in num_cols:
        Q1 = X_train[col].quantile(0.25)
        Q3 = X_train[col].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - factor * IQR
        upper = Q3 + factor * IQR
        bounds[col] = (lower, upper)

    for df_split in [X_train, X_val, X_test]:
        for col, (lower, upper) in bounds.items():
            df_split[col] = df_split[col].clip(lower=lower, upper=upper)

    print(f"[outliers] Winsorized {len(num_cols)} numerical columns using IQR bounds from training set.")
    return X_train, X_val, X_test

# ======================================================================================================================
#                                             ENCODING CATEGORICAL VARIABLES
#                                            THE LABEL IS THE ONLY CATEGORICAL
# ======================================================================================================================

def encode_labels(y_train, y_val, y_test):
    """
    Label-encode the target column (GALAXY / QSO / STAR → 0 / 1 / 2).
    Returns encoded arrays and the fitted encoder.
    """
    le = LabelEncoder()
    y_train_enc = le.fit_transform(y_train)
    y_val_enc = le.transform(y_val)
    y_test_enc = le.transform(y_test)

    print(f"[encoding] Classes: {list(le.classes_)}")
    return y_train_enc, y_val_enc, y_test_enc, le

# ======================================================================================================================
#                                                FEATURE ENGINEERING
# ======================================================================================================================

def engineer_features(X_train, X_val, X_test):
    """
    Add 4 domain-informed features derived from photometric bands.
    All are standard SDSS color indices used in spectral classification.

    color_ug (u-g): separates stars from galaxies along a temperature axis.
    color_gr (g-r): separates quasars from stars and galaxies.
    color_ri (r-i): useful for redder objects and cool stars.
    color_iz (i-z): near-infrared color, good for cool stars and high-z quasars.
    """
    for df_split in [X_train, X_val, X_test]:
        df_split["color_ug"] = df_split["u"] - df_split["g"]
        df_split["color_gr"] = df_split["g"] - df_split["r"]
        df_split["color_ri"] = df_split["r"] - df_split["i"]
        df_split["color_iz"] = df_split["i"] - df_split["z"]

    print("[engineering] Added features: color_ug, color_gr, color_ri, color_iz")
    return X_train, X_val, X_test

# ======================================================================================================================
#                                                 FEATURE SCALING
# ======================================================================================================================

def scale_features(X_train, X_val, X_test, scaler_path="models/scaler.pkl"):
    """
    Fit StandardScaler on X_train, apply to all splits, save the scaler.
    """
    num_cols = X_train.select_dtypes(include="number").columns.tolist()

    scaler = StandardScaler()
    X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
    X_val[num_cols] = scaler.transform(X_val[num_cols])
    X_test[num_cols] = scaler.transform(X_test[num_cols])

    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    full_path = os.path.join(base, scaler_path)
    joblib.dump(scaler, full_path)
    print(f"[scaling] StandardScaler fitted and saved to {full_path}")
    return X_train, X_val, X_test, scaler

# ======================================================================================================================
#                                                 EXPLORATORY PCA
# ======================================================================================================================

def exploratory_pca(X_train, y_train, n_components=None, save_plots=True):
    """
    Runs PCA on scaled X_train for exploratory insight only.
    Produces three plots:
      1. Scree plot (explained variance per component)
      2. PCA loadings heatmap (top 3 components)
      3. 2D scatter on PC1 vs PC2 colored by class
    """

    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    num_cols = X_train.select_dtypes(include="number").columns.tolist()
    X_np = X_train[num_cols].values

    n_components = n_components or len(num_cols)
    pca = PCA(n_components=n_components, random_state=42)
    X_pca = pca.fit_transform(X_np)

    evr = pca.explained_variance_ratio_
    cumulative = np.cumsum(evr)

    # ── Plot 1: Scree plot ──
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(range(1, len(evr) + 1), evr, alpha=0.7, label="Per component")
    ax.plot(range(1, len(evr) + 1), cumulative, "o-", color="coral", label="Cumulative")
    ax.axhline(0.90, linestyle="--", color="gray", linewidth=0.8, label="90% threshold")
    ax.set_xlabel("Principal Component")
    ax.set_ylabel("Explained Variance Ratio")
    ax.set_title("Scree Plot – SDSS17 Stellar Classification")
    ax.legend()
    plt.tight_layout()
    if save_plots:
        plt.savefig(os.path.join(base, "pca_scree.png"), dpi=150)
        print("[pca] Saved pca_scree.png")
    plt.show()

    # ── Plot 2: Loadings heatmap ──
    loadings = pd.DataFrame(
        pca.components_[:3].T,
        index=num_cols,
        columns=["PC1", "PC2", "PC3"]
    )
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(loadings.values, aspect="auto", cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(3));
    ax.set_xticklabels(["PC1", "PC2", "PC3"])
    ax.set_yticks(range(len(num_cols)));
    ax.set_yticklabels(num_cols, fontsize=9)
    plt.colorbar(im, ax=ax)
    ax.set_title("PCA Loadings – First 3 Components")
    plt.tight_layout()
    if save_plots:
        plt.savefig(os.path.join(base, "pca_loadings.png"), dpi=150)
        print("[pca] Saved pca_loadings.png")
    plt.show()

    # ── Plot 3: 2D scatter PC1 vs PC2 ──
    classes = np.unique(y_train)
    colors = ["#378ADD", "#D85A30", "#1D9E75"]
    fig, ax = plt.subplots(figsize=(7, 5))
    class_names = ["GALAXY", "QSO", "STAR"]
    for cls, col, name in zip(classes, colors, class_names):
        mask = y_train == cls
        ax.scatter(X_pca[mask, 0], X_pca[mask, 1],
                   s=2, alpha=0.4, label=name, color=col)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title("2D PCA Projection – coloured by class")
    ax.legend(markerscale=5)
    plt.tight_layout()
    if save_plots:
        plt.savefig(os.path.join(base, "pca_scatter.png"), dpi=150)
        print("[pca] Saved pca_scatter.png")
    plt.show()

    # Print summary
    for i, (var, cum) in enumerate(zip(evr, cumulative), 1):
        print(f"  PC{i}: {var:.3f}  (cumulative: {cum:.3f})")

    print("\n[pca] Top feature contributors to PC1:")
    print(loadings["PC1"].abs().sort_values(ascending=False).head(5))

    return pca, X_pca

# ======================================================================================================================
#                                                 MASTER PIPELINE
# ======================================================================================================================

def run_preprocessing(path="data/dataset.csv", scaler_path="models/scaler.pkl"):
    """
    Runs the full preprocessing pipeline in the correct order.
    Returns all splits ready for model training.
    """
    df = load_data(path)
    explore(df)

    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df)
    X_train, X_val, X_test = treat_outliers(X_train, X_val, X_test)
    y_train_enc, y_val_enc, y_test_enc, le = encode_labels(y_train, y_val, y_test)
    X_train, X_val, X_test = engineer_features(X_train, X_val, X_test)
    X_train, X_val, X_test, scaler = scale_features(X_train, X_val, X_test, scaler_path)
    pca, X_pca = exploratory_pca(X_train, y_train_enc)

    print("\n[preprocessing] Done. All splits ready for training.")
    return (
        X_train, X_val, X_test,
        y_train_enc, y_val_enc, y_test_enc,
        le, scaler
    )

if __name__ == "__main__":
    run_preprocessing()