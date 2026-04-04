import joblib
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from src.preprocessing import run_preprocessing


def train_classical(X_train, y_train, X_val, y_val, model_path="models/classical_model.pkl"):
    model = RandomForestClassifier(n_estimators=100, max_depth=10,
                                   random_state=42, n_jobs=-1)

    model.fit(X_train, y_train)

    importances = model.feature_importances_
    features = X_train.columns.tolist()
    indices = np.argsort(importances)[::-1]

    plt.figure(figsize=(10, 5))
    plt.bar(range(len(features)), importances[indices])
    plt.xticks(range(len(features)), [features[i] for i in indices], rotation=45, ha="right")
    plt.title("Random Forest Feature Importances")
    plt.tight_layout()

    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    plt.savefig(os.path.join(base, "feature_importance.png"), dpi=150)

    val_preds = model.predict(X_val)
    print("[classical] Validation report:")
    print(classification_report(y_val, val_preds,
                                target_names=["GALAXY", "QSO", "STAR"]))

    # Save model
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    full_path = os.path.join(base, model_path)
    joblib.dump(model, full_path)
    print(f"[classical] Model saved to {full_path}")

    return model

#=======================================================================================================================
#                                                       CROSS VALIDATION
#======================================================================================================================



def tune_classical(X_train, y_train, X_val, y_val,
                   model_path="models/classical_model_tuned.pkl"):

    from sklearn.model_selection import RandomizedSearchCV

    param_grid = {
        "n_estimators": [50, 100, 200],
        "max_depth": [5, 10, 15, None],
        "min_samples_split": [2, 5, 10]
    }

    search = RandomizedSearchCV(
        RandomForestClassifier(random_state=42, n_jobs=-1),
        param_grid,
        n_iter=10,
        cv=5,
        random_state=42,
        verbose=1
    )

    search.fit(X_train, y_train)

    print(f"[tune] Best params: {search.best_params_}")

    # Confirm on val set
    best_classical_model = search.best_estimator_
    val_preds = best_classical_model.predict(X_val)
    print("[tune] Validation report:")
    print(classification_report(y_val, val_preds,
                                target_names=["GALAXY", "QSO", "STAR"]))

    # Save
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    full_path = os.path.join(base, model_path)
    joblib.dump(best_classical_model, full_path)
    print(f"[tune] Tuned model saved to {full_path}")

    return best_classical_model

if __name__ == "__main__":
    X_train, X_val, X_test, y_train, y_val, y_test, le, scaler = run_preprocessing()
    model = train_classical(X_train, y_train, X_val, y_val)
    tuned_model = tune_classical(X_train, y_train, X_val, y_val)