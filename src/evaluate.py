import os
import joblib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from sklearn.metrics import (classification_report, confusion_matrix,
                              roc_auc_score, ConfusionMatrixDisplay)
from src.preprocessing import run_preprocessing
from src.train_neural import StarClassifier


def load_models(classical_path="models/classical_model.pkl",
                neural_path="models/neural_network.pt"):
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    # Load classical model
    classical_model = joblib.load(os.path.join(base, classical_path))
    print("[evaluate] Classical model loaded.")

    # Load neural network
    neural_model = StarClassifier(input_size=12)
    neural_model.load_state_dict(torch.load(os.path.join(base, neural_path)))
    neural_model.eval()
    print("[evaluate] Neural network loaded.")

    return classical_model, neural_model
#=======================================================================================================================
#                                                EVALUATING MODELS
#=======================================================================================================================

def evaluate_models(classical_model, neural_model, X_test, y_test):
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

    # ── Classical model predictions ──
    classical_preds = classical_model.predict(X_test)
    classical_proba = classical_model.predict_proba(X_test)

    # ── Neural network predictions ──
    X_test_t = torch.FloatTensor(X_test.values)
    with torch.no_grad():
        outputs = neural_model(X_test_t)
        neural_proba = torch.softmax(outputs, dim=1).numpy()
        neural_preds = outputs.argmax(dim=1).numpy()

    # ── Classification reports ──
    print("\n── Classical Model ──")
    print(classification_report(y_test, classical_preds,
                                target_names=["GALAXY", "QSO", "STAR"]))

    print("\n── Neural Network ──")
    print(classification_report(y_test, neural_preds,
                                target_names=["GALAXY", "QSO", "STAR"]))

    # ── ROC-AUC ──
    classical_auc = roc_auc_score(y_test, classical_proba, multi_class="ovr")
    neural_auc = roc_auc_score(y_test, neural_proba, multi_class="ovr")
    print(f"\nROC-AUC — Classical: {classical_auc:.4f} | Neural: {neural_auc:.4f}")

    # ── Confusion matrices ──
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, preds, title in zip(axes,
                                [classical_preds, neural_preds],
                                ["Random Forest", "Neural Network"]):
        cm = confusion_matrix(y_test, preds)
        disp = ConfusionMatrixDisplay(cm, display_labels=["GALAXY", "QSO", "STAR"])
        disp.plot(ax=ax, colorbar=False)
        ax.set_title(title)

    plt.tight_layout()
    plt.savefig(os.path.join(base, "confusion_matrices.png"), dpi=150)

    return classical_preds, neural_preds, classical_auc, neural_auc

#=======================================================================================================================
#                                               EVALUATING TUNED RANDOM FOREST
#=======================================================================================================================

def evaluate_tuned(tuned_model, X_test, y_test):
    print("\n── Tuned Random Forest (Test Set) ──")

    preds = tuned_model.predict(X_test)
    proba = tuned_model.predict_proba(X_test)

    print(classification_report(y_test, preds,
                                target_names=["GALAXY", "QSO", "STAR"]))

    auc = roc_auc_score(y_test, proba, multi_class="ovr")
    print(f"ROC-AUC: {auc:.4f}")

    # Update best model to tuned version
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    joblib.dump(tuned_model, os.path.join(base, "models/best_model.pkl"))
    print("[evaluate] best_model.pkl updated to tuned Random Forest")

    return auc
#=======================================================================================================================
#                                               SAVING THE BEST MODEL
#=======================================================================================================================

def save_best_model(classical_model, neural_model,
                    classical_auc, neural_auc,
                    best_path="models/best_model.pkl"):
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    full_path = os.path.join(base, best_path)

    if classical_auc >= neural_auc:
        joblib.dump(classical_model, full_path)
        print(f"\n[evaluate] Best model: Random Forest (AUC={classical_auc:.4f})")
    else:
        torch.save(neural_model.state_dict(),
                   full_path.replace(".pkl", ".pt"))
        print(f"\n[evaluate] Best model: Neural Network (AUC={neural_auc:.4f})")

    print(f"[evaluate] Saved to {full_path}")


if __name__ == "__main__":
    X_train, X_val, X_test, y_train, y_val, y_test, le, scaler = run_preprocessing()
    classical_model, neural_model = load_models()
    classical_preds, neural_preds, classical_auc, neural_auc = evaluate_models(
        classical_model, neural_model, X_test, y_test
    )
    save_best_model(classical_model, neural_model, classical_auc, neural_auc)

    # evaluate tuned model
    tuned_model = joblib.load(os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "models/classical_model_tuned.pkl"
    ))
    evaluate_tuned(tuned_model, X_test, y_test)