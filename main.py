from src.preprocessing import run_preprocessing
from src.train_classical import train_classical, tune_classical
from src.train_neural import train_neural, StarClassifier
from src.evaluate import load_models, evaluate_models, save_best_model, evaluate_tuned
import joblib
import os

def main():
    # Preprocessing
    X_train, X_val, X_test, y_train, y_val, y_test, le, scaler = run_preprocessing()

    # Classical model
    classical_model = train_classical(X_train, y_train, X_val, y_val)

    # Neural network
    neural_model = train_neural(X_train, y_train, X_val, y_val)

    # Evaluation
    classical_model, neural_model = load_models()
    classical_preds, neural_preds, classical_auc, neural_auc = evaluate_models(
        classical_model, neural_model, X_test, y_test
    )
    save_best_model(classical_model, neural_model, classical_auc, neural_auc)

    # Hyperparameter tuning
    tuned_model = tune_classical(X_train, y_train, X_val, y_val)
    evaluate_tuned(tuned_model, X_test, y_test)

    print("\n[main] Pipeline complete!")

if __name__ == "__main__":
    main()
