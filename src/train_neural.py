import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from src.preprocessing import run_preprocessing

# ======================================================================================================================
#                                                 ARCHITECTURE
# ======================================================================================================================
class StarClassifier(nn.Module):
    def __init__(self, input_size=12):
        super(StarClassifier, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.LeakyReLU(0.01),
            nn.Dropout(0.3),
            nn.Linear(64, 32),
            nn.LeakyReLU(0.01),
            nn.Linear(32, 3)
        )

    def forward(self, x):
        return self.network(x)

# ======================================================================================================================
#                                                 TRAINING
# ======================================================================================================================

def train_neural(X_train, y_train, X_val, y_val,
                 epochs=100, batch_size=64, patience=10,
                 model_path="models/neural_network.pt"):

    torch.manual_seed(42) #set seed to 42

    # Convert to tensors
    X_train_t = torch.FloatTensor(X_train.values)
    y_train_t = torch.LongTensor(y_train)
    X_val_t   = torch.FloatTensor(X_val.values)
    y_val_t   = torch.LongTensor(y_val)

    # DataLoaders
    train_dataset = TensorDataset(X_train_t, y_train_t)
    train_loader  = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    # Model, loss, optimizer
    model     = StarClassifier(input_size=X_train.shape[1])
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # Training loop
    train_losses, val_losses = [], []
    best_val_loss = float("inf")
    best_weights  = None
    patience_counter = 0

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0
        for X_batch, y_batch in train_loader:
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss    = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

        # Validation
        model.eval()
        with torch.no_grad():
            val_outputs = model(X_val_t)
            val_loss    = criterion(val_outputs, y_val_t).item()

        train_losses.append(epoch_loss / len(train_loader))
        val_losses.append(val_loss)

        # Early stopping
        if val_loss < best_val_loss:
            best_val_loss    = val_loss
            best_weights     = model.state_dict().copy()
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"[neural] Early stopping at epoch {epoch+1}")
                break

        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch+1}: train_loss={train_losses[-1]:.4f}, val_loss={val_loss:.4f}")

    # Restore best weights
    model.load_state_dict(best_weights)

    # Validation report
    from sklearn.metrics import classification_report
    model.eval()
    with torch.no_grad():
        val_preds = model(X_val_t).argmax(dim=1).numpy()

    print("[neural] Validation report:")
    print(classification_report(y_val, val_preds, target_names=["GALAXY", "QSO", "STAR"]))

    # Plot loss curves
    plt.figure(figsize=(8, 4))
    plt.plot(train_losses, label="Train loss")
    plt.plot(val_losses,   label="Val loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Neural Network Training vs Validation Loss")
    plt.legend()
    plt.tight_layout()
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    plt.savefig(os.path.join(base, "nn_loss_curve.png"), dpi=150)

    # Save model
    full_path = os.path.join(base, model_path)
    torch.save(model.state_dict(), full_path)
    print(f"[neural] Model saved to {full_path}")

    return model

if __name__ == "__main__":
    X_train, X_val, X_test, y_train, y_val, y_test, le, scaler = run_preprocessing()
    model = train_neural(X_train, y_train, X_val, y_val)