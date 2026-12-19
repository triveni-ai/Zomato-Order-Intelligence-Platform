
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import joblib

from pathlib import Path
from torch.utils.data import TensorDataset, DataLoader

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    accuracy_score
)

from src.features import build_features
from src.preprocessing import create_preprocessor


# --------------------------------------------------
# 1. REPRODUCIBILITY
# --------------------------------------------------

torch.manual_seed(42)
np.random.seed(42)

device = torch.device("cpu")

print("Using device:", device)


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

train = pd.read_csv("data/train_imputed.csv")
test = pd.read_csv("data/test_imputed.csv")

DROP_COLUMNS = [
    "cancelled",
    "refund_issued",
    "delivery_time_min"
]

X = train.drop(columns=DROP_COLUMNS)
y = train["cancelled"].to_numpy(dtype=np.float32)

X_test = test.drop(columns=DROP_COLUMNS)
y_test = test["cancelled"].to_numpy(dtype=np.float32)

print("\nFull training shape:", X.shape)
print("Test shape:", X_test.shape)


# --------------------------------------------------
# 3. SPLIT RAW TRAINING DATA
# --------------------------------------------------

X_fit, X_val, y_fit, y_val = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nModel fitting rows:", len(X_fit))
print("Validation rows:", len(X_val))


# --------------------------------------------------
# 4. FEATURE ENGINEERING
# --------------------------------------------------

# Learn frequency counts from model-fitting data only
freq_counts = X_fit["restaurant_id"].value_counts().to_dict()

X_fit_engineered = build_features(
    X_fit,
    freq_counts
)

X_val_engineered = build_features(
    X_val,
    freq_counts
)

X_test_engineered = build_features(
    X_test,
    freq_counts
)

print("\nEngineered shapes:")
print("Training:", X_fit_engineered.shape)
print("Validation:", X_val_engineered.shape)
print("Test:", X_test_engineered.shape)


# --------------------------------------------------
# 5. FIT PREPROCESSOR ON TRAINING DATA ONLY
# --------------------------------------------------

preprocessor = create_preprocessor(model_type="linear")

X_fit_processed = preprocessor.fit_transform(
    X_fit_engineered
)

X_val_processed = preprocessor.transform(
    X_val_engineered
)

X_test_processed = preprocessor.transform(
    X_test_engineered
)

X_fit_processed = np.asarray(
    X_fit_processed,
    dtype=np.float32
)

X_val_processed = np.asarray(
    X_val_processed,
    dtype=np.float32
)

X_test_processed = np.asarray(
    X_test_processed,
    dtype=np.float32
)

print("\nProcessed shapes:")
print("Training:", X_fit_processed.shape)
print("Validation:", X_val_processed.shape)
print("Test:", X_test_processed.shape)


# --------------------------------------------------
# 6. VERIFY FEATURE AVAILABILITY
# --------------------------------------------------

feature_names = preprocessor.get_feature_names_out()

for forbidden in ["prep_time_min", "rider_load"]:

    assert not any(
        forbidden in str(name) for name in feature_names
    ), f"{forbidden} must not be used!"

print("\nFeature availability check passed!")


# --------------------------------------------------
# 7. CONVERT DATA TO PYTORCH TENSORS
# --------------------------------------------------

X_fit_tensor = torch.tensor(
    X_fit_processed,
    dtype=torch.float32
)

y_fit_tensor = torch.tensor(
    y_fit,
    dtype=torch.float32
).view(-1, 1)

X_val_tensor = torch.tensor(
    X_val_processed,
    dtype=torch.float32
)

y_val_tensor = torch.tensor(
    y_val,
    dtype=torch.float32
).view(-1, 1)

X_test_tensor = torch.tensor(
    X_test_processed,
    dtype=torch.float32
)


train_dataset = TensorDataset(
    X_fit_tensor,
    y_fit_tensor
)

train_loader = DataLoader(
    train_dataset,
    batch_size=128,
    shuffle=True
)


# --------------------------------------------------
# 8. BUILD NEURAL NETWORK
# --------------------------------------------------

input_size = X_fit_processed.shape[1]


class CancellationNN(nn.Module):

    def __init__(self, input_size):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(input_size, 64),
            nn.ReLU(),
            nn.Dropout(0.25),

            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.15),

            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.network(x)


model = CancellationNN(input_size).to(device)

print("\nNeural network:")
print(model)


# --------------------------------------------------
# 9. HANDLE CLASS IMBALANCE
# --------------------------------------------------

positive_count = (y_fit == 1).sum()
negative_count = (y_fit == 0).sum()

pos_weight = torch.tensor(
    [negative_count / positive_count],
    dtype=torch.float32
)

criterion = nn.BCEWithLogitsLoss(
    pos_weight=pos_weight
)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001,
    weight_decay=0.0001
)

print("\nPositive class weight:", pos_weight.item())


# --------------------------------------------------
# 10. TRAIN WITH EARLY STOPPING
# --------------------------------------------------

EPOCHS = 50
PATIENCE = 7

best_val_loss = float("inf")
best_state = None
patience_counter = 0

for epoch in range(EPOCHS):

    model.train()

    train_loss_total = 0.0

    for batch_X, batch_y in train_loader:

        optimizer.zero_grad()

        logits = model(batch_X)

        loss = criterion(logits, batch_y)

        loss.backward()

        optimizer.step()

        train_loss_total += loss.item()

    average_train_loss = (
        train_loss_total / len(train_loader)
    )

    model.eval()

    with torch.no_grad():

        val_logits = model(X_val_tensor)

        val_loss = criterion(
            val_logits,
            y_val_tensor
        ).item()

    if val_loss < best_val_loss:

        best_val_loss = val_loss

        best_state = {
            key: value.detach().clone()
            for key, value in model.state_dict().items()
        }

        patience_counter = 0

    else:

        patience_counter += 1

    if (epoch + 1) % 5 == 0:

        print(
            f"Epoch {epoch + 1}/{EPOCHS} | "
            f"Train Loss: {average_train_loss:.4f} | "
            f"Validation Loss: {val_loss:.4f}"
        )

    if patience_counter >= PATIENCE:

        print("\nEarly stopping triggered.")
        break


model.load_state_dict(best_state)

print("\nBest validation loss:", best_val_loss)


# --------------------------------------------------
# 11. SELECT THRESHOLD USING VALIDATION DATA
# --------------------------------------------------

model.eval()

with torch.no_grad():

    val_probabilities = torch.sigmoid(
        model(X_val_tensor)
    ).numpy().ravel()


FN_COST = 120
FP_COST = 15

thresholds = np.arange(0.05, 0.951, 0.01)

threshold_results = []

for threshold in thresholds:

    val_predictions = (
        val_probabilities >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_val.astype(int),
        val_predictions,
        labels=[0, 1]
    ).ravel()

    total_cost = (
        fn * FN_COST +
        fp * FP_COST
    )

    threshold_results.append({

        "threshold": threshold,
        "total_cost": total_cost,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp
    })


threshold_df = pd.DataFrame(threshold_results)

best_row = threshold_df.loc[
    threshold_df["total_cost"].idxmin()
]

best_threshold = float(best_row["threshold"])

print("\n--- BEST VALIDATION THRESHOLD ---")
print(best_row)


# --------------------------------------------------
# 12. FINAL TEST EVALUATION
# --------------------------------------------------

# Test data is used only here, after model and
# threshold selection are complete.

model.eval()

with torch.no_grad():

    test_probabilities = torch.sigmoid(
        model(X_test_tensor)
    ).numpy().ravel()


test_predictions = (
    test_probabilities >= best_threshold
).astype(int)

tn, fp, fn, tp = confusion_matrix(
    y_test.astype(int),
    test_predictions,
    labels=[0, 1]
).ravel()


print("\n--- PYTORCH TEST RESULTS ---")

print("Threshold:", best_threshold)

print(
    "Accuracy:",
    accuracy_score(y_test, test_predictions)
)

print(
    "Precision:",
    precision_score(
        y_test,
        test_predictions,
        zero_division=0
    )
)

print(
    "Recall:",
    recall_score(
        y_test,
        test_predictions,
        zero_division=0
    )
)

print(
    "F1:",
    f1_score(
        y_test,
        test_predictions,
        zero_division=0
    )
)

print(
    "PR AUC:",
    average_precision_score(
        y_test,
        test_probabilities
    )
)

print("\nConfusion Matrix:")
print(confusion_matrix(
    y_test.astype(int),
    test_predictions,
    labels=[0, 1]
))

test_cost = fn * FN_COST + fp * FP_COST

print("\nFalse Negative:", fn)
print("False Positive:", fp)
print("Total test cost: INR", test_cost)

print(
    "Cost per 1000 orders:",
    test_cost / len(y_test) * 1000
)


# --------------------------------------------------
# 13. SAVE MODEL AND PREPROCESSING ARTIFACTS
# --------------------------------------------------

Path("models").mkdir(exist_ok=True)
Path("reports").mkdir(exist_ok=True)

torch.save(
    model.state_dict(),
    "models/cancel_neural_network.pth"
)

joblib.dump(
    preprocessor,
    "models/cancel_neural_network_preprocessor.joblib"
)

with open(
    "models/cancel_neural_network_metadata.json",
    "w"
) as file:

    json.dump({

        "input_size": int(input_size),
        "threshold": best_threshold,
        "false_negative_cost_inr": FN_COST,
        "false_positive_cost_inr": FP_COST,
        "frequency_counts": freq_counts,
        "feature_names": feature_names.tolist(),
        "random_state": 42

    }, file, indent=4)


threshold_df.to_csv(
    "reports/partB_neural_network_thresholds.csv",
    index=False
)

pd.DataFrame({

    "order_id": test["order_id"],
    "actual_cancelled": y_test.astype(int),
    "predicted_probability": test_probabilities,
    "predicted_cancelled": test_predictions

}).to_csv(
    "reports/partB_neural_network_predictions.csv",
    index=False
)

print("\nNeural network and preprocessing artifacts saved!")
