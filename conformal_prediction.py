# Conformal Prediction in PyTorch
# This notebook demonstrates how to implement conformal prediction for uncertainty quantification

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_regression, make_classification
from sklearn.model_selection import train_test_split

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)

# %% [markdown]
## Part 1: Conformal Prediction for Regression

# %% [markdown]
### Generate synthetic regression data

# Generate data
X, y = make_regression(n_samples=1000, n_features=10, noise=10, random_state=42)
X = X.astype(np.float32)
y = y.astype(np.float32)

# Split: train (60%), calibration (20%), test (20%)
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.4, random_state=42)
X_calib, X_test, y_calib, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

# Convert to tensors
X_train_t = torch.from_numpy(X_train)
y_train_t = torch.from_numpy(y_train)
X_calib_t = torch.from_numpy(X_calib)
y_calib_t = torch.from_numpy(y_calib)
X_test_t = torch.from_numpy(X_test)
y_test_t = torch.from_numpy(y_test)

print(f"Train size: {len(X_train)}, Calibration size: {len(X_calib)}, Test size: {len(X_test)}")

# %% [markdown]
### Define and train a neural network

class RegressionNet(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )
    
    def forward(self, x):
        return self.net(x).squeeze()

# Initialize model
model = RegressionNet(X_train.shape[1])
optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
criterion = nn.MSELoss()

# Train the model
model.train()
for epoch in range(100):
    optimizer.zero_grad()
    predictions = model(X_train_t)
    loss = criterion(predictions, y_train_t)
    loss.backward()
    optimizer.step()
    
    if (epoch + 1) % 20 == 0:
        print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")

# %% [markdown]
### Implement Conformal Prediction

def conformal_prediction_regression(model, X_calib, y_calib, X_test, alpha=0.1):
    """
    Implements conformal prediction for regression.
    
    Args:
        model: trained PyTorch model
        X_calib: calibration features
        y_calib: calibration targets
        X_test: test features
        alpha: desired miscoverage rate (e.g., 0.1 for 90% coverage)
    
    Returns:
        predictions, lower_bounds, upper_bounds
    """
    model.eval()
    
    with torch.no_grad():
        # Get predictions on calibration set
        calib_preds = model(X_calib)
        
        # Compute nonconformity scores (absolute residuals)
        scores = torch.abs(y_calib - calib_preds)
        
        # Compute quantile of scores
        n = len(scores)
        q_level = np.ceil((n + 1) * (1 - alpha)) / n
        q_hat = torch.quantile(scores, q_level)
        
        print(f"Conformal quantile (q_hat): {q_hat:.4f}")
        
        # Get predictions on test set
        test_preds = model(X_test)
        
        # Construct prediction intervals
        lower = test_preds - q_hat
        upper = test_preds + q_hat
    
    return test_preds, lower, upper

# Apply conformal prediction
alpha = 0.1  # 90% coverage
test_preds, lower_bounds, upper_bounds = conformal_prediction_regression(
    model, X_calib_t, y_calib_t, X_test_t, alpha=alpha
)

# %% [markdown]
### Evaluate coverage

# Calculate empirical coverage
coverage = ((y_test_t >= lower_bounds) & (y_test_t <= upper_bounds)).float().mean()
print(f"\nDesired coverage: {1-alpha:.1%}")
print(f"Empirical coverage: {coverage:.1%}")

# Calculate average interval width
avg_width = (upper_bounds - lower_bounds).mean()
print(f"Average prediction interval width: {avg_width:.4f}")

# %% [markdown]
### Visualize results

plt.figure(figsize=(12, 5))

# Plot 1: Predictions vs True Values
plt.subplot(1, 2, 1)
plt.scatter(y_test, test_preds.numpy(), alpha=0.5)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.xlabel('True Values')
plt.ylabel('Predictions')
plt.title('Predictions vs True Values')
plt.grid(True, alpha=0.3)

# Plot 2: Prediction Intervals
plt.subplot(1, 2, 2)
n_show = 50  # Show first 50 test points
indices = np.arange(n_show)
plt.errorbar(indices, test_preds[:n_show].numpy(), 
             yerr=[test_preds[:n_show].numpy() - lower_bounds[:n_show].numpy(),
                   upper_bounds[:n_show].numpy() - test_preds[:n_show].numpy()],
             fmt='o', alpha=0.6, capsize=3, label='Prediction Intervals')
plt.scatter(indices, y_test[:n_show], color='red', s=30, alpha=0.7, label='True Values', zorder=5)
plt.xlabel('Test Sample Index')
plt.ylabel('Value')
plt.title(f'Conformal Prediction Intervals ({1-alpha:.0%} Coverage)')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# %% [markdown]
## Part 2: Conformal Prediction for Classification

# %% [markdown]
### Generate classification data

X_cls, y_cls = make_classification(n_samples=1000, n_features=20, n_classes=3, 
                                    n_informative=15, random_state=42)
X_cls = X_cls.astype(np.float32)
y_cls = y_cls.astype(np.int64)

# Split data
X_train_cls, X_temp_cls, y_train_cls, y_temp_cls = train_test_split(
    X_cls, y_cls, test_size=0.4, random_state=42
)
X_calib_cls, X_test_cls, y_calib_cls, y_test_cls = train_test_split(
    X_temp_cls, y_temp_cls, test_size=0.5, random_state=42
)

# Convert to tensors
X_train_cls_t = torch.from_numpy(X_train_cls)
y_train_cls_t = torch.from_numpy(y_train_cls)
X_calib_cls_t = torch.from_numpy(X_calib_cls)
y_calib_cls_t = torch.from_numpy(y_calib_cls)
X_test_cls_t = torch.from_numpy(X_test_cls)
y_test_cls_t = torch.from_numpy(y_test_cls)

# %% [markdown]
### Train classification model

class ClassificationNet(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, num_classes)
        )
    
    def forward(self, x):
        return self.net(x)

model_cls = ClassificationNet(X_train_cls.shape[1], 3)
optimizer_cls = torch.optim.Adam(model_cls.parameters(), lr=0.01)
criterion_cls = nn.CrossEntropyLoss()

# Train
model_cls.train()
for epoch in range(100):
    optimizer_cls.zero_grad()
    logits = model_cls(X_train_cls_t)
    loss = criterion_cls(logits, y_train_cls_t)
    loss.backward()
    optimizer_cls.step()
    
    if (epoch + 1) % 20 == 0:
        print(f"Epoch {epoch+1}, Loss: {loss.item():.4f}")

# %% [markdown]
### Implement Conformal Prediction for Classification (APS method)

def conformal_prediction_classification(model, X_calib, y_calib, X_test, alpha=0.1):
    """
    Implements Adaptive Prediction Sets (APS) for classification.
    
    Returns prediction sets for each test sample.
    """
    model.eval()
    
    with torch.no_grad():
        # Get softmax probabilities on calibration set
        calib_logits = model(X_calib)
        calib_probs = torch.softmax(calib_logits, dim=1)
        
        # Compute nonconformity scores (1 - probability of true class)
        scores = 1 - calib_probs[torch.arange(len(y_calib)), y_calib]
        
        # Compute quantile
        n = len(scores)
        q_level = np.ceil((n + 1) * (1 - alpha)) / n
        q_hat = torch.quantile(scores, q_level)
        
        print(f"Conformal threshold (q_hat): {q_hat:.4f}")
        
        # Get probabilities on test set
        test_logits = model(X_test)
        test_probs = torch.softmax(test_logits, dim=1)
        
        # Construct prediction sets: include all classes with 1 - prob <= q_hat
        # Equivalently: prob >= 1 - q_hat
        prediction_sets = test_probs >= (1 - q_hat)
    
    return prediction_sets, test_probs

# Apply conformal prediction
alpha_cls = 0.1
pred_sets, test_probs_cls = conformal_prediction_classification(
    model_cls, X_calib_cls_t, y_calib_cls_t, X_test_cls_t, alpha=alpha_cls
)

# %% [markdown]
### Evaluate classification results

# Calculate coverage
coverage_cls = torch.zeros(len(y_test_cls_t), dtype=torch.bool)
for i in range(len(y_test_cls_t)):
    coverage_cls[i] = pred_sets[i, y_test_cls_t[i]]

empirical_coverage = coverage_cls.float().mean()
print(f"\nDesired coverage: {1-alpha_cls:.1%}")
print(f"Empirical coverage: {empirical_coverage:.1%}")

# Calculate average set size
avg_set_size = pred_sets.sum(dim=1).float().mean()
print(f"Average prediction set size: {avg_set_size:.2f}")

# Show some examples
print("\nExample prediction sets:")
for i in range(5):
    predicted_classes = torch.where(pred_sets[i])[0].tolist()
    true_class = y_test_cls_t[i].item()
    print(f"Sample {i}: True class = {true_class}, Prediction set = {predicted_classes}")

# %% [markdown]
### Visualize classification results

plt.figure(figsize=(12, 5))

# Plot 1: Set sizes
plt.subplot(1, 2, 1)
set_sizes = pred_sets.sum(dim=1).numpy()
plt.hist(set_sizes, bins=np.arange(0.5, 4.5, 1), edgecolor='black', alpha=0.7)
plt.xlabel('Prediction Set Size')
plt.ylabel('Frequency')
plt.title('Distribution of Prediction Set Sizes')
plt.xticks([1, 2, 3])
plt.grid(True, alpha=0.3)

# Plot 2: Coverage by set size
plt.subplot(1, 2, 2)
for size in range(1, 4):
    mask = set_sizes == size
    if mask.sum() > 0:
        cov = coverage_cls[mask].float().mean().item()
        plt.bar(size, cov, alpha=0.7, label=f'Size {size}')

plt.axhline(y=1-alpha_cls, color='r', linestyle='--', label=f'Target ({1-alpha_cls:.0%})')
plt.xlabel('Prediction Set Size')
plt.ylabel('Coverage Rate')
plt.title('Coverage by Prediction Set Size')
plt.ylim([0, 1.1])
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

print("\n✓ Conformal prediction provides valid uncertainty quantification!")
print("✓ Coverage guarantees hold regardless of model accuracy!")