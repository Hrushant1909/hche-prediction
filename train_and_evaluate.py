"""
HCHE Deep Learning Project — Full Training & Evaluation Pipeline
================================================================
Deep Learning for Thermal-Hydraulic Performance Prediction
of Helical Coil Heat Exchangers

Team: Aryan Tiwari, Vedant Salvi, Hrushant Motinge, Suyash Dixit
Guides: Dr. Diptee Ghusse, Dr. Pramod Kothmire
MIT Academy of Engineering, Pune
"""

import os
import warnings
import pickle
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings('ignore')
np.random.seed(42)
torch.manual_seed(42)

# ─── Paths ───────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, 'data', 'HCHE_Dataset.csv')
PLOTS_DIR = os.path.join(BASE_DIR, 'plots')
MODELS_DIR = os.path.join(BASE_DIR, 'models')
os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

# ─── Configuration ───────────────────────────────────────────────────────────
INPUT_FEATURES = [
    'T_hot_in_C', 'T_cold_in_C',
    'flow_rate_hot_kg_s', 'flow_rate_cold_kg_s',
    'fluid_density_hot', 'fluid_density_cold',
    'fluid_viscosity_hot', 'fluid_viscosity_cold',
    'specific_heat_hot', 'specific_heat_cold',
    'thermal_conductivity_hot', 'thermal_conductivity_cold',
    'tube_diameter', 'coil_diameter', 'coil_pitch',
    'number_of_turns', 'shell_diameter',
    'Re_hot', 'Re_cold', 'Pr_hot', 'Pr_cold', 'De'
]

TARGET_COLS = [
    'nusselt_number', 'effectiveness', 'friction_factor',
    'heat_transfer_coeff', 'pressure_drop_total'
]

TARGET_LABELS = {
    'nusselt_number': 'Nusselt Number (Nu)',
    'effectiveness': 'Effectiveness (ε)',
    'friction_factor': 'Friction Factor (f)',
    'heat_transfer_coeff': 'Heat Transfer Coeff (h)',
    'pressure_drop_total': 'Pressure Drop (ΔP)'
}


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 1: Data Loading & Exploration
# ═══════════════════════════════════════════════════════════════════════════════
print("=" * 70)
print("STEP 1: Data Loading & Exploration")
print("=" * 70)

df = pd.read_csv(DATA_PATH)
print(f"Dataset shape: {df.shape}")
print(f"Missing values: {df.isnull().sum().sum()}")
print(f"\nFeature statistics:")
print(df[INPUT_FEATURES + TARGET_COLS].describe().round(4).to_string())


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 2: Define Features and Targets
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("STEP 2: Define Features and Targets")
print("=" * 70)

X = df[INPUT_FEATURES].copy()
y = df[TARGET_COLS].copy()
print(f"Input features: {X.shape[1]} columns")
print(f"Target outputs:  {y.shape[1]} columns")
print(f"Input features: {INPUT_FEATURES}")
print(f"Target columns: {TARGET_COLS}")


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 3: Outlier Removal (3×IQR + physical validity)
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("STEP 3: Outlier Removal")
print("=" * 70)

n_before = len(df)

# Physical validity checks
mask = (y['nusselt_number'] > 0) & \
       (y['friction_factor'] > 0) & \
       (y['effectiveness'] >= 0) & (y['effectiveness'] <= 1) & \
       (y['heat_transfer_coeff'] > 0) & \
       (y['pressure_drop_total'] > 0)

X = X[mask]
y = y[mask]
print(f"After physical validity check: {len(X)} rows (removed {n_before - len(X)})")

# IQR-based outlier removal on targets
n_before_iqr = len(X)
for col in TARGET_COLS:
    Q1 = y[col].quantile(0.25)
    Q3 = y[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 3 * IQR
    upper = Q3 + 3 * IQR
    mask_iqr = (y[col] >= lower) & (y[col] <= upper)
    X = X[mask_iqr]
    y = y[mask_iqr]

print(f"After 3×IQR outlier removal: {len(X)} rows (removed {n_before_iqr - len(X)})")


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 4: Train / Validation / Test Split (70/15/15)
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("STEP 4: Train/Val/Test Split (70/15/15)")
print("=" * 70)

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.30, random_state=42
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.50, random_state=42
)

print(f"Training set:   {X_train.shape[0]} samples")
print(f"Validation set: {X_val.shape[0]} samples")
print(f"Test set:       {X_test.shape[0]} samples")


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 5: Scaling
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("STEP 5: Feature & Target Scaling")
print("=" * 70)

# Input: MinMaxScaler
input_scaler = MinMaxScaler()
X_train_scaled = input_scaler.fit_transform(X_train)
X_val_scaled = input_scaler.transform(X_val)
X_test_scaled = input_scaler.transform(X_test)

# Output: StandardScaler
output_scaler = StandardScaler()
y_train_scaled = output_scaler.fit_transform(y_train)
y_val_scaled = output_scaler.transform(y_val)
y_test_scaled = output_scaler.transform(y_test)

print("Input scaler: MinMaxScaler [0, 1]")
print("Output scaler: StandardScaler (Z-score)")
print("Scalers fitted on training data only ✓")

# Save scalers
with open(os.path.join(MODELS_DIR, 'input_scaler.pkl'), 'wb') as f:
    pickle.dump(input_scaler, f)
with open(os.path.join(MODELS_DIR, 'output_scaler.pkl'), 'wb') as f:
    pickle.dump(output_scaler, f)


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 6: Model 1 — MLP (ANN) Baseline
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("STEP 6: Model 1 — MLP (ANN) Baseline")
print("=" * 70)

mlp = MLPRegressor(
    hidden_layer_sizes=(256, 128, 64, 32),
    activation='relu',
    solver='adam',
    max_iter=500,
    random_state=42,
    early_stopping=True,
    validation_fraction=0.15,
    learning_rate_init=0.001,
    batch_size=64,
    verbose=False
)
mlp.fit(X_train_scaled, y_train_scaled)

# Save training loss curve
mlp_loss_curve = mlp.loss_curve_
mlp_val_scores = mlp.validation_scores_ if hasattr(mlp, 'validation_scores_') else None

y_pred_mlp_scaled = mlp.predict(X_test_scaled)
y_pred_mlp = output_scaler.inverse_transform(y_pred_mlp_scaled)

print(f"MLP converged in {mlp.n_iter_} iterations")
print(f"Final training loss: {mlp_loss_curve[-1]:.6f}")

# Save model
with open(os.path.join(MODELS_DIR, 'mlp_model.pkl'), 'wb') as f:
    pickle.dump(mlp, f)


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 7: Model 2 — Random Forest Ensemble
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("STEP 7: Model 2 — Random Forest Ensemble")
print("=" * 70)

rf = MultiOutputRegressor(
    RandomForestRegressor(
        n_estimators=200,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=42,
        n_jobs=-1
    )
)
rf.fit(X_train_scaled, y_train)  # RF does not need scaled outputs

y_pred_rf = rf.predict(X_test_scaled)
print("Random Forest trained ✓ (200 trees)")

with open(os.path.join(MODELS_DIR, 'rf_model.pkl'), 'wb') as f:
    pickle.dump(rf, f)


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 8: Model 3 — Gradient Boosting
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("STEP 8: Model 3 — Gradient Boosting")
print("=" * 70)

gb = MultiOutputRegressor(
    GradientBoostingRegressor(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.1,
        subsample=0.8,
        random_state=42
    )
)
gb.fit(X_train_scaled, y_train)  # GB does not need scaled outputs

y_pred_gb = gb.predict(X_test_scaled)
print("Gradient Boosting trained ✓ (200 boosting rounds)")

with open(os.path.join(MODELS_DIR, 'gb_model.pkl'), 'wb') as f:
    pickle.dump(gb, f)


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 9: Model 4 — Physics-Informed Neural Network (PINN)
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("STEP 9: Model 4 — Physics-Informed Neural Network (PINN)")
print("=" * 70)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")


class PINN(nn.Module):
    """Physics-Informed Neural Network for HCHE prediction."""
    def __init__(self, in_dim=22, out_dim=5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(0.1),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, out_dim)
        )

    def forward(self, x):
        return self.net(x)


def physics_loss_fn(pred_original, inputs_original):
    """
    Physics-based loss enforcing Blasius friction factor correlation.
    f ≈ 0.316 × Re^(-0.25)
    
    pred_original: predictions in original scale
    inputs_original: inputs in original scale (unscaled)
    """
    re_idx = INPUT_FEATURES.index('Re_hot')
    Re = inputs_original[:, re_idx]
    
    # Blasius correlation for friction factor
    f_blasius = 0.316 * torch.pow(Re + 1e-8, -0.25)
    f_pred = pred_original[:, 2]  # friction_factor
    
    loss_friction = torch.mean((f_pred - f_blasius) ** 2)
    
    # Physical constraint: Nu > 0, f > 0, effectiveness in [0,1]
    loss_nu_positive = torch.mean(torch.relu(-pred_original[:, 0]))
    loss_f_positive = torch.mean(torch.relu(-pred_original[:, 2]))
    loss_eff_bounds = torch.mean(torch.relu(pred_original[:, 1] - 1.0)) + \
                      torch.mean(torch.relu(-pred_original[:, 1]))
    
    return loss_friction + 0.1 * (loss_nu_positive + loss_f_positive + loss_eff_bounds)


# Prepare PyTorch tensors
X_train_t = torch.FloatTensor(X_train_scaled).to(device)
y_train_t = torch.FloatTensor(y_train_scaled).to(device)
X_val_t = torch.FloatTensor(X_val_scaled).to(device)
y_val_t = torch.FloatTensor(y_val_scaled).to(device)
X_test_t = torch.FloatTensor(X_test_scaled).to(device)

# Original-scale inputs for physics loss
X_train_orig_t = torch.FloatTensor(X_train.values).to(device)

train_dataset = TensorDataset(X_train_t, y_train_t, X_train_orig_t)
train_loader = DataLoader(train_dataset, batch_size=64, shuffle=True)

pinn_model = PINN(in_dim=22, out_dim=5).to(device)
optimizer = optim.Adam(pinn_model.parameters(), lr=0.001, weight_decay=1e-5)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=15, factor=0.5)
mse_loss = nn.MSELoss()

lambda_phys = 0.1
n_epochs = 300
pinn_train_losses = []
pinn_val_losses = []
best_val_loss = float('inf')
patience_counter = 0
patience = 30

print(f"Training PINN for up to {n_epochs} epochs (lambda_phys={lambda_phys})...")

for epoch in range(n_epochs):
    pinn_model.train()
    epoch_loss = 0.0
    for X_batch, y_batch, X_orig_batch in train_loader:
        optimizer.zero_grad()
        pred = pinn_model(X_batch)
        
        # Data loss (MSE on scaled targets)
        data_loss = mse_loss(pred, y_batch)
        
        # Physics loss (on original scale predictions)
        pred_original = torch.FloatTensor(
            output_scaler.inverse_transform(pred.detach().cpu().numpy())
        ).to(device)
        phys_loss = physics_loss_fn(pred_original, X_orig_batch)
        
        total_loss = data_loss + lambda_phys * phys_loss
        total_loss.backward()
        optimizer.step()
        epoch_loss += total_loss.item()
    
    avg_train_loss = epoch_loss / len(train_loader)
    pinn_train_losses.append(avg_train_loss)
    
    # Validation
    pinn_model.eval()
    with torch.no_grad():
        val_pred = pinn_model(X_val_t)
        val_loss = mse_loss(val_pred, y_val_t).item()
        pinn_val_losses.append(val_loss)
    
    scheduler.step(val_loss)
    
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        patience_counter = 0
        torch.save(pinn_model.state_dict(), os.path.join(MODELS_DIR, 'pinn_best.pth'))
    else:
        patience_counter += 1
    
    if patience_counter >= patience:
        print(f"  Early stopping at epoch {epoch+1}")
        break
    
    if (epoch + 1) % 50 == 0:
        print(f"  Epoch {epoch+1}: train_loss={avg_train_loss:.6f}, val_loss={val_loss:.6f}")

# Load best model and predict
pinn_model.load_state_dict(torch.load(os.path.join(MODELS_DIR, 'pinn_best.pth'), weights_only=True))
pinn_model.eval()
with torch.no_grad():
    y_pred_pinn_scaled = pinn_model(X_test_t).cpu().numpy()
    y_pred_pinn = output_scaler.inverse_transform(y_pred_pinn_scaled)

print(f"PINN training complete. Best val loss: {best_val_loss:.6f}")


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 10: Evaluation Metrics
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("STEP 10: Evaluation Metrics")
print("=" * 70)

y_test_np = y_test.values


def compute_metrics(y_true, y_pred, model_name):
    """Compute R², RMSE, MAE, MAPE for each target."""
    results = {}
    for i, col in enumerate(TARGET_COLS):
        yt = y_true[:, i]
        yp = y_pred[:, i]
        r2 = r2_score(yt, yp)
        rmse = np.sqrt(mean_squared_error(yt, yp))
        mae = mean_absolute_error(yt, yp)
        # MAPE with protection against zero
        mask = np.abs(yt) > 1e-10
        if mask.sum() > 0:
            mape = np.mean(np.abs((yt[mask] - yp[mask]) / yt[mask])) * 100
        else:
            mape = 0.0
        results[col] = {'R2': r2, 'RMSE': rmse, 'MAE': mae, 'MAPE': mape}
    return results


models_results = {
    'MLP (ANN)': compute_metrics(y_test_np, y_pred_mlp, 'MLP'),
    'Random Forest': compute_metrics(y_test_np, y_pred_rf, 'Random Forest'),
    'Gradient Boosting': compute_metrics(y_test_np, y_pred_gb, 'Gradient Boosting'),
    'PINN': compute_metrics(y_test_np, y_pred_pinn, 'PINN'),
}

# Print comprehensive results table
print(f"\n{'Model':<20} {'Target':<25} {'R²':>8} {'RMSE':>14} {'MAE':>14} {'MAPE%':>8}")
print("-" * 90)
for model_name, metrics in models_results.items():
    for col, m in metrics.items():
        print(f"{model_name:<20} {TARGET_LABELS[col]:<25} {m['R2']:>8.4f} {m['RMSE']:>14.4f} "
              f"{m['MAE']:>14.4f} {m['MAPE']:>8.2f}")
    print()

# Summary table
print("\n" + "=" * 70)
print("SUMMARY: R² Scores by Model and Target")
print("=" * 70)
summary_data = []
for model_name, metrics in models_results.items():
    row = {'Model': model_name}
    for col, m in metrics.items():
        row[TARGET_LABELS[col]] = m['R2']
    row['Average R²'] = np.mean([m['R2'] for m in metrics.values()])
    summary_data.append(row)

summary_df = pd.DataFrame(summary_data)
print(summary_df.to_string(index=False, float_format='%.4f'))

# Save results
summary_df.to_csv(os.path.join(PLOTS_DIR, 'model_comparison_results.csv'), index=False)
with open(os.path.join(MODELS_DIR, 'evaluation_results.json'), 'w') as f:
    json.dump(models_results, f, indent=2)


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 11: Feature Importance
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("STEP 11: Feature Importance (Random Forest)")
print("=" * 70)

importances = np.mean(
    [est.feature_importances_ for est in rf.estimators_], axis=0
)
feat_imp = pd.Series(importances, index=INPUT_FEATURES).sort_values(ascending=False)
print("\nTop 10 Features:")
for feat, imp in feat_imp.head(10).items():
    print(f"  {feat:<35} {imp:.4f}")


# ═══════════════════════════════════════════════════════════════════════════════
# STEP 12: Visualizations
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("STEP 12: Generating All Visualizations")
print("=" * 70)

plt.style.use('seaborn-v0_8-whitegrid')
COLORS = {
    'MLP (ANN)': '#2196F3',
    'Random Forest': '#4CAF50',
    'Gradient Boosting': '#FF9800',
    'PINN': '#9C27B0'
}

# ─── Plot 1: Model R² Comparison Bar Chart ────────────────────────────────
print("  [1/8] R² Comparison Bar Chart...")
fig, ax = plt.subplots(figsize=(14, 7))
x = np.arange(len(TARGET_COLS))
width = 0.18
for i, (model_name, metrics) in enumerate(models_results.items()):
    r2_vals = [metrics[col]['R2'] for col in TARGET_COLS]
    bars = ax.bar(x + i * width, r2_vals, width, label=model_name,
                  color=COLORS[model_name], edgecolor='white', linewidth=0.5)
    for bar, val in zip(bars, r2_vals):
        ax.text(bar.get_x() + bar.get_width() / 2., bar.get_height() + 0.002,
                f'{val:.3f}', ha='center', va='bottom', fontsize=7, fontweight='bold')

ax.set_xlabel('Target Variable', fontsize=12)
ax.set_ylabel('R² Score', fontsize=12)
ax.set_title('Model Comparison — R² Score per Target Variable', fontsize=14, fontweight='bold')
ax.set_xticks(x + 1.5 * width)
ax.set_xticklabels([TARGET_LABELS[c] for c in TARGET_COLS], rotation=15, ha='right')
ax.set_ylim(0, 1.08)
ax.axhline(y=0.95, color='red', linestyle='--', alpha=0.5, label='R²=0.95 threshold')
ax.legend(loc='lower right', fontsize=10)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, '01_r2_comparison.png'), dpi=200)
plt.close()


# ─── Plot 2: Predicted vs Actual Scatter Plots ────────────────────────────
print("  [2/8] Predicted vs Actual Scatter Plots...")
fig, axes = plt.subplots(2, 3, figsize=(18, 12))
axes = axes.flatten()
predictions = {
    'MLP (ANN)': y_pred_mlp,
    'Random Forest': y_pred_rf,
    'Gradient Boosting': y_pred_gb,
    'PINN': y_pred_pinn
}

for idx, col in enumerate(TARGET_COLS):
    ax = axes[idx]
    for model_name, y_pred in predictions.items():
        ax.scatter(y_test_np[:, idx], y_pred[:, idx], alpha=0.3, s=10,
                   color=COLORS[model_name], label=model_name)
    
    # Perfect prediction line
    mn = min(y_test_np[:, idx].min(), min(p[:, idx].min() for p in predictions.values()))
    mx = max(y_test_np[:, idx].max(), max(p[:, idx].max() for p in predictions.values()))
    ax.plot([mn, mx], [mn, mx], 'k--', alpha=0.5, linewidth=1.5, label='Perfect')
    ax.set_xlabel(f'Actual {TARGET_LABELS[col]}', fontsize=10)
    ax.set_ylabel(f'Predicted {TARGET_LABELS[col]}', fontsize=10)
    ax.set_title(TARGET_LABELS[col], fontsize=12, fontweight='bold')
    ax.legend(fontsize=7, loc='upper left')

axes[5].axis('off')
fig.suptitle('Predicted vs Actual — All Models', fontsize=16, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, '02_pred_vs_actual.png'), dpi=200, bbox_inches='tight')
plt.close()


# ─── Plot 3: Feature Correlation Heatmap ──────────────────────────────────
print("  [3/8] Feature Correlation Heatmap...")
corr_cols = INPUT_FEATURES + TARGET_COLS
corr_matrix = df[corr_cols].corr()
mask = np.triu(np.ones_like(corr_matrix, dtype=bool))

fig, ax = plt.subplots(figsize=(20, 16))
sns.heatmap(corr_matrix, mask=mask, cmap='RdBu_r', center=0,
            annot=False, fmt='.2f', square=True,
            linewidths=0.5, ax=ax, cbar_kws={'shrink': 0.8})
ax.set_title('Feature Correlation Heatmap (Lower Triangle)', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, '03_correlation_heatmap.png'), dpi=200)
plt.close()


# ─── Plot 4: Target Variable Distributions ────────────────────────────────
print("  [4/8] Target Variable Distributions...")
fig, axes = plt.subplots(1, 5, figsize=(22, 4.5))
colors = ['#2196F3', '#4CAF50', '#FF9800', '#F44336', '#9C27B0']
for i, col in enumerate(TARGET_COLS):
    axes[i].hist(y[col], bins=40, color=colors[i], alpha=0.75, edgecolor='white')
    axes[i].set_title(TARGET_LABELS[col], fontsize=11, fontweight='bold')
    axes[i].set_xlabel('Value', fontsize=9)
    axes[i].set_ylabel('Frequency', fontsize=9)
    # Add stats
    axes[i].axvline(y[col].mean(), color='black', linestyle='--', alpha=0.7, label=f'Mean: {y[col].mean():.2f}')
    axes[i].legend(fontsize=7)

fig.suptitle('Target Variable Distributions', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, '04_target_distributions.png'), dpi=200)
plt.close()


# ─── Plot 5: Feature Importance ───────────────────────────────────────────
print("  [5/8] Feature Importance Plot...")
fig, ax = plt.subplots(figsize=(10, 8))
feat_imp_sorted = feat_imp.sort_values(ascending=True)
colors_fi = plt.cm.viridis(np.linspace(0.2, 0.9, len(feat_imp_sorted)))
ax.barh(range(len(feat_imp_sorted)), feat_imp_sorted.values, color=colors_fi)
ax.set_yticks(range(len(feat_imp_sorted)))
ax.set_yticklabels(feat_imp_sorted.index, fontsize=9)
ax.set_xlabel('Mean Feature Importance (RF)', fontsize=12)
ax.set_title('Feature Importance — Random Forest (Averaged)', fontsize=14, fontweight='bold')
for i, v in enumerate(feat_imp_sorted.values):
    ax.text(v + 0.001, i, f'{v:.4f}', va='center', fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, '05_feature_importance.png'), dpi=200)
plt.close()


# ─── Plot 6: Training Loss Curves ─────────────────────────────────────────
print("  [6/8] Training Loss Curves...")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# MLP loss curve
ax1.plot(mlp_loss_curve, color='#2196F3', linewidth=1.5, label='Training Loss')
ax1.set_xlabel('Epoch', fontsize=11)
ax1.set_ylabel('Loss', fontsize=11)
ax1.set_title('MLP (sklearn) Training Loss', fontsize=13, fontweight='bold')
ax1.set_yscale('log')
ax1.legend()
ax1.grid(True, alpha=0.3)

# PINN loss curves
ax2.plot(pinn_train_losses, color='#9C27B0', linewidth=1.5, label='Train Loss', alpha=0.8)
ax2.plot(pinn_val_losses, color='#FF9800', linewidth=1.5, label='Validation Loss', alpha=0.8)
ax2.set_xlabel('Epoch', fontsize=11)
ax2.set_ylabel('Loss', fontsize=11)
ax2.set_title('PINN Training & Validation Loss', fontsize=13, fontweight='bold')
ax2.set_yscale('log')
ax2.legend()
ax2.grid(True, alpha=0.3)

fig.suptitle('Model Training Convergence', fontsize=15, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, '06_training_loss.png'), dpi=200, bbox_inches='tight')
plt.close()


# ─── Plot 7: RMSE Comparison (Log Scale) ──────────────────────────────────
print("  [7/8] RMSE Comparison (Log Scale)...")
fig, ax = plt.subplots(figsize=(14, 7))
x = np.arange(len(TARGET_COLS))
width = 0.18
for i, (model_name, metrics) in enumerate(models_results.items()):
    rmse_vals = [metrics[col]['RMSE'] for col in TARGET_COLS]
    ax.bar(x + i * width, rmse_vals, width, label=model_name,
           color=COLORS[model_name], edgecolor='white', linewidth=0.5)

ax.set_xlabel('Target Variable', fontsize=12)
ax.set_ylabel('RMSE (log scale)', fontsize=12)
ax.set_title('RMSE Comparison — All Models (Log Scale)', fontsize=14, fontweight='bold')
ax.set_xticks(x + 1.5 * width)
ax.set_xticklabels([TARGET_LABELS[c] for c in TARGET_COLS], rotation=15, ha='right')
ax.set_yscale('log')
ax.legend(fontsize=10)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, '07_rmse_comparison.png'), dpi=200)
plt.close()


# ─── Plot 8: Physics Scatter — Re vs Nu, De vs Nu ─────────────────────────
print("  [8/8] Physics Scatter Plots...")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

# Re vs Nu colored by effectiveness
sc1 = ax1.scatter(df['Re_hot'], df['nusselt_number'], c=df['effectiveness'],
                  cmap='viridis', alpha=0.5, s=8, edgecolors='none')
ax1.set_xlabel('Reynolds Number (Re_hot)', fontsize=11)
ax1.set_ylabel('Nusselt Number (Nu)', fontsize=11)
ax1.set_title('Re vs Nu (colored by Effectiveness)', fontsize=13, fontweight='bold')
plt.colorbar(sc1, ax=ax1, label='Effectiveness (ε)')

# De vs Nu colored by friction factor
sc2 = ax2.scatter(df['De'], df['nusselt_number'], c=df['friction_factor'],
                  cmap='plasma', alpha=0.5, s=8, edgecolors='none')
ax2.set_xlabel('Dean Number (De)', fontsize=11)
ax2.set_ylabel('Nusselt Number (Nu)', fontsize=11)
ax2.set_title('De vs Nu (colored by Friction Factor)', fontsize=13, fontweight='bold')
plt.colorbar(sc2, ax=ax2, label='Friction Factor (f)')

fig.suptitle('Physical Relationships in HCHE Dataset', fontsize=15, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, '08_physics_scatter.png'), dpi=200, bbox_inches='tight')
plt.close()


# ─── Bonus Plot: MAPE Comparison ──────────────────────────────────────────
print("  [Bonus] MAPE Comparison...")
fig, ax = plt.subplots(figsize=(14, 7))
x = np.arange(len(TARGET_COLS))
width = 0.18
for i, (model_name, metrics) in enumerate(models_results.items()):
    mape_vals = [metrics[col]['MAPE'] for col in TARGET_COLS]
    ax.bar(x + i * width, mape_vals, width, label=model_name,
           color=COLORS[model_name], edgecolor='white', linewidth=0.5)

ax.set_xlabel('Target Variable', fontsize=12)
ax.set_ylabel('MAPE (%)', fontsize=12)
ax.set_title('Mean Absolute Percentage Error — All Models', fontsize=14, fontweight='bold')
ax.set_xticks(x + 1.5 * width)
ax.set_xticklabels([TARGET_LABELS[c] for c in TARGET_COLS], rotation=15, ha='right')
ax.legend(fontsize=10)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, '09_mape_comparison.png'), dpi=200)
plt.close()


print("\n" + "=" * 70)
print("ALL DONE! Results saved to:")
print(f"  Models:  {MODELS_DIR}/")
print(f"  Plots:   {PLOTS_DIR}/")
print(f"  Metrics: {os.path.join(PLOTS_DIR, 'model_comparison_results.csv')}")
print("=" * 70)
