# Deep Learning for Thermal-Hydraulic Performance Prediction of Helical Coil Heat Exchangers

**Course:** Deep Learning (2311332) — Multi-Disciplinary Miner  
**Institution:** MIT Academy of Engineering, Pune  
**Team:** Aryan Tiwari, Vedant Salvi, Hrushant Motinge, Suyash Dixit  
**Guides:** Dr. Diptee Ghusse, Dr. Pramod Kothmire

---

## Project Overview

This project trains deep learning models to predict the thermal-hydraulic performance of Helical Coil Heat Exchangers (HCHEs) — replacing expensive CFD simulations with millisecond-level inference.

**Targets predicted:** Nusselt Number (Nu), Effectiveness (ε), Friction Factor (f), Heat Transfer Coefficient (h), Total Pressure Drop (ΔP)

**Models implemented:**
1. MLP (ANN) — sklearn baseline with 4 hidden layers
2. Random Forest Ensemble — 200 trees
3. Gradient Boosting — 200 boosting rounds
4. Physics-Informed Neural Network (PINN) — PyTorch, with Blasius friction correlation as physics loss

---

## Project Structure

```
HCHE_Project/
├── data/
│   └── HCHE_Dataset.csv          # 2000-sample dataset (35 columns)
├── models/
│   ├── mlp_model.pkl             # Trained MLP
│   ├── rf_model.pkl              # Trained Random Forest
│   ├── gb_model.pkl              # Trained Gradient Boosting
│   ├── pinn_best.pth             # Trained PINN (PyTorch)
│   ├── input_scaler.pkl          # MinMaxScaler for inputs
│   ├── output_scaler.pkl         # StandardScaler for outputs
│   └── evaluation_results.json   # Full metrics
├── plots/
│   ├── 01_r2_comparison.png
│   ├── 02_pred_vs_actual.png
│   ├── 03_correlation_heatmap.png
│   ├── 04_target_distributions.png
│   ├── 05_feature_importance.png
│   ├── 06_training_loss.png
│   ├── 07_rmse_comparison.png
│   ├── 08_physics_scatter.png
│   ├── 09_mape_comparison.png
│   └── model_comparison_results.csv
├── app/
│   └── streamlit_app.py          # Web deployment
├── train_and_evaluate.py         # Main training pipeline
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Train all models & generate plots
```bash
python train_and_evaluate.py
```

### 3. Launch the Streamlit app
```bash
streamlit run app/streamlit_app.py
```

---

## Dataset

- **2,000 samples × 35 columns** — no missing values
- **22 input features:** temperatures, flow rates, fluid properties, geometry, dimensionless numbers
- **5 target outputs:** Nu, ε, f, h, ΔP
- Outlier removal via 3×IQR + physical validity (Nu>0, f>0, ε∈[0,1])
- Split: 70% train / 15% validation / 15% test
- Scaling: MinMax (inputs), StandardScaler (outputs)

---

## PINN Physics Loss

The PINN enforces the **Blasius friction factor correlation** as a soft physics constraint:

```
f ≈ 0.316 × Re^(-0.25)
```

Total loss = MSE_data + λ × (friction_physics_loss + positivity_constraints)

This encourages physically consistent predictions even in unseen operating regimes.

---

## SDG Alignment

| SDG | Contribution |
|-----|-------------|
| SDG 7 — Clean Energy | Optimized HCHEs reduce industrial energy waste |
| SDG 9 — Industry Innovation | AI surrogate for rapid industrial design |
| SDG 13 — Climate Action | Lower energy consumption → lower GHG emissions |

---

## References

1. Manlapaz & Churchill (1981) — Empirical HCHE correlation
2. Jayakumar et al. (2008) — CFD benchmark for HCHE
3. Alimoradi & Veysi (2016) — ANN for shell-and-coil HE
4. Raissi et al. (2019) — Physics-Informed Neural Networks
5. Kwon et al. (2020) — Deep NN for industrial HE
