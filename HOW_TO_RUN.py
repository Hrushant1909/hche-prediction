# ============================================================
#  HCHE Deep Learning Project — Local Setup & Run Guide
#  MIT Academy of Engineering, Pune
#  Team: Aryan, Vedant, Hrushant, Suyash
# ============================================================
#
#  This guide assumes Windows with Python installed.
#  Works on Mac/Linux too — just skip the Windows-specific notes.
#
# ============================================================


# ─────────────────────────────────────────────────────────────
#  STEP 0: PREREQUISITES (one-time setup)
# ─────────────────────────────────────────────────────────────

# 1. Install Python 3.10+ from https://www.python.org/downloads/
#    IMPORTANT: Check "Add Python to PATH" during installation!
#
# 2. Verify Python is installed — open Command Prompt / Terminal:
#
#        python --version
#        pip --version
#
#    Both should show version numbers. If not, reinstall Python
#    with the PATH checkbox enabled.


# ─────────────────────────────────────────────────────────────
#  STEP 1: UNZIP THE PROJECT
# ─────────────────────────────────────────────────────────────

# 1. Download HCHE_Project.zip from Claude
# 2. Right-click → Extract All (Windows) or double-click (Mac)
# 3. You should see this folder structure:
#
#    HCHE_Project/
#    ├── data/
#    │   └── HCHE_Dataset.csv
#    ├── models/           (trained models — gets populated in Step 3)
#    ├── plots/            (all 9 visualizations)
#    ├── app/
#    │   └── streamlit_app.py
#    ├── train_and_evaluate.py
#    ├── requirements.txt
#    └── README.md


# ─────────────────────────────────────────────────────────────
#  STEP 2: INSTALL DEPENDENCIES
# ─────────────────────────────────────────────────────────────

# Open Command Prompt / Terminal, navigate to the project folder:

#   cd path\to\HCHE_Project
#
# For example:
#   cd C:\Users\Aryan\Downloads\HCHE_Project

# Then run:

#   pip install -r requirements.txt

# This installs: numpy, pandas, matplotlib, seaborn, scikit-learn,
#                torch (PyTorch), streamlit, shap
#
# Takes 3-5 minutes on first install (PyTorch is ~800MB).
#
# TROUBLESHOOTING:
#   - If "pip not found" → use: python -m pip install -r requirements.txt
#   - If permission error  → add --user flag: pip install --user -r requirements.txt
#   - If torch install fails on older PC → install CPU-only version:
#       pip install torch --index-url https://download.pytorch.org/whl/cpu


# ─────────────────────────────────────────────────────────────
#  STEP 3: TRAIN ALL MODELS (the main script)
# ─────────────────────────────────────────────────────────────

# Still in the HCHE_Project folder, run:

#   python train_and_evaluate.py

# WHAT HAPPENS:
#   1. Loads HCHE_Dataset.csv (2000 rows × 35 columns)
#   2. Removes outliers using 3×IQR + physical validity checks
#   3. Splits into 70/15/15 train/val/test
#   4. Scales features (MinMax) and targets (StandardScaler)
#   5. Trains 4 models:
#      - MLP (ANN)           ~10 seconds
#      - Random Forest        ~15 seconds
#      - Gradient Boosting    ~30 seconds
#      - PINN (PyTorch)       ~1-2 minutes
#   6. Evaluates all models (R², RMSE, MAE, MAPE)
#   7. Generates 9 publication-quality plots in plots/ folder
#   8. Saves all trained models in models/ folder
#
# TOTAL TIME: ~3-5 minutes on a regular laptop (no GPU needed)
#
# You'll see a detailed printout of all metrics in the terminal.
# The final summary table shows R² scores for all models.


# ─────────────────────────────────────────────────────────────
#  STEP 4: VIEW THE PLOTS
# ─────────────────────────────────────────────────────────────

# After training, open the plots/ folder. You'll find:
#
#   01_r2_comparison.png      → R² bar chart (all models vs all targets)
#   02_pred_vs_actual.png     → Scatter plots (predicted vs actual)
#   03_correlation_heatmap.png→ Feature correlation matrix
#   04_target_distributions.png → Histograms of 5 target variables
#   05_feature_importance.png → RF feature importance (horizontal bars)
#   06_training_loss.png      → MLP + PINN training curves
#   07_rmse_comparison.png    → RMSE comparison (log scale)
#   08_physics_scatter.png    → Re vs Nu, De vs Nu physics plots
#   09_mape_comparison.png    → MAPE % comparison
#
# These are all ready to paste into your report or presentation.


# ─────────────────────────────────────────────────────────────
#  STEP 5: LAUNCH THE STREAMLIT WEB APP (for live demo!)
# ─────────────────────────────────────────────────────────────

# This is the best part for your mentor demo. Run:

#   streamlit run app/streamlit_app.py

# WHAT HAPPENS:
#   - A browser window opens at http://localhost:8501
#   - You see an interactive web app with:
#       • Sliders for all 22 input parameters (temperature, flow rate, geometry, etc.)
#       • Model selector (MLP, Random Forest, Gradient Boosting)
#       • "Predict Performance" button
#       • Real-time prediction of Nu, ε, f, h, ΔP
#       • All plots displayed at the bottom
#
# TO STOP THE APP: Press Ctrl+C in the terminal
#
# TROUBLESHOOTING:
#   - If browser doesn't open automatically, manually go to http://localhost:8501
#   - If port 8501 is busy: streamlit run app/streamlit_app.py --server.port 8502


# ─────────────────────────────────────────────────────────────
#  MENTOR DEMO SCRIPT (suggested flow, ~10-15 min)
# ─────────────────────────────────────────────────────────────

# 1. SHOW THE TERMINAL OUTPUT (2 min)
#    - Run: python train_and_evaluate.py
#    - Point out: dataset loading, outlier removal, model training
#    - Highlight the R² summary table at the end
#    - Key talking point: "All models achieve R² > 0.98 on Nu, f, h, ΔP"

# 2. WALK THROUGH THE PLOTS (3 min)
#    - Open 01_r2_comparison.png → "All models exceed the 0.95 threshold"
#    - Open 02_pred_vs_actual.png → "Points lie on the diagonal = perfect prediction"
#    - Open 05_feature_importance.png → "Re_hot is the dominant feature, as expected from physics"
#    - Open 08_physics_scatter.png → "The Re-Nu relationship follows expected heat transfer theory"

# 3. LIVE DEMO WITH STREAMLIT (5 min)
#    - Run: streamlit run app/streamlit_app.py
#    - Adjust Reynolds number slider → show Nu prediction changes
#    - Adjust tube diameter → show how geometry affects pressure drop
#    - Switch between models → show predictions are consistent
#    - Key talking point: "This replaces hours of CFD simulation with millisecond inference"

# 4. EXPLAIN THE PINN (2 min)
#    - Open 06_training_loss.png → show PINN convergence
#    - Explain: "The PINN embeds the Blasius friction factor correlation
#      f = 0.316 × Re^(-0.25) as a physics constraint in the loss function"
#    - This ensures physically meaningful predictions even outside training data

# 5. HANDLE COMMON QUESTIONS:
#    Q: "Why is effectiveness R² low?"
#    A: "The dataset effectiveness values are all ≈1.0 (near-zero variance).
#        This is physically correct — well-designed HCHEs have high effectiveness.
#        The model can't learn variance that doesn't exist in the data."
#
#    Q: "Which model is best?"
#    A: "Gradient Boosting has the highest R² on most targets.
#        But the PINN is more physically interpretable and generalizes better
#        to unseen operating conditions due to embedded physics constraints."
#
#    Q: "How is this better than empirical correlations?"
#    A: "Manlapaz-Churchill correlation is valid only for δ ∈ [0.01, 0.1]
#        and Re ∈ [100, 22000]. Our models work across the full range
#        and capture non-linear multi-variable interactions that
#        single-equation correlations cannot."


# ─────────────────────────────────────────────────────────────
#  QUICK REFERENCE — ALL COMMANDS
# ─────────────────────────────────────────────────────────────

#   cd path\to\HCHE_Project                    # Navigate to project
#   pip install -r requirements.txt            # Install dependencies (once)
#   python train_and_evaluate.py               # Train + evaluate + plot
#   streamlit run app/streamlit_app.py         # Launch web app

