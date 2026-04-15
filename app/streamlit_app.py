"""
HCHE Performance Predictor — Streamlit Web App
================================================
Interactive tool for predicting thermal-hydraulic performance
of Helical Coil Heat Exchangers using trained DL models.

Run:  streamlit run app/streamlit_app.py
"""

import streamlit as st
import numpy as np
import pandas as pd
import pickle
import os
import json

# ─── Page Config ──────────────────────────────────────────────────────────
st.set_page_config(
    page_title="HCHE Performance Predictor",
    page_icon="🔥",
    layout="wide"
)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, 'models')
PLOTS_DIR = os.path.join(BASE_DIR, 'plots')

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

# ─── Load models ──────────────────────────────────────────────────────────
@st.cache_resource
def load_models():
    models = {}
    scalers = {}
    try:
        with open(os.path.join(MODELS_DIR, 'input_scaler.pkl'), 'rb') as f:
            scalers['input'] = pickle.load(f)
        with open(os.path.join(MODELS_DIR, 'output_scaler.pkl'), 'rb') as f:
            scalers['output'] = pickle.load(f)
        with open(os.path.join(MODELS_DIR, 'mlp_model.pkl'), 'rb') as f:
            models['MLP (ANN)'] = pickle.load(f)
        with open(os.path.join(MODELS_DIR, 'rf_model.pkl'), 'rb') as f:
            models['Random Forest'] = pickle.load(f)
        with open(os.path.join(MODELS_DIR, 'gb_model.pkl'), 'rb') as f:
            models['Gradient Boosting'] = pickle.load(f)
    except FileNotFoundError as e:
        st.error(f"Model files not found. Run train_and_evaluate.py first.\n{e}")
        return None, None
    return models, scalers


# ─── UI ───────────────────────────────────────────────────────────────────
st.title("🔥 HCHE Performance Predictor")
st.markdown("""
**Deep Learning for Thermal-Hydraulic Performance Prediction of Helical Coil Heat Exchangers**  
*MIT Academy of Engineering, Pune — DL (2311332)*
""")

models, scalers = load_models()

if models and scalers:
    st.sidebar.header("⚙️ Input Parameters")
    
    st.sidebar.subheader("🌡️ Temperatures")
    T_hot_in = st.sidebar.slider("Hot Inlet Temp (°C)", 40.0, 150.0, 80.0, 1.0)
    T_cold_in = st.sidebar.slider("Cold Inlet Temp (°C)", 10.0, 50.0, 25.0, 1.0)
    
    st.sidebar.subheader("💧 Flow Rates")
    flow_hot = st.sidebar.number_input("Hot Flow Rate (kg/s)", 0.01, 5.0, 1.0, 0.01)
    flow_cold = st.sidebar.number_input("Cold Flow Rate (kg/s)", 0.01, 5.0, 1.0, 0.01)
    
    st.sidebar.subheader("🧪 Fluid Properties (Hot)")
    density_hot = st.sidebar.number_input("Density Hot (kg/m³)", 900.0, 1100.0, 980.0, 1.0)
    viscosity_hot = st.sidebar.number_input("Viscosity Hot (Pa·s)", 0.0001, 0.005, 0.0003, 0.0001, format="%.4f")
    cp_hot = st.sidebar.number_input("Specific Heat Hot (J/kg·K)", 3800.0, 4500.0, 4200.0, 10.0)
    k_hot = st.sidebar.number_input("Thermal Cond. Hot (W/m·°C)", 0.4, 0.7, 0.58, 0.01)
    
    st.sidebar.subheader("🧪 Fluid Properties (Cold)")
    density_cold = st.sidebar.number_input("Density Cold (kg/m³)", 950.0, 1100.0, 998.0, 1.0)
    viscosity_cold = st.sidebar.number_input("Viscosity Cold (Pa·s)", 0.0001, 0.005, 0.001, 0.0001, format="%.4f")
    cp_cold = st.sidebar.number_input("Specific Heat Cold (J/kg·K)", 3800.0, 4500.0, 4186.0, 10.0)
    k_cold = st.sidebar.number_input("Thermal Cond. Cold (W/m·°C)", 0.4, 0.7, 0.60, 0.01)
    
    st.sidebar.subheader("📐 Geometry")
    tube_d = st.sidebar.number_input("Tube Diameter (m)", 0.005, 0.05, 0.016, 0.001, format="%.3f")
    coil_d = st.sidebar.number_input("Coil Diameter (m)", 0.1, 0.8, 0.35, 0.01)
    coil_pitch = st.sidebar.number_input("Coil Pitch (m)", 0.01, 0.15, 0.05, 0.005)
    n_turns = st.sidebar.slider("Number of Turns", 3.0, 20.0, 9.0, 0.5)
    shell_d = st.sidebar.number_input("Shell Diameter (m)", 0.15, 1.0, 0.40, 0.01)
    
    st.sidebar.subheader("🔢 Dimensionless Numbers")
    Re_hot = st.sidebar.number_input("Re (Hot)", 1000.0, 2000000.0, 50000.0, 1000.0)
    Re_cold = st.sidebar.number_input("Re (Cold)", 100.0, 50000.0, 3500.0, 100.0)
    Pr_hot = st.sidebar.number_input("Pr (Hot)", 0.5, 15.0, 2.0, 0.1)
    Pr_cold = st.sidebar.number_input("Pr (Cold)", 0.5, 15.0, 6.0, 0.1)
    De = st.sidebar.number_input("Dean Number", 500.0, 500000.0, 50000.0, 500.0)
    
    model_choice = st.selectbox("Select Model", list(models.keys()))
    
    if st.button("🚀 Predict Performance", type="primary"):
        X_input = np.array([[
            T_hot_in, T_cold_in, flow_hot, flow_cold,
            density_hot, density_cold, viscosity_hot, viscosity_cold,
            cp_hot, cp_cold, k_hot, k_cold,
            tube_d, coil_d, coil_pitch, n_turns, shell_d,
            Re_hot, Re_cold, Pr_hot, Pr_cold, De
        ]])
        
        X_scaled = scalers['input'].transform(X_input)
        
        model = models[model_choice]
        if model_choice == 'MLP (ANN)':
            pred_scaled = model.predict(X_scaled)
            pred = scalers['output'].inverse_transform(pred_scaled)
        else:
            pred = model.predict(X_scaled)
        
        st.subheader("📊 Predicted Performance")
        col1, col2, col3, col4, col5 = st.columns(5)
        col1.metric("Nusselt Number (Nu)", f"{pred[0][0]:.2f}")
        col2.metric("Effectiveness (ε)", f"{pred[0][1]:.4f}")
        col3.metric("Friction Factor (f)", f"{pred[0][2]:.6f}")
        col4.metric("Heat Transfer Coeff (h)", f"{pred[0][3]:.2f} W/m²·°C")
        col5.metric("Pressure Drop (ΔP)", f"{pred[0][4]:.2f} Pa")
    
    # Show evaluation results if available
    st.markdown("---")
    st.subheader("📈 Model Evaluation Results")
    results_path = os.path.join(PLOTS_DIR, 'model_comparison_results.csv')
    if os.path.exists(results_path):
        results_df = pd.read_csv(results_path)
        st.dataframe(results_df.style.format(precision=4), use_container_width=True)
    
    # Show plots
    st.subheader("📊 Visualizations")
    plot_files = sorted([f for f in os.listdir(PLOTS_DIR) if f.endswith('.png')])
    for pf in plot_files:
        st.image(os.path.join(PLOTS_DIR, pf), caption=pf.replace('.png', '').replace('_', ' ').title())
