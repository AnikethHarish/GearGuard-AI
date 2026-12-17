import streamlit as st
import numpy as np
import pandas as pd
import scipy.signal as signal
from scipy.stats import kurtosis, skew
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import plotly.graph_objects as go
import plotly.express as px

st.set_page_config(
    page_title="GearGuard AI | Multimodal Gearbox Diagnostics",
    page_icon="⚙️",
    layout="wide"
)

@st.cache_data
def generate_gearbox_dataset(n_samples=400, fs=4000, duration=0.5):
    np.random.seed(42)
    t = np.linspace(0, duration, int(fs * duration), endpoint=False)
    n_teeth = 24
    data = []
    classes = ["Healthy", "Tooth Wear", "Surface Pitting", "Tooth Crack"]

    for _ in range(n_samples):
        fault_class = np.random.choice(classes)
        rpm = np.random.uniform(900, 2400)
        load_nm = np.random.uniform(10, 50)
        noise_level = np.random.uniform(0.1, 0.6)

        shaft_freq = rpm / 60.0
        gmf = shaft_freq * n_teeth

        vib = (0.5 + 0.01 * load_nm) * np.sin(2 * np.pi * gmf * t) + 0.2 * np.sin(2 * np.pi * 2 * gmf * t)
        aco = 0.4 * np.sin(2 * np.pi * gmf * t + 0.3) + 0.15 * np.sin(2 * np.pi * 3 * gmf * t)

        if fault_class == "Tooth Wear":
            vib += 0.45 * np.sin(2 * np.pi * 2 * gmf * t) + 0.3 * np.sin(2 * np.pi * 3 * gmf * t)
            aco += 0.65 * np.sin(2 * np.pi * 2.5 * gmf * t) + np.random.normal(0, 0.25, len(t))
        elif fault_class == "Surface Pitting":
            mod = 1 + 0.6 * np.sin(2 * np.pi * shaft_freq * t)
            vib = vib * mod + 0.35 * np.sin(2 * np.pi * (gmf + 2 * shaft_freq) * t)
            aco = aco * mod + 0.4 * np.sin(2 * np.pi * (gmf - 2 * shaft_freq) * t)
        elif fault_class == "Tooth Crack":
            impulse_indices = np.arange(0, len(t), int(fs / shaft_freq))
            impulses = np.zeros_like(t)
            for idx in impulse_indices:
                if idx < len(t):
                    decay = np.exp(-np.arange(min(60, len(t) - idx)) / 10.0)
                    impulses[idx:idx+len(decay)] += 2.2 * decay * np.sin(2 * np.pi * 4 * gmf * t[:len(decay)])
            vib += impulses
            aco += 0.8 * impulses

        vib += np.random.normal(0, noise_level * 0.5, len(t))
        aco += np.random.normal(0, noise_level * 1.1, len(t))

        features = extract_multimodal_features(vib, aco, fs, rpm, load_nm)
        features["Fault_Class"] = fault_class
        data.append(features)

    return pd.DataFrame(data)

def extract_multimodal_features(vib, aco, fs, rpm, load_nm):
    vib_rms = np.sqrt(np.mean(vib**2))
    vib_kurt = kurtosis(vib)
    vib_crest = np.max(np.abs(vib)) / (vib_rms + 1e-8)
    vib_skew = skew(vib)

    vib_fft = np.abs(np.fft.rfft(vib))
    vib_spec_energy = np.sum(vib_fft**2) / len(vib_fft)

    aco_rms = np.sqrt(np.mean(aco**2))
    aco_kurt = kurtosis(aco)
    aco_zcr = ((aco[:-1] * aco[1:]) < 0).sum() / len(aco)
    freqs, psd = signal.welch(aco, fs)
    aco_spec_centroid = np.sum(freqs * psd) / (np.sum(psd) + 1e-8)
    aco_high_band = np.sum(psd[freqs > 1000])

    return {
        "RPM": rpm,
        "Load_Nm": load_nm,
        "Vib_RMS": vib_rms,
        "Vib_Kurtosis": vib_kurt,
        "Vib_CrestFactor": vib_crest,
        "Vib_Skewness": vib_skew,
        "Vib_SpecEnergy": vib_spec_energy,
        "Aco_RMS": aco_rms,
        "Aco_Kurtosis": aco_kurt,
        "Aco_ZCR": aco_zcr,
        "Aco_SpecCentroid": aco_spec_centroid,
        "Aco_HighBandEnergy": aco_high_band
    }

@st.cache_resource
def train_models(df):
    vib_cols = ["Vib_RMS", "Vib_Kurtosis", "Vib_CrestFactor", "Vib_Skewness", "Vib_SpecEnergy"]
    aco_cols = ["Aco_RMS", "Aco_Kurtosis", "Aco_ZCR", "Aco_SpecCentroid", "Aco_HighBandEnergy"]
    fusion_cols = vib_cols + aco_cols + ["RPM", "Load_Nm"]

    X_train, X_test, y_train, y_test = train_test_split(
        df[fusion_cols], df["Fault_Class"], test_size=0.25, random_state=42, stratify=df["Fault_Class"]
    )

    models = {
        "Acoustic-Only Baseline": RandomForestClassifier(n_estimators=100, random_state=42).fit(X_train[aco_cols], y_train),
        "Vibration-Only Baseline": RandomForestClassifier(n_estimators=100, random_state=42).fit(X_train[vib_cols], y_train),
        "Multimodal Fusion (Ours)": GradientBoostingClassifier(n_estimators=120, random_state=42).fit(X_train[fusion_cols], y_train)
    }

    metrics = {}
    for name, model in models.items():
        cols = aco_cols if "Acoustic" in name else (vib_cols if "Vibration" in name else fusion_cols)
        preds = model.predict(X_test[cols])
        metrics[name] = {
            "Accuracy": accuracy_score(y_test, preds),
            "F1-Score": f1_score(y_test, preds, average="weighted"),
            "Confusion_Matrix": confusion_matrix(y_test, preds, labels=model.classes_),
            "Classes": model.classes_
        }
    return models, metrics, (vib_cols, aco_cols, fusion_cols)

df = generate_gearbox_dataset()
models, metrics, feature_sets = train_models(df)
vib_cols, aco_cols, fusion_cols = feature_sets

st.title("⚙️ GearGuard AI: Multimodal Gearbox Condition Monitoring")
st.markdown("**Department of Mechanical Engineering | AI-Assisted Acoustic & Vibration Sensor Fusion**")

tab1, tab2, tab3 = st.tabs([
    "🎛️ Live Fault Simulator & Diagnostics",
    "📊 Baseline vs. Fusion Benchmark",
    "🛠️ Engineering & Work-Order Report"
])

with tab1:
    st.sidebar.header("🔧 Test Rig Operating Parameters")
    sim_fault = st.sidebar.selectbox("Injected Gearbox Condition", ["Healthy", "Tooth Wear", "Surface Pitting", "Tooth Crack"])
    sim_rpm = st.sidebar.slider("Input Shaft Speed (RPM)", 900, 2400, 1500, step=50)
    sim_load = st.sidebar.slider("Applied Torque Load (Nm)", 10, 50, 30, step=5)
    sim_noise = st.sidebar.slider("Shop-Floor Background Noise Level", 0.05, 0.80, 0.25, step=0.05)

    fs = 4000
    t = np.linspace(0, 0.5, int(fs * 0.5), endpoint=False)
    shaft_freq = sim_rpm / 60.0
    gmf = shaft_freq * 24

    vib = (0.5 + 0.01 * sim_load) * np.sin(2 * np.pi * gmf * t) + 0.2 * np.sin(2 * np.pi * 2 * gmf * t)
    aco = 0.4 * np.sin(2 * np.pi * gmf * t + 0.3) + 0.15 * np.sin(2 * np.pi * 3 * gmf * t)

    if sim_fault == "Tooth Wear":
        vib += 0.45 * np.sin(2 * np.pi * 2 * gmf * t) + 0.3 * np.sin(2 * np.pi * 3 * gmf * t)
        aco += 0.65 * np.sin(2 * np.pi * 2.5 * gmf * t) + np.random.normal(0, 0.25, len(t))
    elif sim_fault == "Surface Pitting":
        mod = 1 + 0.6 * np.sin(2 * np.pi * shaft_freq * t)
        vib = vib * mod + 0.35 * np.sin(2 * np.pi * (gmf + 2 * shaft_freq) * t)
        aco = aco * mod + 0.4 * np.sin(2 * np.pi * (gmf - 2 * shaft_freq) * t)
    elif sim_fault == "Tooth Crack":
        impulse_indices = np.arange(0, len(t), int(fs / shaft_freq))
        impulses = np.zeros_like(t)
        for idx in impulse_indices:
            if idx < len(t):
                decay = np.exp(-np.arange(min(60, len(t) - idx)) / 10.0)
                impulses[idx:idx+len(decay)] += 2.2 * decay * np.sin(2 * np.pi * 4 * gmf * t[:len(decay)])
        vib += impulses
        aco += 0.8 * impulses

    vib += np.random.normal(0, sim_noise * 0.5, len(t))
    aco += np.random.normal(0, sim_noise * 1.1, len(t))

    live_feats = pd.DataFrame([extract_multimodal_features(vib, aco, fs, sim_rpm, sim_load)])

    pred_aco = models["Acoustic-Only Baseline"].predict(live_feats[aco_cols])[0]
    pred_vib = models["Vibration-Only Baseline"].predict(live_feats[vib_cols])[0]
    fusion_model = models["Multimodal Fusion (Ours)"]
    pred_fus = fusion_model.predict(live_feats[fusion_cols])[0]
    prob_fus = np.max(fusion_model.predict_proba(live_feats[fusion_cols])) * 100

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Gear Mesh Freq (GMF)", f"{gmf:.1f} Hz", f"Shaft: {shaft_freq:.1f} Hz")
    c2.metric("Acoustic-Only Prediction", pred_aco, "Sensitive to Noise" if pred_aco != sim_fault else "Match")
    c3.metric("Vibration-Only Prediction", pred_vib, "Missed Acoustic Cue" if pred_vib != sim_fault else "Match")
    c4.metric("Multimodal Fusion Prediction", pred_fus, f"Confidence: {prob_fus:.1f}%")

    col_wave, col_fft = st.columns(2)
    with col_wave:
        st.subheader("Synchronized Time-Domain Signals")
        fig_w = go.Figure()
        fig_w.add_trace(go.Scatter(x=t[:400], y=vib[:400], name="Accelerometer (g)", line=dict(color="#1f77b4")))
        fig_w.add_trace(go.Scatter(x=t[:400], y=aco[:400], name="Microphone (Pa)", line=dict(color="#ff7f0e"), opacity=0.7))
        fig_w.update_layout(xaxis_title="Time (s)", yaxis_title="Amplitude", height=350, margin=dict(l=20, r=20, t=30, b=20))
        st.plotly_chart(fig_w, use_container_width=True)

    with col_fft:
        st.subheader("Frequency Spectrum (FFT)")
        freqs = np.fft.rfftfreq(len(vib), 1/fs)
        vib_mag = np.abs(np.fft.rfft(vib)) / len(vib)
        aco_mag = np.abs(np.fft.rfft(aco)) / len(aco)
        fig_f = go.Figure()
        fig_f.add_trace(go.Scatter(x=freqs, y=vib_mag, name="Vibration FFT", line=dict(color="#1f77b4")))
        fig_f.add_trace(go.Scatter(x=freqs, y=aco_mag, name="Acoustic FFT", line=dict(color="#ff7f0e"), opacity=0.7))
        fig_f.add_vline(x=gmf, line_dash="dash", line_color="red", annotation_text="GMF")
        fig_f.update_layout(xaxis_title="Frequency (Hz)", yaxis_title="Magnitude", height=350, margin=dict(l=20, r=20, t=30, b=20))
        st.plotly_chart(fig_f, use_container_width=True)

with tab2:
    st.subheader("Model Performance Comparison (Test Set)")
    comp_df = pd.DataFrame([
        {"Model": k, "Accuracy": v["Accuracy"], "F1-Score": v["F1-Score"]}
        for k, v in metrics.items()
    ])
    fig_bar = px.bar(comp_df, x="Model", y=["Accuracy", "F1-Score"], barmode="group", text_auto=".3f")
    st.plotly_chart(fig_bar, use_container_width=True)

    st.subheader("Confusion Matrices")
    cm_cols = st.columns(3)
