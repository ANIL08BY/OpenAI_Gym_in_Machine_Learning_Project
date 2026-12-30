import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from huggingface_hub import hf_hub_download
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="OpenAI Gym & MIMIC-III Clinical RL Decision Support",
    page_icon="🏥",
    layout="wide",
)

REPO_ID = "Anl08By/OpenAI_Gym_in_Machine_Learning_Project"
HF_SUBFOLDER = "saved_models_gym_mimic"


def safe_joblib_load(filepath):
    try:
        return joblib.load(filepath)
    except Exception:
        import joblib.numpy_pickle as jnp
        import sklearn.tree._tree as _stree

        OrigTree = _stree.Tree
        orig_find_class = jnp.NumpyUnpickler.find_class

        def patched_find_class(self, module, name):
            if module == "sklearn.tree._tree" and name == "Tree":
                class TreeAdapter:
                    def __new__(cls, *args):
                        if len(args) == 3:
                            try:
                                return OrigTree(*args, 1)
                            except TypeError:
                                return OrigTree(*args)
                        if len(args) == 4:
                            try:
                                return OrigTree(*args)
                            except TypeError:
                                return OrigTree(*args[:3])
                        return OrigTree(*args)

                return TreeAdapter
            return orig_find_class(self, module, name)

        jnp.NumpyUnpickler.find_class = patched_find_class
        try:
            return joblib.load(filepath)
        finally:
            jnp.NumpyUnpickler.find_class = orig_find_class


def load_keras_or_numpy_model(filepath):
    try:
        import tensorflow as tf
        return tf.keras.models.load_model(filepath)
    except Exception:
        import json
        import tempfile
        import zipfile
        import h5py

        class NumpySequentialModel:
            def __init__(self, layers_weights):
                self.layers_weights = layers_weights

            def predict(self, x_arr, verbose=0):
                out = np.asarray(x_arr, dtype=np.float32)
                for kernel, bias, activation in self.layers_weights:
                    out = out @ kernel + bias
                    if activation == "relu":
                        out = np.maximum(0.0, out)
                    elif activation == "sigmoid":
                        out = 1.0 / (1.0 + np.exp(-np.clip(out, -50.0, 50.0)))
                return out

        with zipfile.ZipFile(filepath, "r") as zf:
            cfg = json.loads(zf.read("config.json").decode("utf-8"))
            weights_bytes = zf.read("model.weights.h5")

        with tempfile.NamedTemporaryFile(suffix=".h5", delete=False) as tmp:
            tmp.write(weights_bytes)
            tmp_path = tmp.name

        extracted = []
        try:
            with h5py.File(tmp_path, "r") as hf:
                layers_grp = hf.get("layers", hf)
                dense_configs = [
                    ly["config"]
                    for ly in cfg.get("config", {}).get("layers", [])
                    if ly.get("class_name") == "Dense"
                ]
                avail_keys = sorted(list(layers_grp.keys()))
                for idx, d_cfg in enumerate(dense_configs):
                    lname = d_cfg.get("name", "")
                    act = d_cfg.get("activation", "linear")
                    target_grp = None
                    if lname in layers_grp:
                        target_grp = layers_grp[lname]
                    else:
                        dense_keys = [k for k in avail_keys if "dense" in k.lower()]
                        if idx < len(dense_keys):
                            target_grp = layers_grp[dense_keys[idx]]
                    if target_grp is not None:
                        vars_grp = target_grp.get("vars", target_grp)
                        kernel = np.asarray(vars_grp["0"], dtype=np.float32)
                        bias = np.asarray(vars_grp["1"], dtype=np.float32)
                        extracted.append((kernel, bias, act))
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

        return NumpySequentialModel(extracted)


@st.cache_resource
def load_artifacts():
    def fetch_file(filename):
        try:
            return hf_hub_download(
                repo_id=REPO_ID, subfolder=HF_SUBFOLDER, filename=filename
            )
        except Exception:
            return hf_hub_download(repo_id=REPO_ID, filename=filename)

    q_fl = safe_joblib_load(fetch_file("qtable_frozenlake.pkl"))
    q_clin_bundle = safe_joblib_load(fetch_file("qtable_clinical_mimic.pkl"))
    v_bellman = safe_joblib_load(fetch_file("bellman_value_vector.pkl"))
    pca_model = safe_joblib_load(fetch_file("pca_model.pkl"))
    scaler_bundle = safe_joblib_load(fetch_file("standard_scaler.pkl"))
    le = safe_joblib_load(fetch_file("label_encoder.pkl"))
    dt_model = safe_joblib_load(fetch_file("decision_tree_model.pkl"))
    lr_model = safe_joblib_load(fetch_file("logistic_regression_model.pkl"))
    rf_model = safe_joblib_load(fetch_file("random_forest_model.pkl"))
    nlp_pipeline = safe_joblib_load(fetch_file("nlp_clinical_pipeline.pkl"))
    ann_model = load_keras_or_numpy_model(fetch_file("ann_clinical_survival.keras"))
    summary_bundle = safe_joblib_load(fetch_file("analytics_summary.pkl"))

    try:
        latest_report = safe_joblib_load(fetch_file("latest_clinical_agent_report.pkl"))
    except Exception:
        latest_report = ""

    return {
        "q_fl": q_fl,
        "q_clin": q_clin_bundle["q_table"],
        "actions": q_clin_bundle["actions"],
        "v_bellman": v_bellman,
        "pca": pca_model,
        "scaler": scaler_bundle["scaler"],
        "columns": scaler_bundle["columns"],
        "le": le,
        "dt": dt_model,
        "lr": lr_model,
        "rf": rf_model,
        "nlp": nlp_pipeline,
        "ann": ann_model,
        "segments": summary_bundle["segments"],
        "models": summary_bundle["models"],
        "graph": summary_bundle["graph"],
        "report": latest_report,
    }


@st.cache_resource
def build_in_memory_clinical_rag(q_clin, actions_map):
    tiers = [
        "Stabil_Izlem",
        "Orta_Risk",
        "Yuksek_Sepsis_Riski",
        "Kritik_Yogun_Bakim",
    ]
    units = ["micu", "sicu", "ccu", "csru"]
    diagnoses = [
        "sepsis emergency",
        "pneumonia respiratory failure",
        "congestive heart failure",
        "acute kidney injury shock",
    ]
    records = []
    for s in range(16):
        tier = tiers[s // 4]
        opt_act = actions_map[int(np.argmax(q_clin[s]))]
        unit = units[s % 4]
        diag = diagnoses[s // 4]
        doc = (
            f"State: {s}/15 | Tier: {tier} | Unit: {unit.upper()} | "
            f"Diagnosis: {diag} | Optimal_RL_Action: {opt_act}"
        )
        records.append(doc)
    vec = TfidfVectorizer()
    mat = vec.fit_transform([r.lower() for r in records])
    return records, vec, mat


st.title("🏥 OpenAI Gym (`gymnasium`) & MIMIC-III Klinik Sepsis RL Karar Destek Sistemi")
st.markdown(
    "**MIMIC-III Yoğun Bakım Veri Seti** üzerinde eğitilmiş **OpenAI Gym Q-Learning (`Q_table`)**, "
    "**Bellman Değer İterasyonu (`V`)**, **ML / NLP / ANN Deep Learning Sağkalım Modelleri** ve "
    "**ChromaDB gerektirmeyen bellek içi klinik vaka eşleştirme** arayüzü."
)

try:
    artifacts = load_artifacts()
except Exception as err:
    st.error(
        f"Hugging Face Hub (`{REPO_ID}`) üzerinden model dosyaları yüklenemedi. "
        f"Hugging Face `saved_models_gym_mimic/` klasöründeki model dosyaları okunurken sürüm veya bağlantı hatası oluştu. Hata: {err}"
    )
    st.stop()

q_clin = artifacts["q_clin"]
q_fl = artifacts["q_fl"]
actions_map = {int(k): v for k, v in artifacts["actions"].items()}
v_bellman = artifacts["v_bellman"]
segments_df = artifacts["segments"]
models_df = artifacts["models"]
graph_df = artifacts["graph"]
feature_cols = artifacts["columns"]
clin_records, rag_vec, rag_mat = build_in_memory_clinical_rag(q_clin, actions_map)

best_row = models_df.sort_values("Accuracy", ascending=False).iloc[0]
m1, m2, m3, m4 = st.columns(4)
m1.metric("RL Klinik Durum Uzayı", "16 Durum × 4 Aksiyon")
m2.metric("En Başarılı Sağkalım Modeli", str(best_row["Model"]))
m3.metric("En Yüksek Test Doğruluğu", f"%{float(best_row['Accuracy']) * 100:.2f}")
m4.metric("Merkezi Klinik Düğüm", str(graph_df.index[0]))

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "🩺 Canlı Klinik RL & ANN Simülatörü",
        "🎮 OpenAI Gym Q-Table & Bellman Analizi",
        "📊 Klinik Katmanlar & Model Başarısı",
        "🕸️ NetworkX Birim Ağı & Ajan Raporu",
    ]
)

with tab1:
    st.subheader("Yoğun Bakım Hasta Durumu Simülasyonu ve Optimal RL Tedavi Önerisi")
    c_in1, c_in2 = st.columns(2)

    with c_in1:
        sev_level = st.slider(
            "Klinik Şiddet Seviyesi (0: Düşük → 3: Kritik)", min_value=0, max_value=3, value=2
        )
        lab_level = st.slider(
            "Anormal Laboratuvar / Organ Stres Seviyesi (0: Normal → 3: Ağır)",
            min_value=0,
            max_value=3,
            value=3,
        )
        icu_los = st.number_input("Yoğun Bakım Yatış Süresi (LOS - Gün)", min_value=0.1, max_value=60.0, value=6.5, step=0.5)
        abn_ratio = st.slider("Anormal Tetkik Oranı (abnormal_lab_ratio)", 0.0, 1.0, 0.42, 0.02)

    with c_in2:
        rx_count = st.number_input("Toplam Reçete / İlaç Adedi", min_value=0, max_value=300, value=45, step=5)
        diag_count = st.number_input("Eşlik Eden ICD Tanı Sayısı", min_value=1, max_value=40, value=12, step=1)
        clin_query = st.text_input(
            "Klinik Kabul Notu (NLP & Benzer Vaka Araması İçin):",
            value="micu emergency sepsis respiratory failure",
        )

    rl_state = int(sev_level * 4 + lab_level)
    opt_action_id = int(np.argmax(q_clin[rl_state]))
    opt_action_name = actions_map[opt_action_id]
    bellman_val = float(v_bellman[rl_state])

    if st.button("🩺 Optimal RL Tedavisini ve Sağkalım Olasılığını Hesapla", type="primary"):
        scaler_means = getattr(artifacts["scaler"], "mean_", np.zeros(len(feature_cols)))
        row_dict = {col: float(scaler_means[i]) for i, col in enumerate(feature_cols)}

        overrides = {
            "los": icu_los,
            "abnormal_lab_ratio": abn_ratio,
            "prescription_count": float(rx_count),
            "diagnosis_count": float(diag_count),
            "drugs_per_icu_day": float(rx_count) / (icu_los + 0.5),
        }
        for k, val in overrides.items():
            if k in row_dict:
                row_dict[k] = val

        for col in feature_cols:
            if col.lower().split("_")[-1] in clin_query.lower():
                row_dict[col] = 1.0

        x_live = artifacts["scaler"].transform(pd.DataFrame([row_dict], columns=feature_cols))
        ann_surv = float(artifacts["ann"].predict(x_live, verbose=0)[0][0])
        rf_surv = float(artifacts["rf"].predict_proba(x_live)[0][1])
        nlp_surv = float(artifacts["nlp"].predict_proba([clin_query.lower()])[0][1])
        mean_surv = (ann_surv + rf_surv + nlp_surv) / 3.0

        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Hesaplanan RL Durumu", f"Durum {rl_state} / 15")
        r2.metric("Optimal Q-Learning Tedavisi", opt_action_name)
        r3.metric("Bellman Durum Değeri (V)", f"{bellman_val:.2f}")
        r4.metric("Bileşik Sağkalım Tahmini", f"%{mean_surv * 100:.1f}")

        q_vec = rag_vec.transform([f"{clin_query} {opt_action_name}".lower()])
        sims = cosine_similarity(q_vec, rag_mat).flatten()
        st.markdown("**Bellek İçi Klinik Hafızadan Eşleşen En Benzer 3 MIMIC-III Vakası:**")
        for idx in sims.argsort()[::-1][:3]:
            st.code(f"(Benzerlik: {sims[idx]:.3f}) {clin_records[idx]}")

        st.info(
            "Bilgilendirme: Bu çıktı MIMIC-III verisi üzerinde eğitilmiş karar destek simülasyonudur; "
            "kesin tıbbi tanı ve tedavi kararı uzman hekime aittir."
        )

with tab2:
    col_q1, col_q2 = st.columns(2)
    with col_q1:
        st.subheader("MIMIC-III Klinik Sepsis Q-Tablosu (16×4)")
        fig_qc, ax_qc = plt.subplots(figsize=(6.5, 5.5))
        sns.heatmap(
            q_clin,
            annot=True,
            fmt=".1f",
            cmap="YlGnBu",
            xticklabels=list(actions_map.values()),
            ax=ax_qc,
        )
        ax_qc.set_ylabel("Klinik Durum (0: Stabil → 15: Kritik)")
        plt.xticks(rotation=25)
        plt.tight_layout()
        st.pyplot(fig_qc)

    with col_q2:
        st.subheader("Bellman Değer Matrisi (4×4) & Klasik FrozenLake Q-Tablosu")
        fig_bv, ax_bv = plt.subplots(figsize=(6, 4))
        sns.heatmap(
            np.round(v_bellman.reshape(4, 4), 2),
            annot=True,
            fmt=".2f",
            cmap="Purples",
            ax=ax_bv,
        )
        ax_bv.set_title("Bellman Optimal Durum Değerleri V(s) [4 Şiddet × 4 Organ Stresi]")
        ax_bv.set_xlabel("Organ / Laboratuvar Stres Seviyesi (0..3)")
        ax_bv.set_ylabel("Klinik Şiddet Seviyesi (0..3)")
        plt.tight_layout()
        st.pyplot(fig_bv)
        st.caption(f"Doğrulanan Klasik OpenAI Gym `FrozenLake-v1` Maksimum Q Değeri: `{float(q_fl.max()):.4f}`")

with tab3:
    ca, cb = st.columns(2)
    with ca:
        st.subheader("Yoğun Bakım Klinik Risk Katmanları")
        st.dataframe(segments_df, use_container_width=True)
    with cb:
        st.subheader("ML, NLP ve ANN Sağkalım Modelleri")
        st.dataframe(models_df.round(4), use_container_width=True)
        fig_md, ax_md = plt.subplots(figsize=(6, 3.8))
        ax_md.barh(
            models_df["Model"],
            models_df["Accuracy"],
            color=["#16a34a", "#2563eb", "#0d9488", "#f97316", "#7c3aed"][: len(models_df)],
        )
        ax_md.set_xlim(0, 1.05)
        ax_md.set_xlabel("Test Doğruluk Skoru")
        plt.tight_layout()
        st.pyplot(fig_md)

with tab4:
    cg_a, cg_b = st.columns([1, 1.2])
    with cg_a:
        st.subheader("NetworkX Klinik Birim & Tanı PageRank Liderleri")
        st.dataframe(graph_df.head(12).round(4), use_container_width=True)
    with cg_b:
        st.subheader("Kaydedilen Son Klinik RL Ajan Raporu")
        if artifacts["report"]:
            st.markdown(artifacts["report"])
        else:
            st.info("İlk sekmeden hasta parametrelerini girerek canlı klinik RL karar raporu üretebilirsiniz.")
