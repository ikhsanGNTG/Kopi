"""
Coffee Roast Level Preference Predictor
UAS Pembelajaran Mesin - Genap 2025/2026
Kelompok: Ilmi Ikhsan (A11.2024.15825) & Jessica Leilani Handoko (A11.2024.15833)

Aplikasi Streamlit ini mengimplementasikan pipeline machine learning end-to-end
(EDA -> preprocessing -> modeling -> evaluasi -> deployment) untuk memprediksi
preferensi tingkat sangrai kopi (roast level) berdasarkan profil demografis dan
kebiasaan menyeduh konsumen.

Dataset: Coffee Taste Test Survey Dataset (Kaggle)
https://www.kaggle.com/datasets/nalisha/coffee-taste-test-survey-dataset
"""

import os
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

# --------------------------------------------------------------------------------------
# KONFIGURASI HALAMAN
# --------------------------------------------------------------------------------------
st.set_page_config(
    page_title="Coffee Roast Preference Predictor",
    page_icon="☕",
    layout="wide",
)

DATA_CANDIDATES = [
    "24_Coffee_Taste_Test.csv",
    os.path.join("data", "24_Coffee_Taste_Test.csv"),
]

FEATURES_NOMINAL = ["gender", "brew_method", "purchase_location"]
FEATURES_ORDINAL = ["age_group", "coffee_expertise"]
FEATURES_NUMERIC = ["bitterness_rating", "acidity_rating"]
TARGET = "roast_level"


# --------------------------------------------------------------------------------------
# HELPER: MAPPING NAMA KOLOM (mengikuti logika di laporan)
# --------------------------------------------------------------------------------------
def find_column_by_keyword(df, keywords):
    for col in df.columns:
        if any(kw.lower() in col.lower() for kw in keywords):
            return col
    return None


def standardize_columns(df):
    df = df.copy()
    real_roast = find_column_by_keyword(
        df, ["roast_level", "roast preference", "prefer_roast"]
    ) or "roast_level"
    real_age = find_column_by_keyword(df, ["age_group", "age"]) or "age_group"
    real_brew = find_column_by_keyword(
        df, ["brew_method", "how do you brew", "brew"]
    ) or "brew_method"
    real_gender = find_column_by_keyword(df, ["gender"]) or "gender"
    real_location = find_column_by_keyword(
        df, ["purchase_location", "where do you buy", "purchase"]
    ) or "purchase_location"
    real_acidity = find_column_by_keyword(
        df, ["acidity_rating", "acidity", "acid"]
    ) or "acidity_rating"
    real_bitter = find_column_by_keyword(
        df, ["bitterness_rating", "bitterness", "bitter"]
    ) or "bitterness_rating"
    real_expertise = find_column_by_keyword(
        df, ["coffee_expertise", "expertise", "knowledge"]
    ) or "coffee_expertise"

    mapping = {
        real_roast: "roast_level",
        real_age: "age_group",
        real_brew: "brew_method",
        real_gender: "gender",
        real_location: "purchase_location",
        real_acidity: "acidity_rating",
        real_bitter: "bitterness_rating",
        real_expertise: "coffee_expertise",
    }
    df = df.rename(columns=mapping)
    return df


# --------------------------------------------------------------------------------------
# DATA LOADING
# --------------------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_data(uploaded_file):
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
    else:
        path_found = None
        for path in DATA_CANDIDATES:
            if os.path.exists(path):
                path_found = path
                break
        if path_found is None:
            return None
        df = pd.read_csv(path_found)

    df = standardize_columns(df)

    required = FEATURES_NOMINAL + FEATURES_ORDINAL + FEATURES_NUMERIC + [TARGET]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(
            "Kolom berikut tidak ditemukan setelah mapping otomatis: "
            + ", ".join(missing)
        )

    # (debug) Tampilkan metrik singkat agar mudah dibandingkan antara lokal vs deploy
    before_dupes = len(df)
    dup_count = int(df.duplicated().sum())

    # drop_duplicates() TIDAK dipakai agar tidak mengurangi jumlah responden
    # secara tidak sengaja saat deploy.
    after_dupes = len(df)

    st.caption(
        f"Debug load_data(): rows (tanpa drop_duplicates)={before_dupes}, duplikat_terdeteksi={dup_count}"
    )


    df[TARGET] = df[TARGET].fillna(df[TARGET].mode()[0])
    return df



# --------------------------------------------------------------------------------------
# PREPROCESSING PIPELINE (identik dengan yang dijelaskan di laporan)
# --------------------------------------------------------------------------------------
def build_preprocessor():
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    nominal_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    ordinal_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ordinal", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, FEATURES_NUMERIC),
            ("nom", nominal_transformer, FEATURES_NOMINAL),
            ("ord", ordinal_transformer, FEATURES_ORDINAL),
        ]
    )
    return preprocessor


# --------------------------------------------------------------------------------------
# TRAINING (di-cache supaya tidak retrain setiap interaksi)
# --------------------------------------------------------------------------------------
@st.cache_resource(show_spinner="Melatih model...")
def train_models(df):
    X = df[FEATURES_NUMERIC + FEATURES_NOMINAL + FEATURES_ORDINAL]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    preprocessor = build_preprocessor()
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)

    models = {
        "Decision Tree": DecisionTreeClassifier(random_state=42, max_depth=10),
        "Random Forest": RandomForestClassifier(random_state=42, n_estimators=100),
        "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=5),
    }

    results = {}
    fitted_models = {}
    confusion_matrices = {}

    for name, model in models.items():
        model.fit(X_train_processed, y_train)
        y_pred = model.predict(X_test_processed)

        results[name] = {
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred, average="weighted", zero_division=0),
            "Recall": recall_score(y_test, y_pred, average="weighted", zero_division=0),
            "F1-Score": f1_score(y_test, y_pred, average="weighted", zero_division=0),
        }
        confusion_matrices[name] = confusion_matrix(y_test, y_pred, labels=sorted(y.unique()))
        fitted_models[name] = model

    perf_df = pd.DataFrame(results).T.sort_values("F1-Score", ascending=False)
    best_model_name = perf_df.index[0]

    return {
        "preprocessor": preprocessor,
        "models": fitted_models,
        "performance": perf_df,
        "confusion_matrices": confusion_matrices,
        "labels": sorted(y.unique()),
        "best_model_name": best_model_name,
        "X_test": X_test,
        "y_test": y_test,
    }


# --------------------------------------------------------------------------------------
# SIDEBAR: DATA SOURCE + NAVIGASI
# --------------------------------------------------------------------------------------
st.sidebar.title("☕ Coffee Roast Predictor")
st.sidebar.markdown("**UAS Pembelajaran Mesin — Genap 2025/2026**")
st.sidebar.markdown("Ilmi Ikhsan A11.2024.15825 \nJessica Leilani Handoko A11.2024.15833")
st.sidebar.divider()

uploaded_file = st.sidebar.file_uploader(
    "Upload dataset (opsional jika file lokal belum tersedia)", type=["csv"]
)

try:
    df = load_data(uploaded_file)
except ValueError as e:
    st.sidebar.error(str(e))
    st.stop()

if df is None:
    st.warning(
        "⚠️ Dataset `24_Coffee_Taste_Test.csv` tidak ditemukan di folder aplikasi. "
        "Silakan upload file CSV melalui sidebar untuk menjalankan aplikasi."
    )
    st.stop()

page = st.sidebar.radio(
    "Navigasi",
    [
        "🏠 Dashboard EDA",
        "🔮 Model Demo",
        "📊 Evaluasi Model",
        "🧠 Interpretasi Hasil",
        "📄 Dokumentasi",
    ],
)

results = train_models(df)

# --------------------------------------------------------------------------------------
# HALAMAN 1: DASHBOARD EDA
# --------------------------------------------------------------------------------------
if page == "🏠 Dashboard EDA":
    st.title("Dashboard Exploratory Data Analysis")
    st.caption("Eksplorasi data survei Coffee Taste Test sebelum pemodelan")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Jumlah Responden", f"{df.shape[0]:,}")
    c2.metric("Jumlah Fitur", df.shape[1])
    c3.metric("Kelas Target", df[TARGET].nunique())
    c4.metric("Missing Values (total)", int(df.isnull().sum().sum()))

    st.divider()
    st.subheader("Insight 1 — Distribusi Target (Roast Level Preference)")
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.countplot(
        data=df, x=TARGET, order=df[TARGET].value_counts().index, palette="copper", ax=ax
    )
    ax.set_xlabel("Tingkat Sangrai Kopi")
    ax.set_ylabel("Jumlah Responden")
    st.pyplot(fig)
    st.caption("Mengecek apakah terjadi ketidakseimbangan kelas (class imbalance) pada target.")

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Insight 2 — Usia vs Preferensi Roast")
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        sns.countplot(data=df, x="age_group", hue=TARGET, palette="viridis", ax=ax2)
        plt.setp(ax2.get_xticklabels(), rotation=45, ha="right")
        st.pyplot(fig2)

    with col_b:
        st.subheader("Insight 3 — Metode Seduh Terpopuler")
        fig3, ax3 = plt.subplots(figsize=(6, 4))
        brew_counts = df["brew_method"].value_counts().head(7)
        sns.barplot(x=brew_counts.values, y=brew_counts.index, ax=ax3, color="#a67c52")
        ax3.set_xlabel("Jumlah Responden")
        st.pyplot(fig3)

    col_c, col_d = st.columns(2)
    with col_c:
        st.subheader("Insight 4 — Acidity vs Bitterness")
        fig4, ax4 = plt.subplots(figsize=(6, 4))
        sns.scatterplot(
            data=df, x="acidity_rating", y="bitterness_rating", hue=TARGET, alpha=0.6, ax=ax4
        )
        st.pyplot(fig4)

    with col_d:
        st.subheader("Insight 5 — Korelasi Fitur Numerik")
        fig5, ax5 = plt.subplots(figsize=(6, 4))
        corr = df[FEATURES_NUMERIC].corr()
        sns.heatmap(corr, annot=True, cmap="BrBG", fmt=".2f", linewidths=0.5, ax=ax5)
        st.pyplot(fig5)

    st.divider()
    with st.expander("Lihat sampel data mentah"):
        st.dataframe(df.head(20))

# --------------------------------------------------------------------------------------
# HALAMAN 2: MODEL DEMO
# --------------------------------------------------------------------------------------
elif page == "🔮 Model Demo":
    st.title("Prediksi Preferensi Roast Level")
    st.caption(
        f"Model terbaik yang digunakan secara default: **{results['best_model_name']}**"
    )

    model_choice = st.selectbox(
        "Pilih model untuk prediksi", list(results["models"].keys()),
        index=list(results["models"].keys()).index(results["best_model_name"]),
    )

    st.subheader("Masukkan Profil Konsumen")
    col1, col2 = st.columns(2)

    with col1:
        gender = st.selectbox("Jenis Kelamin", sorted(df["gender"].dropna().unique()))
        brew_method = st.selectbox("Metode Seduh di Rumah", sorted(df["brew_method"].dropna().unique()))
        purchase_location = st.selectbox(
            "Lokasi Membeli Kopi", sorted(df["purchase_location"].dropna().unique())
        )

    with col2:
        age_group = st.selectbox("Kelompok Usia", sorted(df["age_group"].dropna().unique()))
        coffee_expertise = st.selectbox(
            "Tingkat Keahlian Kopi", sorted(df["coffee_expertise"].dropna().unique())
        )
        bitterness_rating = st.slider(
            "Skor Bitterness (blind taste test)",
            float(df["bitterness_rating"].min()),
            float(df["bitterness_rating"].max()),
            float(df["bitterness_rating"].median()),
        )
        acidity_rating = st.slider(
            "Skor Acidity (blind taste test)",
            float(df["acidity_rating"].min()),
            float(df["acidity_rating"].max()),
            float(df["acidity_rating"].median()),
        )

    if st.button("🔮 Prediksi Preferensi Roast Level", type="primary"):
        input_df = pd.DataFrame(
            [{
                "bitterness_rating": bitterness_rating,
                "acidity_rating": acidity_rating,
                "gender": gender,
                "brew_method": brew_method,
                "purchase_location": purchase_location,
                "age_group": age_group,
                "coffee_expertise": coffee_expertise,
            }]
        )
        input_processed = results["preprocessor"].transform(input_df)
        model = results["models"][model_choice]
        prediction = model.predict(input_processed)[0]

        st.success(f"### Prediksi: **{prediction}**")

        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(input_processed)[0]
            proba_df = pd.DataFrame(
                {"Roast Level": model.classes_, "Probabilitas": proba}
            ).sort_values("Probabilitas", ascending=False)
            st.bar_chart(proba_df.set_index("Roast Level"))

# --------------------------------------------------------------------------------------
# HALAMAN 3: EVALUASI MODEL
# --------------------------------------------------------------------------------------
elif page == "📊 Evaluasi Model":
    st.title("Evaluasi & Perbandingan Model")

    st.subheader("Tabel Perbandingan Performa")
    st.dataframe(
        results["performance"].style.format("{:.4f}").highlight_max(axis=0, color="#c9e6c9")
    )

    st.divider()
    st.subheader("Confusion Matrix")
    model_for_cm = st.selectbox("Pilih model", list(results["models"].keys()))
    cm = results["confusion_matrices"][model_for_cm]
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=results["labels"], yticklabels=results["labels"], ax=ax
    )
    ax.set_xlabel("Prediksi")
    ax.set_ylabel("Aktual")
    st.pyplot(fig)

    st.divider()
    st.subheader("Ringkasan Metrik")
    st.markdown(
        """
- **Accuracy** — persentase total prediksi benar dari model untuk seluruh kategori roast level.
- **Precision** — keakuratan model saat memberi label kelas tertentu (meminimalkan salah sasaran rekomendasi).
- **Recall** — kemampuan model menjaring seluruh konsumen pada kelompok preferensi tertentu.
- **F1-Score** — rata-rata harmonik precision & recall, ukuran performa objektif untuk kasus multi-kelas.
"""
    )

# --------------------------------------------------------------------------------------
# HALAMAN 4: INTERPRETASI HASIL
# --------------------------------------------------------------------------------------
elif page == "🧠 Interpretasi Hasil":
    st.title("Interpretasi Hasil & Insight Bisnis")

    best_name = results["best_model_name"]
    best_row = results["performance"].loc[best_name]
    st.info(
        f"**Model terbaik: {best_name}** — Accuracy {best_row['Accuracy']:.2%}, "
        f"F1-Score {best_row['F1-Score']:.2%} pada data uji."
    )

    rf_model = results["models"].get("Random Forest")
    if rf_model is not None and hasattr(rf_model, "feature_importances_"):
        st.subheader("Feature Importance (Random Forest)")
        try:
            feature_names = results["preprocessor"].get_feature_names_out()
        except Exception:
            feature_names = [f"feature_{i}" for i in range(len(rf_model.feature_importances_))]

        importance_df = pd.DataFrame(
            {"Fitur": feature_names, "Importance": rf_model.feature_importances_}
        ).sort_values("Importance", ascending=False).head(15)

        fig, ax = plt.subplots(figsize=(8, 6))
        sns.barplot(data=importance_df, x="Importance", y="Fitur", ax=ax, color="#735945")
        st.pyplot(fig)

    st.subheader("Insight Bisnis")
    st.markdown(
        """
- **Random Forest** terbukti paling tangguh memetakan interaksi non-linear antara skor blind taste test
  (acidity, bitterness) dengan atribut kategorikal konsumen (metode seduh, lokasi pembelian, dsb).
- **KNN** cenderung lebih lemah karena sensitif terhadap dimensi data yang membengkak setelah One-Hot Encoding
  (*curse of dimensionality*).
- Tim pemasar/pemilik kafe dapat memanfaatkan hasil prediksi untuk merekomendasikan varian roast secara
  personal kepada pelanggan baru hanya dari kuesioner singkat (usia, metode seduh favorit, dan preferensi rasa).
"""
    )

# --------------------------------------------------------------------------------------
# HALAMAN 5: DOKUMENTASI
# --------------------------------------------------------------------------------------
elif page == "📄 Dokumentasi":
    st.title("Dokumentasi Aplikasi")

    st.subheader("Tentang Dataset")
    st.markdown(
        """
Dataset **Coffee Taste Test Survey** diambil dari Kaggle
([link dataset](https://www.kaggle.com/datasets/nalisha/coffee-taste-test-survey-dataset)),
berisi ± 4.042 responden dan 57 fitur mencakup data demografis, kebiasaan menyeduh kopi,
serta hasil *blind taste test* (skor bitterness & acidity).
"""
    )

    st.subheader("Metodologi")
    st.markdown(
        """
1. **Data Acquisition** — mengambil dataset survei dari Kaggle.
2. **EDA** — analisis kualitas data, distribusi, dan korelasi antar fitur (lihat tab *Dashboard EDA*).
3. **Preprocessing** — imputasi median/modus, One-Hot Encoding (fitur nominal), Ordinal Encoding
   (fitur bertingkat), StandardScaler (fitur numerik), split data 80:20 dengan stratifikasi.
4. **Modeling** — melatih tiga algoritma klasifikasi: Decision Tree, Random Forest, dan K-Nearest Neighbors.
5. **Evaluation & Deployment** — evaluasi dengan Accuracy/Precision/Recall/F1/Confusion Matrix,
   lalu diimplementasikan ke aplikasi Streamlit ini.
"""
    )

    st.subheader("Cara Menggunakan Aplikasi")
    st.markdown(
        """
- **Dashboard EDA** — menampilkan statistik data dan lima insight visual utama.
- **Model Demo** — isi profil konsumen (demografis + skor rasa) lalu klik tombol prediksi
  untuk melihat prediksi roast level beserta probabilitasnya.
- **Evaluasi Model** — membandingkan performa ketiga model dan melihat confusion matrix.
- **Interpretasi Hasil** — melihat fitur paling berpengaruh dan insight bisnis dari model terbaik.
- **Dokumentasi** — halaman ini.

Jika dataset lokal `24_Coffee_Taste_Test.csv` tidak ditemukan, gunakan tombol upload
di sidebar untuk mengunggah file CSV secara manual.
"""
    )

    st.subheader("Tim Pengembang")
    st.markdown(
        """
- Ilmi Ikhsan — A11.2024.15825
- Jessica Leilani Handoko — A11.2024.15833

Teknik Informatika, Universitas Dian Nuswantoro — 2026
"""
    )
