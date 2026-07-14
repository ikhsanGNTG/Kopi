# ☕ Coffee Roast Level Preference Predictor

Aplikasi Streamlit untuk memprediksi preferensi tingkat sangrai kopi (*roast level*)
konsumen berdasarkan profil demografis, kebiasaan menyeduh, dan hasil *blind taste test*.

Dibuat untuk **UAS Pembelajaran Mesin — Genap 2025/2026, Universitas Dian Nuswantoro**.

**Kelompok:**
- Ilmi Ikhsan — A11.2024.15825
- Jessica Leilani Handoko — A11.2024.15833

## Dataset

[Coffee Taste Test Survey Dataset (Kaggle)](https://www.kaggle.com/datasets/nalisha/coffee-taste-test-survey-dataset)
— ± 4.042 responden, 57 fitur.

## Struktur Folder

```
.
├── app.py                 # Aplikasi Streamlit utama
├── requirements.txt        # Dependency Python
├── data/
│   └── 24_Coffee_Taste_Test.csv   # Taruh dataset di sini (tidak disertakan di repo)
└── README.md
```

## Cara Menjalankan Secara Lokal

1. Clone repo ini dan masuk ke foldernya:
   ```bash
   git clone <url-repo-anda>
   cd <nama-folder>
   ```
2. (Opsional tapi disarankan) buat virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate   # Windows: venv\Scripts\activate
   ```
3. Install dependency:
   ```bash
   pip install -r requirements.txt
   ```
4. Unduh dataset dari Kaggle, letakkan sebagai `data/24_Coffee_Taste_Test.csv`
   (atau upload langsung lewat sidebar aplikasi saat berjalan).
5. Jalankan aplikasi:
   ```bash
   streamlit run app.py
   ```
6. Buka `http://localhost:8501` di browser.

## Fitur Aplikasi

| Halaman | Deskripsi |
|---|---|
| 🏠 Dashboard EDA | Statistik data & 5 insight visual kunci |
| 🔮 Model Demo | Input profil konsumen → prediksi roast level + probabilitas |
| 📊 Evaluasi Model | Tabel perbandingan Accuracy/Precision/Recall/F1 & confusion matrix |
| 🧠 Interpretasi Hasil | Feature importance & insight bisnis |
| 📄 Dokumentasi | Penjelasan dataset, metodologi, dan cara pakai |

## Metodologi Singkat

1. **Data Acquisition** — dataset survei dari Kaggle.
2. **EDA** — analisis kualitas data, distribusi, korelasi.
3. **Preprocessing** — imputasi median/modus, One-Hot Encoding (nominal),
   Ordinal Encoding (bertingkat), StandardScaler (numerik), split 80:20 stratified.
4. **Modeling** — Decision Tree, Random Forest, K-Nearest Neighbors.
5. **Evaluation & Deployment** — Accuracy/Precision/Recall/F1/Confusion Matrix,
   di-deploy sebagai aplikasi Streamlit ini.

## Deployment

Aplikasi ini dapat di-deploy gratis melalui [Streamlit Community Cloud](https://streamlit.io/cloud):
1. Push repo ini ke GitHub (public).
2. Login ke share.streamlit.io dengan akun GitHub.
3. Pilih repo ini, branch `main`, dan file utama `app.py`.
4. Deploy — Anda akan mendapat link publik untuk disertakan di laporan.

## Referensi

- Dataset: https://www.kaggle.com/datasets/nalisha/coffee-taste-test-survey-dataset
