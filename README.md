# Dasbor Prediksi TPT Kabupaten/Kota di Pulau Jawa

Dasbor Streamlit untuk menampilkan hasil prediksi Tingkat Pengangguran Terbuka (TPT)
dan interpretasi SHAP dari model Linear Regression, Random Forest, dan XGBoost.

## Isi repositori
- `app.py` : kode dasbor
- `requirements.txt` : pustaka yang dibutuhkan (versi sama dengan Colab)
- `.streamlit/config.toml` : tema tampilan
- `artefak/` : hasil Bagian 7 notebook (model, metrik, prediksi, nilai SHAP)

## Menjalankan di komputer sendiri
```
pip install -r requirements.txt
streamlit run app.py
```
