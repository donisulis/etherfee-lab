# EtherFee Lab

Dashboard Gradio yang membandingkan **Logistic Regression**, **KNN**, dan **Random Forest** untuk mengklasifikasikan fee transaksi Ethereum (tinggi/rendah).

Doni Sulistiyawan (12010223140055), Laboratorium Teknologi Keuangan, Universitas Diponegoro.

## Isi
- `app.py`: data, pelatihan tiga model, dan tampilan Gradio. Variabel `app` adalah aplikasi ASGI (FastAPI) yang dijalankan Vercel.
- `ethereum.csv`: 4.901 transaksi Ethereum yang sudah dibersihkan di notebook Colab.
- `requirements.txt`, `vercel.json`, `.python-version`: konfigurasi deploy Vercel.

## Menjalankan lokal
```bash
pip install -r requirements.txt
python app.py   # buka http://localhost:7860
```

## Deploy
Import repo ini di https://vercel.com/new. Vercel otomatis mendeteksi `app.py` sebagai aplikasi Python.
