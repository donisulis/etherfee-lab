# EtherFee Lab

Dashboard Gradio yang membandingkan **Logistic Regression**, **KNN**, dan **Random Forest** untuk mengklasifikasikan fee transaksi Ethereum (tinggi/rendah).

Doni Sulistiyawan (12010223140055), Laboratorium Teknologi Keuangan, Universitas Diponegoro.

## Demo
https://etherfee-lab.vercel.app

## Isi
- `app.py`: data, pelatihan tiga model, dan tampilan Gradio. Variabel `app` adalah aplikasi ASGI (FastAPI) yang dijalankan oleh uvicorn.
- `ethereum.csv`: 4.901 transaksi Ethereum yang sudah dibersihkan di notebook Colab.
- `requirements.txt`: daftar library Python.
- `vercel.json`, `.python-version`: konfigurasi deploy Vercel (paket Hobby, gratis).

## Menjalankan lokal
```bash
pip install -r requirements.txt
python app.py   # buka http://localhost:7860
```

## Deploy (Vercel, gratis)
[![Deploy with Vercel](https://vercel.com/button)](https://vercel.com/new/clone?repository-url=https://github.com/donisulis/etherfee-lab)

Import repo ini di https://vercel.com/new. Vercel mendeteksi `app.py` (variabel `app`, aplikasi ASGI/FastAPI) sebagai aplikasi Python. Tombol prediksi memakai `queue=False` agar cocok dengan server serverless.
