# EtherFee Lab

Dashboard Gradio yang membandingkan **Logistic Regression**, **KNN**, dan **Random Forest** untuk mengklasifikasikan fee transaksi Ethereum (tinggi/rendah).

Doni Sulistiyawan (12010223140055), Laboratorium Teknologi Keuangan, Universitas Diponegoro.

## Demo
https://etherfee-lab.onrender.com

## Isi
- `app.py`: data, pelatihan tiga model, dan tampilan Gradio. Variabel `app` adalah aplikasi ASGI (FastAPI) yang dijalankan oleh uvicorn.
- `ethereum.csv`: 4.901 transaksi Ethereum yang sudah dibersihkan di notebook Colab.
- `requirements.txt`: daftar library Python.
- `Dockerfile`, `render.yaml`: konfigurasi deploy Render (paket gratis).

## Menjalankan lokal
```bash
pip install -r requirements.txt
python app.py   # buka http://localhost:7860
```

## Deploy (Render, gratis)
[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/donisulis/etherfee-lab)

1. Login ke https://render.com dengan akun GitHub.
2. New > Blueprint, pilih repo ini. Render membaca `render.yaml` dan membangun `Dockerfile`.
3. Setelah selesai, dashboard tersedia di https://etherfee-lab.onrender.com

Catatan: layanan gratis Render tidur setelah tidak ada pengunjung, jadi akses pertama bisa butuh sekitar satu menit untuk menyala kembali.
