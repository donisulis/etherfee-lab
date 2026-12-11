# EtherFee Lab

Dashboard Gradio yang membandingkan **Logistic Regression**, **KNN**, dan **Random Forest** untuk mengklasifikasikan fee transaksi Ethereum (tinggi/rendah).

Doni Sulistiyawan (12010223140055), Laboratorium Teknologi Keuangan, Universitas Diponegoro.

## Demo
https://etherfee-lab.pages.dev

Dashboard berjalan sepenuhnya di browser dengan **Gradio-Lite** (Pyodide/WebAssembly), jadi bisa di-hosting gratis sebagai situs statis di Cloudflare Pages. Pembukaan pertama butuh sekitar 30 sampai 60 detik untuk mengunduh Python dan library-nya.

## Isi
- `index.html`: halaman Gradio-Lite yang memuat `app.py` dan `ethereum.csv`.
- `app.py`: data, pelatihan tiga model (parameter terbaik hasil GridSearchCV + TimeSeriesSplit di notebook), dan tampilan Gradio.
- `ethereum.csv`: 4.901 transaksi Ethereum yang sudah dibersihkan di notebook Colab.
- `requirements.txt`: library untuk menjalankan lokal.

## Menjalankan lokal
```bash
pip install -r requirements.txt
python app.py
```

## Deploy (Cloudflare Pages, gratis)
Workers & Pages > Create > Pages > hubungkan repo ini. Framework preset: None, build command kosong, output directory `/`.
