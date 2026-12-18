# Analisis Pembatalan Pemesanan Hotel

Proyek analisis data end-to-end (Data Preparation, EDA, Visualisasi, Machine Learning opsional, dan Dashboard Streamlit) untuk memahami faktor-faktor yang berkaitan dengan pembatalan pemesanan hotel.

**Dashboard online:** https://hotel-booking-demandgdg.streamlit.app/

## Dataset

**Hotel Booking Demand** (Resort Hotel dan City Hotel), 119.390 baris dan 32 kolom pada data mentah. Setelah cleaning (hapus kolom `company` dan `agent`, isi missing value, hapus duplikat dan data tidak logis, tambah `total_guests`) tersisa **87.190 baris**. Data bersih disimpan di `hotel_bookings_clean.csv`.

## Pertanyaan Analisis

1. Apakah semakin aktif tamu berinteraksi dengan hotel, semakin kecil peluang mereka membatalkan?
2. Segmen pasar mana yang menyebabkan potensi kehilangan pendapatan terbesar akibat pembatalan?

## Struktur Proyek

```
├── notebook.ipynb
├── dashboard.py
├── hotel_bookings_clean.csv
├── requirements.txt
└── README.md
```

## Cara Menjalankan

pip install -r requirements.txt
streamlit run dashboard.py


Untuk notebook, buka `notebook.ipynb` di Jupyter atau Google Colab lalu jalankan semua sel.

## Ringkasan Insight

- Sekitar **27,5%** dari 87.190 pemesanan dibatalkan.
- Cancel rate turun seiring naiknya keterlibatan tamu: **39,7%** (tanpa interaksi), **22,8%**, dan **10,7%** pada tamu yang makin aktif. Hubungan ini bukan sebab-akibat.
- **Online TA** menyumbang **81,0%** dari total potensi pendapatan yang hilang dengan cancel rate **35,4%**, jauh di atas Direct dan Offline TA/TO (±14,7%).
- Model Decision Tree (akurasi 75,8%) menunjukkan `lead_time` sebagai faktor terpenting, diikuti jumlah special request dan ADR.

## Screenshot Dashboard

![Dashboard](screenshot.png)
