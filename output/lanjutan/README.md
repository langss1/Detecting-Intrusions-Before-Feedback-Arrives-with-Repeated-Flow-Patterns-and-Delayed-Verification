# Pelatihan acuan IDS

Kerjakan di salinan terpisah agar arsip acuan utuh. Untuk jaringan, buat direktori raw dan bukti baru. Pertahankan hanya kalibrasi.npy dan layanan.npy di bukti untuk simulasi. Sediakan tabel publik Network-Flows/UNSW_Flow.parquet dan Network-Flows/CICIDS_Flow.parquet sebagai raw/N.parquet dan raw/C.parquet. Cocokkan SHA-256 dengan bukti/sumber.csv. Skrip ambil.py dapat mengambil dua berkas publik setelah direktori raw dibuat. Gunakan OPENBLAS_NUM_THREADS=1 dan OMP_NUM_THREADS=2. Jalankan tahap pengembangan terlebih dahulu karena tahap uji memuat model hasil tahap tersebut.

```
python siapkan.py N C
python latih.py N C
python perbarui.py dev N C
python lokal.py dev N C
python akhir.py dev N C
python jaringan.py dev 7 N C
python stat_ids.py dev 7
python perbarui.py uji N C
python lokal.py uji N C
python akhir.py uji N C
python jaringan.py uji 7 N C
python stat_ids.py uji 7
python cek_kausal.py
python waktu.py
```

