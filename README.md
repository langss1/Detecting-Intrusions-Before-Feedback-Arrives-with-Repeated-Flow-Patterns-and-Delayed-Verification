# Deteksi intrusi sebelum umpan balik tersedia

**Faisal Ihsan Santoso dan Gilang Wasis Wicaksono**

Simulasi ini menguji apakah pengulangan pola aliran dapat membantu mengenali serangan sebelum label pertama tersedia. Setiap blok berisi 100 aliran berurutan. Dua label dipilih secara acak. Pada korpus CIC, label tersedia setelah jeda 300 detik dan tambahan pengaman 60 detik. Keputusan yang sudah dikeluarkan tetap berlaku.

## Hasil utama

| Evaluasi | Daya tangkap | Tingkat alarm palsu |
|---|---:|---:|
| Lima hari A, kebijakan akhir | 94,64% | 0,096% |
| Lima hari B, uji terkunci pertama | 82,60% | 1,587% |
| Lima hari B setelah revisi | 80,59% | 0,262% |
| Sepuluh hari CSE-CIC-IDS2018 setelah revisi | 90,59% | 0,221% |

Uji terkunci pertama pada B melewati batas alarm palsu 1%. Karena B kemudian digunakan untuk perbaikan, hasil gabungan bersifat eksploratif. Daya tangkap rata-rata per hari hanya 63,34%. Infiltrasi dan serangan web masih sulit dideteksi. Berkas SSDP mencakup satu jendela dengan 763 aliran normal dan lima alarm palsu. Hasilnya hanya deskriptif.

[Ringkasan](output/validasi_R7/hasil/summary10.csv) · [Per hari](output/validasi_R7/hasil/day10.csv) · [Per keluarga](output/validasi_R7/hasil/family10.csv) · [Interval](output/validasi_R7/hasil/ci10.csv) · [Sensitivitas](output/validasi_R7/hasil/loo10.csv)

## Verifikasi luring

Gunakan Python 3.11 dalam lingkungan virtual. Jalankan dari akar repositori.

```sh
python -m pip install -r requirements.txt
python verifikasi.py
python verifikasi.py --ulang
```

Perintah pertama memasang dependensi. Kedua perintah berikutnya berjalan tanpa jaringan. Pemeriksa mencocokkan sidik SHA-256 berkas numerik dan menjalankan audit pada salinan sementara. Opsi `--ulang` juga menghitung ulang tabel utama dan membandingkannya dengan hasil acuan. Skrip eksperimen yang dijalankan langsung dapat menimpa keluarannya. Gunakan salinan terpisah untuk eksperimen baru.

Pemeriksaan putaran 10 mencakup 34.654.600 aliran pada 23 unit, termasuk data pengembangan dan pengujian terdahulu. Tabel gabungan sepuluh hari di atas hanya mencakup 16.232.300 aliran. `--ulang` menjalankan [akhir10.py](output/validasi_R7/akhir10.py) dengan argumen `transfer` dan membandingkan kelima CSV utama. [cek10.py](output/validasi_R7/cek10.py) menyusun keputusan per aliran secara terpisah dari komponen yang tersimpan.

## Alur analisis

| Lokasi | Fungsi |
|---|---|
| [Studi awal](output/paper_3/) dan [pelatihan acuan](output/lanjutan/README.md) | Menyiapkan UNSW-NB15 dan CICIDS2017 serta melatih model pembanding. |
| [R3](output/validasi_R3/), [R4](output/validasi_R4/), [R5](output/validasi_R5/) | Menguji pengurutan, biaya dan waktu layanan. |
| [R6](output/validasi_R6/) | Menyimulasikan label tertunda dan membandingkan dua jeda pada lima hari awal. |
| [R7](output/validasi_R7/BACA.md) | Memetakan kelompok uji, kode model, ablasi, 5.000 pengambilan sampel per interval dan prosedur dari data asli. |
| [Catatan putaran 4–10](output/validasi_R7/putaran/) | Memuat rencana, kegagalan dan perubahan antarputaran. |

R7 adalah revisi dokumen. Dalam CSV, aturan `R7` adalah putaran 5 dan `p10` adalah putaran 10. Lihat [kamus kode](output/validasi_R7/BACA.md) sebelum membandingkan hasil. Biaya per seribu aliran dihitung dengan rumus `1000 × (3 FN + FP) / n`.

## Pelatihan ulang

Pemeriksaan luring memakai prediksi, indikator keputusan dan statistik turunan. Untuk melatih ulang, ikuti [persiapan acuan](output/lanjutan/README.md) lalu [petunjuk pemrosesan](output/validasi_R7/BACA.md). Data asli dan model acuan lokal diperlukan untuk jalur ini. Periksa [sidik berkas sumber](output/validasi_R7/sumber.txt) sebelum memproses data. Skrip pengunduhan bersifat opsional dan perlu akses jaringan. Buat direktori `raw` dan `input` di setiap tahap yang membutuhkannya. Gunakan hanya model yang asalnya dapat diverifikasi.

## Lisensi

Kode dan dokumentasi asli tersedia di bawah [lisensi MIT](LICENSE). Dataset, model, dan perangkat lunak pihak ketiga tetap mengikuti ketentuan pemiliknya. Repositori ini tidak menyertakan data mentah atau model terserialisasi.
