# Replikasi deteksi intrusi

Jalankan dari folder ekstraksi dengan Python 3.11.7, NumPy, pandas 2.1.3, scikit-learn 1.9.1 dan joblib. Jalankan pemeriksaan integritas di akar repositori sebelum menjalankan skrip. Salin folder jika ingin mempertahankan semua keluaran asli.

## Verifikasi tanpa unduh

1. Jalankan `python akhir10.py transfer`. Ini membentuk ulang day10.csv, summary10.csv, family10.csv, loo10.csv dan ci10.csv dalam hasil dari masker keputusan. Gunakan CSV putaran 10 untuk membandingkan semua model pada data yang sama. Statistik dihitung ulang dari keluaran biner dan kelompok waktu, tanpa mengulang pelatihan.
2. Jalankan `python cek10.py` untuk memeriksa keputusan tiap aliran dengan rumus alternatif, agregasi dan jumlah galat. Pengukuran waktu bersifat lokal. Tidak diperlukan koneksi atau layanan eksternal.
3. Berkas hasil/bukti tanpa akhiran memuat label y, id keluarga numerik ids, prediksi acuan base, hutan berambang tinggi early, hutan mandiri et, hitungan sebaran u dan frekuensi b, serta post (sudah ada pelatihan terkait) dan indeks window per 100 aliran. Akhiran 6, 7, 8, 9 mencatat komponen tiap putaran. Tidak disertakan alamat, cap waktu absolut atau tabel mentah.

## Kamus

- N dan C adalah uji historis UNSW-NB15 dan CICIDS2017, akhiran d untuk pengembangan. Pada C, hari Jumat telah berulang kali ditinjau.
- A memakai E2 F2 G2 H2 I2 dari 14, 16, 21 Februari, 2 Maret dan 22 Februari 2018. B memakai J7 K7 L7 M7 N7 dari 20, 15, 23, 28 Februari dan 1 Maret. Data A dan B berasal dari CSE-CIC-IDS2018.
- CICDDoS2019 memakai P9/Q9 untuk Syn dan R9/S9 untuk UDPLag, masing-masing dari 01-12 lalu 03-11. T9/U9 adalah Portmap dan LDAP dari 03-11. V9/W9 adalah DrDoS_NTP dari 01-12 dan NetBIOS dari 03-11. X9 adalah DrDoS_SSDP dari 01-12. Reset memori tiap berkas. Tanggal dapat berulang dan unit tidak dianggap organisasi independen.
- Kode lama R6, R7, full, final, best, p9, p10 berturut-turut berarti nomor putaran 3, 5, 6, 7, 8, 9, 10 dalam naskah. Nama arsip R7 menunjukkan revisi dokumen. Tabel tambahan round4.csv dan round5.csv memuat penyaringan kandidat. ns10 nf10 nd10 nh10 nu10 meniadakan satu cabang. p9 meniadakan kanal UDP ternormalisasi. carry10 mengembalikan suara beku pindahan, nlocal10 menutup pengecualian lokal dan ncheck10 mematikan verifikasi cabang. vsR6 berarti selisih terhadap putaran 3.
- Daya tangkap dihitung sebagai 100 TP/(TP+FN). FPR adalah 100 FP/(FP+TN). Biaya per seribu adalah 1000 (3 FN+FP)/n. Makro adalah rerata persentase tak berbobot antarberkas. Interval persentil berasal dari 5.000 sampel berpasangan per jendela 15 menit terisi dalam berkas yang sama, benih 73, dengan penyebut nol dikecualikan. Batas bersyarat ini tidak mengoreksi pemilihan model, korelasi antarjendela atau pengujian berganda.

## Pengulangan dari data asli

Kode implementasi disertakan untuk pemeriksaan. Pengulangan penuh memerlukan data asli dan model dari ruang kerja privat. SHA data publik ada di sumber.txt. Gunakan struktur output/validasi_R7, dengan direktori hasil, input dan raw. Berkas model lokal C_model2.joblib pada output/lanjutan/raw serta input dan skor historis pada output/validasi_R6 diperlukan untuk replikasi dari nol. Dataset dan objek model serial tidak disalin ke paket anonim.

Letakkan CSV berhuruf J sampai N dan P sampai X di raw sesuai kamus. Jalankan pra.py JKLMN, uji9.py P9 Q9, replayrs.py R9 S9, replaytu.py T9 U9, replayvw.py V9 W9 dan replayx.py X9 memakai Python. Untuk data A dan historis gunakan input serta skor putaran 3 yang sudah tersimpan. Jalankan deteksi.py dan persist.py untuk grid. Jalankan konfirmasi.py untuk N C Cd Nd E2 F2 G2 H2 I2 J7 K7 L7 M7 N7 sebagai argumen terpisah. Gunakan direktori bukti baru untuk membentuk ulang komponen. Jalankan normalisasi.py dengan semua kode berkas sebagai argumen, lalu akhir10.py transfer. Periksa semua kode menggunakan kamus kategori sumber. Jangan memuat objek model dari pihak yang tidak dipercaya.

Pembagian beban, penguncian dan hasil negatif tercatat di putaran. 

Catatan statistik. Hanya ada satu jendela SSDP. Persentil bootstrap identik pada baris ssdp merupakan degenerasi, jangan gunakan sebagai interval ketidakpastian. Presisi kosong bila tidak ada alarm. Seri 10 menggunakan hasil akhir dengan penanganan penyebut nol pada pembanding. lock10.sha256 merujuk versi prakoreksi tersebut. lock9.sha256 merujuk komponen sampai putaran 9. Ukuran sampel per berkas tercantum dalam day10.csv.
