# IDS baseline training

Use a separate working copy. Run the following steps from `output/lanjutan`. The [offline verification procedure](../../README.md) runs independently of this training workflow.

1. Prepare fresh `raw` and `bukti` directories. Copy only `kalibrasi.npy` and `layanan.npy` from the archived evidence into the new `bukti` directory for the simulation.
2. Place `Network-Flows/UNSW_Flow.parquet` at `raw/N.parquet` and `Network-Flows/CICIDS_Flow.parquet` at `raw/C.parquet`. Alternatively, run `python ambil.py` to download the two public files. Verify both SHA-256 hashes against the [source manifest](bukti/sumber.csv).
3. Set the environment variables `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=2`. Run the development stage (`dev`) first. The test stage (`uji`) loads models trained during development.

```sh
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

See the [replication guide](../validasi_R7/BACA.md) for the later evaluation stages.
