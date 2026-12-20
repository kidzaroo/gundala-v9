# Ablasi laju tunnel

Lanjutan dari [TUNNEL_VS_HARD_NEGATIVE.md](TUNNEL_VS_HARD_NEGATIVE.md) §7b. Pertanyaannya: apakah model window 15 detik gagal pada `tunnel-gt.json` karena tunnel di data latih terlalu deras, dan apakah melatih dengan tunnel yang dijarangkan memperbaikinya?

Jawabannya: **laju memang berpengaruh, tetapi bukan penyebab utama kegagalan pada `tunnel-gt.json`.** Melatih dengan tunnel yang dijarangkan memperbaiki recall pada `tunnel.json` berlaju rendah, namun recall pada `tunnel-gt.json` tetap 33–74 %. Target (recall > 95 %) tetap tidak tercapai pada file itu.

Semua angka berasal dari satu run, seed 42, 15 November 2026. Kode: `tunnel_rate_ablation.py` (file baru; tidak ada file lain yang diubah).

## 1. Cara kerja

```bash
.venv/bin/python tunnel_rate_ablation.py      # ± 2 menit, butuh output experiment_11
```

1. **Baca `features.parquet` dan `split_manifest.csv`** dari `experiment_11`. Split per SLD tidak berubah.
2. **Jarangkan tunnel.** Tiap event tunnel mendapat satu angka acak; laju 1/N menyimpan event dengan angka < 1/N. Subset-nya bersarang: event di laju 1/100 juga ada di laju 1/10.
3. **Hitung ulang fitur window 15 detik** pada event yang tersisa. Fitur per-query tidak berubah. Hard negative tidak dijarangkan.
4. **Latih ulang model window 15 detik** (task tunnel vs hard negative, feature set `query_only`, aturan threshold sama) pada tiga variasi data latih: laju 1/10, laju 1/100, dan campuran 1 + 1/10 + 1/100. Model laju 1 adalah model tersimpan dari `experiment_11`.
5. **Nilai** tiap model pada:
   - SLD tunnel test dari `tunnel.json` pada laju 1, 1/10, 1/100, 1/1000;
   - `tunnel-gt.json` apa adanya (sekitar 4 query/detik) dan dijarangkan 1/10; file ini tidak pernah dipakai untuk training atau threshold;
   - hard negative test, untuk FPR.

Model per-query ikut dinilai sebagai pembanding. Fiturnya tidak terpengaruh penjarangan, jadi tidak dilatih ulang.

Jumlah event yang dinilai:

| Data | Laju 1 | 1/10 | 1/100 | 1/1000 |
|---|--:|--:|--:|--:|
| `tunnel.json` test | 416.857 | 41.940 | 4.162 | 393 |
| `tunnel-gt.json` | 300.890 | 30.150 | — | — |

## 2. Hasil

### Recall per event

| Model | Data latih | `tunnel.json` 1 | 1/10 | 1/100 | 1/1000 | `tunnel-gt` 1 | `tunnel-gt` 1/10 | FPR hard negative |
|---|---|--:|--:|--:|--:|--:|--:|--:|
| LightGBM per-query | laju 1 | 0,977 | 0,977 | 0,974 | 0,980 | 0,427 | 0,424 | 0,250 % |
| LightGBM 15 dtk | laju 1 | 1,000 | 1,000 | 0,906 | 0,779 | 0,476 | 0,632 | 0,098 % |
| LightGBM 15 dtk | laju 1/10 | 0,944 | 1,000 | 0,998 | 0,980 | 0,328 | 0,562 | 0,104 % |
| LightGBM 15 dtk | laju 1/100 | 0,973 | 1,000 | 0,988 | 0,942 | 0,622 | 0,636 | 0,220 % |
| LightGBM 15 dtk | campuran | 1,000 | 1,000 | 0,965 | 0,911 | 0,458 | 0,519 | 0,023 % |
| Random Forest per-query | laju 1 | 0,943 | 0,943 | 0,940 | 0,952 | 0,500 | 0,496 | 0,608 % |
| Random Forest 15 dtk | laju 1 | 1,000 | 0,976 | 0,918 | 0,751 | 0,737 | 0,768 | 0,352 % |
| Random Forest 15 dtk | laju 1/10 | 0,993 | 1,000 | 0,972 | 0,880 | 0,482 | 0,609 | 0,065 % |
| Random Forest 15 dtk | laju 1/100 | 0,821 | 0,919 | 0,974 | 0,906 | 0,448 | 0,504 | 0,093 % |
| Random Forest 15 dtk | campuran | 1,000 | 1,000 | 0,995 | 0,934 | 0,658 | 0,723 | 0,184 % |

### Yang terlihat

1. **Model laju 1 memang bergantung pada laju.** Pada `tunnel.json` yang dijarangkan, recall model window turun dari 100 % ke 91–92 % (laju 1/100) dan 75–78 % (laju 1/1000). Model per-query tidak terpengaruh.
2. **Melatih dengan campuran laju memperbaiki itu tanpa menaikkan FPR.** Random Forest campuran: 99,5 % pada laju 1/100 dan 93,4 % pada 1/1000, dengan FPR 0,18 %. LightGBM campuran: 96,5 % dan 91,1 %, FPR 0,02 %. Pada laju 1/1000 hanya ada 393 event, jadi angka kolom itu kasar.
3. **Melatih pada satu laju saja merusak laju lain.** Random Forest laju 1/100 turun ke 82 % pada laju 1. Campuran adalah satu-satunya variasi yang stabil di semua laju `tunnel.json`.
4. **Tidak ada variasi yang memperbaiki `tunnel-gt.json`.** Recall terbaik tetap model laju 1 Random Forest (73,7 %), dan sebagian variasi justru lebih rendah. FPR semua variasi di bawah 0,5 %.

### Deteksi per sesi pada `tunnel-gt.json`

Per sesi hasilnya tetap jauh lebih baik daripada per event: semua variasi mendeteksi 11–12 dari 13 sesi pada laju asli dan 11–12 dari 12 sesi pada laju 1/10, dengan median 0,9–1,7 detik (laju asli) dan 1,3–8,7 detik (laju 1/10). Waktu terburuk bisa sangat panjang: sampai 3.562 detik pada satu sesi untuk LightGBM campuran.

## 3. Mengapa `tunnel-gt.json` tetap gagal

Bedanya dengan `tunnel.json` bukan hanya laju:

| | `tunnel.json` | `tunnel-gt.json` |
|---|--:|--:|
| Porsi query pendek (≤ 30 karakter) | 19,8 % | 42,9 % |
| Median nama unik per 15 dtk di sekitar query pendek | 1.277–2.883 (kecuali `det` 88, `dnsshell` 238) | 44–93 (satu host: 3,5) |

- **Query pendek mendominasi.** Hampir separuh event `tunnel-gt.json` adalah query sekitar 22 karakter seperti `paeik5ka.www.ggy666.tk`. Model campuran LightGBM mendeteksi 1,6 % di antaranya dan 79 % query panjang; Random Forest campuran 40 % dan 85 %.
- **Query pendek itu tidak punya penanda yang aman.** Bentuknya mirip hard negative, dan jumlah nama uniknya (44–93 per 15 detik) tumpang-tindih dengan hard negative yang paling ramai: persentil 99,9 hard negative adalah 50 nama unik per 15 detik (lookup DNSBL `pccc.com` dan `spamhaus.org`). Menandai pola itu sebagai tunnel akan menaikkan FPR.
- **Penjarangan acak tidak meniru perilaku ini.** Menjarangkan `tunnel.json` menurunkan laju tetapi tidak mengubah komposisinya: query pendeknya tetap muncul bersama query panjang dari sesi yang sama. Query panjang `tunnel-gt.json` pun hanya terdeteksi 79–85 %, jadi ada perbedaan lain (tool, konfigurasi, jaringan) yang tidak tertangkap oleh penjarangan.

## 4. Kesimpulan

- **Untuk `tunnel.json`:** latih dengan campuran laju. Random Forest window 15 detik campuran memenuhi target sampai laju 1/100 (recall 99,5 %, FPR 0,18 %). LightGBM campuran memberi FPR terendah (0,02 %) dengan recall 96,5 % pada laju 1/100.
- **Untuk `tunnel-gt.json`:** target per event belum tercapai oleh konfigurasi mana pun, dan ablasi ini menunjukkan penjarangan bukan jalan keluarnya. Yang belum dicoba adalah memasukkan sebagian `tunnel-gt.json` ke data latih (misalnya dibagi per host) dan menilai pada host sisanya.
- **Ukuran per event mungkin terlalu ketat untuk tunnel seperti ini.** Query kontrol pendek secara individual sulit dibedakan dari hard negative, sedangkan per sesi 11–12 dari 13 sesi terdeteksi. Jika yang dibutuhkan adalah alert per sesi atau per host, hasilnya jauh lebih dekat ke target.

## 5. Keterbatasan

- Satu seed untuk split dan untuk penjarangan; laju 1/1000 hanya menyisakan 393 event test.
- Penjarangan acak mengasumsikan tunnel lambat adalah tunnel cepat yang dikurangi. `tunnel-gt.json` menunjukkan asumsi itu tidak cukup.
- `tunnel-gt.json` hanya satu domain dari empat host, dengan 13 sesi.
- Hanya feature set `query_only` dan window 15 detik yang diuji.

## 6. Output

Di `outputs/experiment_12_rate_ablation/`:

| File | Isi |
|---|---|
| `rate_ablation.csv` | satu baris per model × data latih × data yang dinilai: recall, FPR hard negative, threshold, deteksi per sesi |
| `models/*.joblib` | enam model window 15 detik yang dilatih ulang |
