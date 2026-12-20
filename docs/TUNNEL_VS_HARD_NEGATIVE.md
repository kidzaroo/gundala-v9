# Tunnel vs hard negative: LightGBM dan Random Forest, per-query dan window 15 detik

Eksperimen ini menjawab satu pertanyaan: bisakah traffic DNS tunnel dibedakan dari *hard negative*, yaitu traffic benign yang mirip tunnel (subdomain panjang, entropy tinggi, banyak digit)?

Target: **FPR < 0,5 % dan recall > 95 %**.

Semua kode ada di satu file baru, `tunnel_vs_hardneg.py`. File proyek yang sudah ada hanya di-*import*, tidak ada yang diubah. Semua angka di dokumen ini berasal dari satu run dengan seed 42 pada 15 November 2026.

## 1. Ringkasan hasil

| Konfigurasi (task utama: tunnel vs hard negative) | Recall | FPR | F1 | PR-AUC | Target tercapai |
|---|--:|--:|--:|--:|:-:|
| LightGBM, per-query | 97,67 % | 0,250 % | 0,9877 | 0,99985 | ya |
| Random Forest, per-query | 94,27 % | 0,608 % | 0,9693 | 0,99963 | tidak |
| **LightGBM, window 15 dtk** | **99,99 %** | **0,098 %** | **0,9998** | **1,00000** | **ya** |
| Random Forest, window 15 dtk | 99,99 % | 0,352 % | 0,9992 | 1,00000 | ya |

Test set: 416.857 event tunnel dan 171.081 event hard negative, semuanya dari domain (SLD) yang tidak ada di training.

Tiga hal yang perlu dibaca bersama tabel di atas:

1. **Di dalam `tunnel.json`, hanya window 15 detik yang bertahan pada tool yang belum pernah dilihat.** Saat satu tool dikeluarkan seluruhnya dari training (§7), model window 15 detik tetap mendeteksi ≥ 99,8 % event tool itu dengan FPR ≤ 0,41 %, untuk kedelapan tool. Model per-query jatuh sampai 39 % (ozymandns) dan 44 % (cobaltstrike). Jadi angka 97,67 % LightGBM per-query hanya berlaku untuk tool yang keluarganya sudah dikenal.
2. **Fitur window menang terutama karena tunnel di dataset ini sangat deras.** Median 1.478 query per 15 detik per `(src_ip, SLD)`, dibanding 3 pada hard negative. Tunnel yang lambat tidak ada di data, jadi belum teruji (§9).
3. **Hard negative harus ikut dilatih.** Model yang dilatih dengan benign biasa salah menandai 19–24 % hard negative pada per-query dan 3–7 % pada window 15 detik (§6).

4. **Target tidak tercapai pada capture tunnel lain yang lebih lambat.** Model yang sama, dinilai pada `data/tunnel-gt.json` (satu domain, sekitar 4 query/detik, tidak ikut dilatih), hanya mencapai recall 43–74 % per event (§7b). Hasil di tabel atas berlaku untuk tunnel berlaju tinggi seperti di `tunnel.json`.

Rekomendasi: **LightGBM dengan window 15 detik** adalah konfigurasi terbaik pada `tunnel.json`, tetapi belum layak dianggap memenuhi target secara umum sebelum tunnel berlaju rendah ikut dilatih. Waktu proses per event 6,9 md (median), lihat §8.

## 2. Data

| File | Isi | Baris | Rentang waktu | Jaringan |
|---|---|--:|---|---|
| `data/benign.json` | benign | 11.209.423 | 115 jam, 2026 | 211 src IP, `10.102.x.x` |
| `data/hard_negative.json` | benign mirip tunnel | 336.263 | sama dengan benign | 197 src IP, 736 SLD |
| `data/tunnel.json` | tunnel | 1.461.132 | April–Desember 2019 | 33 src IP, `198.41.0.x` |

Hal yang ditemukan saat memeriksa data, dan keputusan yang diambil:

- **`hard_negative.json` adalah subset dari `benign.json`.** Semua 336.263 barisnya ditemukan di `benign.json` (dicocokkan lewat `uid` + `ts`). Maka kelas "benign biasa" di eksperimen ini adalah `benign.json` tanpa baris hard negative.
- **Sebagian SLD hard negative hanya terambil sebagian.** Contoh: `google.com` punya 3.800 baris di hard negative tetapi 158.932 baris di benign. Fitur window dihitung per `(src_ip, SLD)`, jadi window hard negative dihitung dari stream benign yang lengkap, bukan dari `hard_negative.json` saja.
- **Tunnel berasal dari capture lab yang berbeda.** Delapan tool (iodine, dnscat, cobaltstrike, dns2tcp, dnsshell, ozymandns, dnsexfiltrator, det) pada 20 SLD berpola `<tool>-<tipe record>.com`, misalnya `iodine-txt.com`. Ini menimbulkan dua artefak yang ditangani di §4.
- **34.518 baris `tunnel.json` (2,4 %) dibuang** karena bukan query tunnel: 34.246 tanpa nama query dan 272 traffic latar mesin lab (`firefox.com`, `ubuntu.com`, dan sejenisnya). Recall di dokumen ini dihitung atas event yang membawa nama domain tool.
- **Duplikat dihapus dengan `deduplicate` milik proyek.** 25.000 baris tunnel identik hilang (semuanya `dnscat-cname.com`) dan 29 baris benign.

Jumlah event setelah persiapan:

| Kelas | Event | Keterangan |
|---|--:|---|
| tunnel | 1.401.614 | 20 SLD, 8 tool |
| hard negative | 336.263 | 736 SLD |
| benign biasa | 1.285.588 | sampel 15 % grup `(src_ip, SLD)`, lihat §3 langkah 1 |

## 3. Langkah-langkah

Jalankan dari folder `dns_tunneling_detection`:

```bash
.venv/bin/python tunnel_vs_hardneg.py prepare   # ± 3 menit
.venv/bin/python tunnel_vs_hardneg.py run       # ± 22 menit
.venv/bin/python tunnel_vs_hardneg.py loto      # ± 25 menit
.venv/bin/python tunnel_vs_hardneg.py report    # beberapa detik
```

### Langkah 1: `prepare`, dari JSON ke tabel fitur

1. **Baca hard negative** untuk mendapat kunci `(uid, ts)` dan daftar 736 SLD-nya.
2. **Baca `benign.json` sambil menyaring.** Sebuah baris disimpan jika SLD-nya termasuk SLD hard negative (untuk konteks window), atau jika grup `(src_ip, SLD)`-nya terpilih oleh `crc32(src_ip|SLD) % 100 < 15`. Grup diambil utuh, sehingga fitur window setiap event yang disimpan sama dengan hasil pada stream penuh. Penyaringan diperlukan karena 11,2 juta baris tidak muat di RAM 16 GB.
3. **Normalisasi record** dengan `normalize_record` (loader proyek), lalu `deduplicate`.
4. **Fitur per-query** dengan `add_event_features` (`src/feature_extraction.py`).
5. **Fitur window 15 detik** dengan `compute_window_features` (`src/window_features.py`): window `(t − 15, t]` per `(src_ip, SLD)`, hanya melihat ke belakang.
6. **Beri label jenis**: `hard_negative`, `benign`, atau `context`. Baris `context` (358.013 baris, hanya dipakai sebagai riwayat window) dibuang setelah fitur window dihitung.
7. **Proses `tunnel.json`** dengan cara yang sama, lalu simpan hanya SLD tool.
8. Simpan `features.parquet` dan `prepare_counts.json`.

### Langkah 2: `run`, split, training, evaluasi

1. **Split per SLD** (`group_sld` milik proyek, 70/30, seed 42). Semua event satu SLD masuk satu sisi, jadi test hanya berisi domain yang belum pernah dilihat dan grup window tidak pernah terpotong. Dari TRAIN, 20 % dipisah lagi per SLD sebagai validation.

   | Kelas | Fit | Validation | Test |
   |---|--:|--:|--:|
   | tunnel | 821.451 | 163.306 | 416.857 |
   | hard negative | 78.052 | 87.130 | 171.081 |
   | benign biasa | 830.185 | 139.929 | 315.474 |

   Tunnel test: `dns2tcp-txt`, `dnscat-cname`, `dnscat-mx`, `dnsshell-txt`, `iodine-mx`, `iodine-srv`. Dari keenamnya, hanya `dnsshell` yang tool-nya sama sekali tidak ada di training.

   Split dihitung sekali atas gabungan ketiga kelas, sehingga kedua task memakai event tunnel yang sama. Akibatnya porsi test hard negative menjadi 51 %, bukan 30 %, karena dua SLD terbesarnya (`amazonaws.com`, `surriel.com`) jatuh ke test.

2. **Dua task** dengan event tunnel yang sama:
   - `hardneg`: tunnel (1) vs hard negative (0). Ini task utama.
   - `benign`: tunnel (1) vs benign biasa (0). Dipakai untuk membandingkan feature importance.

3. **Model**: pipeline proyek (`build_pipeline`) dengan hyperparameter `config.yaml`, tanpa tuning. LightGBM 300 pohon, Random Forest 200 pohon, `class_weight=balanced`, tanpa oversampling.

4. **Threshold**: 0,5, kecuali jika validation butuh nilai lebih tinggi supaya FPR validation ≤ 0,25 % (separuh target, sebagai margin untuk domain baru). Threshold dipilih dari model yang dilatih tanpa SLD validation, lalu model akhir dilatih ulang pada seluruh TRAIN. Test tidak pernah dipakai.

5. **Evaluasi pada test**: recall, FPR, precision, F1, PR-AUC, ROC-AUC, recall per SLD tunnel, false positive per SLD, dan FPR pada kelas negatif yang tidak dilatih.

6. **Feature importance**: bawaan model (gain untuk LightGBM, impurity untuk Random Forest, keduanya sebagai proporsi), permutation importance pada 100.000 event test, dan AUC tiap fitur sendirian pada TRAIN.

7. **Waktu proses dan detection latency** (§8).

### Langkah 3: `loto`, leave-one-tool-out

Untuk tiap tool, semua event tool itu dikeluarkan dari training dan dari pemilihan threshold, lalu seluruh event-nya dinilai. Hard negative memakai split yang sama dengan `run`. Hasil di §7.

### Langkah 4: `report`

Membuat dua gambar di `figures/` dari tabel hasil.

## 4. Fitur yang dipakai

Feature set utama adalah `query_only` milik proyek, dikurangi dua fitur hyphen:

| Kelompok | Jumlah | Fitur |
|---|--:|---|
| Per-query, leksikal | 16 | `query_length`, `num_labels`, `subdomain_length`, `subdomain_num_labels`, `max_label_length`, `mean_label_length`, `query_entropy`, `subdomain_entropy`, `digit_count`, `digit_ratio`, `letter_count`, `letter_ratio`, `unique_char_count`, `unique_char_ratio`, `longest_digit_run`, `longest_alpha_run` |
| Per-query, biner | 4 | `is_ip_query`, `is_reverse_dns`, `is_single_label`, `is_valid_domain` |
| Window 15 dtk | 15 | `win_count`, `win_query_rate`, `win_unique_queries`, `win_unique_query_ratio`, `win_unique_subdomains`, `win_unique_subdomain_ratio`, `win_query_len_mean/std/max`, `win_entropy_mean/std`, `win_subdomain_len_mean`, `win_digit_ratio_mean`, `win_iat_mean/std` |

Per-query memakai 20 fitur, window 15 detik memakai 35 fitur.

Dua kelompok fitur sengaja tidak dipakai:

- **Fitur respons dan protokol** (answers, TTL, rcode, qtype, flag, proto, dst IP). Tunnel dan hard negative direkam di jaringan berbeda, sehingga fitur ini lebih mencerminkan cara perekaman daripada perilaku tunnel. Contoh: `rcode` terisi pada 97 % event tunnel tetapi hanya 37 % hard negative, dan `flag_rd` saja sudah memberi AUC 0,89. Ablasi di §5 menunjukkan bahwa memakainya justru merusak model per-query.
- **`hyphen_count` dan `hyphen_ratio`.** Semua SLD tunnel mengandung tanda hubung (`iodine-txt.com`), sehingga 100 % query tunnel punya hyphen, dibanding 43 % hard negative. Di subdomain sendiri, hyphen hanya muncul pada ozymandns, dnsexfiltrator, dan 22 % iodine. Fitur ini membaca nama domain lab, bukan muatan tunnel.

Fitur leksikal lain (panjang, entropy, jumlah karakter) masih dihitung atas seluruh query, termasuk SLD. Pengaruh nama SLD pada fitur itu kecil dibanding subdomain tunnel yang panjangnya puluhan sampai ratusan karakter, tetapi tidak nol.

## 5. Hasil evaluasi

### Task utama: tunnel vs hard negative

| Window | Model | Threshold | Recall | FPR | Precision | F1 | PR-AUC | ROC-AUC | FP | FN |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| per-query | LightGBM | 0,997 | 0,97665 | 0,00250 | 0,99895 | 0,98768 | 0,99985 | 0,99966 | 428 | 9.732 |
| per-query | Random Forest | 0,600 | 0,94272 | 0,00608 | 0,99736 | 0,96927 | 0,99963 | 0,99916 | 1.041 | 23.879 |
| 15 dtk | LightGBM | 0,610 | 0,99993 | 0,00098 | 0,99960 | 0,99976 | 1,00000 | 1,00000 | 167 | 29 |
| 15 dtk | Random Forest | 0,500 | 0,99987 | 0,00352 | 0,99856 | 0,99921 | 1,00000 | 1,00000 | 602 | 56 |

Catatan pembacaan:

- **PR-AUC hampir jenuh di semua baris**, karena 71 % event test adalah tunnel. Recall dan FPR pada threshold terpilih lebih informatif untuk membandingkan konfigurasi.
- **Random Forest per-query tidak bisa mencapai target pada split ini.** Bahkan dengan threshold yang dibaca langsung dari test supaya FPR tepat 0,5 %, recall-nya 93,97 % (kolom `recall_at_fpr_0.5pct`).
- **Kelemahan per-query ada di `iodine-mx.com`**: recall 91,1 % (LightGBM) dan 78,0 % (Random Forest). SLD test lainnya ≥ 99,9 %.

Recall per SLD tunnel di test:

| SLD | Event | Tool ada di train | LGBM per-query | RF per-query | LGBM 15 dtk | RF 15 dtk |
|---|--:|:-:|--:|--:|--:|--:|
| `dns2tcp-txt.com` | 48.588 | ya | 0,9994 | 1,0000 | 1,0000 | 1,0000 |
| `dnscat-cname.com` | 25.000 | ya | 1,0000 | 1,0000 | 1,0000 | 1,0000 |
| `dnscat-mx.com` | 50.000 | ya | 1,0000 | 1,0000 | 1,0000 | 1,0000 |
| `dnsshell-txt.com` | 75.024 | tidak | 0,9989 | 1,0000 | 1,0000 | 0,9999 |
| `iodine-mx.com` | 108.394 | ya | 0,9113 | 0,7797 | 0,9999 | 0,9999 |
| `iodine-srv.com` | 109.851 | ya | 1,0000 | 1,0000 | 0,9999 | 0,9997 |

False positive terkumpul di beberapa SLD saja (dari 171.081 event hard negative test):

| Konfigurasi | SLD penyumbang terbesar (FP / event SLD itu) |
|---|---|
| LGBM per-query | `cloudfront.net` 199/545, `pphosted.com` 102/184, `sparkpostmail.com` 73/320, `amazonaws.com` 32/47.012 |
| RF per-query | `cloudfront.net` 278/545, `amazonaws.com` 198/47.012, `support-intelligence.net` 177/17.417, `spo-msedge.net` 144/432 |
| LGBM 15 dtk | `support-intelligence.net` 108/17.417, `sparkpostmail.com` 51/320, `amazonaws.com` 7/47.012 |
| RF 15 dtk | `support-intelligence.net` 598/17.417, `amazonaws.com` 4/47.012 |

Artinya FPR rata-rata menyembunyikan domain yang hampir selalu salah: 37 % query `cloudfront.net` ditandai tunnel oleh LightGBM per-query. Whitelist kecil per SLD akan menghapus sebagian besar false positive ini, tetapi itu belum diuji.

### Ablasi: semua fitur (termasuk respons dan protokol)

| Window | Model | Recall | FPR | F1 | Target tercapai |
|---|---|--:|--:|--:|:-:|
| per-query | LightGBM | 0,74646 | 0,01858 | 0,85111 | tidak |
| per-query | Random Forest | 0,93886 | 0,00026 | 0,96841 | tidak |
| 15 dtk | LightGBM | 0,99979 | 0,00173 | 0,99954 | ya |
| 15 dtk | Random Forest | 0,99992 | 0,00010 | 0,99994 | ya |

LightGBM per-query dengan semua fitur hampir tidak mendeteksi `dnsshell-txt.com` (recall 0,08 %), tool yang tidak ada di training. Model itu menaruh 50 % gain pada `flag_rd`, yaitu ciri perekaman, sehingga gagal saat ciri itu berbeda. Pada window 15 detik, Random Forest dengan semua fitur memberi FPR terendah (0,010 %), tetapi sebagian keunggulan itu berasal dari fitur yang sama.

## 6. Feature importance: apa yang membedakan

### Tunnel vs benign biasa

Benign biasa mudah dipisahkan dengan bentuk query saja. AUC satu fitur pada TRAIN:

| Fitur | Median tunnel | Median benign | AUC |
|---|--:|--:|--:|
| `unique_char_count` | 28 | 13 | 0,986 |
| `query_entropy` | 4,33 | 3,57 | 0,976 |
| `mean_label_length` | 23,6 | 6,0 | 0,969 |
| `letter_count` | 86 | 18 | 0,942 |
| `digit_count` | 30 | 0 | 0,941 |
| `longest_digit_run` | 3 | 0 | 0,933 |
| `digit_ratio` | 0,167 | 0,000 | 0,931 |
| `query_length` | 126 | 24 | 0,929 |

Model per-query bertumpu pada `unique_char_count` (69 % gain LightGBM, 20 % Random Forest), `mean_label_length`, dan `query_entropy`. Inilah fitur "entropy tinggi dan nama panjang" yang biasa dipakai.

### Tunnel vs hard negative

Fitur yang sama melemah, karena hard negative juga panjang dan acak:

| Fitur | Median tunnel | Median hard negative | AUC vs hard negative | AUC vs benign |
|---|--:|--:|--:|--:|
| `mean_label_length` | 23,6 | 7,0 | 0,843 | 0,969 |
| `unique_char_count` | 28 | 19 | 0,837 | 0,986 |
| `digit_count` | 30 | 5 | 0,814 | 0,941 |
| `max_label_length` | 57 | 15 | 0,813 | 0,862 |
| `query_entropy` | 4,33 | 4,03 | 0,789 | 0,976 |
| `subdomain_entropy` | 4,02 | 3,75 | 0,648 | 0,871 |
| `digit_ratio` | 0,167 | 0,086 | 0,620 | 0,931 |
| `subdomain_num_labels` | 4 | 2 | 0,527 | 0,834 |

Entropy turun paling tajam: `query_entropy` dari 0,976 ke 0,789 dan `subdomain_entropy` dari 0,871 ke 0,648. Yang masih bertahan adalah **panjang label**: tunnel mengisi label sampai mendekati batas 63 karakter, sedangkan hard negative punya banyak label pendek.

Model per-query untuk task ini menyebar ke lebih banyak fitur. LightGBM: `mean_label_length` 34 %, `num_labels` 16 %, `digit_count` 12 %, `longest_digit_run` 8 %, `subdomain_num_labels` 7 %. Random Forest: `mean_label_length` 17 %, `subdomain_length` 10 %, `max_label_length` 10 %, `digit_count` 9 %, `query_length` 9 %. Permutation importance memberi urutan serupa: `mean_label_length` (AUC turun 0,032 pada LightGBM), `digit_count` (0,009), `num_labels` (0,004).

### Fitur window: sama kuatnya untuk kedua task

| Fitur | Median tunnel | Median hard negative | Median benign | AUC vs hard negative | AUC vs benign |
|---|--:|--:|--:|--:|--:|
| `win_unique_queries` | 1.474 | 1 | 1 | 1,000 | 1,000 |
| `win_unique_subdomains` | 1.474 | 1 | 1 | 1,000 | 1,000 |
| `win_count` | 1.478 | 3 | 12 | 0,999 | 0,993 |
| `win_query_rate` (query/dtk) | 98,5 | 0,2 | 0,8 | 0,999 | 0,993 |
| `win_iat_mean` (dtk) | 0,009 | 1,841 | 0,292 | 0,038 | 0,149 |
| `win_query_len_max` | 223 | 44 | 27 | 0,922 | 1,000 |

Tunnel mengirim ribuan nama **berbeda** ke satu domain dalam 15 detik. Hard negative mengulang sedikit nama dengan laju rendah. LightGBM window menaruh 83 % gain pada `win_unique_queries` dan 15 % pada `win_unique_subdomains`. Random Forest membaginya ke `win_unique_queries` 19 %, `win_unique_subdomains` 17 %, `win_query_rate` 14 %, `win_count` 13 %, `win_iat_mean` 9 %.

Permutation importance model window hampir nol untuk semua fitur. Ini bukan berarti fiturnya tidak berguna: fitur window saling menggantikan, jadi mengacak satu fitur tidak menurunkan AUC yang sudah 1,000.

### Mengapa hard negative harus ada di training

FPR pada kelas negatif yang tidak dilatih (test, SLD baru):

| Model dilatih pada | Dinilai pada | LGBM per-query | RF per-query | LGBM 15 dtk | RF 15 dtk |
|---|---|--:|--:|--:|--:|
| tunnel vs benign biasa | hard negative | 23,61 % | 19,02 % | 6,78 % | 3,26 % |
| tunnel vs hard negative | benign biasa | 0,001 % | 0,012 % | 0,000 % | 0,000 % |

Model yang hanya mengenal benign biasa belajar "panjang dan acak berarti tunnel", lalu menandai hampir seperempat hard negative. Sebaliknya, model yang dilatih dengan hard negative tetap bersih pada benign biasa.

Gambar: `figures/feature_importance.png` (importance model per task) dan `figures/feature_separation.png` (AUC satu fitur untuk kedua task).

## 7. Leave-one-tool-out

Recall pada tool yang seluruh event-nya dikeluarkan dari training dan pemilihan threshold:

| Tool yang dikeluarkan | Event | LGBM per-query | RF per-query | LGBM 15 dtk | RF 15 dtk |
|---|--:|--:|--:|--:|--:|
| cobaltstrike | 150.005 | 0,4418 | 0,5370 | 0,9989 | 0,9986 |
| det | 38.365 | 0,9807 | 0,9825 | 0,9992 | 0,9995 |
| dns2tcp | 96.632 | 0,8635 | 0,9926 | 0,9999 | 0,9999 |
| dnscat | 225.000 | 1,0000 | 1,0000 | 1,0000 | 0,9997 |
| dnsexfiltrator | 42.520 | 1,0000 | 1,0000 | 1,0000 | 1,0000 |
| dnsshell | 75.024 | 0,9989 | 1,0000 | 1,0000 | 0,9999 |
| iodine | 699.131 | 0,7022 | 0,7079 | 0,9995 | 0,9997 |
| ozymandns | 74.937 | 0,3915 | 0,3918 | 0,9982 | 0,9992 |

| | LGBM per-query | RF per-query | LGBM 15 dtk | RF 15 dtk |
|---|--:|--:|--:|--:|
| Tool dengan recall > 95 % | 4 dari 8 | 5 dari 8 | 8 dari 8 | 8 dari 8 |
| Recall terendah | 0,3915 | 0,3918 | 0,9982 | 0,9986 |
| Run dengan FPR hard negative < 0,5 % | 7 dari 8 | 2 dari 8 | 8 dari 8 | 8 dari 8 |
| FPR hard negative tertinggi | 0,555 % | 0,683 % | 0,413 % | 0,371 % |

Bentuk query sangat bergantung pada tool: cobaltstrike dan ozymandns memakai query pendek (median 47–52 karakter) yang mirip hard negative. Perilaku dalam window (banyak nama unik, laju tinggi) sama untuk semua tool di dataset ini.

## 7b. Uji eksternal: `tunnel-gt.json`

```bash
.venv/bin/python tunnel_vs_hardneg.py external --external-tunnel data/tunnel-gt.json --tunnel-slds ggy666.tk
```

`tunnel-gt.json` tidak berpola `<tool>-<tipe>.com` dan hanya punya satu domain tunnel (`ggy666.tk`, 4 src IP), jadi tidak bisa di-split per SLD. File ini dipakai sebagai test eksternal: model dan threshold dari `run` dipakai apa adanya, tanpa training atau pemilihan apa pun pada file ini. Dari 432.413 baris, 391 baris traffic latar dibuang dan 131.132 duplikat dihapus, sehingga tersisa 300.890 event.

| Konfigurasi | Recall per event | Sesi terdeteksi | Median waktu deteksi | Maksimum |
|---|--:|--:|--:|--:|
| LightGBM, per-query | 42,7 % | 11 / 13 | 0,89 dtk | 7,6 dtk |
| Random Forest, per-query | 50,0 % | 12 / 13 | 1,01 dtk | 195,9 dtk |
| LightGBM, 15 dtk | 47,6 % | 11 / 13 | 0,89 dtk | 7,6 dtk |
| Random Forest, 15 dtk | 73,7 % | 12 / 13 | 1,01 dtk | 196,9 dtk |
| LightGBM, 15 dtk, semua fitur | 89,3 % | 12 / 13 | 0,74 dtk | 208,2 dtk |
| Random Forest, 15 dtk, semua fitur | 88,5 % | 12 / 13 | 0,11 dtk | 196,0 dtk |

Tidak ada konfigurasi yang mencapai recall 95 %. Penyebabnya terlihat dari event yang lolos dan yang terlewat oleh LightGBM window 15 detik:

| Median | Terdeteksi | Terlewat |
|---|--:|--:|
| `query_length` | 233 | 22 |
| `mean_label_length` | 30,6 | 4,75 |
| `win_count` (per 15 dtk) | 62 | 66 |
| `win_query_rate` (query/dtk) | 4,1 | 4,4 |

- **Laju tunnel ini sekitar 4 query/detik**, dibanding sekitar 100 query/detik di `tunnel.json`. Model window belajar bahwa tunnel berarti ribuan nama unik per 15 detik, sehingga 60-an nama unik tidak cukup untuk memicunya.
- **Tanpa sinyal window, model kembali ke bentuk query.** Query panjang (median 233 karakter) terdeteksi; query pendek seperti `paeik5ka.www.ggy666.tk` atau `gq41qdw9ba.www.ggy666.tk` (median 22 karakter, kemungkinan paket kontrol dan keepalive) sebagian besar terlewat: recall 12–60 % pada kelompok host dan tipe record yang median panjang query-nya 22 karakter.
- **Per sesi hasilnya lebih baik**: 11–12 dari 13 sesi terdeteksi, dengan median di bawah 1 detik, karena cukup satu query panjang untuk memicu alert. Host `192.168.68.114` (34.555 query KEY pendek) hampir tidak pernah terdeteksi.
- **Model dengan semua fitur lebih tinggi (88–89 %)**, tetapi sebagian karena fitur respons dan protokol yang di §4 dinilai sebagai ciri perekaman. Angka itu tetap di bawah target.

Ini mengonfirmasi keterbatasan pertama di §9 dengan data nyata. Melatih dengan `tunnel.json` yang dijarangkan sudah dicoba dan tidak memperbaiki recall pada file ini; lihat [TUNNEL_RATE_ABLATION.md](TUNNEL_RATE_ABLATION.md). Memasukkan sebagian host `tunnel-gt.json` ke data latih belum dicoba.

## 8. Waktu proses dan detection latency

### Waktu proses per event

Diukur pada model task utama dengan memproses 2.000 event satu per satu (1.000 hard negative dan 1.000 tunnel pertama, urut waktu): fitur per-query, update window, lalu `predict_proba` untuk satu baris dengan satu thread. Mesin: Apple Silicon 10 core, CPU saja.

| Window | Model | Median | p95 | p99 | Fitur per-query | Update window | Model |
|---|---|--:|--:|--:|--:|--:|--:|
| per-query | LightGBM | 5,80 md | 6,10 md | 6,53 md | 4,21 md | — | 1,57 md |
| per-query | Random Forest | 11,22 md | 13,75 md | 16,27 md | 4,63 md | — | 6,59 md |
| 15 dtk | LightGBM | 6,94 md | 8,89 md | 11,79 md | 4,72 md | 0,39 md | 1,84 md |
| 15 dtk | Random Forest | 11,90 md | 26,27 md | 39,20 md | 4,75 md | 0,39 md | 6,75 md |

- **Window 15 detik menambah sekitar 1 md** dibanding per-query; update state window sendiri hanya 0,39 md.
- **Sebagian besar waktu adalah overhead pandas untuk DataFrame satu baris**, bukan komputasinya. Ekstraksi fitur 4–5 md per event berasal dari `add_event_features` yang dirancang untuk batch.
- **Dalam batch, model jauh lebih cepat**: 0,002 md per event (LightGBM) dan 0,001 md (Random Forest) untuk `predict_proba` pada seluruh test, belum termasuk ekstraksi fitur.
- Random Forest sekitar dua kali lebih lambat dari LightGBM per event, dan file modelnya 12–13 MB dibanding 1 MB.

### Detection latency per sesi

Definisi proyek (`src/detection_latency.py`): sesi adalah rangkaian event satu `(src_ip, SLD)` dengan jeda maksimum 300 detik; latency adalah selang dari event pertama sesi sampai event pertama yang ditandai. Fitur `query_only` tidak menunggu jawaban DNS, jadi rtt tidak ditambahkan.

| Window | Model | Sesi terdeteksi | Median | p95 | Maksimum | Event ke- (median / maks) |
|---|---|--:|--:|--:|--:|--:|
| per-query | LightGBM | 19 / 19 | 0,000 dtk | 0,108 dtk | 0,847 dtk | 1 / 2 |
| per-query | Random Forest | 19 / 19 | 0,000 dtk | 0,090 dtk | 0,847 dtk | 1 / 2 |
| 15 dtk | LightGBM | 19 / 19 | 0,000 dtk | 0,116 dtk | 0,927 dtk | 1 / 4 |
| 15 dtk | Random Forest | 19 / 19 | 0,000 dtk | 0,401 dtk | 0,847 dtk | 1 / 8 |

Semua 19 sesi tunnel di test terdeteksi, sebagian besar pada event pertama dan paling lambat pada event ke-8. Model window tidak perlu menunggu 15 detik, karena fitur per-query tetap ikut dipakai saat window masih kosong. Sampelnya kecil (19 sesi dari 4 tool).

## 9. Keterbatasan

1. **Model gagal pada tunnel yang lebih lambat.** Semua tunnel di data latih mengirim puluhan sampai ratusan query per detik, dan keunggulan window 15 detik bertumpu pada laju itu. Pada `tunnel-gt.json` (sekitar 4 query/detik) recall per event turun ke 43–74 % (§7b). Tunnel yang lebih lambat lagi, misalnya satu query tiap beberapa detik, belum diuji.
2. **Dua kelas direkam di jaringan dan tahun berbeda** (lab 2019 vs jaringan produksi 2026). Fitur respons dan hyphen sudah dibuang, tetapi perbedaan lain yang tidak terlihat mungkin masih ikut membantu model.
3. **Satu split, satu seed, tanpa tuning.** Hasil bisa bergeser pada split lain. Random Forest per-query gagal tipis (recall 94,3 %, FPR 0,61 %) dan LightGBM per-query lolos dengan margin yang tidak besar pada FPR (0,25 %).
4. **FPR dihitung per event, dan false positive terkumpul di beberapa domain.** Di operasional, satu domain yang terus-menerus salah ditandai lebih mengganggu daripada yang tersirat oleh angka 0,1 %.
5. **Hard negative hanya berasal dari satu jaringan** dengan 736 SLD, dan didominasi lookup DNSBL, layanan cloud, dan proxy Microsoft.
6. **Waktu proses streaming mengukur implementasi pandas saat ini**, bukan batas bawah. Angkanya berguna untuk membandingkan konfigurasi, bukan sebagai perkiraan throughput produksi.
7. **2,4 % baris `tunnel.json` dibuang** (tanpa query atau bukan domain tool). Jika baris tanpa query dihitung sebagai tunnel yang tak terdeteksi, recall semua konfigurasi turun sekitar 2,4 poin.

## 10. Output

Semua di `outputs/experiment_11_tunnel_vs_hardneg/`:

| File | Isi |
|---|---|
| `results.csv` | satu baris per konfigurasi: metrik, threshold, waktu proses, detection latency |
| `recall_by_sld.csv` | recall per SLD tunnel di test |
| `false_positives_by_sld.csv` | false positive per SLD negatif di test |
| `feature_importance.csv` | importance model dan permutation importance per konfigurasi |
| `feature_separation.csv` | median per kelas dan AUC satu fitur (TRAIN) |
| `leave_one_tool_out.csv` | recall dan FPR saat satu tool dikeluarkan |
| `external_tunnel-gt.csv`, `external_tunnel-gt_by_source.csv` | recall model tersimpan pada `tunnel-gt.json`, total dan per src IP |
| `split_manifest.csv`, `split_counts.csv` | subset tiap event dan jumlah per kelas |
| `prepare_counts.json` | jumlah baris di tiap tahap persiapan |
| `features.parquet` | tabel fitur (454 MB) |
| `models/*.joblib` | 12 pipeline terlatih |
| `figures/*.png` | dua gambar feature importance |

Nama konfigurasi: `<task>_w<window>_<model>_<feature set>`, misalnya `hardneg_w15_lightgbm_query_only`.
