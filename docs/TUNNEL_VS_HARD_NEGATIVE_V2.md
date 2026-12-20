# Tunnel vs hard negative, versi 2: tanpa pola nama domain

`tunnel_vs_hardneg_v2.py` menggantikan `tunnel_vs_hardneg.py` untuk data yang domain tunnel-nya tidak berpola `<tool>-<tipe record>.com`. Metode, fitur, split, model, dan aturan threshold tidak berubah; lihat [TUNNEL_VS_HARD_NEGATIVE.md](TUNNEL_VS_HARD_NEGATIVE.md). Dokumen ini hanya mencatat perbedaannya.

Angka berasal dari satu run, seed 42, 15 November 2026.

## 1. Yang berubah

| Bagian | Versi 1 | Versi 2 |
|---|---|---|
| Memilih baris tunnel | regex `<tool>-<tipe>.com` | aturan di bawah, atau daftar eksplisit `--tunnel-slds` |
| Uji generalisasi | `loto`: satu tool dikeluarkan (nama tool dibaca dari domain) | `unseen`: 5-fold per domain |
| Rincian recall test | per tool dan SLD | per SLD |
| Tahap `external` | wajib `--tunnel-slds` | memilih domain dengan aturan yang sama |
| Folder output | `outputs/experiment_11_tunnel_vs_hardneg` | `outputs/experiment_13_tunnel_vs_hardneg_v2` |

### Aturan memilih domain tunnel

File tunnel juga berisi traffic biasa dari host yang menjalankan tunnel (browser, NTP, update, reverse lookup, record tanpa query). Sebuah domain dianggap tunnel jika ketiganya terpenuhi:

1. bertipe registrable (bukan query kosong, reverse DNS, IP, atau label tunggal);
2. tidak pernah di-query di file benign;
3. punya minimal 1.000 event di file tunnel (`MIN_TUNNEL_SLD_EVENTS`).

Baris lain dibuang. Domain yang dipakai dan yang dibuang ditulis ke `prepare_counts.json` (`tunnel_slds`, `tunnel_slds_dropped`), dan daftar SLD benign ke `benign_slds.txt` supaya tahap `external` memakai aturan yang sama.

Aturan ini bisa salah pada dua keadaan, dan untuk itu ada `--tunnel-slds`:

- domain tunnel dengan kurang dari 1.000 event akan terbuang;
- domain benign yang ramai di file tunnel tetapi tidak ada di file benign akan ikut dianggap tunnel.

Periksa `prepare_counts.json` setelah `prepare`, sebelum menjalankan `run`.

### Tahap `unseen`

Domain tunnel dibagi menjadi 5 fold berukuran mirip. Tiap fold dikeluarkan sekali dari training dan dari pemilihan threshold, lalu semua event-nya dinilai, sehingga setiap domain diuji sebagai domain baru. Hard negative memakai split `run`.

Tanpa nama tool, domain dari tool yang sama bisa berada di fold berbeda. Jadi `unseen` menguji **domain baru**, bukan **tool baru**, dan lebih longgar daripada `loto` di versi 1.

## 2. Menjalankan

```bash
.venv/bin/python tunnel_vs_hardneg_v2.py prepare   # ± 3 menit
.venv/bin/python tunnel_vs_hardneg_v2.py run       # run + unseen + external: ± 30 menit
.venv/bin/python tunnel_vs_hardneg_v2.py unseen
.venv/bin/python tunnel_vs_hardneg_v2.py report
.venv/bin/python tunnel_vs_hardneg_v2.py external --external-tunnel data/tunnel-gt.json
```

Dataset lain: tambahkan `--benign`, `--tunnel`, `--hard-negative`, dan `--output` pada `prepare`; `run` butuh `--tunnel`, `--hard-negative`, dan `--output` yang sama. Syarat yang masih berlaku: hard negative harus subset file benign (dicocokkan lewat `uid` + `ts`), format JSON Lines Zeek, dan tunnel harus punya beberapa domain supaya bisa di-split per SLD (minimal 5 untuk `unseen`).

## 3. Hasil

### Sama dengan versi 1 pada data yang sama

Pada `tunnel.json`, aturan baru memilih 20 domain yang sama dan membuang 34.518 baris yang sama dengan regex versi 1. Recall, FPR, F1, PR-AUC, dan threshold ke-12 konfigurasi identik dengan versi 1 (selisih 0), begitu juga hasil `external` pada `tunnel-gt.json` (domain `ggy666.tk` terpilih otomatis).

| Konfigurasi (tunnel vs hard negative) | Recall | FPR | F1 | PR-AUC | Target |
|---|--:|--:|--:|--:|:-:|
| LightGBM, per-query | 97,67 % | 0,250 % | 0,9877 | 0,99985 | ya |
| Random Forest, per-query | 94,27 % | 0,608 % | 0,9693 | 0,99963 | tidak |
| LightGBM, 15 dtk | 99,99 % | 0,098 % | 0,9998 | 1,00000 | ya |
| Random Forest, 15 dtk | 99,99 % | 0,352 % | 0,9992 | 1,00000 | ya |

### Domain yang belum pernah dilihat (`unseen`)

| | LGBM per-query | RF per-query | LGBM 15 dtk | RF 15 dtk |
|---|--:|--:|--:|--:|
| Domain dengan recall > 95 % | 15 dari 20 | 14 dari 20 | 20 dari 20 | 20 dari 20 |
| Recall terendah | 39,6 % | 39,2 % | 96,9 % | 97,9 % |
| FPR hard negative tertinggi (5 fold) | 0,488 % | 0,610 % | 0,358 % | 0,368 % |

Domain yang gagal pada per-query (recall LightGBM / Random Forest):

| Domain | LGBM per-query | RF per-query |
|---|--:|--:|
| `ozymandns-txt.com` | 39,6 % | 39,2 % |
| `dns2tcp-key.com` | 72,3 % | 76,4 % |
| `iodine-private.com` | 81,1 % | 80,5 % |
| `iodine-txt.com` | 89,5 % | 89,5 % |
| `iodine-null.com` | 93,1 % | 93,2 % |
| `iodine-mx.com` | 96,5 % | 77,2 % |

Pada window 15 detik, recall terendah adalah `det-a.com` (96,9 %, LightGBM) dan `dnsexfiltrator-txt.com` (97,9 %, Random Forest); domain lainnya ≥ 99,8 %.

Kesimpulannya sama dengan versi 1: window 15 detik memenuhi target pada domain baru dari `tunnel.json`, per-query tidak. Hasil pada `tunnel-gt.json` juga tidak berubah (recall 43–74 % per event), jadi keterbatasan di [TUNNEL_VS_HARD_NEGATIVE.md](TUNNEL_VS_HARD_NEGATIVE.md) §7b dan [TUNNEL_RATE_ABLATION.md](TUNNEL_RATE_ABLATION.md) tetap berlaku.

## 4. Yang tidak diubah

- **Fitur hyphen tetap tidak dipakai.** Semua domain tunnel di `tunnel.json` mengandung tanda hubung, sehingga `hyphen_count` dan `hyphen_ratio` akan mengajari model nama domain lab. Ini sifat data latih, bukan asumsi kode.
- **Fitur leksikal lain masih dihitung atas seluruh query**, termasuk nama domainnya. Pada data nyata, nama domain tunnel bebas dipilih penyerang, jadi fitur yang hanya membaca subdomain akan lebih aman. Itu mengubah definisi fitur proyek dan belum dikerjakan.

## 5. Output

Sama dengan versi 1, dengan perbedaan berikut:

| File | Isi |
|---|---|
| `unseen_domains.csv` | menggantikan `leave_one_tool_out.csv`: recall per domain yang dikeluarkan, fold, threshold, FPR hard negative |
| `benign_slds.txt` | SLD yang muncul di file benign, dipakai aturan pemilihan domain |
| `prepare_counts.json` | kini juga memuat `tunnel_slds` dan `tunnel_slds_dropped` |
| `recall_by_sld.csv` | tanpa kolom `tool` dan `tool_in_train` |
