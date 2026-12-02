# Prak_Machine-Learning

Kumpulan praktikum Mesin Pembelajaran oleh **Acaryanandana Alif Fajar**, NRP **3325600031**, S.Tr. Sains Data Terapan, Politeknik Elektronika Negeri Surabaya.

## Materi

| Folder | Notebook | Materi |
| --- | --- | --- |
| `M1_Find_S` | `Find_S.ipynb` | Find-S |
| `M2_Naive_Bayes` | `Naive_Bayes.ipynb` | Naive Bayes: HMAP, ketenagakerjaan, ikan, dan laptop |
| `M3_Probabilitas_Bersyarat` | `Probabilitas_Bersyarat.ipynb` | Probabilitas Bersyarat |
| `M4_Naive_Bayes_Bermain_Olah_Raga` | `Naive_Bayes_Bermain_Olah_Raga.ipynb` | Naive Bayes untuk Bermain Olah Raga |
| `M5_Nearest_Neighbor` | `Nearest_Neighbor.ipynb` | Nearest Neighbor |
| `M6_Decision_Tree` | `Decision_Tree.ipynb` | Decision Tree |
| `M10_Validation_Rule_dan_KNN` | `Validation_Rule_dan_KNN.ipynb` | Validation Rule dan k-NN |
| `M11_NN_Seven_Segment` | `NN_untuk_Seven_Segment.ipynb` | NN untuk Seven Segment |

Nomor M mengikuti modul pada proyek yang sudah ada. Nama materi mengikuti judul tugas. Setiap folder materi hanya berisi notebook `.ipynb` dan folder `data` jika memakai dataset eksternal. Data yang sejak awal ditulis langsung di notebook tetap berada di notebook tersebut.

## Berkas Pendukung

| Lokasi | Isi |
| --- | --- |
| `archieve/laporan/` | Laporan praktikum dengan nama sesuai materi |
| `archieve/pendukung/python/` | Versi Python dari notebook M1-M4 |
| `archieve/pendukung/jalankan_semua.py` | Menjalankan versi Python M1-M4 dan 94 pemeriksaan hasil laprak |
| `archieve/hasil_run/` | Log dan hasil pemeriksaan lokal |
| `archieve/` | Kode asli, ZIP pengumpulan, dan cadangan sebelum penataan |
| `archieve/.run/` | Konfigurasi Run yang dapat dipakai di PyCharm |

`archieve/`, `archieve/hasil_run/`, virtual environment, dan pengaturan pribadi IDE dikecualikan dari Git. Output yang sudah tersimpan di notebook tetap disertakan.

## Menjalankan Notebook

Di PyCharm, gunakan interpreter proyek `.venv/bin/python`, buka notebook sesuai materi, kemudian pilih **Run All**. Lokasi data mendukung direktori kerja pada folder materi maupun root proyek.

Untuk menyiapkan environment baru:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Notebook NN untuk Seven Segment memakai TensorFlow. Tambahkan dependensinya melalui:

```bash
python -m pip install -r pendukung/requirements_seven_segment.txt
```

Untuk menjalankan kembali pemeriksaan M1-M4:

```bash
.venv/bin/python pendukung/jalankan_semua.py
```

Konfigurasi **Jalankan Semua M1-M4** di PyCharm menjalankan perintah yang sama. Hasil tersimpan di `archieve/hasil_run/` dengan nama sesuai materi.

## Catatan Perhitungan

- M1 diambil dari notebook Find-S pada ZIP tugas pertama.
- M2 disusun ulang dari empat kasus pada laprak, menggunakan pecahan eksak tanpa smoothing.
- M3 diperbaiki mengikuti laprak: A adalah sakit paru-paru dan B adalah merokok. P(A|B) = 6/8 = 75%. Kedua sudut pandang hipertensi sudah lengkap, dengan total 40 peluang.
- M4 mempertahankan label D7 = No sesuai laprak. Prediksi awal, setelah D15, dan setelah D16 berturut-turut adalah No, No, Yes.

## Repository

[JustNandoo/Prak_Machine-Learning](https://github.com/JustNandoo/Prak_Machine-Learning)
