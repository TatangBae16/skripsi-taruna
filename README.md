# Klasifikasi Berita Hoaks Berbahasa Indonesia dengan XLM-RoBERTa dan LIME

Aplikasi web untuk mengklasifikasikan narasi berita berbahasa Indonesia menjadi **hoaks** atau **nonhoaks**, lengkap dengan penjelasan prediksi menggunakan **LIME** (_Local Interpretable Model-agnostic Explanations_). Aplikasi ini merupakan luaran skripsi "Implementasi XAI (LIME) untuk Transparansi Klasifikasi Berita Hoax Berbahasa Indonesia Berbasis XLM-RoBERTa", S1 Teknik Informatika, Universitas Sriwijaya.

![Tampilan aplikasi](docs/tampilan.png)

## Fitur

- **Prediksi**: kelas dan peluang hoaks/nonhoaks dari model XLM-RoBERTa-base hasil _fine-tuning_.
- **Penjelasan LIME**: bobot tiap kata terhadap prediksi, ditampilkan sebagai grafik batang dan tabel. Bobot positif mendorong prediksi ke hoaks, bobot negatif ke nonhoaks.
- **Uji kesetiaan (_faithfulness_)**: membandingkan penurunan peluang saat kata teratas LIME dihapus dengan penurunan saat kata acak dihapus.
- **Konfigurasi di bilah samping**: batas kata narasi, jumlah sampel LIME, dan jumlah kata yang disorot.

## Cara kerja

1. Teks dibersihkan melalui tujuh tahap prapemrosesan yang sama dengan pembuatan data latih, lalu dipotong sampai batas kata yang dipilih.
2. XLM-RoBERTa menghitung peluang kelas dengan panjang maksimum 256 _token_.
3. LIME (`LimeTextExplainer`, representasi _bag of words_, `random_state=42`) mengganggu teks dan menaksir bobot setiap kata untuk kelas hoaks.
4. Uji kesetiaan menghapus tiga kata teratas LIME (atau kurang jika fitur lebih sedikit), lalu membandingkan penurunan peluangnya dengan penghapusan kata acak dalam jumlah yang sama.

## Model dan hasil

Model yang dipakai adalah XLM-RoBERTa-base skenario narasi dengan _seed_ 99, yaitu _seed_ terbaik berdasarkan data validasi. Pelatihan memakai _learning rate_ 1e-5, _batch size_ efektif 32, maksimum tiga _epoch_, _optimizer_ AdamW, dan _early stopping_.

| Pengujian                                                                 | Hasil                                                                                 |
| ------------------------------------------------------------------------- | ------------------------------------------------------------------------------------- |
| Data uji internal, _seed_ 99                                              | _accuracy_ 98,16%; _precision_ 98,52%; _recall_ 97,79%; _F1-score_ 98,15%; AUC 0,9985 |
| Data uji internal, rata-rata lima _seed_                                  | _accuracy_ 98,03 ± 0,45%                                                              |
| Data eksternal, kedua kelas dari sumber berbeda (rata-rata lima _seed_)   | _accuracy_ 97,22% dan 98,81% pada dua data uji                                        |
| Data eksternal, kedua kelas dari sumber yang sama (rata-rata lima _seed_) | _accuracy_ 68,36%                                                                     |

## Catatan penggunaan

- Aplikasi ini bukan pemeriksa fakta. Prediksi tidak dibandingkan dengan bukti eksternal, dan peluang yang ditampilkan berasal dari pola teks pada data latih.
- _Accuracy_ yang tinggi pada data internal tidak berlaku untuk semua sumber. Pada data eksternal yang kedua kelasnya berasal dari sumber yang sama, _accuracy_ turun menjadi 68,36%.
- Penjelasan LIME untuk satu teks tidak stabil. Kesamaan lima kata teratas antara dua pengulangan hanya 0,285 dari nilai maksimum 1 pada 500 sampel, sehingga hasil LIME dibaca sebagai pola dari banyak teks, bukan sebagai alasan prediksi satu teks.
- Uji kesetiaan di aplikasi memakai satu teks dan satu undian kata acak, sehingga hasilnya tidak dapat digeneralisasi.

## Instalasi

Prasyarat: Python 3.10 atau lebih baru.

```bash
git clone https://github.com/TatangBae16/skripsi-taruna.git
cd NAMA-REPO
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Bobot model tidak disertakan di repositori karena ukurannya besar. Unduh dari [LINK_MODEL(https://drive.google.com/file/d/1kks-0j9kLkUwbplLnv45YdaJiny7lBRY/view?usp=sharing)] berikut, lalu letakkan isinya di folder `Model_Hoax_XLMR_narasi_bersih_seed99/` sejajar dengan `app.py`.

## Menjalankan

```bash
streamlit run app.py
```

Aplikasi terbuka di browser. Perangkat yang dipakai (CPU atau GPU) ditampilkan di bilah samping.

| Pengaturan               | Rentang          | Bawaan |
| ------------------------ | ---------------- | ------ |
| Batas kata narasi        | 50 sampai 300    | 100    |
| Jumlah sampel LIME       | 100 sampai 2.000 | 500    |
| Jumlah kata yang disorot | 3 sampai 30      | 10     |

Semakin besar jumlah sampel LIME, semakin lama proses penjelasan berjalan.

## Struktur repositori

```
.
├── app.py
├── requirements.txt
├── README.md
├── docs/tampilan.png
└── Model_Hoax_XLMR_narasi_bersih_seed99/   (diunduh terpisah)
```

## Data

Data latih dan uji tidak disertakan. Sumber data:

- Data utama: [Deteksi Berita Hoaks Indo - Dataset](https://www.kaggle.com/datasets/mochamadabdulazis/deteksi-berita-hoaks-indo-dataset)
- Data eksternal: [Indonesian Fact and Hoax Political News](https://www.kaggle.com/datasets/linkgish/indonesian-fact-and-hoax-political-news), [Indonesian Hoax News Dataset](https://www.kaggle.com/datasets/ireddragonicy/indonesian-hoax-news-dataset), dan [Indonesian News Article from Kompas.com](https://www.kaggle.com/datasets/yogaarifin/indonesian-news-article-from-kompas-com)

## Teknologi

Streamlit, PyTorch, Hugging Face Transformers, LIME, dan Altair.

## Penulis

Taruna Rajasa Iryawan, 09021282328071. Program Studi Teknik Informatika, Universitas Sriwijaya, 2026.
