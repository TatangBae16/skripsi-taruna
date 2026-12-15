print("[START] Memulai aplikasi...", flush=True)

import html
import re
from dataclasses import dataclass
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import torch
from lime.lime_text import LimeTextExplainer
from transformers import AutoTokenizer, XLMRobertaForSequenceClassification

print("[IMPORT] Semua library berhasil dimuat.", flush=True)

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "Model_Hoax_XLMR_narasi_bersih_seed99"
CLASS_NAMES = ['Nonhoaks', 'Hoaks']

print("=== PEMERIKSAAN MODEL ===", flush=True)

print("Lokasi model:", MODEL_PATH, flush=True)
print("Folder tersedia:", MODEL_PATH.exists(), flush=True)

if MODEL_PATH.exists():
    print("Isi folder:", flush=True)

    for file in MODEL_PATH.iterdir():
        print("-", file.name, flush=True)

print("=========================", flush=True)


# ==========================================
# 1. KELAS PREPROCESS
# ==========================================
class Preprocess:
    """Prapemrosesan teks narasi: tujuh tahap pembersihan yang sama dengan pembuatan data latih."""

    LABEL_BEBAS = [
        r'hoaks?\s+artikel(?:\s+berjudul)?', r'hoa(?:ks|x)', r'tidak\s+benar(?:[,:]?\s+dalam\s+(?:foto|video|gambar)\s+ini)?',
        r'keliru', r'menyesatkan', r'klarifikasi', r'salah\s+konteks', r'cek\s*fakta(?:\s+masuk\s+sekolah|\s+pilkada)?',
        r'informasi\s+palsu', r'narasi(?:\s+(?:keliru|salah|hoa(?:ks|x)|menyesatkan))?'
    ]
    LABEL_AMBIGU = [
        r'sebagian\s+benar', r'belum\s+ada\s+bukti', r'belum\s+terbukti', r'salah', r'benar', r'parodi', r'satire?', r'komedi',
        r'disinformasi', r'misinformasi', r'manipulasi', r'penipuan', r'klarifikasi', r'klarifaksi', r'klariifikasi',
        r'hati-hati(?:,\s*hoa(?:ks|x))?'
    ]
    LABEL_KURUNG_TAMBAHAN = [
        r'video', r'isu', r'foto', r'policy\s+brief', r'dokumentasi', r'modul\s+ajar[^\]\)]*', r'pernyataan\s+terbuka',
        r'open\s+statement', r'cekfakta\s+pilkada'
    ]
    SAMBUNG = r'(?:\s+(?:bahwa|soal|tentang|dengan\s+klaim)\b)?'

    def __init__(self):
        label_kurung = self.LABEL_BEBAS + self.LABEL_AMBIGU + self.LABEL_KURUNG_TAMBAHAN
        self.re_punkt_awal = re.compile(r'^[\s:;,.\-–—!?"\'*]+')
        self.re_kurung = re.compile(r'^\s*[\[\(]\s*(?:' + self._alt(label_kurung) + r')\b\s*[\]\)\[]?')
        self.re_bebas = re.compile(r'^\s*(?:' + self._alt(self.LABEL_BEBAS) + r')\b' + self.SAMBUNG)
        self.re_ambigu = re.compile(r'^\s*(?:' + self._alt(self.LABEL_AMBIGU) + r')\s*(?:[:,!\]\)])')
        self.re_sufiks = re.compile(r'\s*[-–—|]\s*(?:times indonesia)\s*$')
        self.re_placeholder = re.compile(r'\bini(?:[\s,.]+(?:dan\s+)?ini)+\b')
        self.re_tahun = re.compile(r'\b(?:19|20)\d{2}\b')
        self.re_hari = re.compile(r'\b(?:senin|selasa|rabu|kamis|jumat|sabtu|minggu)\b')

    @staticmethod
    def _alt(daftar):
        return '|'.join(sorted(daftar, key=len, reverse=True))

    def hapus_label_awal(self, teks):
        while True:
            sebelum = teks
            teks = self.re_kurung.sub('', teks)
            teks = self.re_punkt_awal.sub('', teks)
            teks = self.re_bebas.sub('', teks)
            teks = self.re_ambigu.sub('', teks)
            if teks == sebelum:
                return teks.strip()

    def pipeline_pembersihan(self, teks):
        """Tahap 1 sampai 4: dekode, hapus tag, huruf kecil, hapus penanda label dan akhiran sumber."""
        if pd.isna(teks):
            return ""
        teks = html.unescape(str(teks))
        teks = teks.replace('\u200b', '').replace('\xa0', ' ')
        for rusak, benar in {'â€“': '-', 'â€”': '-', 'â€™': "'", 'â€œ': '"', 'â€\x9d': '"'}.items():
            teks = teks.replace(rusak, benar)
        teks = teks.replace('“', '"').replace('”', '"').replace('‘', "'").replace('’', "'")
        teks = re.sub(r'<.*?>', ' ', teks)
        teks = re.sub(r'inline3\s*\{.*?\}|gpt-inline3-passback', ' ', teks)
        teks = teks.lower()
        teks = self.hapus_label_awal(teks)
        teks = self.re_sufiks.sub('', teks)
        if teks.count('"') % 2 == 1:
            teks = teks.strip('"')
        teks = re.sub(r'\s+', ' ', teks).strip()
        return teks

    def bersihkan_narasi_lanjutan(self, s):
        """Tahap 5: pembersihan lanjutan."""
        s = re.sub(r'copyright\s+antara\b.*$', ' ', s)
        s = self.re_placeholder.sub(' ', s)
        s = re.sub(r'\byg\b', 'yang', s)
        s = re.sub(r'\barsip\b', ' ', s)
        s = re.sub(r'\bnarasi\b', ' ', s)
        return re.sub(r'\s+', ' ', s).strip()

    def seragamkan(self, s):
        """Tahap 6: hapus tahun, nama hari, dan tanda baca."""
        s = self.re_tahun.sub(' ', s)
        s = self.re_hari.sub(' ', s)
        s = re.sub(r'[^\w\s]', ' ', s)
        return re.sub(r'\s+', ' ', s).strip()

    def potong_kata(self, s, n_max):
        """Tahap 7: potong teks sampai n_max kata."""
        return ' '.join(s.split()[:n_max])

    def pipeline_narasi(self, teks, batas_kata=100):
        return self.potong_kata(
            self.seragamkan(self.bersihkan_narasi_lanjutan(self.pipeline_pembersihan(teks))),
            n_max=batas_kata,
        )


# ==========================================
# 2. KELAS PREDICTION
# ==========================================
class Prediction:
    """Memuat model XLM-RoBERTa beserta tokenizer dan menghitung peluang kelas."""

    def __init__(self, model_path):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = XLMRobertaForSequenceClassification.from_pretrained(model_path)
        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def predict_logits(self, texts, batch_size=16):
        """Logit [Nonhoaks, Hoaks]. Dihitung per kelompok kecil supaya memori GPU tidak penuh saat LIME mengirim ratusan teks."""
        batch = [t if t.strip() else 'kosong' for t in texts]
        hasil = []
        for mulai in range(0, len(batch), batch_size):
            enc = self.tokenizer(batch[mulai:mulai + batch_size], padding=True, truncation=True,
                                 max_length=256, return_tensors='pt').to(self.device)
            hasil.append(self.model(**enc).logits.float().cpu())
        return torch.cat(hasil).numpy()

    def predict_proba(self, texts):
        return torch.softmax(torch.from_numpy(self.predict_logits(texts)), dim=-1).numpy()

    def margin(self, teks):
        """Selisih logit Hoaks dan Nonhoaks (skala log-odds) untuk satu teks."""
        z = self.predict_logits([teks])[0]
        return float(z[1] - z[0])


@st.cache_resource
def muat_prediction():
    try:
        print("[MODEL] Mulai memuat model...", flush=True)
        prediction = Prediction(MODEL_PATH)
        print(f"[MODEL] Berhasil dimuat di {prediction.device}.", flush=True)
        return prediction
    except Exception as e:
        print(f"[MODEL] GAGAL memuat model: {e}", flush=True)
        st.error(f"Gagal memuat model. Error: {e}")
        return None


# ==========================================
# 3. KELAS LIMEEXPLAINER
# ==========================================
class LimeExplainer:
    """Membungkus LimeTextExplainer untuk menghitung bobot kata terhadap kelas Hoaks."""

    def __init__(self, prediction):
        self.prediction = prediction

    def jelaskan(self, teks_bersih, num_features, num_samples):
        explainer = LimeTextExplainer(class_names=CLASS_NAMES, split_expression=r'\s+', bow=True, random_state=42)
        explanation = explainer.explain_instance(
            teks_bersih, self.prediction.predict_proba, num_features=num_features, num_samples=num_samples, labels=(1,)
        )
        return explanation.as_list(label=1)


# ==========================================
# 4. KELAS FAITHFULNESSTEST
# ==========================================
@dataclass
class HasilFaithfulness:
    top_k_kata: set
    acak_k_kata: set
    turun_top: float
    turun_acak: float
    efek: float
    berbalik: bool
    kategori: str  # 'belum_terbukti', 'kurang', atau 'faithful'


class FaithfulnessTest:
    """Uji kesetiaan: membandingkan penurunan peluang saat kata LIME teratas dan kata acak dihapus."""

    def __init__(self, prediction):
        self.prediction = prediction

    def jalankan(self, teks_bersih, pasangan_kata_bobot, kelas_prediksi, probs, k):
        arah = 1 if kelas_prediksi == 'Hoaks' else -1

        df = pd.DataFrame(pasangan_kata_bobot, columns=['Kata', 'Bobot'])
        df['S'] = df['Bobot'] * arah
        top_k_kata = set(df.sort_values('S', ascending=False).head(k)['Kata'].tolist())

        kata_teks = teks_bersih.split()
        rng = np.random.default_rng(42)
        # kata acak diambil dari kata unik di luar kata LIME teratas (urutan kemunculan dijaga agar hasil tetap);
        # bila kata lain kurang dari k (teks sangat pendek), seluruh kata unik teks dipakai
        kolam = [w for w in dict.fromkeys(kata_teks) if w not in top_k_kata]
        if len(kolam) < k:
            kolam = list(dict.fromkeys(kata_teks))
        acak_k_kata = set(rng.choice(kolam, size=min(k, len(kolam)), replace=False))

        teks_tanpa_top = ' '.join(w for w in kata_teks if w not in top_k_kata)
        teks_tanpa_acak = ' '.join(w for w in kata_teks if w not in acak_k_kata)

        idx_pred = probs.argmax()
        p_asli = probs[idx_pred]
        p_tanpa_top = self.prediction.predict_proba([teks_tanpa_top])[0][idx_pred]
        p_tanpa_acak = self.prediction.predict_proba([teks_tanpa_acak])[0][idx_pred]

        # ukuran efek: seberapa jauh margin log-odds searah prediksi bergeser (bukan hanya mana yang lebih besar)
        m_asli = arah * self.prediction.margin(teks_bersih)
        m_top = arah * self.prediction.margin(teks_tanpa_top)
        efek = (m_asli - m_top) / m_asli if m_asli > 0 else 0.0  # bagian margin yang hilang
        berbalik = m_top < 0

        turun_top = (p_asli - p_tanpa_top) * 100
        turun_acak = (p_asli - p_tanpa_acak) * 100

        if turun_top <= turun_acak:
            kategori = 'belum_terbukti'
        elif efek < 0.10:
            kategori = 'kurang'
        else:
            kategori = 'faithful'

        return HasilFaithfulness(top_k_kata, acak_k_kata, turun_top, turun_acak, efek, berbalik, kategori)


# ==========================================
# 5. KELAS GUI
# ==========================================
class GUI:
    """Antarmuka Streamlit: menyusun halaman, membaca masukan pengguna, dan menampilkan hasil."""

    # Tema warna kustom (Navy & Cream)
    COLOR_NAVY = "#1B3A57"
    COLOR_CREAM = "#A8441F"
    COLOR_FAKTA = "#264653"  # Biru gelap kehijauan (Sisi Fakta)
    COLOR_HOAX = "#A8441F"   # Oranye Bata / Terracotta (Sisi Hoaks)

    CSS = """
<style>
    /* Mengubah font default */
    html, body, [class*="css"] {
        font-family: 'Inter', 'Segoe UI', sans-serif;
    }

    /* Styling Disclaimer */
    .disclaimer-box {
        background-color: #F2B8B5;
        padding: 15px;
        border-radius: 8px;
        border-left: 5px solid #1B3A57;
        margin-bottom: 20px;
        color: #333333;
    }

    .device-info {
        background-color: #4C4541;
        color: #FFFFFF;
        padding: 0.75rem 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
    }

    /* Styling Metrik (Penurunan Probabilitas) */
    [data-testid="stMetricValue"] {
        font-size: 2.2rem !important;
        color: #1B3A57 !important;
        font-weight: 700 !important;
    }
    [data-testid="stMetricDelta"] {
        font-size: 1.1rem !important;
    }
</style>
"""

    DISCLAIMER = """
<div class="disclaimer-box">
    <strong>⚠️ DISCLAIMER:</strong> Sistem ini dirancang sebagai pengklasifikasi <strong>pola gaya bahasa dan linguistik</strong> dari dataset,
    bukan sistem pemeriksa fakta otomatis (<i>Automated Fact-Checking</i>) berbasis bukti eksternal di dunia nyata.
    Hasil prediksi didasarkan murni pada kecenderungan teks mengikuti karakteristik penulisan narasi hoaks atau artikel berita arus utama.
</div>
"""

    PANDUAN = """
        **1. Probabilitas Model:** Persentase keyakinan model terhadap kelas tersebut.\n
        **2. Bobot LIME:** Semakin besar nilai positif, semakin kuat kata tersebut mendorong ke arah Hoaks. Nilai negatif mendorong ke Nonhoaks.\n
        **3. Uji Kesetiaan (Faithfulness):** Jika penurunan probabilitas saat menghapus kata LIME lebih besar daripada menghapus kata acak, maka penjelasan LIME dianggap valid (setia pada logika model).
        """

    def __init__(self, preprocess, prediction, lime, faithfulness):
        self.preprocess = preprocess
        self.prediction = prediction
        self.lime = lime
        self.faithfulness = faithfulness

    # ---------- Halaman dan konfigurasi ----------
    @staticmethod
    def siapkan_halaman():
        st.set_page_config(page_title="XAI Hoaks Indonesia", page_icon="📰", layout="wide")
        st.markdown(GUI.CSS, unsafe_allow_html=True)
        st.title("Klasifikasi Berita Hoaks Berbahasa Indonesia dengan Explainable AI LIME")
        st.markdown(GUI.DISCLAIMER, unsafe_allow_html=True)

    def sidebar(self):
        device = self.prediction.device if self.prediction is not None else None
        with st.sidebar:
            st.header("⚙️ Konfigurasi Sistem")
            batas_kata = st.slider("Batas Kata Narasi (Pemotongan)", min_value=50, max_value=300, value=100, step=50,
                                   help="Teks yang terlalu panjang akan dipotong sampai batas ini sesuai Data Latih model.")
            num_samples = st.slider("Jumlah Sampel LIME (Stabilitas)", min_value=100, max_value=2000, value=500, step=100,
                                    help="Eksperimen stabilitas (Bab 4). Semakin besar, hasil semakin konsisten.")
            num_features = st.slider("Batas Fitur Kata Disorot", min_value=3, max_value=30, value=10)
            st.markdown(
                f'<div class="device-info">💻 <strong>Device:</strong> {str(device).upper()}</div>',
                unsafe_allow_html=True,
            )
            st.markdown("---")
            with st.expander("ℹ️ Cara Membaca Hasil"):
                st.write(self.PANDUAN)
        return batas_kata, num_samples, num_features

    @staticmethod
    def siapkan_state():
        if 'prediksi_selesai' not in st.session_state:
            st.session_state.prediksi_selesai = False
            st.session_state.teks_asli = ""
            st.session_state.teks_bersih = ""
            st.session_state.predicted_class = ""
            st.session_state.probs = None

    # ---------- Tahap 1: prediksi ----------
    def tahap_prediksi(self, user_input, batas_kata):
        if user_input.strip() == "":
            st.warning("Silakan masukkan teks narasi berita terlebih dahulu!")
        elif self.prediction is None:
            st.error("Model belum dimuat.")
        else:
            teks_bersih = self.preprocess.pipeline_narasi(user_input, batas_kata)

            if not teks_bersih.strip():
                st.error("⚠️ Teks menjadi kosong setelah pembersihan simbol/huruf. Masukkan teks yang valid.")
                st.session_state.prediksi_selesai = False
            else:
                probs = self.prediction.predict_proba([teks_bersih])[0]
                predicted_class = CLASS_NAMES[probs.argmax()]

                st.session_state.prediksi_selesai = True
                st.session_state.teks_asli = user_input
                st.session_state.teks_bersih = teks_bersih
                st.session_state.predicted_class = predicted_class
                st.session_state.probs = probs

    def tampil_hasil_prediksi(self):
        st.markdown("---")
        colA, colB = st.columns([1, 1])

        with colA:
            st.subheader("📋 Hasil Prediksi Model")
            conf_persen = st.session_state.probs[st.session_state.probs.argmax()] * 100
            if st.session_state.predicted_class == 'Hoaks':
                st.markdown(f"<h3 style='color: {self.COLOR_HOAX};'>⚠️ TERDETEKSI HOAKS</h3>", unsafe_allow_html=True)
                st.write(f"Keyakinan Model: **{conf_persen:.2f}%**")
            else:
                st.markdown(f"<h3 style='color: {self.COLOR_FAKTA};'>✅ TERDETEKSI NON-HOAKS</h3>", unsafe_allow_html=True)
                st.write(f"Keyakinan Model: **{conf_persen:.2f}%**")

            with st.expander("Lihat Perbandingan Teks (Prapemrosesan)"):
                st.write("**Asli:**", st.session_state.teks_asli)
                st.write("**Masukan Model:**", st.session_state.teks_bersih)

        with colB:
            st.subheader("📊 Metrik Probabilitas")
            prob_df = pd.DataFrame({
                'Kelas': ['Nonhoaks', 'Hoaks'],
                'Probabilitas (%)': [st.session_state.probs[0] * 100, st.session_state.probs[1] * 100]
            })
            chart = alt.Chart(prob_df).mark_bar().encode(
                y=alt.Y('Kelas', sort=['Nonhoaks', 'Hoaks'], title=None),
                x=alt.X('Probabilitas (%)', scale=alt.Scale(domain=[0, 100])),
                color=alt.Color('Kelas', scale=alt.Scale(domain=['Nonhoaks', 'Hoaks'], range=[self.COLOR_FAKTA, self.COLOR_HOAX]), legend=None),
                tooltip=['Kelas', 'Probabilitas (%)']
            ).properties(height=180)
            st.altair_chart(chart, use_container_width=True)

    # ---------- Tahap 2: LIME ----------
    def tahap_lime(self, num_samples, num_features):
        st.markdown("---")
        st.subheader("💡 Transparansi Keputusan (Explainable AI)")
        st.info("Klik tombol di bawah untuk membongkar fitur kata mana yang menyebabkan model mengambil keputusan di atas.")

        if st.button("🚀 Eksekusi LIME & Uji Faithfulness", type="primary"):
            with st.spinner(f"Menjalankan {num_samples} permutasi LIME..."):
                teks_bersih = st.session_state.teks_bersih
                jumlah_kata = len(teks_bersih.split())
                actual_num_features = min(num_features, jumlah_kata)

                pasangan_kata_bobot = self.lime.jelaskan(teks_bersih, actual_num_features, num_samples)

                df_lime = pd.DataFrame(pasangan_kata_bobot, columns=['Kata', 'Bobot (Sisi Hoaks)'])
                df_lime['Pengaruh'] = np.where(df_lime['Bobot (Sisi Hoaks)'] > 0, 'Mendorong ke Hoaks', 'Mendorong ke Nonhoaks')

                self.tampil_penjelasan(df_lime)
                self.tahap_faithfulness(teks_bersih, pasangan_kata_bobot, actual_num_features)

    @staticmethod
    def format_bobot_dinamis(val):
        # Presisi desimal dinamis untuk angka bobot yang sangat kecil
        if abs(val) < 0.0001 and val != 0:
            return f"{val:.7f}"
        else:
            return f"{val:.4f}"

    def tampil_penjelasan(self, df_lime):
        col_L1, col_L2 = st.columns([3, 2])
        with col_L1:
            st.write("**Diagram Pengaruh Kata (LIME)**")
            chart_lime = alt.Chart(df_lime).mark_bar().encode(
                x=alt.X('Bobot (Sisi Hoaks):Q', title='Bobot Peluang'),
                y=alt.Y('Kata:N', sort=alt.EncodingSortField(field="Bobot (Sisi Hoaks)", order="descending"), title=None),
                color=alt.Color('Pengaruh:N', scale=alt.Scale(domain=['Mendorong ke Hoaks', 'Mendorong ke Nonhoaks'], range=[self.COLOR_CREAM, self.COLOR_NAVY]))
            ).properties(height=450)
            st.altair_chart(chart_lime, use_container_width=True)

        with col_L2:
            st.write("**Tabel Detail Bobot LIME**")
            st.dataframe(df_lime.style.format({'Bobot (Sisi Hoaks)': self.format_bobot_dinamis}), use_container_width=True, hide_index=True)

            st.write("**Kesimpulan Alasan Model:**")
            top_hoax = df_lime[df_lime['Bobot (Sisi Hoaks)'] > 0].sort_values(by='Bobot (Sisi Hoaks)', ascending=False)
            top_fakta = df_lime[df_lime['Bobot (Sisi Hoaks)'] < 0].sort_values(by='Bobot (Sisi Hoaks)')

            if st.session_state.predicted_class == 'Hoaks':
                if not top_hoax.empty:
                    st.caption(f"Pada teks ini, kata yang paling mendorong model ke **Hoaks** adalah: `{', '.join(top_hoax['Kata'].head(3).tolist())}`. Ini menjelaskan keputusan model pada teks ini, bukan bukti bahwa kata-kata itu khas hoaks di seluruh dataset.")
                else:
                    st.caption("Model memprediksi Hoaks berdasarkan kombinasi kata, tanpa satu kata pun yang dominan.")
            else:
                if not top_fakta.empty:
                    st.caption(f"Pada teks ini, kata yang paling mendorong model ke **Nonhoaks** adalah: `{', '.join(top_fakta['Kata'].head(3).tolist())}`. Ini menjelaskan keputusan model pada teks ini, bukan bukti bahwa kata-kata itu khas berita arus utama di seluruh dataset.")
                else:
                    st.caption("Model memprediksi Nonhoaks berdasarkan kombinasi kata, tanpa satu kata pun yang dominan.")

    # ---------- Tahap 3: uji kesetiaan ----------
    @staticmethod
    def bersihkan_list_kata(list_kata):
        # Mengubah set {'satu', 'dua'} menjadi string rapi: "satu, dua"
        return ", ".join(list_kata).replace("np.str_('", "").replace("')", "")

    def tahap_faithfulness(self, teks_bersih, pasangan_kata_bobot, actual_num_features):
        st.markdown("---")
        st.subheader("🧪 Uji Kesetiaan (Faithfulness) Model terhadap Penjelasan LIME")
        st.write("Mengukur penurunan keyakinan model ketika kata teratas LIME dihapus, dibandingkan dengan menghapus kata acak.")

        hasil = self.faithfulness.jalankan(
            teks_bersih, pasangan_kata_bobot, st.session_state.predicted_class,
            st.session_state.probs, k=min(3, actual_num_features),
        )
        turun_top, turun_acak = hasil.turun_top, hasil.turun_acak

        # Format agar desimal yang sangat kecil tidak menjadi 0.00%
        str_turun_top = f"{turun_top:.6f}%" if abs(turun_top) < 0.01 and turun_top != 0 else f"{turun_top:.2f}%"
        str_turun_acak = f"{turun_acak:.6f}%" if abs(turun_acak) < 0.01 and turun_acak != 0 else f"{turun_acak:.2f}%"

        colU1, colU2 = st.columns(2)
        with colU1:
            st.metric(label=f"Hapus Kata LIME: {self.bersihkan_list_kata(hasil.top_k_kata)}",
                      value=str_turun_top,
                      delta=f"-{str_turun_top}" if turun_top > 0 else f"+{abs(turun_top):.2f}%",
                      delta_color="inverse")
        with colU2:
            st.metric(label=f"Hapus Kata Acak: {self.bersihkan_list_kata(hasil.acak_k_kata)}",
                      value=str_turun_acak,
                      delta=f"-{str_turun_acak}" if turun_acak > 0 else f"+{abs(turun_acak):.2f}%",
                      delta_color="inverse")

        if hasil.kategori == 'belum_terbukti':
            st.warning("⚠️ **Belum Terbukti Faithful!** Pada teks ini, menghapus kata pilihan LIME tidak menurunkan probabilitas lebih besar daripada kata acak.")
        elif hasil.kategori == 'kurang':
            st.info(f"ℹ️ **Kurang Faithful! (Lebih berpengaruh daripada kata acak, tetapi efeknya kecil.)** Keyakinan Model (Skala log-odds) hanya turun {max(hasil.efek, 0) * 100:.1f}% dan prediksi tidak berubah, jadi kata-kata ini belum cukup menjelaskan keyakinan model.")
        else:
            dampak = "sampai prediksi berbalik kelas" if hasil.berbalik else f"dan Keyakinan Model (Skala log-odds) turun {hasil.efek * 100:.0f}%"
            st.success(f"✔️ **Faithful! (Didukung uji hapus kata.)** Menghapus kata pilihan LIME menurunkan probabilitas lebih besar daripada kata acak, {dampak}. Ini hasil satu teks dengan satu undian kata acak, belum bisa digeneralisasi.")

    # ---------- Alur utama halaman ----------
    def jalankan(self):
        batas_kata, num_samples, num_features = self.sidebar()
        self.siapkan_state()

        user_input = st.text_area("Masukkan Narasi Berita:", height=150, placeholder="Ketik atau tempel teks narasi berita di sini...")

        if st.button("🔍 Analisis Prediksi", type="primary", use_container_width=True):
            self.tahap_prediksi(user_input, batas_kata)

        if st.session_state.prediksi_selesai:
            self.tampil_hasil_prediksi()
            self.tahap_lime(num_samples, num_features)


# ==========================================
# 6. TITIK MASUK
# ==========================================
def main():
    print("[MAIN] Memulai main()", flush=True)

    GUI.siapkan_halaman()
    print("[GUI] Halaman berhasil disiapkan.", flush=True)

    prediction = muat_prediction()

    gui = GUI(
        Preprocess(),
        prediction,
        LimeExplainer(prediction),
        FaithfulnessTest(prediction)
    )

    print("[GUI] Menjalankan antarmuka...", flush=True)
    gui.jalankan()


if __name__ == "__main__":
    main()