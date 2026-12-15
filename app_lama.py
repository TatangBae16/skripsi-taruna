import streamlit as st
import torch
import numpy as np
import pandas as pd
import re
import html
import time
from transformers import AutoTokenizer, XLMRobertaForSequenceClassification
from lime.lime_text import LimeTextExplainer
import streamlit.components.v1 as components
import altair as alt

# ==========================================
# 1. KONFIGURASI TAMPILAN
# ==========================================
st.set_page_config(page_title="XAI Hoaks Indonesia", page_icon="📰", layout="wide")

# Konfigurasi Tema Warna Kustom (Navy & Cream)
COLOR_NAVY = "#1B3A57"  # Biru Dongker / Navy
COLOR_CREAM = "#A8441F" # Cream / Coklat Muda / Sand
COLOR_FAKTA = "#264653" # Biru gelap kehijauan (Sisi Fakta)
COLOR_HOAX = "#A8441F"  # Oranye Bata / Terracotta (Sisi Hoaks)

# Custom CSS untuk memperindah font dan metrik
st.markdown("""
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
""", unsafe_allow_html=True)

st.title("Klasifikasi Berita Hoaks Berbahasa Indonesia dengan Explainable AI LIME")
st.markdown(f"""
<div class="disclaimer-box">
    <strong>⚠️ DISCLAIMER:</strong> Sistem ini dirancang sebagai pengklasifikasi <strong>pola gaya bahasa dan linguistik</strong> dari dataset, 
    bukan sistem pemeriksa fakta otomatis (<i>Automated Fact-Checking</i>) berbasis bukti eksternal di dunia nyata. 
    Hasil prediksi didasarkan murni pada kecenderungan teks mengikuti karakteristik penulisan narasi hoaks atau artikel berita arus utama.
</div>
""", unsafe_allow_html=True)

# ==========================================
# 2. FUNGSI PRE-PROCESSING 
# ==========================================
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
LABEL_KURUNG = LABEL_BEBAS + LABEL_AMBIGU + [
    r'video', r'isu', r'foto', r'policy\s+brief', r'dokumentasi', r'modul\s+ajar[^\]\)]*', r'pernyataan\s+terbuka', 
    r'open\s+statement', r'cekfakta\s+pilkada'
]

def _alt(daftar):  
    return '|'.join(sorted(daftar, key=len, reverse=True))

SAMBUNG = r'(?:\s+(?:bahwa|soal|tentang|dengan\s+klaim)\b)?'
RE_PUNKT_AWAL = re.compile(r'^[\s:;,.\-–—!?"\'*]+')
RE_KURUNG = re.compile(r'^\s*[\[\(]\s*(?:' + _alt(LABEL_KURUNG) + r')\b\s*[\]\)\[]?')
RE_BEBAS  = re.compile(r'^\s*(?:' + _alt(LABEL_BEBAS) + r')\b' + SAMBUNG)
RE_AMBIGU = re.compile(r'^\s*(?:' + _alt(LABEL_AMBIGU) + r')\s*(?:[:,!\]\)])')
RE_SUFIKS = re.compile(r'\s*[-–—|]\s*(?:times indonesia)\s*$')

def hapus_label_awal(teks):
    while True:                       
        sebelum = teks
        teks = RE_KURUNG.sub('', teks)
        teks = RE_PUNKT_AWAL.sub('', teks)
        teks = RE_BEBAS.sub('', teks)
        teks = RE_AMBIGU.sub('', teks)
        if teks == sebelum:
            return teks.strip()

def pipeline_pembersihan(teks):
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
    teks = hapus_label_awal(teks)     
    teks = RE_SUFIKS.sub('', teks)    
    if teks.count('"') % 2 == 1:      
        teks = teks.strip('"')
    teks = re.sub(r'\s+', ' ', teks).strip()
    return teks

RE_PLACEHOLDER = re.compile(r'\bini(?:[\s,.]+(?:dan\s+)?ini)+\b')
def bersihkan_narasi_lanjutan(s):
    s = re.sub(r'copyright\s+antara\b.*$', ' ', s)    
    s = RE_PLACEHOLDER.sub(' ', s)
    s = re.sub(r'\byg\b', 'yang', s)
    s = re.sub(r'\barsip\b', ' ', s)
    s = re.sub(r'\bnarasi\b', ' ', s)
    return re.sub(r'\s+', ' ', s).strip()

RE_TAHUN = re.compile(r'\b(?:19|20)\d{2}\b')
RE_HARI  = re.compile(r'\b(?:senin|selasa|rabu|kamis|jumat|sabtu|minggu)\b')
def seragamkan(s):
    s = RE_TAHUN.sub(' ', s)
    s = RE_HARI.sub(' ', s)
    s = re.sub(r'[^\w\s]', ' ', s) 
    return re.sub(r'\s+', ' ', s).strip()

def potong_kata(s, n_max):
    return ' '.join(s.split()[:n_max])

def pipeline_narasi(teks, batas_kata=100):
    return potong_kata(seragamkan(bersihkan_narasi_lanjutan(pipeline_pembersihan(teks))), n_max=batas_kata)

# ==========================================
# 3. LOAD MODEL & TOKENIZER
# ==========================================
@st.cache_resource
def load_model_and_tokenizer():
    MODEL_PATH = "./Model_Hoax_XLMR_narasi_bersih" 
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
        model = XLMRobertaForSequenceClassification.from_pretrained(MODEL_PATH)
        model.to(device)
        model.eval()
        return model, tokenizer, device
    except Exception as e:
        st.error(f"Gagal memuat model. Error: {e}")
        return None, None, None

model, tokenizer, device = load_model_and_tokenizer()
class_names = ['Nonhoaks', 'Hoaks']

@torch.no_grad()
def predict_logits(texts, batch_size=16):
    """Logit [Nonhoaks, Hoaks]. Dihitung per kelompok kecil supaya memori GPU tidak penuh saat LIME mengirim ratusan teks."""
    batch = [t if t.strip() else 'kosong' for t in texts]
    hasil = []
    for mulai in range(0, len(batch), batch_size):
        enc = tokenizer(batch[mulai:mulai + batch_size], padding=True, truncation=True, max_length=256, return_tensors='pt').to(device)
        hasil.append(model(**enc).logits.float().cpu())
    return torch.cat(hasil).numpy()

def predict_proba(texts):
    return torch.softmax(torch.from_numpy(predict_logits(texts)), dim=-1).numpy()

# Format presisi desimal dinamis untuk angka bobot yang sangat kecil
def format_bobot_dinamis(val):
    if abs(val) < 0.0001 and val != 0:
        return f"{val:.7f}" # Jika angka sangat kecil, tampilkan 7 desimal
    else:
        return f"{val:.4f}"

# Fungsi pembersih string representation numpy untuk judul metrik
def bersihkan_list_kata(list_kata):
    # Mengubah set {'satu', 'dua'} menjadi string rapi: "satu, dua"
    return ", ".join(list_kata).replace("np.str_('", "").replace("')", "")

# ==========================================
# 4. SIDEBAR & INPUT
# ==========================================
with st.sidebar:
    st.header("⚙️ Konfigurasi Sistem")
    batas_kata = st.slider("Batas Kata Narasi (Pemotongan)", min_value=50, max_value=300, value=100, step=50,
                           help="Teks yang terlalu panjang akan dipotong sampai batas ini sesuai Data Latih model.")
    num_samples = st.slider("Jumlah Sampel LIME (Stabilitas)", min_value=100, max_value=2000, value=500, step=100, 
                            help="Semakin besar, penjelasan cenderung lebih konsisten, tetapi waktu komputasi bertambah.")
    num_features = st.slider("Batas Fitur Kata Disorot", min_value=3, max_value=30, value=10)
    st.markdown(
        f'<div class="device-info">💻 <strong>Device:</strong> {str(device).upper()}</div>',
        unsafe_allow_html=True,
    )
    st.markdown("---")
    with st.expander("ℹ️ Cara Membaca Hasil"):
        st.write("""
        **1. Probabilitas Model:** Persentase keyakinan model terhadap kelas tersebut.\n
        **2. Bobot LIME:** Semakin besar nilai positif, semakin kuat kata tersebut mendorong ke arah Hoaks. Nilai negatif mendorong ke Nonhoaks.\n
        **3. Uji Kesetiaan (Faithfulness):** Tiga kata teratas LIME dihapus lalu dibandingkan dengan tiga kata acak. Jika kata LIME menurunkan probabilitas lebih besar, penjelasan didukung untuk teks ini. Ini bukti per teks, bukan bukti umum.
        """)

# State Session
if 'prediksi_selesai' not in st.session_state:
    st.session_state.prediksi_selesai = False
    st.session_state.teks_asli = ""
    st.session_state.teks_bersih = ""
    st.session_state.predicted_class = ""
    st.session_state.probs = None

user_input = st.text_area("Masukkan Narasi Berita:", height=150, placeholder="Ketik atau tempel teks narasi berita di sini...")

# TAHAP 1: PREDIKSI KLASIFIKASI
if st.button("🔍 Analisis Prediksi", type="primary", use_container_width=True):
    if user_input.strip() == "":
        st.warning("Silakan masukkan teks narasi berita terlebih dahulu!")
    elif model is None:
        st.error("Model belum dimuat.")
    else:
        start_time = time.time()
        teks_bersih = pipeline_narasi(user_input, batas_kata)
        
        if not teks_bersih.strip():
            st.error("⚠️ Teks menjadi kosong setelah pembersihan simbol/huruf. Masukkan teks yang valid.")
            st.session_state.prediksi_selesai = False
        else:
            probs = predict_proba([teks_bersih])[0]
            predicted_class_idx = probs.argmax()
            predicted_class = class_names[predicted_class_idx]
            
            st.session_state.prediksi_selesai = True
            st.session_state.teks_asli = user_input
            st.session_state.teks_bersih = teks_bersih
            st.session_state.predicted_class = predicted_class
            st.session_state.probs = probs
            st.session_state.waktu_prediksi = time.time() - start_time

# TAMPILKAN HASIL PREDIKSI
if st.session_state.prediksi_selesai:
    st.markdown("---")
    colA, colB = st.columns([1, 1])
    
    with colA:
        st.subheader("📋 Hasil Prediksi Model")
        conf_persen = st.session_state.probs[st.session_state.probs.argmax()] * 100
        if st.session_state.predicted_class == 'Hoaks':
            st.markdown(f"<h3 style='color: {COLOR_HOAX};'>⚠️ TERDETEKSI HOAKS</h3>", unsafe_allow_html=True)
            st.write(f"Keyakinan Model: **{conf_persen:.2f}%**")
        else:
            st.markdown(f"<h3 style='color: {COLOR_FAKTA};'>✅ TERDETEKSI NON-HOAKS</h3>", unsafe_allow_html=True)
            st.write(f"Keyakinan Model: **{conf_persen:.2f}%**")
            
        with st.expander("Lihat Perbandingan Teks (Prapemrosesan)"):
            st.write("**Asli:**", st.session_state.teks_asli)
            st.write("**Masukan Model:**", st.session_state.teks_bersih)

    with colB:
        st.subheader("📊 Metrik Probabilitas")
        prob_df = pd.DataFrame({
            'Kelas': ['Nonhoaks', 'Hoaks'],
            'Probabilitas (%)': [st.session_state.probs[0]*100, st.session_state.probs[1]*100]
        })
        chart = alt.Chart(prob_df).mark_bar().encode(
            y=alt.Y('Kelas', sort=['Nonhoaks', 'Hoaks'], title=None),
            x=alt.X('Probabilitas (%)', scale=alt.Scale(domain=[0, 100])),
            color=alt.Color('Kelas', scale=alt.Scale(domain=['Nonhoaks', 'Hoaks'], range=[COLOR_FAKTA, COLOR_HOAX]), legend=None),
            tooltip=['Kelas', 'Probabilitas (%)']
        ).properties(height=180)
        st.altair_chart(chart, use_container_width=True)

    # TAHAP 2: LIME XAI
    st.markdown("---")
    st.subheader("💡 Transparansi Keputusan (Explainable AI)")
    st.info("Klik tombol di bawah untuk membongkar fitur kata mana yang menyebabkan model mengambil keputusan di atas.")
    
    if st.button("🚀 Eksekusi LIME & Uji Faithfulness", type="primary"):
        start_lime = time.time()
        with st.spinner(f"Menjalankan {num_samples} permutasi LIME..."):
            teks_bersih = st.session_state.teks_bersih
            jumlah_kata = len(teks_bersih.split())
            actual_num_features = min(num_features, jumlah_kata)
            
            explainer = LimeTextExplainer(class_names=class_names, split_expression=r'\s+', bow=True, random_state=42)
            explanation = explainer.explain_instance(
                teks_bersih, predict_proba, num_features=actual_num_features, num_samples=num_samples, labels=(1,)
            )
            
            waktu_lime = time.time() - start_lime
            pasangan_kata_bobot = explanation.as_list(label=1)
            
            df_lime = pd.DataFrame(pasangan_kata_bobot, columns=['Kata', 'Bobot (Sisi Hoaks)'])
            df_lime['Pengaruh'] = np.where(df_lime['Bobot (Sisi Hoaks)'] > 0, 'Mendorong ke Hoaks', 'Mendorong ke Nonhoaks')
            
            col_L1, col_L2 = st.columns([3, 2])
            with col_L1:
                st.write("**Diagram Pengaruh Kata (LIME)**")
                chart_lime = alt.Chart(df_lime).mark_bar().encode(
                    x=alt.X('Bobot (Sisi Hoaks):Q', title='Bobot Peluang'),
                    y=alt.Y('Kata:N', sort=alt.EncodingSortField(field="Bobot (Sisi Hoaks)", order="descending"), title=None),
                    color=alt.Color('Pengaruh:N', scale=alt.Scale(domain=['Mendorong ke Hoaks', 'Mendorong ke Nonhoaks'], range=[COLOR_CREAM, COLOR_NAVY]))
                ).properties(height=450)
                st.altair_chart(chart_lime, use_container_width=True)
                
            with col_L2:
                st.write("**Tabel Detail Bobot LIME**")
                # Menerapkan format dinamis agar angka desimal yang sangat kecil tetap terlihat
                st.dataframe(df_lime.style.format({'Bobot (Sisi Hoaks)': format_bobot_dinamis}), use_container_width=True, hide_index=True)
                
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

            # TAHAP 3: UJI PENGHAPUSAN (FAITHFULNESS)
            st.markdown("---")
            st.subheader("🧪 Uji Kesetiaan (Faithfulness) Model terhadap Penjelasan LIME")
            st.write("Mengukur penurunan keyakinan model ketika kata teratas LIME dihapus, dibandingkan dengan menghapus kata acak.")
            
            k = min(3, actual_num_features)
            arah = 1 if st.session_state.predicted_class == 'Hoaks' else -1
            
            df_filtered = df_lime.copy()
            df_filtered['S'] = df_filtered['Bobot (Sisi Hoaks)'] * arah
            top_k_kata = set(df_filtered.sort_values('S', ascending=False).head(k)['Kata'].tolist())
            
            kata_teks = teks_bersih.split()
            rng = np.random.default_rng(42)
            acak_k_kata = set(rng.choice(kata_teks, size=min(k, len(kata_teks)), replace=False))
            
            teks_tanpa_top = ' '.join(w for w in kata_teks if w not in top_k_kata)
            teks_tanpa_acak = ' '.join(w for w in kata_teks if w not in acak_k_kata)
            
            p_asli = st.session_state.probs[st.session_state.probs.argmax()]
            idx_pred = st.session_state.probs.argmax()
            
            p_tanpa_top = predict_proba([teks_tanpa_top])[0][idx_pred]
            p_tanpa_acak = predict_proba([teks_tanpa_acak])[0][idx_pred]

            # ukuran efek: seberapa jauh margin log-odds searah prediksi bergeser (bukan hanya mana yang lebih besar)
            def margin_searah(teks):
                enc = tokenizer([teks if teks.strip() else 'kosong'], truncation=True, max_length=256, return_tensors='pt').to(device)
                with torch.no_grad():
                    z = model(**enc).logits[0].float().cpu().numpy()
                return arah * float(z[1] - z[0])

            m_asli = margin_searah(teks_bersih)
            m_top = margin_searah(teks_tanpa_top)
            efek = (m_asli - m_top) / m_asli if m_asli > 0 else 0.0   # bagian margin yang hilang
            berbalik = m_top < 0   
            
            turun_top = (p_asli - p_tanpa_top) * 100
            turun_acak = (p_asli - p_tanpa_acak) * 100
            
            # Format agar desimal yang sangat kecil tidak menjadi 0.00%
            str_turun_top = f"{turun_top:.6f}%" if abs(turun_top) < 0.01 and turun_top != 0 else f"{turun_top:.2f}%"
            str_turun_acak = f"{turun_acak:.6f}%" if abs(turun_acak) < 0.01 and turun_acak != 0 else f"{turun_acak:.2f}%"
            
            colU1, colU2 = st.columns(2)
            with colU1:
                st.metric(label=f"Hapus Kata LIME: {bersihkan_list_kata(top_k_kata)}", 
                          value=str_turun_top, 
                          delta=f"-{str_turun_top}" if turun_top > 0 else f"+{abs(turun_top):.2f}%", 
                          delta_color="inverse")
            with colU2:
                st.metric(label=f"Hapus Kata Acak: {bersihkan_list_kata(acak_k_kata)}", 
                          value=str_turun_acak, 
                          delta=f"-{str_turun_acak}" if turun_acak > 0 else f"+{abs(turun_acak):.2f}%", 
                          delta_color="inverse")

            if turun_top <= turun_acak:
                st.warning("⚠️ **Belum Terbukti Faithful!** Pada teks ini, menghapus kata pilihan LIME tidak menurunkan probabilitas lebih besar daripada kata acak.")
            elif efek < 0.10:
                st.info(f"ℹ️ **Kurang Faithful! (Lebih berpengaruh daripada kata acak, tetapi efeknya kecil.)** Keyakinan Model (Skala log-odds) hanya turun {max(efek, 0) * 100:.1f}% dan prediksi tidak berubah, jadi kata-kata ini belum cukup menjelaskan keyakinan model.")
            else:
                dampak = "sampai prediksi berbalik kelas" if berbalik else f"dan Keyakinan Model (Skala log-odds) turun {efek * 100:.0f}%"
                st.success(f"✔️ **Faithful! (Didukung uji hapus kata.)** Menghapus kata pilihan LIME menurunkan probabilitas lebih besar daripada kata acak, {dampak}. Ini hasil satu teks dengan satu undian kata acak, belum bisa digeneralisasi.")
            
            # if turun_top > turun_acak:
            #     st.success("✔️ **Faithful!** Menghapus kata pilihan LIME menurunkan probabilitas lebih tinggi daripada menghapus kata acak. Ini membuktikan penjelasan LIME akurat mewakili perilaku model.")
            # else:
            #     st.warning("⚠️ **Kurang Faithful!** Pada sampel khusus ini, penurunan probabilitas dari kata LIME tidak lebih besar dari kata acak.")
                
            # --- META DATA DETAIL TEKNIS ---
            # st.markdown("---")
            # st.caption(f"""
            # **Detail Teknis Sistem (Log Eksekusi):**
            # * **Model Backbone:** XLM-RoBERTa (Base)
            # * **Waktu Inferensi Model:** {st.session_state.waktu_prediksi:.3f} detik
            # * **Waktu Eksekusi LIME:** {waktu_lime:.3f} detik ({num_samples} sampel perturbasi)
            # * **Batas Pemotongan Narasi:** {batas_kata} kata
            # """)
            