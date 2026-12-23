import os
import joblib
import pandas as pd
import streamlit as st
from utils import clean_features, Winsorizer, CAT_COLS, NUM_COLS  # wajib agar joblib bisa load

st.set_page_config(page_title="Prediksi Pindah Kerja", page_icon="💼", layout="wide")

LABEL = {
    "kode_kota": "Kode kota",
    "jenis_kelamin": "Jenis kelamin",
    "pengalaman_relevan": "Pengalaman relevan",
    "status_kuliah": "Status kuliah",
    "pendidikan": "Pendidikan",
    "jurusan": "Jurusan",
    "ukuran_perusahaan": "Ukuran perusahaan (jumlah karyawan)",
    "tipe_perusahaan": "Tipe perusahaan",
    "sumber_info": "Sumber info program",
    "sertifikasi_it": "Sertifikasi IT",
    "indeks_pembangunan_kota": "Indeks pembangunan kota (0-1)",
    "lama_pengalaman_thn": "Lama pengalaman (tahun)",
    "jeda_pindah_kerja_thn": "Jeda pindah kerja (tahun)",
    "jam_pelatihan": "Jam pelatihan",
    "skor_tes_awal": "Skor tes awal",
    "jumlah_modul_selesai": "Jumlah modul selesai",
    "skor_kepuasan_kerja": "Skor kepuasan kerja",
    "persentase_kenaikan_gaji": "Persentase kenaikan gaji (%)",
    "jarak_rumah_ke_kantor_km": "Jarak rumah ke kantor (km)",
    "estimasi_gaji_bulanan_juta": "Estimasi gaji bulanan (juta Rp)",
}

DESC = {
    "kode_kota": "Kode kota tempat tinggal peserta.",
    "jenis_kelamin": "Jenis kelamin peserta.",
    "pengalaman_relevan": "Apakah peserta punya pengalaman yang relevan.",
    "status_kuliah": "Status perkuliahan peserta saat ini.",
    "pendidikan": "Jenjang pendidikan terakhir.",
    "jurusan": "Bidang jurusan pendidikan.",
    "ukuran_perusahaan": "Jumlah karyawan di perusahaan saat ini.",
    "tipe_perusahaan": "Jenis perusahaan tempat bekerja saat ini.",
    "sumber_info": "Dari mana peserta mengetahui program.",
    "sertifikasi_it": "Sertifikasi IT yang dimiliki peserta.",
    "indeks_pembangunan_kota": "Tingkat kemajuan kota, skala 0 sampai 1.",
    "lama_pengalaman_thn": "Total lama pengalaman kerja.",
    "jeda_pindah_kerja_thn": "Selisih tahun pekerjaan sebelumnya dan saat ini.",
    "jam_pelatihan": "Jam pelatihan yang sudah diselesaikan.",
    "skor_tes_awal": "Skor tes awal sebelum pelatihan.",
    "jumlah_modul_selesai": "Modul pelatihan yang sudah diselesaikan.",
    "skor_kepuasan_kerja": "Tingkat kepuasan terhadap pekerjaan saat ini.",
    "persentase_kenaikan_gaji": "Persentase kenaikan gaji terakhir.",
    "jarak_rumah_ke_kantor_km": "Jarak rumah ke tempat kerja.",
    "estimasi_gaji_bulanan_juta": "Estimasi gaji per bulan dalam juta rupiah.",
}

INT_COLS = {"jumlah_modul_selesai"}


@st.cache_resource
def load():
    return joblib.load("model_pindah_kerja.joblib")


def clean_options(cat_opts):
    """Bersihkan pilihan dropdown: placeholder dibuang, variasi penulisan disatukan."""
    out = {}
    for col, vals in cat_opts.items():
        tmp = clean_features(pd.DataFrame({col: list(vals)}))[col]
        out[col] = sorted(tmp.dropna().unique().tolist())
    if "jenis_kelamin" in out:
        out["jenis_kelamin"] = ["laki-laki", "perempuan"]
    return out


def nice(x):
    return str(x).title()


art = load()
pipe, num_info = art["pipeline"], art["num_info"]

# --- BARU: hanya fitur yang dipakai model (hasil seleksi fitur) ---
NUM_SEL = art.get("num_cols", NUM_COLS)
CAT_SEL = art.get("cat_cols", CAT_COLS)
N_FITUR = len(NUM_SEL) + len(CAT_SEL)

cat_opts = clean_options(art["cat_opts"])

# ---------------- Header ----------------
st.title("💼 Prediksi Keinginan Pindah Kerja")
st.caption(f"Model: {art['model_name']}  |  F1 data uji: {art['metrics']['F1']:.3f}  |  "
           f"Akurasi: {art['metrics']['Accuracy']:.3f}  |  Jumlah fitur: {N_FITUR}")

tab_pred, tab_info = st.tabs(["🔮 Prediksi", "ℹ️ Penjelasan fitur & model"])

# ---------------- Tab prediksi ----------------
with tab_pred:
    with st.form("form"):
        data = {}

        if CAT_SEL:
            st.subheader("Data kategori")
            cols = st.columns(3)
            for i, col in enumerate(CAT_SEL):
                with cols[i % 3]:
                    data[col] = st.selectbox(LABEL[col], cat_opts[col], format_func=nice,
                                             help=DESC.get(col), key=col)

        if NUM_SEL:
            st.subheader("Data numerik")
            cols = st.columns(3)
            for i, col in enumerate(NUM_SEL):
                lo, hi, med = num_info[col]
                with cols[i % 3]:
                    if col in INT_COLS:
                        data[col] = st.number_input(LABEL[col], min_value=int(lo), max_value=int(hi),
                                                    value=int(round(med)), step=1,
                                                    help=DESC.get(col), key=col)
                    else:
                        data[col] = st.number_input(LABEL[col], min_value=float(lo), max_value=float(hi),
                                                    value=float(med), help=DESC.get(col), key=col)

        go = st.form_submit_button("Prediksi", type="primary", width="stretch")

    if go:
        X = pd.DataFrame([data])
        pred = int(pipe.predict(X)[0])
        proba = float(pipe.predict_proba(X)[0][1])

        st.divider()
        c1, c2 = st.columns([1, 1])
        with c1:
            if pred == 1:
                st.error("⚠️ Peserta **berpotensi INGIN pindah kerja**")
            else:
                st.success("✅ Peserta **cenderung TIDAK pindah kerja**")
            st.metric("Probabilitas ingin pindah kerja", f"{proba:.1%}")
            st.progress(proba)
        with c2:
            st.bar_chart(pd.DataFrame({"Probabilitas": [1 - proba, proba]},
                                      index=["Tidak pindah", "Pindah"]))

        with st.expander("Lihat data yang dimasukkan"):
            tampil = pd.DataFrame({
                "Fitur": [LABEL[c] for c in X.columns],
                "Nilai": [str(v) for v in X.iloc[0].tolist()],
            })
            st.dataframe(tampil, width="stretch", hide_index=True)

# ---------------- Tab info ----------------
with tab_info:
    st.subheader("Cara kerja")
    st.write(f"Isi {N_FITUR} data peserta lalu klik **Prediksi**. Model memprediksi apakah peserta "
             "berpotensi ingin pindah kerja (1) atau tidak (0). Pembersihan data, imputasi, "
             "scaling, encoding, dan penyeimbangan kelas sudah menjadi bagian dari model (Pipeline).")

    st.subheader("Fitur yang dipakai model")
    semua = CAT_SEL + NUM_SEL
    st.table(pd.DataFrame({"Fitur": [LABEL[c] for c in semua],
                           "Keterangan": [DESC.get(c, "-") for c in semua]}))

    st.subheader("Performa model pada data uji")
    m = art["metrics"]
    c = st.columns(4)
    c[0].metric("Accuracy", f"{m['Accuracy']:.3f}")
    c[1].metric("Precision", f"{m['Precision']:.3f}")
    c[2].metric("Recall", f"{m['Recall']:.3f}")
    c[3].metric("F1-score", f"{m['F1']:.3f}")

    if os.path.exists("outputs/feature_importance.png"):
        st.subheader("Faktor paling berpengaruh")
        st.image("outputs/feature_importance.png")