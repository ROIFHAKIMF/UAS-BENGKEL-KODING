import re
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

PLACEHOLDERS = {"nan", "none", "", "unknown", "?", "-", "n/a", "na", "null", "nil",
                "tidak diketahui", "tidak diisi", "tidak ada data", "kosong", "belum diisi",
                "other", "others", "lainnya", "lain-lain", "lain lain", "undefined", "missing"}

# Kolom dibuang: ID, tanggal, dan kolom berisiko leakage / tidak relevan
DROP_COLS = ["id_peserta", "tanggal_daftar", "sudah_ajukan_resign",
             "akses_lamaran_linkedin", "kode_departemen_asal", "kegiatan_ekstrakurikuler"]

TARGET = "ingin_pindah_kerja"

NUM_COLS = ["indeks_pembangunan_kota", "lama_pengalaman_thn", "jeda_pindah_kerja_thn",
            "jam_pelatihan", "skor_tes_awal", "jumlah_modul_selesai",
            "skor_kepuasan_kerja", "persentase_kenaikan_gaji",
            "jarak_rumah_ke_kantor_km", "estimasi_gaji_bulanan_juta"]

CAT_COLS = ["kode_kota", "jenis_kelamin", "pengalaman_relevan", "status_kuliah",
            "pendidikan", "jurusan", "ukuran_perusahaan", "tipe_perusahaan",
            "sumber_info", "sertifikasi_it"]


def _canon(v):
    """Huruf kecil, rapikan spasi/underscore, placeholder -> NaN."""
    if pd.isna(v):
        return np.nan
    s = str(v).strip().lower().replace("_", " ")
    s = re.sub(r"\s+", " ", s).strip(" .,;:")
    if s in PLACEHOLDERS or not re.search(r"[a-z0-9]", s):
        return np.nan
    return s


def _gender(s):
    if pd.isna(s):
        return np.nan
    if re.search(r"laki|pria|male$|^m$|^l$", s) and "female" not in s:
        return "laki-laki"
    if re.search(r"perempuan|wanita|female|^f$|^p$", s):
        return "perempuan"
    return np.nan  # selain dua itu dianggap tidak valid


def _status_kuliah(s):
    if pd.isna(s):
        return np.nan
    if re.search(r"paruh|part", s):
        return "kuliah paruh waktu"
    if re.search(r"penuh|full", s):
        return "kuliah penuh waktu"
    if re.search(r"^tidak|^no|^belum|^non|tanpa", s):
        return "tidak kuliah"
    return s


def _ya_tidak(s):
    if pd.isna(s):
        return np.nan
    if re.search(r"^tidak|^no\b|^belum|^non", s):
        return "tidak ada"
    if re.search(r"^ada|^ya|^yes|^punya|^sudah|^has", s):
        return "ada"
    return s


def _ukuran(s):
    if pd.isna(s):
        return np.nan
    s = s.replace("/", "-").replace(" - ", "-").replace(" ", "")
    if s == "oct-49":          # Excel mengubah "10-49" menjadi tanggal
        return "10-49"
    return s


def _parse_years(v):
    if pd.isna(v):
        return np.nan
    s = str(v).strip().lower()
    if s in PLACEHOLDERS:
        return np.nan
    if s == "never":
        return 0.0
    m = re.match(r"^([<>]=?)\s*(\d+(\.\d+)?)$", s)
    if m:
        n = float(m.group(2))
        return n + 1 if m.group(1).startswith(">") else max(n - 1, 0)
    return pd.to_numeric(s, errors="coerce")


def clean_features(X):
    """Pembersihan stateless (aman dipakai di Pipeline & app)."""
    X = X.copy()
    for c in X.columns:
        if not pd.api.types.is_numeric_dtype(X[c]):
            X[c] = X[c].map(_canon)
    if "jenis_kelamin" in X:
        X["jenis_kelamin"] = X["jenis_kelamin"].map(_gender)
    if "status_kuliah" in X:
        X["status_kuliah"] = X["status_kuliah"].map(_status_kuliah)
    if "pengalaman_relevan" in X:
        X["pengalaman_relevan"] = X["pengalaman_relevan"].map(_ya_tidak)
    if "sertifikasi_it" in X:
        X["sertifikasi_it"] = X["sertifikasi_it"].map(_ya_tidak)
    if "ukuran_perusahaan" in X:
        X["ukuran_perusahaan"] = X["ukuran_perusahaan"].map(_ukuran)
    for c in ["lama_pengalaman_thn", "jeda_pindah_kerja_thn"]:
        if c in X:
            X[c] = X[c].map(_parse_years).astype(float)
    for c in ["jam_pelatihan", "jarak_rumah_ke_kantor_km", "estimasi_gaji_bulanan_juta",
              "jumlah_modul_selesai", "skor_tes_awal", "skor_kepuasan_kerja"]:
        if c in X:
            X[c] = pd.to_numeric(X[c], errors="coerce")
            X.loc[X[c] < 0, c] = np.nan
    if "indeks_pembangunan_kota" in X:
        X["indeks_pembangunan_kota"] = pd.to_numeric(X["indeks_pembangunan_kota"], errors="coerce")
        X.loc[~X["indeks_pembangunan_kota"].between(0, 1), "indeks_pembangunan_kota"] = np.nan
    return X


class Winsorizer(BaseEstimator, TransformerMixin):
    """Clip outlier dengan batas IQR yang dipelajari dari data latih saja."""
    def __init__(self, k=1.5):
        self.k = k

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        q1 = np.nanpercentile(X, 25, axis=0)
        q3 = np.nanpercentile(X, 75, axis=0)
        iqr = q3 - q1
        self.lo_, self.hi_ = q1 - self.k * iqr, q3 + self.k * iqr
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lo_, self.hi_)

    def get_feature_names_out(self, names=None):
        return np.asarray(names)