import io
import math
import cv2
import numpy as np
from PIL import Image
import streamlit as st


# ==========================================
# KONFIGURASI HALAMAN & STYLE SEDERHANA
# ==========================================
st.set_page_config(
    page_title="UAS Pengolahan Citra Digital - Klasifikasi Objek",
    page_icon="🖼️",
    layout="wide",
)

st.markdown(
    """
    <style>
        .header-box {
            padding: 1rem 1.25rem;
            border-radius: 10px;
            border: 1px solid rgba(148, 163, 184, 0.3);
            background: rgba(30, 41, 59, 0.25);
            margin-bottom: 1rem;
        }
        .header-title {
            font-size: 1.55rem;
            font-weight: 700;
            margin: 0;
        }
        .header-desc {
            font-size: 0.9rem;
            opacity: 0.85;
            margin-top: 0.25rem;
        }
        .hasil-box {
            padding: 1rem 1.25rem;
            border-radius: 10px;
            border-left: 5px solid #10b981;
            background: rgba(16, 185, 129, 0.08);
            margin-bottom: 1rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==========================================
# FUNGSI PENGOLAHAN CITRA & KLASIFIKASI
# ==========================================
def decode_uploaded_image(uploaded_file) -> np.ndarray | None:
    """Mengonversi file unggahan Streamlit menjadi array citra BGR milik OpenCV."""
    file_bytes = np.asarray(bytearray(uploaded_file.read()), dtype=np.uint8)
    return cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)


def preprocess_and_segment(
    img_bgr: np.ndarray,
    blur_ksize: int,
    min_area: int,
    filter_bright_bg: bool,
) -> dict:
    """
    Tahapan preprocessing, segmentasi mask, ekstraksi fitur warna & bentuk,
    serta klasifikasi objek berbasis aturan gabungan fitur.
    """
    tinggi, lebar, _ = img_bgr.shape
    total_piksel = float(tinggi * lebar)

    # 1. Smoothing menggunakan Gaussian Blur untuk meredam noise sebelum segmentasi
    citra_blur = cv2.GaussianBlur(img_bgr, (blur_ksize, blur_ksize), 0)
    citra_gray = cv2.cvtColor(citra_blur, cv2.COLOR_BGR2GRAY)
    citra_hsv = cv2.cvtColor(citra_blur, cv2.COLOR_BGR2HSV)

    # 2. Segmentasi rentang warna utama pada ruang warna HSV
    # Merah berada di dua ujung Hue pada OpenCV (0-10 dan 170-180)
    mask_merah = cv2.bitwise_or(
        cv2.inRange(citra_hsv, np.array([0, 65, 55]), np.array([10, 255, 255])),
        cv2.inRange(citra_hsv, np.array([170, 65, 55]), np.array([180, 255, 255])),
    )
    mask_oranye = cv2.inRange(citra_hsv, np.array([11, 80, 70]), np.array([20, 255, 255]))
    mask_kuning = cv2.inRange(citra_hsv, np.array([21, 65, 70]), np.array([35, 255, 255]))
    mask_hijau = cv2.inRange(citra_hsv, np.array([36, 45, 45]), np.array([86, 255, 255]))

    # Opsional: menyaring latar belakang sangat terang / putih agar tidak mendominasi
    if filter_bright_bg:
        mask_foreground = cv2.inRange(citra_hsv, np.array([0, 25, 30]), np.array([180, 255, 242]))
    else:
        mask_foreground = np.ones((tinggi, lebar), dtype=np.uint8) * 255

    gabungan_warna = cv2.bitwise_or(
        cv2.bitwise_or(mask_merah, mask_oranye),
        cv2.bitwise_or(mask_kuning, mask_hijau),
    )
    mask_awal = cv2.bitwise_and(cv2.bitwise_or(gabungan_warna, mask_foreground), mask_foreground)

    # 3. Operasi morfologi (Closing untuk menutup celah, Opening untuk membersihkan noise kecil)
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask_bersih = cv2.morphologyEx(mask_awal, cv2.MORPH_CLOSE, kernel_close, iterations=2)
    mask_bersih = cv2.morphologyEx(mask_bersih, cv2.MORPH_OPEN, kernel_open, iterations=1)

    # 4. Pencarian kontur objek dan penyaringan berdasarkan luas minimum
    kontur_all, _ = cv2.findContours(mask_bersih, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    kontur_valid = [k for k in kontur_all if cv2.contourArea(k) >= min_area]
    kontur_valid.sort(key=cv2.contourArea, reverse=True)

    # Mask area objek terdeteksi untuk menghitung proporsi warna secara lebih relevan
    mask_objek = np.zeros((tinggi, lebar), dtype=np.uint8)
    if kontur_valid:
        cv2.drawContours(mask_objek, kontur_valid, -1, 255, thickness=cv2.FILLED)
    else:
        mask_objek = mask_bersih

    jumlah_piksel_objek = float(np.count_nonzero(mask_objek))
    if jumlah_piksel_objek < 1.0:
        jumlah_piksel_objek = total_piksel
        mask_objek = np.ones((tinggi, lebar), dtype=np.uint8) * 255

    proporsi_warna = {
        "Merah": float(np.count_nonzero(cv2.bitwise_and(mask_merah, mask_objek))) / jumlah_piksel_objek * 100.0,
        "Oranye": float(np.count_nonzero(cv2.bitwise_and(mask_oranye, mask_objek))) / jumlah_piksel_objek * 100.0,
        "Kuning": float(np.count_nonzero(cv2.bitwise_and(mask_kuning, mask_objek))) / jumlah_piksel_objek * 100.0,
        "Hijau": float(np.count_nonzero(cv2.bitwise_and(mask_hijau, mask_objek))) / jumlah_piksel_objek * 100.0,
    }

    # 5. Ekstraksi fitur bentuk (aspect ratio, circularity, solidity) tiap kontur
    citra_anotasi = img_bgr.copy()
    data_bentuk = []
    rasio_aspek_terbesar = 1.0
    rata_kebulatan = 0.0
    rata_soluntas = 0.0

    if kontur_valid:
        list_ar, list_circ, list_sol = [], [], []
        for nomor, k in enumerate(kontur_valid, start=1):
            luas = float(cv2.contourArea(k))
            keliling = float(cv2.arcLength(k, True))
            x, y, w, h = cv2.boundingRect(k)

            aspect_ratio = max(w, h) / float(max(min(w, h), 1))
            circularity = (4.0 * math.pi * luas) / (keliling * keliling) if keliling > 0 else 0.0
            hull = cv2.convexHull(k)
            luas_hull = float(cv2.contourArea(hull))
            solidity = luas / luas_hull if luas_hull > 0 else 0.0

            list_ar.append(aspect_ratio)
            list_circ.append(min(circularity, 1.0))
            list_sol.append(min(solidity, 1.0))

            cv2.rectangle(citra_anotasi, (x, y), (x + w, y + h), (16, 185, 129), 2)
            cv2.putText(
                citra_anotasi,
                f"Obj #{nomor} (AR:{aspect_ratio:.2f})",
                (x, max(y - 8, 16)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (16, 185, 129),
                2,
            )
            data_bentuk.append(
                {
                    "Objek": f"Objek #{nomor}",
                    "Luas (px)": int(luas),
                    "Rasio Aspek": round(aspect_ratio, 2),
                    "Kebulatan": round(min(circularity, 1.0), 2),
                    "Soluntas": round(min(solidity, 1.0), 2),
                }
            )

        rasio_aspek_terbesar = max(list_ar)
        rata_kebulatan = float(np.mean(list_circ))
        rata_soluntas = float(np.mean(list_sol))

    # 6. Klasifikasi berbasis skor gabungan fitur warna dan geometri bentuk
    faktor_bulat = max(0.0, min(1.0, 1.0 - max(0.0, rasio_aspek_terbesar - 1.35) / 1.2))
    faktor_memanjang = max(0.0, min(1.0, (rasio_aspek_terbesar - 1.25) / 1.6))
    kuning_atau_oranye = max(proporsi_warna["Kuning"], proporsi_warna["Oranye"])

    skor_kelas = {
        "Pisang": 0.65 * proporsi_warna["Kuning"] + 0.15 * proporsi_warna["Hijau"] + 20.0 * faktor_memanjang,
        "Jeruk / Lemon": 0.55 * kuning_atau_oranye + 0.15 * proporsi_warna["Oranye"] + 20.0 * faktor_bulat * (0.5 + 0.5 * rata_kebulatan),
        "Apel / Tomat Merah": 0.65 * proporsi_warna["Merah"] + 0.10 * proporsi_warna["Oranye"] + 15.0 * faktor_bulat + 10.0 * rata_soluntas,
        "Daun / Objek Hijau": 0.70 * proporsi_warna["Hijau"] + 0.10 * proporsi_warna["Kuning"] + 20.0 * min(1.0, 0.5 * faktor_memanjang + 0.5 * (1.0 - rata_kebulatan * 0.4)),
    }

    label_terbaik = max(skor_kelas, key=skor_kelas.get)
    skor_terbaik = skor_kelas[label_terbaik]

    if skor_terbaik < 12.0:
        label_akhir = "Belum Teridentifikasi Spesifik"
        nilai_keyakinan = min(95.0, max(10.0, skor_terbaik * 3.0))
        penjelasan = "Fitur warna dan bentuk kontur belum cukup kuat untuk menentukan salah satu kategori objek secara pasti."
    else:
        label_akhir = label_terbaik
        nilai_keyakinan = min(96.5, max(35.0, skor_terbaik))
        if label_terbaik == "Pisang":
            penjelasan = f"Dominasi warna kuning ({proporsi_warna['Kuning']:.1f}%) dengan kecenderungan bentuk memanjang (rasio aspek {rasio_aspek_terbesar:.2f})."
        elif label_terbaik == "Jeruk / Lemon":
            penjelasan = f"Dominasi warna kuning/oranye ({kuning_atau_oranye:.1f}%) dengan proporsi kontur relatif membulat (rasio aspek {rasio_aspek_terbesar:.2f})."
        elif label_terbaik == "Apel / Tomat Merah":
            penjelasan = f"Dominasi warna merah ({proporsi_warna['Merah']:.1f}%) dengan kepadatan kontur yang cukup baik (soluntas {rata_soluntas:.2f})."
        else:
            penjelasan = f"Dominasi warna hijau ({proporsi_warna['Hijau']:.1f}%) pada area objek yang berhasil tersegmentasi."

    return {
        "gray": citra_gray,
        "mask": mask_bersih,
        "annotated": citra_anotasi,
        "proporsi_warna": proporsi_warna,
        "data_bentuk": data_bentuk,
        "skor_kelas": skor_kelas,
        "label_akhir": label_akhir,
        "nilai_keyakinan": nilai_keyakinan,
        "penjelasan": penjelasan,
    }


# ==========================================
# ANTARMUKA APLIKASI (INPUT - PROSES - HASIL)
# ==========================================
st.markdown(
    """
    <div class="header-box">
        <div class="header-title">Aplikasi Klasifikasi Objek Citra Digital</div>
        <div class="header-desc">Struktur Menu: <b>Input</b> &rarr; <b>Proses</b> &rarr; <b>Hasil</b> (Segmentasi HSV, Morfologi, Ekstraksi Fitur Bentuk & Klasifikasi)</div>
    </div>
    """,
    unsafe_allow_html=True,
)

if "citra_input" not in st.session_state:
    st.session_state.citra_input = None
    st.session_state.nama_file = None

tab_input, tab_proses, tab_hasil = st.tabs(["1. Menu Input", "2. Menu Proses", "3. Menu Hasil"])

with tab_input:
    st.subheader("Input Citra")
    file_upload = st.file_uploader(
        "Unggah gambar objek (.jpg, .jpeg, .png, .jfif, .webp)",
        type=["jpg", "jpeg", "png", "jfif", "webp"],
    )

    if file_upload is not None:
        citra_bgr = decode_uploaded_image(file_upload)
        if citra_bgr is not None:
            st.session_state.citra_input = citra_bgr
            st.session_state.nama_file = file_upload.name
            t, l, k = citra_bgr.shape

            kol_gambar, kol_info = st.columns([2, 1])
            with kol_gambar:
                st.image(
                    cv2.cvtColor(citra_bgr, cv2.COLOR_BGR2RGB),
                    caption=f"Citra Masukan: {file_upload.name}",
                    use_container_width=True,
                )
            with kol_info:
                st.markdown("#### Informasi Citra")
                st.write(f"- **Nama File:** `{file_upload.name}`")
                st.write(f"- **Dimensi:** `{l} x {t}` piksel")
                st.write(f"- **Jumlah Kanal:** `{k}` kanal (BGR)")
                st.write(f"- **Ukuran File:** `{file_upload.size / 1024:.1f} KB`")
                st.success("Citra siap diproses. Silakan buka tab **2. Menu Proses**.")
        else:
            st.error("File gambar gagal dibaca. Coba gunakan format JPG atau PNG.")
    else:
        st.info("Silakan pilih file gambar terlebih dahulu pada menu Input.")

with tab_proses:
    st.subheader("Proses Pengolahan Citra & Ekstraksi Fitur")
    if st.session_state.citra_input is None:
        st.warning("Belum ada citra masukan. Unggah gambar di **1. Menu Input** terlebih dahulu.")
    else:
        citra_bgr = st.session_state.citra_input

        k_blur, k_luas, k_bg = st.columns(3)
        with k_blur:
            ukuran_blur = st.select_slider("Kernel Gaussian Blur", options=[3, 5, 7, 9], value=5)
        with k_luas:
            luas_min = st.slider("Luas Minimum Kontur (px)", min_value=300, max_value=40000, value=1500, step=300)
        with k_bg:
            saring_bg = st.checkbox("Saring latar belakang terang/putih", value=True)

        hasil_proses = preprocess_and_segment(citra_bgr, ukuran_blur, luas_min, saring_bg)
        st.session_state.hasil_proses = hasil_proses

        t1, t2, t3 = st.columns(3)
        with t1:
            st.image(hasil_proses["gray"], caption="Grayscale (Setelah Blur)", clamp=True, use_container_width=True)
        with t2:
            st.image(hasil_proses["mask"], caption="Mask Segmentasi (HSV + Morfologi)", clamp=True, use_container_width=True)
        with t3:
            st.image(
                cv2.cvtColor(hasil_proses["annotated"], cv2.COLOR_BGR2RGB),
                caption="Deteksi Kontur & Rasio Aspek",
                use_container_width=True,
            )

        st.markdown("#### Proporsi Warna pada Area Objek")
        w1, w2, w3, w4 = st.columns(4)
        w1.metric("Merah", f"{hasil_proses['proporsi_warna']['Merah']:.1f}%")
        w2.metric("Oranye", f"{hasil_proses['proporsi_warna']['Oranye']:.1f}%")
        w3.metric("Kuning", f"{hasil_proses['proporsi_warna']['Kuning']:.1f}%")
        w4.metric("Hijau", f"{hasil_proses['proporsi_warna']['Hijau']:.1f}%")

        if hasil_proses["data_bentuk"]:
            st.markdown("#### Parameter Bentuk Kontur")
            st.dataframe(hasil_proses["data_bentuk"], use_container_width=True)
        else:
            st.caption("Tidak ada kontur di atas batas luas minimum saat ini.")

with tab_hasil:
    st.subheader("Hasil Klasifikasi Objek")
    if st.session_state.citra_input is None or "hasil_proses" not in st.session_state:
        st.warning("Lakukan input citra di **1. Menu Input** dan jalankan **2. Menu Proses** terlebih dahulu.")
    else:
        hp = st.session_state.hasil_proses

        st.markdown(
            f"""
            <div class="hasil-box">
                <div style="font-size:0.85rem; opacity:0.8;">KELAS PREDIKSI</div>
                <div style="font-size:1.45rem; font-weight:700; margin:0.2rem 0;">{hp['label_akhir']}</div>
                <div>Skor Fitur Tertinggi: <b>{hp['nilai_keyakinan']:.1f}</b></div>
                <div style="margin-top:0.4rem; font-size:0.92rem;">{hp['penjelasan']}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        kol_kiri, kol_kanan = st.columns([3, 2])
        with kol_kiri:
            st.image(
                cv2.cvtColor(hp["annotated"], cv2.COLOR_BGR2RGB),
                caption="Citra Hasil Deteksi Objek",
                use_container_width=True,
            )
            citra_rgb = cv2.cvtColor(hp["annotated"], cv2.COLOR_BGR2RGB)
            buffer = io.BytesIO()
            Image.fromarray(citra_rgb).save(buffer, format="PNG")
            st.download_button(
                label="Simpan Hasil (.PNG)",
                data=buffer.getvalue(),
                file_name="hasil_uas_citra.png",
                mime="image/png",
            )
        with kol_kanan:
            st.markdown("#### Perbandingan Skor Tiap Kelas")
            for kelas, skor in sorted(hp["skor_kelas"].items(), key=lambda item: item[1], reverse=True):
                nilai_bar = int(max(0, min(100, skor)))
                st.write(f"**{kelas}** ({skor:.1f})")
                st.progress(nilai_bar)
