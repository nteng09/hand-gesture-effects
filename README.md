# Hand Gesture Effects ✋✨

Aplikasi pendeteksi gestur tangan secara *real-time* menggunakan **Python**, **OpenCV**, dan **MediaPipe Hands** untuk memicu efek visual langsung di layar webcam.

## Fitur & Gestur

| Gestur | Pola Jari | Efek Visual |
| :--- | :--- | :--- |
| 👍 **Jempol ke Bawah** | Jempol mengarah ke bawah, empat jari lainnya tertekuk | **HUJAN** — rintik hujan turun dengan nuansa redup |
| 🫶 **Love** | Dua tangan membentuk hati (ujung telunjuk & jempol bertemu) atau satu tangan membentuk simbol love | **LOVE** — partikel hati berwarna merah muda melayang ke atas |
| 🤘 **Rock** | Jari telunjuk & kelingking terangkat, jari tengah & manis tertekuk | **DISKO** — sorotan lampu warna-warni dinamis |

## Struktur Proyek

```text
hand-gesture-effects/
├── gesture_effects.py   # Script utama deteksi gestur dan efek visual
├── requirements.txt     # Daftar library Python yang dibutuhkan
└── README.md            # Dokumentasi proyek
