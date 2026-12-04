import math
import random
import cv2
import mediapipe as mp
import numpy as np

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils


def dist(p1, p2):
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


def get_finger_states(lm, w, h, handedness_label="Right"):
    """
    Mengembalikan dict status jari terangkat (True/False) dan koordinat piksel (x, y).
    Landmark ID MediaPipe Hands:
    4: thumb_tip, 3: thumb_ip, 2: thumb_mcp
    8: index_tip, 6: index_pip
    12: middle_tip, 10: middle_pip
    16: ring_tip, 14: ring_pip
    20: pinky_tip, 18: pinky_pip
    """
    pts = [(int(p.x * w), int(p.y * h)) for p in lm]

    # Jari telunjuk, tengah, manis, kelingking: tip lebih tinggi (y lebih kecil) dari PIP
    index_up = pts[8][1] < pts[6][1]
    middle_up = pts[12][1] < pts[10][1]
    ring_up = pts[16][1] < pts[14][1]
    pinky_up = pts[20][1] < pts[18][1]

    # Jempol: cek posisi horizontal relatif terhadap IP (sederhana & cukup stabil untuk kamera mirror)
    if handedness_label == "Right":
        thumb_up = pts[4][0] < pts[3][0]
    else:
        thumb_up = pts[4][0] > pts[3][0]

    return {
        "pts": pts,
        "thumb": thumb_up,
        "index": index_up,
        "middle": middle_up,
        "ring": ring_up,
        "pinky": pinky_up,
    }


def is_thumbs_down(hand_info):
    """Jempol mengarah ke bawah dan 4 jari lainnya tertekuk."""
    pts = hand_info["pts"]
    four_folded = (
        not hand_info["index"]
        and not hand_info["middle"]
        and not hand_info["ring"]
        and not hand_info["pinky"]
    )
    # Ujung jempol (4) berada di bawah sendi pangkal/IP (3 & 2)
    thumb_pointing_down = pts[4][1] > pts[3][1] + 15 and pts[4][1] > pts[2][1] + 15
    return four_folded and thumb_pointing_down


def is_rock(hand_info):
    """Gestur rock: telunjuk & kelingking terangkat, jari tengah & manis tertekuk."""
    return (
        hand_info["index"]
        and hand_info["pinky"]
        and not hand_info["middle"]
        and not hand_info["ring"]
    )


def is_love_gesture(hands_info):
    """
    Mendeteksi gestur LOVE:
    1) Dua tangan membentuk hati (ujung telunjuk & jempol dua tangan saling berdekatan), ATAU
    2) Satu tangan membuat tanda love (jempol & telunjuk terangkat/membentuk sudut, jari lain tertekuk).
    """
    if len(hands_info) >= 2:
        pts1 = hands_info[0]["pts"]
        pts2 = hands_info[1]["pts"]
        # Jarak antar ujung telunjuk (8) dan antar ujung jempol (4)
        idx_dist = dist(pts1[8], pts2[8])
        thb_dist = dist(pts1[4], pts2[4])
        if idx_dist < 75 and thb_dist < 85:
            return True

    for h_info in hands_info:
        # Fallback 1 tangan: jempol dan telunjuk aktif, jari tengah/manis/kelingking tertekuk
        if (
            h_info["thumb"]
            and h_info["index"]
            and not h_info["middle"]
            and not h_info["ring"]
        ):
            return True

    return False


# --- Generator Efek Visual ---

class RainEffect:
    def __init__(self, w, h, count=90):
        self.w, self.h = w, h
        self.drops = [self._new_drop(random_y=True) for _ in range(count)]

    def _new_drop(self, random_y=False):
        return {
            "x": random.randint(0, self.w),
            "y": random.randint(0, self.h) if random_y else random.randint(-60, 0),
            "len": random.randint(12, 25),
            "speed": random.randint(12, 24),
            "thickness": random.randint(1, 2),
        }

    def update_and_draw(self, frame):
        overlay = frame.copy()
        # Sedikit nuansa biru/gelap tipis
        dark_tint = np.full_like(frame, (45, 30, 20))
        frame[:] = cv2.addWeighted(frame, 0.85, dark_tint, 0.15, 0)

        for d in self.drops:
            x1, y1 = d["x"], d["y"]
            x2, y2 = d["x"] - 2, d["y"] + d["len"]
            cv2.line(overlay, (x1, y1), (x2, y2), (235, 220, 190), d["thickness"])
            d["y"] += d["speed"]
            d["x"] -= 1
            if d["y"] > self.h:
                d.update(self._new_drop(random_y=False))

        frame[:] = cv2.addWeighted(frame, 0.65, overlay, 0.35, 0)


def draw_heart(img, cx, cy, size, color=(60, 40, 235), thickness=-1):
    """Menggambar bentuk hati sederhana menggunakan rumus parametrik."""
    points = []
    for t in np.linspace(0, 2 * np.pi, 60):
        x = 16 * (np.sin(t) ** 3)
        y = -(
            13 * np.cos(t)
            - 5 * np.cos(2 * t)
            - 2 * np.cos(3 * t)
            - np.cos(4 * t)
        )
        px = int(cx + x * (size / 18.0))
        py = int(cy + y * (size / 18.0))
        points.append([px, py])
    pts_arr = np.array([points], dtype=np.int32)
    if thickness == -1:
        cv2.fillPoly(img, pts_arr, color)
    else:
        cv2.polylines(img, pts_arr, True, color, thickness)


class LoveEffect:
    def __init__(self, w, h, count=28):
        self.w, self.h = w, h
        self.hearts = [self._new_heart(random_y=True) for _ in range(count)]
        self.palette = [
            (80, 60, 245),   # merah muda/merah
            (140, 80, 255),  # pink terang
            (180, 105, 255), # hot pink
            (60, 30, 210),   # merah tua
        ]

    def _new_heart(self, random_y=False):
        return {
            "x": random.randint(30, max(31, self.w - 30)),
            "y": random.randint(0, self.h) if random_y else self.h + random.randint(10, 80),
            "size": random.randint(10, 22),
            "speed": random.uniform(2.5, 6.0),
            "sway_phase": random.uniform(0, 2 * np.pi),
            "color": random.choice(self.palette),
        }

    def update_and_draw(self, frame):
        # Border pink lembut
        cv2.rectangle(frame, (0, 0), (self.w - 1, self.h - 1), (180, 105, 255), 14)

        for hr in self.hearts:
            sway_x = int(hr["x"] + 12 * math.sin(hr["y"] * 0.03 + hr["sway_phase"]))
            draw_heart(frame, sway_x, int(hr["y"]), hr["size"], hr["color"], -1)
            hr["y"] -= hr["speed"]
            if hr["y"] < -30:
                hr.update(self._new_heart(random_y=False))


class DiscoEffect:
    def __init__(self, w, h):
        self.w, self.h = w, h
        self.tick = 0
        self.colors = [
            (255, 0, 255),   # magenta
            (0, 255, 255),   # kuning
            (255, 255, 0),   # cyan
            (0, 255, 128),   # hijau neon
            (255, 80, 80),   # biru-ungu
        ]

    def update_and_draw(self, frame):
        self.tick += 1
        overlay = frame.copy()

        # Sorotan cahaya diagonal / kipas dari atas
        origin = (self.w // 2, 0)
        num_beams = 6
        for i in range(num_beams):
            angle_deg = -75 + i * 30 + 12 * math.sin(self.tick * 0.12 + i)
            rad = math.radians(angle_deg)
            length = int(math.hypot(self.w, self.h))
            end_pt = (
                int(origin[0] + length * math.sin(rad)),
                int(origin[1] + length * math.cos(rad)),
            )
            col = self.colors[(i + self.tick // 5) % len(self.colors)]
            cv2.line(overlay, origin, end_pt, col, 45)

        # Tint warna-warni dinamis
        tint_col = self.colors[(self.tick // 6) % len(self.colors)]
        tint_layer = np.full_like(frame, tint_col)

        blended = cv2.addWeighted(frame, 0.65, overlay, 0.35, 0)
        frame[:] = cv2.addWeighted(blended, 0.82, tint_layer, 0.18, 0)


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Webcam tidak dapat dibuka.")
        return

    ret, test_frame = cap.read()
    if not ret:
        print("Gagal membaca frame dari webcam.")
        return

    test_frame = cv2.flip(test_frame, 1)
    h, w, _ = test_frame.shape

    rain = RainEffect(w, h)
    love = LoveEffect(w, h)
    disco = DiscoEffect(w, h)

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        model_complexity=1,
        min_detection_confidence=0.6,
        min_tracking_confidence=0.6,
    ) as hands:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = hands.process(rgb)

            hands_info = []
            if results.multi_hand_landmarks:
                for idx, hand_lm in enumerate(results.multi_hand_landmarks):
                    label = "Right"
                    if results.multi_handedness and idx < len(results.multi_handedness):
                        label = results.multi_handedness[idx].classification[0].label

                    info = get_finger_states(hand_lm.landmark, w, h, label)
                    hands_info.append(info)

                    # Gambar landmark & koneksi tangan
                    mp_draw.draw_landmarks(
                        frame,
                        hand_lm,
                        mp_hands.HAND_CONNECTIONS,
                        mp_draw.DrawingSpec(color=(0, 0, 255), thickness=2, circle_radius=2),
                        mp_draw.DrawingSpec(color=(0, 255, 0), thickness=2),
                    )

            # Tentukan gestur aktif
            active_gesture = None
            if hands_info:
                if is_love_gesture(hands_info):
                    active_gesture = "LOVE"
                elif any(is_thumbs_down(info) for info in hands_info):
                    active_gesture = "HUJAN"
                elif any(is_rock(info) for info in hands_info):
                    active_gesture = "DISKO"

            # Terapkan efek sesuai gestur
            status_text = "Tunjukkan gestur: jempol bawah / love / rock"
            if active_gesture == "HUJAN":
                rain.update_and_draw(frame)
                status_text = "Jempol ke bawah -> HUJAN"
            elif active_gesture == "LOVE":
                love.update_and_draw(frame)
                status_text = "Love -> LOVE"
            elif active_gesture == "DISKO":
                disco.update_and_draw(frame)
                status_text = "Rock -> DISKO"

            # Tampilkan teks status di bagian bawah
            cv2.putText(
                frame,
                status_text,
                (20, h - 25),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            cv2.imshow("Gesture Effects (q untuk keluar)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
