import sys
import cv2
import numpy as np
from PyQt5.QtWidgets import QApplication, QLabel, QWidget, QVBoxLayout, QHBoxLayout
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtCore import QTimer, Qt

class BSDWindow(QWidget):
    def __init__(self, cam_index=0):
        super().__init__()
        self.setWindowTitle("Kör Nokta Algılama Sistemi (BSD)")
        self.resize(800, 600)

        # --- Kamera ayarları ---
        self.cap = cv2.VideoCapture(cam_index)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        # --- OpenCV Arka Plan Ayırıcı (MOG2) ---
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=25, detectShadows=True)

        # --- PyQt5 Arayüz Elemanları ---
        self.video_label = QLabel()
        self.left_warn = QLabel("Sol Kör Nokta: Güvenli")
        self.right_warn = QLabel("Sağ Kör Nokta: Güvenli")

        for lbl in (self.left_warn, self.right_warn):
            lbl.setAlignment(Qt.AlignCenter)
            lbl.setFixedHeight(40)
            lbl.setStyleSheet("background-color: lightgreen; font-weight:bold; font-size:16px;")

        hbox = QHBoxLayout()
        hbox.addWidget(self.left_warn)
        hbox.addWidget(self.right_warn)

        vbox = QVBoxLayout()
        vbox.addWidget(self.video_label)
        vbox.addLayout(hbox)
        self.setLayout(vbox)

        # --- Zamanlayıcı ---
        self.timer = QTimer()
        self.timer.timeout.connect(self.update_frame)
        self.timer.start(40)

    def update_frame(self):
        ret, frame = self.cap.read()
        if not ret:
            return

        frame = cv2.flip(frame, 1)  # Ayna görüntüsü gibi (araç içi kamera benzeri)

        # --- Hareket tespiti ---
        fg_mask = self.bg_subtractor.apply(frame)
        fg_mask = cv2.medianBlur(fg_mask, 5)

        # Gürültü temizleme
        kernel = np.ones((5, 5), np.uint8)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_DILATE, kernel)

        # --- Kör nokta bölgelerini belirle ---
        h, w = frame.shape[:2]
        zone_width = w // 4
        left_zone = (0, 0, zone_width, h)
        right_zone = (w - zone_width, 0, zone_width, h)

        # --- Kontur bul ---
        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        # Kör noktada engel var mı?
        left_detected = False
        right_detected = False

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 800:  # küçük gürültüyü yoksay
                continue

            x, y, cw, ch = cv2.boundingRect(cnt)
            cx, cy = x + cw // 2, y + ch // 2

            # sol bölge kontrolü
            if left_zone[0] < cx < left_zone[0] + left_zone[2]:
                left_detected = True
            # sağ bölge kontrolü
            if right_zone[0] < cx < right_zone[0] + right_zone[2]:
                right_detected = True

        # --- Görsel çizimler ---
        overlay = frame.copy()
        alpha = 0.3
        if left_detected:
            cv2.rectangle(overlay, (left_zone[0], left_zone[1]),
                          (left_zone[0] + left_zone[2], left_zone[1] + left_zone[3]), (0, 0, 255), -1)
        if right_detected:
            cv2.rectangle(overlay, (right_zone[0], right_zone[1]),
                          (right_zone[0] + right_zone[2], right_zone[1] + right_zone[3]), (0, 0, 255), -1)

        frame = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)
        cv2.rectangle(frame, (left_zone[0], left_zone[1]),
                      (left_zone[0] + left_zone[2], left_zone[1] + left_zone[3]), (0, 255, 0), 2)
        cv2.rectangle(frame, (right_zone[0], right_zone[1]),
                      (right_zone[0] + right_zone[2], right_zone[1] + right_zone[3]), (0, 255, 0), 2)

        # --- Uyarı güncelle ---
        if left_detected:
            self.left_warn.setText("Sol Kör Nokta: TEHLİKE!")
            self.left_warn.setStyleSheet("background-color: red; color: white; font-weight:bold; font-size:16px;")
        else:
            self.left_warn.setText("Sol Kör Nokta: Güvenli")
            self.left_warn.setStyleSheet("background-color: lightgreen; font-weight:bold; font-size:16px;")

        if right_detected:
            self.right_warn.setText("Sağ Kör Nokta: TEHLİKE!")
            self.right_warn.setStyleSheet("background-color: red; color: white; font-weight:bold; font-size:16px;")
        else:
            self.right_warn.setText("Sağ Kör Nokta: Güvenli")
            self.right_warn.setStyleSheet("background-color: lightgreen; font-weight:bold; font-size:16px;")

        # --- Görüntüyü PyQt5 üzerinde göster ---
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb_frame.shape
        qt_img = QImage(rgb_frame.data, w, h, ch * w, QImage.Format_RGB888)
        self.video_label.setPixmap(QPixmap.fromImage(qt_img))

    def closeEvent(self, event):
        self.cap.release()
        event.accept()


if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = BSDWindow()
    win.show()
    sys.exit(app.exec_())
