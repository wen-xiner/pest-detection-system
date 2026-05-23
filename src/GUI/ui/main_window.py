"""Main window — mode switching, inference orchestration, result display."""
import os
import sys

import cv2
import numpy as np
from PIL import Image
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QFileDialog, QProgressBar, QGroupBox,
    QButtonGroup, QRadioButton, QMessageBox, QStatusBar, QFrame,
    QSlider,
)
from PyQt5.QtCore import Qt, QThread, pyqtSignal, QMutex
from PyQt5.QtGui import QPixmap, QImage

from classifier import PestClassifier
from database import init_db, insert
from pest_advisor import get_advice
from ui.advice_window import AdviceWindow
from ui.history_window import HistoryWindow

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "..", "models", "best_int8.tflite")
CLASS_NAMES_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "resources", "class_names_zh.txt")
MODEL_PATH = os.path.normpath(MODEL_PATH)
CLASS_NAMES_PATH = os.path.normpath(CLASS_NAMES_PATH)


class CameraThread(QThread):
    """Captures camera frames in a background thread."""
    frame_ready = pyqtSignal(np.ndarray)

    def __init__(self, camera_id=0):
        super().__init__()
        self.camera_id = camera_id
        self._running = False
        self._mutex = QMutex()

    def run(self):
        cap = cv2.VideoCapture(self.camera_id)
        if not cap.isOpened():
            return
        self._running = True
        while self._running:
            ret, frame = cap.read()
            if ret:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                self.frame_ready.emit(rgb)
            self.msleep(33)
        cap.release()

    def stop(self):
        self._mutex.lock()
        self._running = False
        self._mutex.unlock()
        self.wait(3000)


class VideoThread(QThread):
    """Reads video frames in a background thread."""
    frame_ready = pyqtSignal(np.ndarray)
    finished = pyqtSignal()

    def __init__(self, video_path: str):
        super().__init__()
        self.video_path = video_path
        self._running = False

    def run(self):
        cap = cv2.VideoCapture(self.video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        self._running = True
        while self._running:
            ret, frame = cap.read()
            if not ret:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            self.frame_ready.emit(rgb)
            self.msleep(int(1000.0 / fps))
        cap.release()
        self.finished.emit()

    def stop(self):
        self._running = False
        self.wait(3000)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("害虫识别系统 — Pest Identifier")
        self.resize(960, 720)

        init_db()

        try:
            self.classifier = PestClassifier(MODEL_PATH, CLASS_NAMES_PATH)
            self._model_ok = True
        except Exception as e:
            QMessageBox.critical(self, "模型加载失败", str(e))
            self._model_ok = False

        self._camera_thread = None
        self._video_thread = None
        self._current_frame = None
        self._batch_files = []
        self._batch_idx = 0
        self._last_top3 = None
        self._video_frame_count = 0
        self._conf_threshold = 0.60  # default 60%

        self._build_ui()
        # Set initial mode AFTER all widgets are built
        self.mode_btns.button(0).setChecked(True)

    # ── UI construction ──────────────────────────────────────────

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)

        # -- Step 1: Build all widgets first (no signal-triggered references yet) --

        # Mode selector
        mode_group = QGroupBox("输入模式")
        mode_layout = QHBoxLayout(mode_group)
        self.mode_btns = QButtonGroup(self)
        modes = ["单张图片", "文件夹批量", "摄像头实时", "视频文件"]
        for i, name in enumerate(modes):
            rb = QRadioButton(name)
            self.mode_btns.addButton(rb, i)
            mode_layout.addWidget(rb)
        root.addWidget(mode_group)

        # Control panel — four mode-specific widgets
        self.ctrl_stack = QWidget()
        ctrl_layout = QVBoxLayout(self.ctrl_stack)
        ctrl_layout.setContentsMargins(0, 0, 0, 0)

        # Mode 0: Single image
        self.ctrl_single = QWidget()
        sl = QHBoxLayout(self.ctrl_single)
        sl.setContentsMargins(0, 0, 0, 0)
        self.btn_single = QPushButton("选择图片")
        sl.addWidget(self.btn_single)
        self.lbl_single_path = QLabel("未选择图片")
        self.lbl_single_path.setStyleSheet("color: #888;")
        sl.addWidget(self.lbl_single_path, 1)
        ctrl_layout.addWidget(self.ctrl_single)

        # Mode 1: Folder batch
        self.ctrl_folder = QWidget()
        fl = QHBoxLayout(self.ctrl_folder)
        fl.setContentsMargins(0, 0, 0, 0)
        self.btn_folder = QPushButton("选择文件夹")
        fl.addWidget(self.btn_folder)
        self.lbl_folder_path = QLabel("未选择文件夹")
        self.lbl_folder_path.setStyleSheet("color: #888;")
        fl.addWidget(self.lbl_folder_path, 1)
        self.btn_batch_run = QPushButton("开始批量识别")
        self.btn_batch_run.setEnabled(False)
        fl.addWidget(self.btn_batch_run)
        ctrl_layout.addWidget(self.ctrl_folder)

        # Mode 2: Camera
        self.ctrl_camera = QWidget()
        cl = QHBoxLayout(self.ctrl_camera)
        cl.setContentsMargins(0, 0, 0, 0)
        self.btn_cam_start = QPushButton("打开摄像头")
        cl.addWidget(self.btn_cam_start)
        self.btn_cam_capture = QPushButton("拍照识别")
        self.btn_cam_capture.setEnabled(False)
        cl.addWidget(self.btn_cam_capture)
        self.lbl_cam_status = QLabel("摄像头未开启")
        self.lbl_cam_status.setStyleSheet("color: #888;")
        cl.addWidget(self.lbl_cam_status, 1)
        ctrl_layout.addWidget(self.ctrl_camera)

        # Mode 3: Video
        self.ctrl_video = QWidget()
        vl = QHBoxLayout(self.ctrl_video)
        vl.setContentsMargins(0, 0, 0, 0)
        self.btn_vid_open = QPushButton("打开视频文件")
        vl.addWidget(self.btn_vid_open)
        self.btn_vid_play = QPushButton("播放")
        self.btn_vid_play.setEnabled(False)
        vl.addWidget(self.btn_vid_play)
        self.btn_vid_capture = QPushButton("截帧识别")
        self.btn_vid_capture.setEnabled(False)
        vl.addWidget(self.btn_vid_capture)
        self.lbl_video_path = QLabel("未打开视频")
        self.lbl_video_path.setStyleSheet("color: #888;")
        vl.addWidget(self.lbl_video_path, 1)
        ctrl_layout.addWidget(self.ctrl_video)

        root.addWidget(self.ctrl_stack)

        # Image preview
        self.img_label = QLabel()
        self.img_label.setObjectName("preview_card")
        self.img_label.setAlignment(Qt.AlignCenter)
        self.img_label.setMinimumHeight(300)
        self.img_label.setText("请选择输入来源")
        root.addWidget(self.img_label, 1)

        # Progress bar
        self.progress = QProgressBar()
        self.progress.setVisible(False)
        root.addWidget(self.progress)

        # Result panel
        result_group = QGroupBox("识别结果")
        rl = QVBoxLayout(result_group)

        # Confidence threshold slider
        th_h = QHBoxLayout()
        th_h.setSpacing(8)
        lbl_low = QLabel("低")
        lbl_low.setStyleSheet("color: #D32F2F; font-size: 8pt; font-weight: bold;")
        th_h.addWidget(lbl_low)
        self.slider_threshold = QSlider(Qt.Horizontal)
        self.slider_threshold.setRange(0, 100)
        self.slider_threshold.setValue(60)
        self.slider_threshold.setTickPosition(QSlider.TicksBelow)
        self.slider_threshold.setTickInterval(10)
        th_h.addWidget(self.slider_threshold, 1)
        lbl_high = QLabel("高")
        lbl_high.setStyleSheet("color: #388E3C; font-size: 8pt; font-weight: bold;")
        th_h.addWidget(lbl_high)
        self.lbl_threshold = QLabel("60%")
        self.lbl_threshold.setFixedWidth(40)
        self.lbl_threshold.setAlignment(Qt.AlignCenter)
        self.lbl_threshold.setStyleSheet("font-weight: bold; color: #2E7D32; background: transparent;")
        th_h.addWidget(self.lbl_threshold)
        rl.addLayout(th_h)

        # Result cards — 3 card-style frames with rank badge, name, and confidence bar
        self.result_cards = []
        self.result_name_labels = []
        self.result_conf_bars = []
        for i in range(3):
            card = QFrame()
            card.setObjectName("result_card")
            card_layout = QHBoxLayout(card)
            card_layout.setContentsMargins(10, 8, 10, 8)
            card_layout.setSpacing(12)

            rank = QLabel(str(i + 1))
            rank.setObjectName("rank_badge")
            rank.setAlignment(Qt.AlignCenter)
            card_layout.addWidget(rank)

            name_lbl = QLabel(f"Top {i+1}: —")
            name_lbl.setStyleSheet("font-size: 13pt; font-weight: bold; color: #333; background: transparent;")
            card_layout.addWidget(name_lbl, 1)

            conf_bar = QProgressBar()
            conf_bar.setObjectName("conf_bar")
            conf_bar.setRange(0, 100)
            conf_bar.setValue(0)
            conf_bar.setMaximumWidth(130)
            conf_bar.setTextVisible(False)
            card_layout.addWidget(conf_bar)

            if i == 0:
                self.btn_advice = QPushButton("防治建议")
                self.btn_advice.setObjectName("btnPrimary")
                card_layout.addWidget(self.btn_advice)

            self.result_cards.append(card)
            self.result_name_labels.append(name_lbl)
            self.result_conf_bars.append(conf_bar)
            rl.addWidget(card)
            if i < 2:
                rl.addSpacing(4)
        root.addWidget(result_group)

        # Bottom buttons
        bb = QHBoxLayout()
        bb.addStretch()
        self.btn_history = QPushButton("查看历史记录")
        bb.addWidget(self.btn_history)
        bb.addStretch()
        root.addLayout(bb)

        # Status bar
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("就绪")

        # -- Step 2: Wire all signals --
        for i in range(self.mode_btns.buttons().__len__()):
            rb = self.mode_btns.button(i)
            if rb:
                rb.toggled.connect(lambda checked, idx=i: self._switch_mode(idx) if checked else None)
        self.btn_single.clicked.connect(self._open_single_image)
        self.btn_folder.clicked.connect(self._open_folder)
        self.btn_batch_run.clicked.connect(self._run_batch)
        self.btn_cam_start.clicked.connect(self._toggle_camera)
        self.btn_cam_capture.clicked.connect(self._capture_camera)
        self.btn_vid_open.clicked.connect(self._open_video)
        self.btn_vid_play.clicked.connect(self._toggle_video)
        self.btn_vid_capture.clicked.connect(self._capture_video)
        self.btn_advice.clicked.connect(self._show_advice)
        self.btn_history.clicked.connect(self._open_history)
        self.slider_threshold.valueChanged.connect(self._on_threshold_changed)

    # ── Mode switching ───────────────────────────────────────────

    def _switch_mode(self, idx):
        widgets = [self.ctrl_single, self.ctrl_folder, self.ctrl_camera, self.ctrl_video]
        for i, w in enumerate(widgets):
            w.setVisible(i == idx)
        self._stop_camera()
        self._stop_video()
        self.img_label.setText("请选择输入来源")
        self._clear_results()

    # ── Mode 0: Single image ─────────────────────────────────────

    def _open_single_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择图片", "", "Images (*.png *.jpg *.jpeg *.bmp *.tiff *.webp)")
        if not path:
            return
        self.lbl_single_path.setText(path)
        pix = QPixmap(path)
        self._show_pixmap(pix)
        self._classify_and_show(path, "单张图片")

    # ── Mode 1: Folder batch ─────────────────────────────────────

    def _open_folder(self):
        folder = QFileDialog.getExistingDirectory(self, "选择文件夹")
        if not folder:
            return
        exts = (".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".webp")
        files = []
        for f in sorted(os.listdir(folder)):
            if f.lower().endswith(exts):
                files.append(os.path.join(folder, f))
        if not files:
            QMessageBox.warning(self, "提示", "文件夹中没有图片文件")
            return
        self._batch_files = files
        self.lbl_folder_path.setText(f"{folder} （{len(files)} 张图片）")
        self.btn_batch_run.setEnabled(True)

    def _run_batch(self):
        if not self._batch_files:
            return
        self.progress.setVisible(True)
        self.progress.setMaximum(len(self._batch_files))
        for i, f in enumerate(self._batch_files):
            self.progress.setValue(i + 1)
            self.status_bar.showMessage(f"处理中 ({i + 1}/{len(self._batch_files)}): {os.path.basename(f)}")
            QApplication.processEvents()
            try:
                img = Image.open(f)
                pix = self._pil_to_pixmap(img)
                self.img_label.setPixmap(pix.scaled(
                    self.img_label.width(), self.img_label.height(),
                    Qt.KeepAspectRatio, Qt.SmoothTransformation))
                self._classify_and_show(f, "文件夹批量", img, update_ui=True)
            except Exception as e:
                print(f"[ERROR] {f}: {e}")
        self.progress.setVisible(False)
        self.status_bar.showMessage(f"批量识别完成，共 {len(self._batch_files)} 张", 5000)

    # ── Mode 2: Camera ───────────────────────────────────────────

    def _toggle_camera(self):
        if self._camera_thread and self._camera_thread.isRunning():
            self._stop_camera()
        else:
            self._start_camera()

    def _start_camera(self):
        self._camera_thread = CameraThread(0)
        self._camera_thread.frame_ready.connect(self._on_camera_frame)
        self._camera_thread.start()
        self.btn_cam_start.setText("关闭摄像头")
        self.btn_cam_capture.setEnabled(True)
        self.lbl_cam_status.setText("摄像头运行中...")
        self.lbl_cam_status.setStyleSheet("color: #4CAF50; font-weight: bold;")

    def _stop_camera(self):
        if self._camera_thread:
            self._camera_thread.stop()
            self._camera_thread = None
        self.btn_cam_start.setText("打开摄像头")
        self.btn_cam_capture.setEnabled(False)
        self.lbl_cam_status.setText("摄像头未开启")
        self.lbl_cam_status.setStyleSheet("color: #888;")

    def _on_camera_frame(self, frame: np.ndarray):
        self._current_frame = frame
        h, w, ch = frame.shape
        qimg = QImage(frame.data, w, h, ch * w, QImage.Format_RGB888)
        self.img_label.setPixmap(QPixmap.fromImage(qimg).scaled(
            self.img_label.width(), self.img_label.height(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def _capture_camera(self):
        if self._current_frame is None:
            return
        img = Image.fromarray(self._current_frame)
        self._classify_and_show("camera_capture", "摄像头", img)

    # ── Mode 3: Video ────────────────────────────────────────────

    def _open_video(self):
        path, _ = QFileDialog.getOpenFileName(self, "打开视频", "", "Videos (*.mp4 *.avi *.mov *.mkv *.wmv)")
        if not path:
            return
        self._video_path = path
        self.lbl_video_path.setText(os.path.basename(path))
        self.btn_vid_play.setEnabled(True)

    def _toggle_video(self):
        if self._video_thread and self._video_thread.isRunning():
            self._stop_video()
        else:
            self._start_video()

    def _start_video(self):
        self._video_frame_count = 0
        self._video_thread = VideoThread(self._video_path)
        self._video_thread.frame_ready.connect(self._on_video_frame)
        self._video_thread.finished.connect(self._on_video_finished)
        self._video_thread.start()
        self.btn_vid_play.setText("暂停")
        self.btn_vid_capture.setEnabled(True)

    def _stop_video(self):
        if self._video_thread:
            self._video_thread.stop()
            self._video_thread = None
        self.btn_vid_play.setText("播放")
        self.btn_vid_capture.setEnabled(False)

    def _on_video_frame(self, frame: np.ndarray):
        self._current_frame = frame
        self._video_frame_count += 1
        h, w, ch = frame.shape
        qimg = QImage(frame.data, w, h, ch * w, QImage.Format_RGB888)
        self.img_label.setPixmap(QPixmap.fromImage(qimg).scaled(
            self.img_label.width(), self.img_label.height(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
        # Classify every 5th frame
        if self._video_frame_count % 5 == 0:
            img = Image.fromarray(frame)
            self._classify_and_show("video_frame", "视频文件", img)

    def _on_video_finished(self):
        self._stop_video()
        self.status_bar.showMessage("视频播放完毕", 3000)

    def _capture_video(self):
        if self._current_frame is None:
            return
        img = Image.fromarray(self._current_frame)
        self._classify_and_show("video_capture", "视频文件", img)

    # ── Classification ───────────────────────────────────────────

    def _classify_and_show(self, image_path: str, source: str, pil_img=None, update_ui=True):
        if not self._model_ok:
            return
        if pil_img is None:
            pil_img = Image.open(image_path)
        try:
            top3 = self.classifier.classify(pil_img)
        except Exception as e:
            QMessageBox.critical(self, "识别失败", str(e))
            return
        # Threshold check
        if top3[0][1] < self._conf_threshold:
            if self._last_top3 is not None:
                # Keep previous result, only update display
                top3_for_display = self._last_top3
            else:
                top3_for_display = None
            if update_ui:
                self._display_results(top3_for_display, below_threshold=True)
            return
        self._last_top3 = top3
        insert(image_path, top3, source)
        if update_ui:
            self._display_results(top3, pil_img)

    def _display_results(self, top3: list, pil_img=None, below_threshold=False):
        if below_threshold:
            if top3 is None:
                self.result_name_labels[0].setText("未检测到害虫（置信度低于阈值）")
                self.result_conf_bars[0].setValue(0)
                for i in range(1, 3):
                    self.result_name_labels[i].setText(f"Top {i+1}: —")
                    self.result_conf_bars[i].setValue(0)
            else:
                self.result_name_labels[0].setText("⚠ 当前帧置信度不足，保留上次结果")
                self.result_conf_bars[0].setValue(0)
                for i, (name, conf) in enumerate(top3):
                    pct = int(conf * 100)
                    self.result_name_labels[i].setText(f"{name}  —  {conf:.2%}")
                    self.result_conf_bars[i].setValue(pct)
                for i in range(len(top3), 3):
                    self.result_name_labels[i].setText(f"Top {i+1}: —")
                    self.result_conf_bars[i].setValue(0)
            self.status_bar.showMessage("未检测到害虫", 3000)
            return
        for i, (name, conf) in enumerate(top3):
            pct = int(conf * 100)
            self.result_name_labels[i].setText(f"{name}  —  {conf:.2%}")
            self.result_conf_bars[i].setValue(pct)
        for i in range(len(top3), 3):
            self.result_name_labels[i].setText(f"Top {i+1}: —")
            self.result_conf_bars[i].setValue(0)
        self.status_bar.showMessage(f"识别完成: {top3[0][0]} ({top3[0][1]:.2%})", 5000)

    def _clear_results(self):
        for i in range(3):
            self.result_name_labels[i].setText(f"Top {i+1}: —")
            self.result_conf_bars[i].setValue(0)
        self._last_top3 = None

    # ── Helpers ──────────────────────────────────────────────────

    def _on_threshold_changed(self, value: int):
        self._conf_threshold = value / 100.0
        self.lbl_threshold.setText(f"{value}%")

    def _pil_to_pixmap(self, pil_img: Image.Image) -> QPixmap:
        """Convert PIL Image to QPixmap."""
        img = pil_img.convert("RGB")
        data = img.tobytes("raw", "RGB")
        qimg = QImage(data, img.width, img.height, img.width * 3, QImage.Format_RGB888)
        return QPixmap.fromImage(qimg)

    def _show_pixmap(self, pix: QPixmap):
        self.img_label.setPixmap(pix.scaled(
            self.img_label.width(), self.img_label.height(),
            Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def _show_advice(self):
        if not self._last_top3:
            QMessageBox.information(self, "提示", "请先进行识别")
            return
        name = self._last_top3[0][0]
        advice = get_advice(name)
        dlg = AdviceWindow(name, advice, self)
        dlg.exec_()

    def _open_history(self):
        self._history_win = HistoryWindow()
        self._history_win.show()

    def closeEvent(self, event):
        self._stop_camera()
        self._stop_video()
        event.accept()
