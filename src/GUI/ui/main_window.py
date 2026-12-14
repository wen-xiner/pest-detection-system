"""Main window — mode switching, inference orchestration, result display."""
import os
import sys
import time

import cv2
import numpy as np
from PIL import Image
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QFileDialog, QProgressBar, QGroupBox,
    QButtonGroup, QMessageBox, QStatusBar, QFrame, QSizePolicy,
    QGraphicsDropShadowEffect,
)
from PyQt5.QtCore import (
    Qt, QThread, pyqtSignal, QMutex, QTimer,
    QPropertyAnimation, QEasingCurve, QEvent, QObject, QPoint,
)
from PyQt5.QtGui import QPixmap, QImage, QColor

from classifier import PestClassifier
from database import init_db, insert
from pest_advisor import get_advice
from ui.advice_window import AdviceWindow
from ui.history_window import HistoryWindow

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "..", "models", "best_fp16.tflite")
CLASS_NAMES_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "resources", "class_names_zh.txt")
MODEL_PATH = os.path.normpath(MODEL_PATH)
CLASS_NAMES_PATH = os.path.normpath(CLASS_NAMES_PATH)

# ── Chinese error message mapping ─────────────────────────────────────
_ERROR_ZH = {
    "FileNotFoundError": "模型文件未找到，请确认已下载模型文件并放置在正确路径。",
    "ImportError": "缺少必要的依赖库，请运行 pip install tensorflow-cpu 安装。",
    "ValueError": "模型格式不正确或已损坏，请重新导出模型。",
    "RuntimeError": "模型加载失败，请检查模型文件是否完整。",
}


def _to_chinese_error(exc: Exception) -> str:
    """Convert technical exception to user-friendly Chinese message."""
    cls_name = type(exc).__name__
    if cls_name in _ERROR_ZH:
        return _ERROR_ZH[cls_name]
    return f"识别失败：{exc}"


# ── Inline style constants (avoids Qt :checked pseudo-state glitches) ──
_PRIMARY_STYLE = (
    "background-color: #D4993C; color: #FFFFFF; border: none;"
    "border-radius: 20px; padding: 7px 20px; font-size: 10pt; font-weight: bold;"
)
_DANGER_STYLE = (
    "background-color: #C44536; color: #FFFFFF; border: none;"
    "border-radius: 20px; padding: 7px 20px; font-size: 10pt; font-weight: bold;"
)
_DEFAULT_BTN_STYLE = (
    "background-color: #FFFFFF; color: #3D2B1A; border: 1px solid #D9CEBF;"
    "border-radius: 20px; padding: 7px 20px; font-size: 10pt;"
)


# ── Hover animation helper ────────────────────────────────────────────

class HoverEffect(QObject):
    """Adds a float-up shadow animation to any QPushButton on hover."""

    def __init__(self, parent: QPushButton):
        super().__init__(parent)
        self._btn = parent
        self._shadow = QGraphicsDropShadowEffect()
        self._shadow.setColor(QColor(0, 0, 0, 60))
        self._shadow.setBlurRadius(0)
        self._shadow.setOffset(0, 0)
        self._btn.setGraphicsEffect(self._shadow)
        # Animations
        self._blur_anim = QPropertyAnimation(self._shadow, b"blurRadius")
        self._blur_anim.setDuration(250)
        self._blur_anim.setEasingCurve(QEasingCurve.OutCubic)
        self._offset_anim = QPropertyAnimation(self._shadow, b"offset")
        self._offset_anim.setDuration(250)
        self._offset_anim.setEasingCurve(QEasingCurve.OutCubic)
        # Install self as event filter
        self._btn.installEventFilter(self)

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Enter:
            self._blur_anim.stop()
            self._blur_anim.setStartValue(self._shadow.blurRadius())
            self._blur_anim.setEndValue(18)
            self._blur_anim.start()
            self._offset_anim.stop()
            self._offset_anim.setStartValue(self._shadow.offset())
            self._offset_anim.setEndValue(QPoint(0, 4))
            self._offset_anim.start()
        elif event.type() == QEvent.Leave:
            self._blur_anim.stop()
            self._blur_anim.setStartValue(self._shadow.blurRadius())
            self._blur_anim.setEndValue(0)
            self._blur_anim.start()
            self._offset_anim.stop()
            self._offset_anim.setStartValue(self._shadow.offset())
            self._offset_anim.setEndValue(QPoint(0, 0))
            self._offset_anim.start()
        return False


# ── Camera Thread ─────────────────────────────────────────────────────

class CameraThread(QThread):
    """Captures camera frames in a background thread."""
    frame_ready = pyqtSignal(np.ndarray)
    fps_updated = pyqtSignal(float)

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
        last_time = time.time()
        frame_count = 0
        while self._running:
            ret, frame = cap.read()
            if ret:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                self.frame_ready.emit(rgb)
                frame_count += 1
                now = time.time()
                if now - last_time >= 1.0:
                    self.fps_updated.emit(frame_count / (now - last_time))
                    frame_count = 0
                    last_time = now
            self.msleep(33)
        cap.release()

    def stop(self):
        self._mutex.lock()
        self._running = False
        self._mutex.unlock()
        self.wait(3000)


# ── Video Thread ──────────────────────────────────────────────────────

class VideoThread(QThread):
    """Reads video frames in a background thread."""
    frame_ready = pyqtSignal(np.ndarray)
    finished = pyqtSignal()
    progress_updated = pyqtSignal(int, int)  # current_frame, total_frames

    def __init__(self, video_path: str):
        super().__init__()
        self.video_path = video_path
        self._running = False

    def run(self):
        cap = cv2.VideoCapture(self.video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self._running = True
        frame_idx = 0
        while self._running:
            ret, frame = cap.read()
            if not ret:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            self.frame_ready.emit(rgb)
            frame_idx += 1
            self.progress_updated.emit(frame_idx, total)
            self.msleep(int(1000.0 / fps))
        cap.release()
        self.finished.emit()

    def stop(self):
        self._running = False
        self.wait(3000)


# ── Main Window ───────────────────────────────────────────────────────

class MainWindow(QMainWindow):

    logout_requested = pyqtSignal()

    def __init__(self):
        super().__init__()
        self.setWindowTitle("害虫识别系统 — 稻田晨光")
        self.setMinimumSize(800, 600)
        self.resize(1024, 768)
        self._logged_in_user = None

        init_db()

        try:
            self.classifier = PestClassifier(MODEL_PATH, CLASS_NAMES_PATH)
            self._model_ok = True
        except Exception as e:
            QMessageBox.critical(self, "模型加载失败", _to_chinese_error(e))
            self._model_ok = False

        self._camera_thread = None
        self._video_thread = None
        self._current_frame = None
        self._batch_files = []
        self._batch_idx = 0
        self._last_top3 = None
        self._video_frame_count = 0
        self._camera_fps = 0.0
        self._conf_threshold = 0.60  # "标准" 默认

        self._build_ui()
        # Set initial state directly (avoid signal-triggered layout before show)
        self._apply_initial_state()

    def _apply_initial_state(self):
        """Set initial visibility before show() to prevent layout glitches."""
        for w in [self.ctrl_single, self.ctrl_folder, self.ctrl_camera, self.ctrl_video]:
            w.setVisible(False)
        self.ctrl_single.setVisible(True)
        # Force mode 0 & threshold default active styles (avoid QSS :checked glitch)
        self._btn_modes[0].setChecked(True)
        self._btn_modes[0].setStyleSheet(
            "background-color: #D4993C; color: #FFFFFF; border: 1px solid #D4993C;"
            "border-radius: 20px; padding: 8px 18px; font-size: 10pt; font-weight: bold;"
        )
        active_th = (
            "background-color: #D4993C; color: #FFFFFF; border: 1px solid #D4993C;"
            "border-radius: 16px; padding: 5px 16px; font-size: 9pt; font-weight: bold;"
        )
        self._threshold_btns[1][0].setStyleSheet(active_th)
        self._show_empty_preview()
        self._clear_results()

    # ── UI construction ──────────────────────────────────────────

    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(12, 12, 12, 8)
        root.setSpacing(8)

        # ═══════════════════════════════════════════════════════════
        # TOP TOOLBAR — mode buttons + threshold
        # ═══════════════════════════════════════════════════════════
        toolbar = QWidget()
        toolbar.setObjectName("filter_bar")  # reuse white card style
        tb = QHBoxLayout(toolbar)
        tb.setContentsMargins(12, 10, 12, 10)
        tb.setSpacing(16)

        # Mode selector
        self._mode_btn_group = QButtonGroup(self)
        self._mode_btn_group.setExclusive(True)
        self._btn_modes = []
        mode_widget = QWidget()
        mode_widget.setStyleSheet("background: transparent;")
        ml = QHBoxLayout(mode_widget)
        ml.setContentsMargins(0, 0, 0, 0)
        ml.setSpacing(6)
        modes = ["🖼 单张", "📁 批量", "📷 摄像", "🎬 视频"]
        for i, name in enumerate(modes):
            btn = QPushButton(name)
            btn.setObjectName("btnMode")
            btn.setCheckable(True)
            btn.setCursor(Qt.PointingHandCursor)
            btn.setToolTip(["单张图片识别", "文件夹批量识别", "摄像头实时识别", "视频文件识别"][i])
            self._mode_btn_group.addButton(btn, i)
            self._btn_modes.append(btn)
            ml.addWidget(btn)
        tb.addWidget(mode_widget)

        # Separator
        sep = QFrame()
        sep.setFrameShape(QFrame.VLine)
        sep.setStyleSheet("color: #E5DFD5; background: #E5DFD5; max-width: 1px;")
        tb.addWidget(sep)

        # Threshold
        th_widget = QWidget()
        th_widget.setStyleSheet("background: transparent;")
        thl = QHBoxLayout(th_widget)
        thl.setContentsMargins(0, 0, 0, 0)
        thl.setSpacing(6)
        th_label = QLabel("严格度")
        th_label.setStyleSheet("font-size: 10pt; font-weight: bold; color: #5C4A32; background: transparent;")
        thl.addWidget(th_label)
        self._threshold_group = QButtonGroup(self)
        self._threshold_group.setExclusive(True)
        self._threshold_btns = []
        for label, value, tip in [
            ("宽松", 0.40, "结果较多，可能包含误判"),
            ("标准", 0.60, "平衡准确率和检出率"),
            ("严格", 0.80, "仅显示高度确定的害虫"),
        ]:
            btn = QPushButton(label)
            btn.setObjectName("btn_threshold")
            btn.setCheckable(True)
            btn.setCursor(Qt.PointingHandCursor)
            btn.setToolTip(tip)
            self._threshold_group.addButton(btn)
            self._threshold_btns.append((btn, value))
            thl.addWidget(btn)
        tb.addWidget(th_widget)
        tb.addStretch()

        # User info + logout
        self._lbl_user = QLabel("👤 —")
        self._lbl_user.setStyleSheet(
            "font-size: 10pt; font-weight: bold; color: #5C4A32;"
            "background-color: #FFF9EE; border: 1px solid #E5D0A8;"
            "border-radius: 14px; padding: 6px 16px;"
        )
        tb.addWidget(self._lbl_user)
        btn_logout = QPushButton("退出登录")
        btn_logout.setStyleSheet(_DANGER_STYLE)
        btn_logout.setCursor(Qt.PointingHandCursor)
        btn_logout.clicked.connect(self._on_logout)
        tb.addWidget(btn_logout)

        root.addWidget(toolbar)

        # ═══════════════════════════════════════════════════════════
        # BODY — left: preview, right: controls + results
        # ═══════════════════════════════════════════════════════════
        body = QHBoxLayout()
        body.setSpacing(12)

        # ── LEFT: Preview ──────────────────────────────────────
        left_panel = QVBoxLayout()
        left_panel.setSpacing(6)

        self.preview_container = QFrame()
        self.preview_container.setObjectName("preview_card")
        pc_layout = QVBoxLayout(self.preview_container)
        pc_layout.setContentsMargins(0, 0, 0, 0)

        self.img_label = QLabel()
        self.img_label.setAlignment(Qt.AlignCenter)
        self.img_label.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        # Empty state
        self._empty_widget = QWidget()
        ev = QVBoxLayout(self._empty_widget)
        ev.setAlignment(Qt.AlignCenter)
        ev.setSpacing(8)
        empty_icon = QLabel("🌾")
        empty_icon.setAlignment(Qt.AlignCenter)
        empty_icon.setStyleSheet("font-size: 36pt; background: transparent;")
        ev.addWidget(empty_icon)
        empty_hint = QLabel("选择图片或摄像头开始识别")
        empty_hint.setAlignment(Qt.AlignCenter)
        empty_hint.setStyleSheet("font-size: 11pt; color: #BFB8AD; background: transparent;")
        ev.addWidget(empty_hint)

        pc_layout.addWidget(self.img_label)
        pc_layout.addWidget(self._empty_widget)
        self._empty_widget.setVisible(True)
        self.img_label.setVisible(False)

        # Status overlay
        self._status_overlay = QLabel("", self.preview_container)
        self._status_overlay.setObjectName("status_overlay")
        self._status_overlay.setVisible(False)
        self._status_overlay.move(8, 8)

        left_panel.addWidget(self.preview_container, 1)
        left_panel.setStretch(0, 1)

        # Progress bar
        self.progress = QProgressBar()
        self.progress.setVisible(False)
        left_panel.addWidget(self.progress)

        body.addLayout(left_panel, 3)

        # ── RIGHT: Controls + Results ──────────────────────────
        right_panel = QWidget()
        right_panel.setFixedWidth(350)
        right_panel.setStyleSheet("background: transparent;")
        rp = QVBoxLayout(right_panel)
        rp.setContentsMargins(0, 0, 0, 0)
        rp.setSpacing(8)

        # Mode-specific controls
        self.ctrl_stack = QWidget()
        ctrl_stack_style = "background: #FFFFFF; border: 1px solid #E5DFD5; border-radius: 10px;"
        self.ctrl_stack.setStyleSheet(ctrl_stack_style)
        ctrl_layout = QVBoxLayout(self.ctrl_stack)
        ctrl_layout.setContentsMargins(10, 8, 10, 8)
        ctrl_layout.setSpacing(6)

        # Mode 0: Single
        self.ctrl_single = QWidget()
        self.ctrl_single.setStyleSheet("background: transparent;")
        ssl = QVBoxLayout(self.ctrl_single)
        ssl.setContentsMargins(0, 0, 0, 0)
        ssl.setSpacing(6)
        self.btn_single = QPushButton("📷 选择图片")
        self.btn_single.setCursor(Qt.PointingHandCursor)
        ssl.addWidget(self.btn_single)
        self.lbl_single_path = QLabel("未选择图片")
        self.lbl_single_path.setWordWrap(True)
        self.lbl_single_path.setStyleSheet("color: #8C7D6B; font-size: 9pt; background: transparent;")
        ssl.addWidget(self.lbl_single_path)
        self.btn_single_run = QPushButton("🔍 开始识别")
        self.btn_single_run.setStyleSheet(_PRIMARY_STYLE)
        self.btn_single_run.setEnabled(False)
        self.btn_single_run.setCursor(Qt.PointingHandCursor)
        ssl.addWidget(self.btn_single_run)
        ctrl_layout.addWidget(self.ctrl_single)

        # Mode 1: Folder
        self.ctrl_folder = QWidget()
        self.ctrl_folder.setStyleSheet("background: transparent;")
        sfl = QVBoxLayout(self.ctrl_folder)
        sfl.setContentsMargins(0, 0, 0, 0)
        sfl.setSpacing(6)
        self.btn_folder = QPushButton("📁 选择文件夹")
        self.btn_folder.setCursor(Qt.PointingHandCursor)
        sfl.addWidget(self.btn_folder)
        self.lbl_folder_path = QLabel("未选择文件夹")
        self.lbl_folder_path.setWordWrap(True)
        self.lbl_folder_path.setStyleSheet("color: #8C7D6B; font-size: 9pt; background: transparent;")
        sfl.addWidget(self.lbl_folder_path)
        self.btn_batch_run = QPushButton("▶ 开始批量识别")
        self.btn_batch_run.setStyleSheet(_PRIMARY_STYLE)
        self.btn_batch_run.setEnabled(False)
        self.btn_batch_run.setCursor(Qt.PointingHandCursor)
        sfl.addWidget(self.btn_batch_run)
        ctrl_layout.addWidget(self.ctrl_folder)

        # Mode 2: Camera
        self.ctrl_camera = QWidget()
        self.ctrl_camera.setStyleSheet("background: transparent;")
        scl = QVBoxLayout(self.ctrl_camera)
        scl.setContentsMargins(0, 0, 0, 0)
        scl.setSpacing(6)
        self.btn_cam_start = QPushButton("📹 打开摄像头")
        self.btn_cam_start.setStyleSheet(_PRIMARY_STYLE)
        self.btn_cam_start.setCursor(Qt.PointingHandCursor)
        scl.addWidget(self.btn_cam_start)
        self.lbl_cam_status = QLabel("摄像头未开启")
        self.lbl_cam_status.setStyleSheet("color: #8C7D6B; font-size: 9pt; background: transparent;")
        scl.addWidget(self.lbl_cam_status)
        self.btn_cam_capture = QPushButton("📸 拍照识别")
        self.btn_cam_capture.setEnabled(False)
        self.btn_cam_capture.setCursor(Qt.PointingHandCursor)
        scl.addWidget(self.btn_cam_capture)
        ctrl_layout.addWidget(self.ctrl_camera)

        # Mode 3: Video
        self.ctrl_video = QWidget()
        self.ctrl_video.setStyleSheet("background: transparent;")
        svl = QVBoxLayout(self.ctrl_video)
        svl.setContentsMargins(0, 0, 0, 0)
        svl.setSpacing(6)
        self.btn_vid_open = QPushButton("🎬 打开视频文件")
        self.btn_vid_open.setCursor(Qt.PointingHandCursor)
        svl.addWidget(self.btn_vid_open)
        self.lbl_video_path = QLabel("未打开视频")
        self.lbl_video_path.setWordWrap(True)
        self.lbl_video_path.setStyleSheet("color: #8C7D6B; font-size: 9pt; background: transparent;")
        svl.addWidget(self.lbl_video_path)
        play_row = QHBoxLayout()
        self.btn_vid_play = QPushButton("▶ 播放")
        self.btn_vid_play.setEnabled(False)
        self.btn_vid_play.setStyleSheet(_PRIMARY_STYLE)
        self.btn_vid_play.setCursor(Qt.PointingHandCursor)
        play_row.addWidget(self.btn_vid_play)
        self.btn_vid_capture = QPushButton("截帧识别")
        self.btn_vid_capture.setEnabled(False)
        self.btn_vid_capture.setCursor(Qt.PointingHandCursor)
        play_row.addWidget(self.btn_vid_capture)
        svl.addLayout(play_row)
        ctrl_layout.addWidget(self.ctrl_video)

        rp.addWidget(self.ctrl_stack)

        # ── Results ────────────────────────────────────────────
        result_group = QGroupBox("识别结果")
        rl = QVBoxLayout(result_group)
        rl.setSpacing(6)
        rl.setContentsMargins(10, 16, 10, 10)

        self.result_cards = []
        self.result_name_labels = []
        self.result_conf_bars = []
        for i in range(3):
            card = QFrame()
            card.setObjectName(f"result_card_{i + 1}")
            card_layout = QHBoxLayout(card)
            card_layout.setContentsMargins(8, 6, 8, 6)
            card_layout.setSpacing(10)

            rank = QLabel(str(i + 1))
            rank.setObjectName(f"rank_badge_{i + 1}")
            rank.setAlignment(Qt.AlignCenter)
            card_layout.addWidget(rank)

            name_lbl = QLabel(f"Top {i+1}: —")
            name_lbl.setStyleSheet("font-size: 11pt; font-weight: bold; color: #3D2B1A; background: transparent;")
            name_lbl.setWordWrap(True)
            card_layout.addWidget(name_lbl, 1)

            conf_bar = QProgressBar()
            conf_bar.setObjectName("conf_bar")
            conf_bar.setRange(0, 100)
            conf_bar.setValue(0)
            conf_bar.setMaximumWidth(100)
            conf_bar.setTextVisible(False)
            card_layout.addWidget(conf_bar)

            self.result_cards.append(card)
            self.result_name_labels.append(name_lbl)
            self.result_conf_bars.append(conf_bar)
            rl.addWidget(card)

        rp.addWidget(result_group)

        # ── Action buttons ─────────────────────────────────────
        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        self.btn_advice = QPushButton("🌱 防治建议")
        self.btn_advice.setStyleSheet(_PRIMARY_STYLE)
        self.btn_advice.setCursor(Qt.PointingHandCursor)
        btn_row.addWidget(self.btn_advice, 1)
        self.btn_history = QPushButton("📋 历史记录")
        self.btn_history.setCursor(Qt.PointingHandCursor)
        btn_row.addWidget(self.btn_history, 1)
        rp.addLayout(btn_row)

        rp.addStretch()
        body.addWidget(right_panel)

        root.addLayout(body, 1)

        # ── Status bar ──
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("🌾 就绪 — 选择识别方式开始")

        # ── Wire signals ── (same as before)
        for i, btn in enumerate(self._btn_modes):
            btn.clicked.connect(lambda checked, idx=i: self._switch_mode(idx) if checked else None)
        self.btn_single.clicked.connect(self._open_single_image)
        self.btn_single_run.clicked.connect(self._run_single)
        self.btn_folder.clicked.connect(self._open_folder)
        self.btn_batch_run.clicked.connect(self._run_batch)
        self.btn_cam_start.clicked.connect(self._toggle_camera)
        self.btn_cam_capture.clicked.connect(self._capture_camera)
        self.btn_vid_open.clicked.connect(self._open_video)
        self.btn_vid_play.clicked.connect(self._toggle_video)
        self.btn_vid_capture.clicked.connect(self._capture_video)
        self.btn_advice.clicked.connect(self._show_advice)
        self.btn_history.clicked.connect(self._open_history)
        for btn, val in self._threshold_btns:
            btn.clicked.connect(lambda checked, v=val: self._on_threshold_changed(v) if checked else None)

        # ── Install hover float-up effects on all buttons ──
        hover_targets = (
            [self.btn_single, self.btn_single_run, self.btn_folder,
             self.btn_batch_run, self.btn_cam_start, self.btn_cam_capture,
             self.btn_vid_open, self.btn_vid_play, self.btn_vid_capture,
             self.btn_advice, self.btn_history]
            + self._btn_modes
            + [b for b, _ in self._threshold_btns]
        )
        for btn in hover_targets:
            HoverEffect(btn)

    # ── Mode switching ───────────────────────────────────────────

    def _switch_mode(self, idx):
        widgets = [self.ctrl_single, self.ctrl_folder, self.ctrl_camera, self.ctrl_video]
        for i, w in enumerate(widgets):
            w.setVisible(i == idx)
        # Force-refresh button styles after QButtonGroup toggling
        for i, btn in enumerate(self._btn_modes):
            if i == idx:
                btn.setStyleSheet(
                    "background-color: #D4993C; color: #FFFFFF; border: 1px solid #D4993C;"
                    "border-radius: 20px; padding: 8px 18px; font-size: 10pt; font-weight: bold;"
                )
            else:
                btn.setStyleSheet("")  # reset to QSS defaults
        self._stop_camera()
        self._stop_video()
        self._show_empty_preview()
        self._clear_results()
        self._status_overlay.setVisible(False)

    # ── Mode 0: Single image ─────────────────────────────────────

    def _open_single_image(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择图片", "", "Images (*.png *.jpg *.jpeg *.bmp *.tiff *.webp)")
        if not path:
            return
        self._single_path = path
        self.lbl_single_path.setText(f"📷 {os.path.basename(path)} — 点击「开始识别」确认")
        pix = QPixmap(path)
        self._show_pixmap(pix)
        self._clear_results()
        self.btn_single_run.setEnabled(True)
        self.status_bar.showMessage(f"已加载：{os.path.basename(path)}", 3000)

    def _run_single(self):
        if not hasattr(self, '_single_path') or not self._single_path:
            return
        self._classify_and_show(self._single_path, "单张图片")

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
        self.lbl_folder_path.setText(f"{os.path.basename(folder)} （{len(files)} 张图片）")
        self.btn_batch_run.setEnabled(True)

    def _run_batch(self):
        if not self._batch_files:
            return
        self.btn_batch_run.setEnabled(False)
        self.progress.setVisible(True)
        self.progress.setMaximum(len(self._batch_files))
        for i, f in enumerate(self._batch_files):
            self.progress.setValue(i + 1)
            self.status_bar.showMessage(f"处理中 ({i + 1}/{len(self._batch_files)}): {os.path.basename(f)}")
            try:
                img = Image.open(f)
                pix = self._pil_to_pixmap(img)
                # Show image immediately in preview
                self._show_empty_widget(False)
                container_w = self.preview_container.width() or 400
                container_h = self.preview_container.height() or 300
                self.img_label.setPixmap(pix.scaled(
                    container_w - 8, container_h - 8,
                    Qt.KeepAspectRatio, Qt.SmoothTransformation))
                self.img_label.repaint()
                QApplication.processEvents()
                self._classify_and_show(f, "文件夹批量", img)
            except Exception as e:
                print(f"[ERROR] {f}: {e}")
        self.progress.setVisible(False)
        self.btn_batch_run.setEnabled(True)
        self.status_bar.showMessage(f"✅ 批量识别完成，共 {len(self._batch_files)} 张", 5000)

    # ── Mode 2: Camera ───────────────────────────────────────────

    def _toggle_camera(self):
        if self._camera_thread and self._camera_thread.isRunning():
            self._stop_camera()
        else:
            self._start_camera()

    def _start_camera(self):
        self._camera_thread = CameraThread(0)
        self._camera_thread.frame_ready.connect(self._on_camera_frame)
        self._camera_thread.fps_updated.connect(self._on_camera_fps)
        self._camera_thread.start()
        self.btn_cam_start.setText("关闭摄像头")
        self.btn_cam_start.setStyleSheet(_DANGER_STYLE)
        self.btn_cam_capture.setEnabled(True)
        self.lbl_cam_status.setText("📹 摄像头运行中")
        self.lbl_cam_status.setStyleSheet("color: #6B8E4E; font-weight: bold; font-size: 9pt;")
        self._status_overlay.setVisible(True)

    def _stop_camera(self):
        if self._camera_thread:
            self._camera_thread.stop()
            self._camera_thread = None
        self.btn_cam_start.setText("打开摄像头")
        self.btn_cam_start.setStyleSheet(_PRIMARY_STYLE)
        self.btn_cam_capture.setEnabled(False)
        self.lbl_cam_status.setText("摄像头未开启")
        self.lbl_cam_status.setStyleSheet("color: #8C7D6B; font-size: 9pt;")
        self._status_overlay.setVisible(False)
        self._camera_fps = 0.0

    def _on_camera_frame(self, frame: np.ndarray):
        self._current_frame = frame
        h, w, ch = frame.shape
        qimg = QImage(frame.data, w, h, ch * w, QImage.Format_RGB888)
        self._show_empty_widget(False)
        self.img_label.setPixmap(QPixmap.fromImage(qimg).scaled(
            self.img_label.width(), self.img_label.height(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
        # Update overlay
        self._status_overlay.setText(f"  📹 {self._camera_fps:.0f} FPS  ")

    def _on_camera_fps(self, fps: float):
        self._camera_fps = fps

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
        self._video_thread.progress_updated.connect(self._on_video_progress)
        self._video_thread.start()
        self.btn_vid_play.setText("⏸ 暂停")
        self.btn_vid_play.setStyleSheet(_DANGER_STYLE)
        self.btn_vid_capture.setEnabled(True)
        self._status_overlay.setVisible(True)

    def _stop_video(self):
        if self._video_thread:
            self._video_thread.stop()
            self._video_thread = None
        self.btn_vid_play.setText("▶ 播放")
        self.btn_vid_play.setStyleSheet(_PRIMARY_STYLE)
        self.btn_vid_capture.setEnabled(False)
        self._status_overlay.setVisible(False)

    def _on_video_frame(self, frame: np.ndarray):
        self._current_frame = frame
        self._video_frame_count += 1
        h, w, ch = frame.shape
        qimg = QImage(frame.data, w, h, ch * w, QImage.Format_RGB888)
        self._show_empty_widget(False)
        self.img_label.setPixmap(QPixmap.fromImage(qimg).scaled(
            self.img_label.width(), self.img_label.height(), Qt.KeepAspectRatio, Qt.SmoothTransformation))
        # Classify every 5th frame
        if self._video_frame_count % 5 == 0:
            img = Image.fromarray(frame)
            self._classify_and_show("video_frame", "视频文件", img)

    def _on_video_progress(self, current: int, total: int):
        pct = int(current / max(total, 1) * 100)
        self._status_overlay.setText(f"  🎬 {current}/{total} ({pct}%)  ")

    def _on_video_finished(self):
        self._stop_video()
        self.status_bar.showMessage("✅ 视频播放完毕", 3000)

    def _capture_video(self):
        if self._current_frame is None:
            return
        img = Image.fromarray(self._current_frame)
        self._classify_and_show("video_capture", "视频文件", img)

    # ── Classification ───────────────────────────────────────────

    def _classify_and_show(self, image_path: str, source: str, pil_img=None):
        if not self._model_ok:
            return
        if pil_img is None:
            try:
                pil_img = Image.open(image_path)
            except Exception as e:
                QMessageBox.critical(self, "读取图片失败", _to_chinese_error(e))
                return
        try:
            top3 = self.classifier.classify(pil_img)
        except Exception as e:
            QMessageBox.critical(self, "识别失败", _to_chinese_error(e))
            return
        # Threshold check
        if top3[0][1] < self._conf_threshold:
            if self._last_top3 is not None:
                top3_for_display = self._last_top3
            else:
                top3_for_display = None
            self._display_results(top3_for_display, below_threshold=True)
            return
        self._last_top3 = top3
        insert(image_path, top3, source)
        self._display_results(top3)

    def _display_results(self, top3: list, below_threshold=False):
        if below_threshold:
            if top3 is None:
                self.result_name_labels[0].setText("🔍 未检测到害虫（置信度低于阈值）")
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
            self.status_bar.showMessage("🔍 未检测到害虫", 3000)
            return

        for i, (name, conf) in enumerate(top3):
            pct = int(conf * 100)
            emoji = ["🥇", "🥈", "🥉"][i] if i < 3 else ""
            self.result_name_labels[i].setText(f"{emoji} {name}  —  {conf:.2%}")
            self.result_conf_bars[i].setValue(pct)
        for i in range(len(top3), 3):
            self.result_name_labels[i].setText(f"Top {i+1}: —")
            self.result_conf_bars[i].setValue(0)
        self.status_bar.showMessage(f"✅ 识别完成: {top3[0][0]} ({top3[0][1]:.2%})", 5000)

    def _clear_results(self):
        for i in range(3):
            self.result_name_labels[i].setText(f"Top {i+1}: —")
            self.result_conf_bars[i].setValue(0)
        self._last_top3 = None

    # ── Preview helpers ──────────────────────────────────────────

    def _show_empty_preview(self):
        """Show empty state, hide image."""
        self.img_label.setVisible(False)
        self._empty_widget.setVisible(True)

    def _show_empty_widget(self, visible: bool):
        """Toggle between empty state and image display."""
        self._empty_widget.setVisible(visible)
        self.img_label.setVisible(not visible)

    def _show_pixmap(self, pix: QPixmap):
        self._show_empty_widget(False)
        self.img_label.setPixmap(pix.scaled(
            self.img_label.width(), self.img_label.height(),
            Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def _pil_to_pixmap(self, pil_img: Image.Image) -> QPixmap:
        """Convert PIL Image to QPixmap."""
        img = pil_img.convert("RGB")
        data = img.tobytes("raw", "RGB")
        qimg = QImage(data, img.width, img.height, img.width * 3, QImage.Format_RGB888)
        return QPixmap.fromImage(qimg)

    # ── Slots ────────────────────────────────────────────────────

    def _on_threshold_changed(self, value: float):
        self._conf_threshold = value
        # Force-refresh threshold button styles
        active_style = (
            "background-color: #D4993C; color: #FFFFFF; border: 1px solid #D4993C;"
            "border-radius: 16px; padding: 5px 16px; font-size: 9pt; font-weight: bold;"
        )
        for btn, val in self._threshold_btns:
            btn.setStyleSheet(active_style if val == value else "")
        pct = int(value * 100)
        labels = {0.40: "宽松", 0.60: "标准", 0.80: "严格"}
        self.status_bar.showMessage(
            f"识别严格度已切换为「{labels.get(value, str(pct) + '%')}」（置信度 ≥ {pct}%）", 2000)

    def _show_advice(self):
        if not self._last_top3:
            QMessageBox.information(self, "提示", "请先进行识别，再查看防治建议。")
            return
        name = self._last_top3[0][0]
        advice = get_advice(name)
        dlg = AdviceWindow(name, advice, self)
        dlg.exec_()

    def _open_history(self):
        self._history_win = HistoryWindow()
        self._history_win.show()

    # ── Account ─────────────────────────────────────────────────

    def set_user(self, username: str):
        """Set the logged-in username shown in toolbar."""
        self._logged_in_user = username
        self._lbl_user.setText(f"👤 {username}")

    def _on_logout(self):
        ret = QMessageBox.question(
            self, "确认退出", "确定要退出当前账号吗？\n\n摄像头和视频将被关闭。",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No,
        )
        if ret != QMessageBox.Yes:
            return
        self._stop_camera()
        self._stop_video()
        self.logout_requested.emit()
        self.close()

    # ── Show event ──────────────────────────────────────────────

    def showEvent(self, event):
        super().showEvent(event)
        # Force layout recalculation on first show to fix initial layout glitches
        self.centralWidget().updateGeometry()
        self.centralWidget().layout().activate()

    def closeEvent(self, event):
        self._stop_camera()
        self._stop_video()
        event.accept()
