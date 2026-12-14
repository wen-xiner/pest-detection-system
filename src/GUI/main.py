"""Pest recognition GUI application entry point."""
import sys
import os

# Ensure E:/pest-detection-system/src/GUI is on sys.path for sibling imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from PyQt5.QtWidgets import QApplication
from PyQt5.QtGui import QFont

from ui.main_window import MainWindow
from ui.auth_window import AuthWindow

# ── Global Stylesheet ────────────────────────────────────────────────
# 「稻田晨光」主题 — 温暖泥土色调，稻谷金为主色，稻绿为辅助色。
# 设计理念：让农民用户感到熟悉和安全，而非冷冰冰的科技产品。

QSS = r"""
/* === Global === */
QWidget {
    background-color: #FBF7F0;
    color: #3D2B1A;
    font-family: "Microsoft YaHei", "Segoe UI", sans-serif;
    font-size: 10pt;
}

/* === PushButton === */
QPushButton {
    background-color: #FFFFFF;
    color: #3D2B1A;
    border: 1px solid #D9CEBF;
    border-radius: 20px;
    padding: 7px 20px;
    font-size: 10pt;
}
QPushButton:hover {
    background-color: #FFF5E5;
    border-color: #D4993C;
    color: #B87D2A;
}
QPushButton:pressed {
    background-color: #F5E1C0;
    border-color: #B87D2A;
}
QPushButton:disabled {
    background-color: #F5F2ED;
    color: #BFB8AD;
    border-color: #E5DFD5;
}

QPushButton#btnPrimary {
    background-color: #D4993C;
    color: #FFFFFF;
    border: none;
    font-weight: bold;
}
QPushButton#btnPrimary:hover {
    background-color: #C2892E;
}
QPushButton#btnPrimary:pressed {
    background-color: #B87D2A;
}
QPushButton#btnPrimary:disabled {
    background-color: #E5D0A8;
    color: #FFFFFF;
}

QPushButton#btnDanger {
    background-color: transparent;
    color: #C44536;
    border: 1px solid #C44536;
}
QPushButton#btnDanger:hover {
    background-color: #FDEDEC;
    color: #A8362A;
    border-color: #A8362A;
}
QPushButton#btnDanger:pressed {
    background-color: #FADBD8;
}

QPushButton#btnMode {
    background-color: #FFFFFF;
    color: #5C4A32;
    border: 1px solid #D9CEBF;
    border-radius: 20px;
    padding: 8px 18px;
    font-size: 10pt;
    font-weight: bold;
}
QPushButton#btnMode:checked {
    background-color: #D4993C;
    color: #FFFFFF;
    border-color: #D4993C;
}
QPushButton#btnMode:hover {
    background-color: #FFF5E5;
    border-color: #D4993C;
}
QPushButton#btnMode:checked:hover {
    background-color: #C2892E;
}

/* === GroupBox === */
QGroupBox {
    background-color: #FFFFFF;
    border: 1px solid #E5DFD5;
    border-radius: 12px;
    margin-top: 18px;
    padding: 22px 18px 18px 18px;
    font-weight: bold;
    font-size: 11pt;
}
QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 18px;
    top: 6px;
    padding: 0 10px;
    color: #B87D2A;
}

/* === Mode button group (flat segmented style) === */
QWidget#mode_bar {
    background-color: #FFFFFF;
    border: 1px solid #E5DFD5;
    border-radius: 12px;
    padding: 6px;
}

/* === RadioButton === */
QRadioButton {
    spacing: 8px;
    padding: 8px 14px;
    background: transparent;
    color: #5C4A32;
    font-weight: bold;
}
QRadioButton::indicator {
    width: 18px;
    height: 18px;
}
QRadioButton::indicator:checked {
    background-color: #D4993C;
    border: 2px solid #D4993C;
    border-radius: 9px;
}
QRadioButton::indicator:unchecked {
    background-color: #FFFFFF;
    border: 2px solid #BFB8AD;
    border-radius: 9px;
}

/* === TableWidget === */
QTableWidget {
    background-color: #FFFFFF;
    border: 1px solid #E5DFD5;
    border-radius: 12px;
    gridline-color: #F0EDE5;
    selection-background-color: #FFF5E5;
    selection-color: #3D2B1A;
    alternate-background-color: #FAF7F2;
}
QTableWidget::item {
    padding: 7px 12px;
    border-bottom: 1px solid #F5F2ED;
}
QTableWidget::item:selected {
    background-color: #F5E1C0;
    color: #5C3A1A;
}
QHeaderView::section {
    background-color: #FAF7F2;
    color: #5C4A32;
    padding: 10px 12px;
    border: none;
    border-bottom: 2px solid #D4993C;
    font-weight: bold;
    font-size: 10pt;
}

/* === ScrollBar === */
QScrollBar:vertical {
    background: transparent;
    width: 8px;
    margin: 0;
}
QScrollBar::handle:vertical {
    background: #D9CEBF;
    border-radius: 4px;
    min-height: 30px;
}
QScrollBar::handle:vertical:hover {
    background: #BFB8AD;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0;
}
QScrollBar:horizontal {
    background: transparent;
    height: 8px;
}
QScrollBar::handle:horizontal {
    background: #D9CEBF;
    border-radius: 4px;
    min-width: 30px;
}
QScrollBar::handle:horizontal:hover {
    background: #BFB8AD;
}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {
    width: 0;
}

/* === ProgressBar === */
QProgressBar {
    background-color: #E5DFD5;
    border: none;
    border-radius: 8px;
    height: 12px;
    text-align: center;
    font-size: 9pt;
    color: #5C4A32;
}
QProgressBar::chunk {
    background-color: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 #D9A84C, stop:1 #C2892E);
    border-radius: 7px;
}

/* === Slider === */
QSlider::groove:horizontal {
    background: #E5DFD5;
    height: 6px;
    border-radius: 3px;
}
QSlider::handle:horizontal {
    background: #D4993C;
    width: 18px;
    height: 18px;
    margin: -6px 0;
    border-radius: 9px;
}
QSlider::handle:horizontal:hover {
    background: #B87D2A;
}
QSlider::sub-page:horizontal {
    background: #E5D0A8;
    border-radius: 3px;
}

/* === LineEdit / DateEdit / ComboBox === */
QLineEdit, QDateEdit, QComboBox {
    background-color: #FFFFFF;
    border: 1px solid #D9CEBF;
    border-radius: 8px;
    padding: 6px 12px;
    font-size: 10pt;
}
QLineEdit:focus, QDateEdit:focus, QComboBox:focus {
    border-color: #D4993C;
}
QComboBox::drop-down {
    subcontrol-origin: padding;
    subcontrol-position: top right;
    width: 26px;
    border-left: 1px solid #E5DFD5;
    border-top-right-radius: 8px;
    border-bottom-right-radius: 8px;
}
QComboBox QAbstractItemView {
    background-color: #FFFFFF;
    border: 1px solid #E5DFD5;
    border-radius: 8px;
    selection-background-color: #FFF5E5;
    selection-color: #3D2B1A;
}

/* === StatusBar === */
QStatusBar {
    background-color: #FAF7F2;
    color: #8C7D6B;
    border-top: 1px solid #E5DFD5;
    padding: 3px 10px;
    font-size: 9pt;
}

/* === ScrollArea === */
QScrollArea {
    border: none;
}

/* === Preview area — empty state === */
QFrame#preview_card {
    background-color: #FFFFFF;
    border: 2px dashed #D9CEBF;
    border-radius: 16px;
}

/* === Result Card — Top-1 (gold tint) === */
QFrame#result_card_1 {
    background-color: #FFF9EE;
    border: 1px solid #E5D0A8;
    border-top: 3px solid #D4993C;
    border-radius: 12px;
    padding: 10px;
}

/* === Result Card — Top-2/3 (white) === */
QFrame#result_card_2, QFrame#result_card_3 {
    background-color: #FFFFFF;
    border: 1px solid #E5DFD5;
    border-radius: 12px;
    padding: 10px;
}

/* === Rank badge — Gold / Silver / Bronze === */
QLabel#rank_badge_1 {
    background-color: #D4993C;
    color: #FFFFFF;
    font-weight: bold;
    font-size: 12pt;
    border-radius: 15px;
    padding: 4px 0px;
    min-width: 30px;
    max-width: 30px;
    min-height: 30px;
    max-height: 30px;
}
QLabel#rank_badge_2 {
    background-color: #A5A0A0;
    color: #FFFFFF;
    font-weight: bold;
    font-size: 12pt;
    border-radius: 15px;
    padding: 4px 0px;
    min-width: 30px;
    max-width: 30px;
    min-height: 30px;
    max-height: 30px;
}
QLabel#rank_badge_3 {
    background-color: #B5835A;
    color: #FFFFFF;
    font-weight: bold;
    font-size: 12pt;
    border-radius: 15px;
    padding: 4px 0px;
    min-width: 30px;
    max-width: 30px;
    min-height: 30px;
    max-height: 30px;
}

/* === Confidence mini progress bar inside result card === */
QProgressBar#conf_bar {
    background-color: #E5DFD5;
    border: none;
    border-radius: 4px;
    height: 8px;
    text-align: left;
    font-size: 9pt;
}
QProgressBar#conf_bar::chunk {
    background-color: #D4993C;
    border-radius: 3px;
}

/* === Hazard badge in advice window === */
QLabel#hazard_extreme {
    background-color: #C44536;
    color: #FFFFFF;
    font-weight: bold;
    border-radius: 14px;
    padding: 5px 24px;
}
QLabel#hazard_high {
    background-color: #E07B39;
    color: #FFFFFF;
    font-weight: bold;
    border-radius: 14px;
    padding: 5px 24px;
}
QLabel#hazard_medium {
    background-color: #D4A43C;
    color: #FFFFFF;
    font-weight: bold;
    border-radius: 14px;
    padding: 5px 24px;
}
QLabel#hazard_low {
    background-color: #6B8E4E;
    color: #FFFFFF;
    font-weight: bold;
    border-radius: 14px;
    padding: 5px 24px;
}
QLabel#hazard_unknown {
    background-color: #A0988A;
    color: #FFFFFF;
    font-weight: bold;
    border-radius: 14px;
    padding: 5px 24px;
}

/* === Advice info card === */
QFrame#advice_card {
    background-color: #FFFFFF;
    border: 1px solid #E5DFD5;
    border-radius: 10px;
    padding: 10px 14px;
}
QFrame#advice_card:hover {
    border-color: #D9CEBF;
    background-color: #FDFAF5;
}

/* === Toolbar / Filter bar container === */
QWidget#filter_bar {
    background-color: #FFFFFF;
    border: 1px solid #E5DFD5;
    border-radius: 12px;
    padding: 8px 12px;
}

/* === Separator line === */
QFrame#toolbar_sep {
    color: #E5DFD5;
    background-color: #E5DFD5;
    max-width: 1px;
    min-width: 1px;
}

/* === Confidence threshold toggle buttons === */
QPushButton#btn_threshold {
    background-color: #FFFFFF;
    color: #5C4A32;
    border: 1px solid #D9CEBF;
    border-radius: 16px;
    padding: 5px 16px;
    font-size: 9pt;
    font-weight: bold;
}
QPushButton#btn_threshold:checked {
    background-color: #D4993C;
    color: #FFFFFF;
    border-color: #D4993C;
}
QPushButton#btn_threshold:hover {
    background-color: #FFF5E5;
    border-color: #D4993C;
}

/* === Status overlay on preview (camera FPS / video frame count) === */
QLabel#status_overlay {
    background-color: rgba(61, 43, 26, 160);
    color: #FFFFFF;
    border-radius: 8px;
    padding: 3px 10px;
    font-size: 9pt;
}

/* === Tooltip === */
QToolTip {
    background-color: #3D2B1A;
    color: #FBF7F0;
    border: 1px solid #5C4A32;
    border-radius: 8px;
    padding: 6px 12px;
    font-size: 9pt;
}
"""

if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    font = QFont("Microsoft YaHei", 10)
    app.setFont(font)
    app.setStyleSheet(QSS)

    # ── Auth gate with logout → re-login loop ──
    _main_win = None

    def show_auth():
        global _main_win
        auth = AuthWindow()
        auth.show()

        def on_login(username):
            global _main_win
            auth.close()
            _main_win = MainWindow()
            _main_win.set_user(username)
            _main_win.setWindowTitle(f"害虫识别系统 — 稻田晨光 — {username}")
            _main_win.logout_requested.connect(show_auth)
            _main_win.show()

        auth.login_success.connect(on_login)

    show_auth()
    sys.exit(app.exec_())
