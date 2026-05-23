"""Pest recognition GUI application entry point."""
import sys
import os

# Ensure E:/pest-detection-system/src/GUI is on sys.path for sibling imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from PyQt5.QtWidgets import QApplication
from PyQt5.QtGui import QFont

from ui.main_window import MainWindow

# ── Global Stylesheet ────────────────────────────────────────────────
# Modern green agricultural theme — applied globally via Fusion style.

QSS = r"""
/* === Global === */
QWidget {
    background-color: #F5F6FA;
    color: #212121;
    font-family: "Microsoft YaHei", "Segoe UI", sans-serif;
    font-size: 10pt;
}

/* === PushButton === */
QPushButton {
    background-color: #FFFFFF;
    color: #424242;
    border: 1px solid #D0D0D0;
    border-radius: 6px;
    padding: 6px 18px;
    font-size: 10pt;
}
QPushButton:hover {
    background-color: #E8F5E9;
    border-color: #4CAF50;
    color: #2E7D32;
}
QPushButton:pressed {
    background-color: #C8E6C9;
    border-color: #388E3C;
}
QPushButton:disabled {
    background-color: #F5F5F5;
    color: #BDBDBD;
    border-color: #E0E0E0;
}

QPushButton#btnPrimary {
    background-color: #4CAF50;
    color: #FFFFFF;
    border: none;
    font-weight: bold;
}
QPushButton#btnPrimary:hover {
    background-color: #43A047;
}
QPushButton#btnPrimary:pressed {
    background-color: #388E3C;
}
QPushButton#btnPrimary:disabled {
    background-color: #C8E6C9;
    color: #FFFFFF;
}

QPushButton#btnDanger {
    background-color: transparent;
    color: #D32F2F;
    border: 1px solid #D32F2F;
}
QPushButton#btnDanger:hover {
    background-color: #FFEBEE;
    color: #B71C1C;
    border-color: #B71C1C;
}
QPushButton#btnDanger:pressed {
    background-color: #FFCDD2;
}

/* === GroupBox === */
QGroupBox {
    background-color: #FFFFFF;
    border: 1px solid #E0E0E0;
    border-radius: 8px;
    margin-top: 16px;
    padding: 20px 16px 16px 16px;
    font-weight: bold;
    font-size: 11pt;
}
QGroupBox::title {
    subcontrol-origin: margin;
    subcontrol-position: top left;
    left: 16px;
    top: 4px;
    padding: 0 8px;
    color: #2E7D32;
}

/* === RadioButton === */
QRadioButton {
    spacing: 6px;
    padding: 6px 12px;
    background: transparent;
}
QRadioButton::indicator {
    width: 16px;
    height: 16px;
}
QRadioButton::indicator:checked {
    background-color: #4CAF50;
    border: 2px solid #4CAF50;
    border-radius: 8px;
}
QRadioButton::indicator:unchecked {
    background-color: #FFFFFF;
    border: 2px solid #BDBDBD;
    border-radius: 8px;
}

/* === TableWidget === */
QTableWidget {
    background-color: #FFFFFF;
    border: 1px solid #E0E0E0;
    border-radius: 6px;
    gridline-color: #F0F0F0;
    selection-background-color: #E8F5E9;
    selection-color: #212121;
    alternate-background-color: #FAFAFA;
}
QTableWidget::item {
    padding: 6px 10px;
    border-bottom: 1px solid #F5F5F5;
}
QTableWidget::item:selected {
    background-color: #C8E6C9;
    color: #1B5E20;
}
QHeaderView::section {
    background-color: #FAFAFA;
    color: #424242;
    padding: 8px 10px;
    border: none;
    border-bottom: 2px solid #4CAF50;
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
    background: #C0C0C0;
    border-radius: 4px;
    min-height: 30px;
}
QScrollBar::handle:vertical:hover {
    background: #A0A0A0;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0;
}
QScrollBar:horizontal {
    background: transparent;
    height: 8px;
}
QScrollBar::handle:horizontal {
    background: #C0C0C0;
    border-radius: 4px;
    min-width: 30px;
}
QScrollBar::handle:horizontal:hover {
    background: #A0A0A0;
}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {
    width: 0;
}

/* === ProgressBar === */
QProgressBar {
    background-color: #E0E0E0;
    border: none;
    border-radius: 6px;
    height: 14px;
    text-align: center;
    font-size: 9pt;
    color: #424242;
}
QProgressBar::chunk {
    background-color: qlineargradient(x1:0, y1:0, x2:1, y2:0,
        stop:0 #66BB6A, stop:1 #43A047);
    border-radius: 5px;
}

/* === Slider === */
QSlider::groove:horizontal {
    background: #E0E0E0;
    height: 6px;
    border-radius: 3px;
}
QSlider::handle:horizontal {
    background: #4CAF50;
    width: 16px;
    height: 16px;
    margin: -5px 0;
    border-radius: 8px;
}
QSlider::handle:horizontal:hover {
    background: #388E3C;
}
QSlider::sub-page:horizontal {
    background: #A5D6A7;
    border-radius: 3px;
}

/* === LineEdit / DateEdit / ComboBox === */
QLineEdit, QDateEdit, QComboBox {
    background-color: #FFFFFF;
    border: 1px solid #D0D0D0;
    border-radius: 6px;
    padding: 5px 10px;
    font-size: 10pt;
}
QLineEdit:focus, QDateEdit:focus, QComboBox:focus {
    border-color: #4CAF50;
}
QComboBox::drop-down {
    subcontrol-origin: padding;
    subcontrol-position: top right;
    width: 24px;
    border-left: 1px solid #E0E0E0;
    border-top-right-radius: 6px;
    border-bottom-right-radius: 6px;
}
QComboBox QAbstractItemView {
    background-color: #FFFFFF;
    border: 1px solid #E0E0E0;
    border-radius: 4px;
    selection-background-color: #E8F5E9;
    selection-color: #212121;
}

/* === StatusBar === */
QStatusBar {
    background-color: #FAFAFA;
    color: #757575;
    border-top: 1px solid #E0E0E0;
    padding: 2px 8px;
    font-size: 9pt;
}

/* === ScrollArea === */
QScrollArea {
    border: none;
}

/* === Preview Card (image display area) === */
QLabel#preview_card {
    background-color: #FFFFFF;
    border: 2px dashed #D0D0D0;
    border-radius: 10px;
    color: #BDBDBD;
    font-size: 14pt;
    padding: 20px;
}

/* === Result Card === */
QFrame#result_card {
    background-color: #FFFFFF;
    border: 1px solid #E0E0E0;
    border-left: 4px solid #4CAF50;
    border-radius: 8px;
    padding: 10px;
}

/* === Rank badge (circle number in result) === */
QLabel#rank_badge {
    background-color: #4CAF50;
    color: #FFFFFF;
    font-weight: bold;
    font-size: 12pt;
    border-radius: 14px;
    padding: 4px 0px;
    min-width: 28px;
    max-width: 28px;
    min-height: 28px;
    max-height: 28px;
}

/* === Confidence mini progress bar inside result card === */
QProgressBar#conf_bar {
    background-color: #E0E0E0;
    border: none;
    border-radius: 4px;
    height: 8px;
    text-align: left;
    font-size: 9pt;
}
QProgressBar#conf_bar::chunk {
    background-color: #4CAF50;
    border-radius: 3px;
}

/* === Hazard badge in advice window === */
QLabel#hazard_extreme {
    background-color: #D32F2F;
    color: #FFFFFF;
    font-weight: bold;
    border-radius: 12px;
    padding: 4px 20px;
}
QLabel#hazard_high {
    background-color: #F57C00;
    color: #FFFFFF;
    font-weight: bold;
    border-radius: 12px;
    padding: 4px 20px;
}
QLabel#hazard_medium {
    background-color: #FBC02D;
    color: #FFFFFF;
    font-weight: bold;
    border-radius: 12px;
    padding: 4px 20px;
}
QLabel#hazard_low {
    background-color: #388E3C;
    color: #FFFFFF;
    font-weight: bold;
    border-radius: 12px;
    padding: 4px 20px;
}
QLabel#hazard_unknown {
    background-color: #9E9E9E;
    color: #FFFFFF;
    font-weight: bold;
    border-radius: 12px;
    padding: 4px 20px;
}

/* === Advice info card === */
QFrame#advice_card {
    background-color: #FFFFFF;
    border: 1px solid #E8E8E8;
    border-left: 3px solid #81C784;
    border-radius: 6px;
    padding: 8px 12px;
}

/* === Filter bar container === */
QWidget#filter_bar {
    background-color: #FFFFFF;
    border: 1px solid #E0E0E0;
    border-radius: 8px;
    padding: 8px;
}
"""

if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    font = QFont("Microsoft YaHei", 10)
    app.setFont(font)
    app.setStyleSheet(QSS)

    win = MainWindow()
    win.show()
    sys.exit(app.exec_())
