"""Pest advice popup dialog — 稻田晨光 warm theme."""
from PyQt5.QtWidgets import (
    QDialog, QVBoxLayout, QLabel, QPushButton, QScrollArea,
    QWidget, QFrame, QHBoxLayout,
)
from PyQt5.QtCore import Qt


class AdviceWindow(QDialog):
    def __init__(self, pest_name: str, advice: dict, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"防治建议 — {pest_name}")
        self.resize(640, 560)

        layout = QVBoxLayout(self)
        layout.setSpacing(16)
        layout.setContentsMargins(20, 20, 20, 20)

        # Title
        title = QLabel(f"「{pest_name}」防治建议")
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet(
            "font-size: 20pt; font-weight: bold; color: #B87D2A; padding: 12px; background: transparent;"
        )
        layout.addWidget(title)

        # Hazard level badge — color-coded via objectName
        level = advice.get("危害等级", "未知")
        badge_name_map = {
            "极高": "hazard_extreme",
            "高": "hazard_high",
            "中": "hazard_medium",
            "低": "hazard_low",
        }
        hazard_emoji = {"极高": "🔴", "高": "🟠", "中": "🟡", "低": "🟢", "未知": "⚪"}
        badge = QLabel(f"{hazard_emoji.get(level, '')} 危害等级：{level}")
        badge.setAlignment(Qt.AlignCenter)
        badge.setObjectName(badge_name_map.get(level, "hazard_unknown"))
        badge.setFixedWidth(220)
        layout.addWidget(badge, alignment=Qt.AlignCenter)

        # Scrollable info cards
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        container = QWidget()
        container.setStyleSheet("background: transparent;")
        cv = QVBoxLayout(container)
        cv.setSpacing(12)
        cv.setContentsMargins(4, 4, 4, 4)

        fields = [
            ("🌿 危害症状", "症状"),
            ("💊 推荐药剂", "推荐药剂"),
            ("📅 防治时机", "防治时机"),
            ("⏱ 安全间隔期", "安全间隔期"),
            ("🐞 生物防治", "生物防治"),
            ("⚠ 免责声明", "免责声明"),
        ]

        for label_text, key in fields:
            value = advice.get(key, "暂无信息")
            card = QFrame()
            card.setObjectName("advice_card")
            cl = QVBoxLayout(card)
            cl.setSpacing(6)
            cl.setContentsMargins(14, 12, 14, 12)

            lbl = QLabel(label_text)
            lbl.setStyleSheet(
                "font-size: 12pt; font-weight: bold; color: #B87D2A; background: transparent;"
            )
            cl.addWidget(lbl)

            val = QLabel(value)
            val.setWordWrap(True)
            val.setStyleSheet(
                "font-size: 11pt; color: #5C4A32; background: transparent; padding: 3px 0; line-height: 1.5;"
            )
            val.setTextInteractionFlags(Qt.TextSelectableByMouse)
            cl.addWidget(val)

            cv.addWidget(card)

        cv.addStretch()
        scroll.setWidget(container)
        layout.addWidget(scroll, 1)

        # Close button
        btn_close = QPushButton("关闭")
        btn_close.setObjectName("btnPrimary")
        btn_close.setCursor(Qt.PointingHandCursor)
        btn_close.clicked.connect(self.accept)
        layout.addWidget(btn_close, alignment=Qt.AlignCenter)
