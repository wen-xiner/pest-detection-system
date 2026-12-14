"""Analysis report window — charts, statistics, and PDF export."""
import os
from collections import Counter

import matplotlib
matplotlib.use("Qt5Agg")
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
import matplotlib.font_manager as fm

from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QLabel, QPushButton,
    QFileDialog, QMessageBox, QScrollArea, QFrame,
)
from PyQt5.QtCore import Qt

from database import query

# ── 稻田晨光 palette ──
_GOLD = "#D4993C"
_RED = "#C44536"
_GREEN = "#6B8E4E"
_BROWN = "#5C4A32"
_CREAM = "#FBF7F0"
_COLORS = [_GOLD, _RED, _GREEN, _BROWN, "#E07B39", "#B87D2A",
           "#8C7D6B", "#D4A43C", "#A5A0A0", "#40916C",
           "#C2892E", "#B5835A", "#6B8E4E", "#D9A84C"]

# ── Chinese font setup ──
_FONT_PATH = None
for candidate in [
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/simhei.ttf",
    "C:/Windows/Fonts/simsun.ttc",
]:
    if os.path.exists(candidate):
        _FONT_PATH = candidate
        break
if _FONT_PATH:
    _ZH_FONT = fm.FontProperties(fname=_FONT_PATH, size=11)
    _ZH_FONT_TITLE = fm.FontProperties(fname=_FONT_PATH, size=14)
else:
    _ZH_FONT = None
    _ZH_FONT_TITLE = None


class AnalysisWindow(QWidget):
    """Pest recognition statistics and report window."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("📊 害虫识别分析报告")
        self.setMinimumSize(900, 700)
        self.resize(960, 760)
        self._build_ui()
        self._load_data()

    # ── UI ───────────────────────────────────────────────────────

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        # Title
        title = QLabel("📊 害虫识别分析报告")
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet(
            "font-size: 20pt; font-weight: bold; color: #B87D2A; background: transparent;"
        )
        layout.addWidget(title)

        # ── Chart area ──
        self._figure = Figure(figsize=(10, 4.5), facecolor=_CREAM)
        self._canvas = FigureCanvas(self._figure)
        self._canvas.setStyleSheet("background: transparent;")
        layout.addWidget(self._canvas, 2)

        # ── Text analysis area ──
        text_frame = QFrame()
        text_frame.setObjectName("advice_card")
        text_frame.setStyleSheet(
            "QFrame#advice_card { background: #FFFFFF; border: 1px solid #E5DFD5; border-radius: 12px; padding: 14px; }"
        )
        tv = QVBoxLayout(text_frame)
        self._text_label = QLabel("正在加载数据…")
        self._text_label.setWordWrap(True)
        self._text_label.setStyleSheet(
            "font-size: 11pt; color: #3D2B1A; background: transparent; line-height: 1.6;"
        )
        self._text_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        tv.addWidget(self._text_label)
        layout.addWidget(text_frame, 1)

        # ── Buttons ──
        btn_row = QHBoxLayout()
        btn_row.setSpacing(12)
        btn_row.addStretch()

        btn_pdf = QPushButton("📄 导出PDF报告")
        btn_pdf.setStyleSheet(
            "background-color: #D4993C; color: #FFFFFF; border: none;"
            "border-radius: 20px; padding: 8px 24px; font-size: 11pt; font-weight: bold;"
        )
        btn_pdf.setCursor(Qt.PointingHandCursor)
        btn_pdf.clicked.connect(self._export_pdf)
        btn_row.addWidget(btn_pdf)

        btn_close = QPushButton("关闭")
        btn_close.setStyleSheet(
            "background-color: #FFFFFF; color: #3D2B1A; border: 1px solid #D9CEBF;"
            "border-radius: 20px; padding: 8px 24px; font-size: 11pt;"
        )
        btn_close.setCursor(Qt.PointingHandCursor)
        btn_close.clicked.connect(self.close)
        btn_row.addWidget(btn_close)

        btn_row.addStretch()
        layout.addLayout(btn_row)

    # ── Data loading & rendering ────────────────────────────────

    def _load_data(self):
        records = query(limit=100000)
        if not records:
            self._text_label.setText("暂无识别记录，请先进行害虫识别后再查看分析报告。")
            self._figure.clear()
            self._canvas.draw()
            return

        # Count per pest
        counter = Counter()
        for r in records:
            counter[r["top1_name"]] += 1

        total = sum(counter.values())
        # Sort by count descending
        sorted_pests = counter.most_common()

        names = [n for n, _ in sorted_pests]
        counts = [c for _, c in sorted_pests]
        percentages = [c / total * 100 for c in counts]

        # ── Draw charts ──
        self._figure.clear()
        fp = _ZH_FONT
        fp_title = _ZH_FONT_TITLE

        # Pie chart (left)
        ax1 = self._figure.add_subplot(1, 2, 1)
        wedges, texts, autotexts = ax1.pie(
            counts, labels=None, autopct="%1.1f%%",
            colors=_COLORS[:len(names)],
            startangle=90, pctdistance=0.75,
        )
        for at in autotexts:
            at.set_fontsize(8)
            if fp:
                at.set_fontproperties(fp)
        ax1.set_title("害虫种类占比", fontsize=14, fontweight="bold",
                       color=_BROWN, fontproperties=fp_title if fp_title else None)

        # Legend below pie
        legend_labels = [f"{n} ({c}次)" for n, c in sorted_pests]
        ax1.legend(wedges, legend_labels, loc="lower center",
                   bbox_to_anchor=(0.5, -0.25), ncol=2,
                   fontsize=7, prop=fp if fp else None)

        # Bar chart (right)
        ax2 = self._figure.add_subplot(1, 2, 2)
        bars = ax2.barh(names[::-1], counts[::-1], color=_COLORS[:len(names)][::-1])
        ax2.set_xlabel("识别次数", fontsize=10, color=_BROWN)
        ax2.set_title("虫害数量排行", fontsize=14, fontweight="bold",
                       color=_BROWN, fontproperties=fp_title if fp_title else None)
        # Show count on bars
        for bar, count in zip(bars, counts[::-1]):
            ax2.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
                     str(count), va="center", fontsize=9, color=_BROWN)
        if fp:
            for label in ax2.get_yticklabels():
                label.set_fontproperties(fp)
            for label in ax2.get_xticklabels():
                label.set_fontproperties(fp)

        self._figure.tight_layout(pad=2.0)
        self._canvas.draw()

        # ── Text analysis ──
        top3 = sorted_pests[:3]
        top3_text = "\n".join(
            [f"  🥇 {top3[0][0]}：{top3[0][1]} 次（{top3[0][1]/total*100:.1f}%）" if top3 else "",
             f"  🥈 {top3[1][0]}：{top3[1][1]} 次（{top3[1][1]/total*100:.1f}%）" if len(top3) > 1 else "",
             f"  🥉 {top3[2][0]}：{top3[2][1]} 次（{top3[2][1]/total*100:.1f}%）" if len(top3) > 2 else ""]
        )

        severity = "偏高"
        if top3 and top3[0][1] / total > 0.3:
            severity = "严重集中，建议重点关注"
        elif len(counter) >= 8:
            severity = "分布较广，需全面防治"
        else:
            severity = "可控"

        analysis = (
            f"<p><b>📋 总览</b>：共识别 <b>{total}</b> 次，涉及 <b>{len(counter)}</b> 种害虫。</p>"
            f"<p><b>⚠ 重点关注</b>：</p><p>{top3_text}</p>"
            f"<p><b>📝 综合评估</b>：{severity}。"
            f"建议对高频害虫制定针对性防治方案，同时持续监测低频率种类以防突发。</p>"
        )
        self._text_label.setText(analysis)

        # Store for PDF export
        self._names = names
        self._counts = counts
        self._percentages = percentages
        self._total = total
        self._counter = counter
        self._top3_text = top3_text
        self._severity = severity

    # ── PDF export ───────────────────────────────────────────────

    def _export_pdf(self):
        if not hasattr(self, "_names"):
            QMessageBox.warning(self, "提示", "暂无数据可导出")
            return

        path, _ = QFileDialog.getSaveFileName(
            self, "导出PDF报告", "pest_analysis_report.pdf", "PDF (*.pdf)")
        if not path:
            return

        try:
            with PdfPages(path) as pdf:
                fp = _ZH_FONT
                fp_title = _ZH_FONT_TITLE

                # Page 1: Charts
                fig1 = Figure(figsize=(11, 8.5), facecolor="white")
                ax1a = fig1.add_subplot(2, 1, 1)
                wedges, texts, autotexts = ax1a.pie(
                    self._counts, labels=None, autopct="%1.1f%%",
                    colors=_COLORS[:len(self._names)], startangle=90,
                )
                for at in autotexts:
                    at.set_fontsize(7)
                    if fp:
                        at.set_fontproperties(fp)
                ax1a.set_title("害虫种类占比", fontsize=16, fontweight="bold", color=_BROWN)
                if fp:
                    ax1a.legend(wedges,
                                [f"{n} ({c}次)" for n, c in zip(self._names, self._counts)],
                                loc="lower center", bbox_to_anchor=(0.5, -0.2),
                                ncol=3, fontsize=7, prop=fp)

                ax1b = fig1.add_subplot(2, 1, 2)
                bars = ax1b.barh(self._names[::-1], self._counts[::-1],
                                 color=_COLORS[:len(self._names)][::-1])
                ax1b.set_xlabel("识别次数", fontsize=11, color=_BROWN)
                ax1b.set_title("虫害数量排行", fontsize=16, fontweight="bold", color=_BROWN)
                for bar, count in zip(bars, self._counts[::-1]):
                    ax1b.text(bar.get_width() + 0.3, bar.get_y() + bar.get_height() / 2,
                              str(count), va="center", fontsize=9, color=_BROWN)
                if fp:
                    for label in ax1b.get_yticklabels():
                        label.set_fontproperties(fp)
                fig1.tight_layout(pad=3.0)
                pdf.savefig(fig1)

                # Page 2: Text report
                fig2 = Figure(figsize=(8.5, 11), facecolor="white")
                ax2 = fig2.add_subplot(1, 1, 1)
                ax2.axis("off")

                report_lines = [
                    "=" * 50,
                    "        害虫识别分析报告",
                    "=" * 50,
                    "",
                    f"  总识别次数：{self._total}",
                    f"  涉及害虫种类：{len(self._counter)} 种",
                    "",
                    "── 重点关注 ──",
                    "",
                ]
                for i, (name, count) in enumerate(self._counter.most_common()[:5]):
                    pct = count / self._total * 100
                    medals = ["🥇", "🥈", "🥉", "  ", "  "]
                    report_lines.append(
                        f"  {medals[i]} {name}：{count} 次（{pct:.1f}%）")

                report_lines += [
                    "",
                    "── 综合评估 ──",
                    f"  {self._severity}",
                    "",
                    "── 完整排名 ──",
                ]
                for i, (name, count) in enumerate(self._counter.most_common(), 1):
                    pct = count / self._total * 100
                    report_lines.append(f"  {i:2d}. {name}  {count}次  {pct:.1f}%")

                report_lines += [
                    "",
                    "=" * 50,
                    "  报告由害虫识别系统自动生成",
                    "  稻田晨光 © 2026",
                ]

                y = 0.95
                for line in report_lines:
                    ax2.text(0.05, y, line, transform=ax2.transAxes,
                             fontsize=12 if "报告" in line and "=" in line else 10,
                             fontweight="bold" if ("──" in line or "=" in line) else "normal",
                             color=_BROWN, fontfamily="monospace",
                             fontproperties=fp if fp else None)
                    y -= 0.025

                pdf.savefig(fig2)

            QMessageBox.information(self, "导出成功",
                                    f"PDF报告已保存到：\n{path}")
        except Exception as e:
            QMessageBox.critical(self, "导出失败", f"导出PDF时出错：{e}")
