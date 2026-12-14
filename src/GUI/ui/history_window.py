"""History records window with filter, export, and delete — 稻田晨光 warm theme."""
import os

from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QTableWidget,
    QTableWidgetItem, QHeaderView, QDateEdit, QComboBox, QLabel,
    QMessageBox, QFileDialog, QAbstractItemView, QLineEdit,
)
from PyQt5.QtCore import Qt, QDate

from database import query, delete, export_csv, init_db
from pest_advisor import get_all_pest_names
from ui.analysis_window import AnalysisWindow


class HistoryWindow(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("📋 历史识别记录")
        self.setMinimumSize(700, 400)
        self.resize(920, 560)
        self._build_ui()
        self._load_data()

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 16, 16, 16)
        layout.setSpacing(12)

        # ── Filter bar ──
        filter_widget = QWidget()
        filter_widget.setObjectName("filter_bar")
        bar = QHBoxLayout(filter_widget)
        bar.setSpacing(10)

        lbl_from = QLabel("起始日期:")
        lbl_from.setStyleSheet("font-weight: bold; color: #5C4A32; background: transparent;")
        bar.addWidget(lbl_from)
        self.dt_from = QDateEdit()
        self.dt_from.setCalendarPopup(True)
        self.dt_from.setDate(QDate.currentDate().addMonths(-1))
        bar.addWidget(self.dt_from)

        lbl_to = QLabel("结束日期:")
        lbl_to.setStyleSheet("font-weight: bold; color: #5C4A32; background: transparent;")
        bar.addWidget(lbl_to)
        self.dt_to = QDateEdit()
        self.dt_to.setCalendarPopup(True)
        self.dt_to.setDate(QDate.currentDate())
        bar.addWidget(self.dt_to)

        lbl_pest = QLabel("害虫名称:")
        lbl_pest.setStyleSheet("font-weight: bold; color: #5C4A32; background: transparent;")
        bar.addWidget(lbl_pest)
        self.cb_pest = QComboBox()
        self.cb_pest.addItem("全部", "")
        for name in get_all_pest_names():
            self.cb_pest.addItem(name, name)
        bar.addWidget(self.cb_pest)

        btn_search = QPushButton("🔍 查询")
        btn_search.setObjectName("btnPrimary")
        btn_search.setCursor(Qt.PointingHandCursor)
        btn_search.clicked.connect(self._load_data)
        bar.addWidget(btn_search)
        layout.addWidget(filter_widget)

        # ── Table ──
        self.table = QTableWidget()
        self.table.setColumnCount(7)
        self.table.setHorizontalHeaderLabels([
            "ID", "图片路径", "Top-1 名称", "置信度", "时间", "来源", "Top-3详情"
        ])
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSortingEnabled(False)
        self.table.setAlternatingRowColors(True)
        self.table.setColumnWidth(0, 45)
        self.table.setColumnWidth(3, 75)
        self.table.setColumnWidth(4, 155)
        self.table.setColumnWidth(5, 85)
        self.table.setColumnHidden(6, True)  # hide raw JSON
        layout.addWidget(self.table)

        # ── Action bar ──
        act_bar = QHBoxLayout()
        act_bar.setSpacing(8)

        lbl_count = QLabel("")
        lbl_count.setStyleSheet("color: #8C7D6B; font-size: 9pt; font-weight: bold;")
        self._lbl_count = lbl_count
        act_bar.addWidget(lbl_count)
        act_bar.addStretch()

        btn_analysis = QPushButton("📊 分析报告")
        btn_analysis.setCursor(Qt.PointingHandCursor)
        btn_analysis.clicked.connect(self._open_analysis)
        act_bar.addWidget(btn_analysis)

        btn_export = QPushButton("📥 导出CSV")
        btn_export.setObjectName("btnPrimary")
        btn_export.setCursor(Qt.PointingHandCursor)
        btn_export.clicked.connect(self._export)
        act_bar.addWidget(btn_export)

        btn_delete = QPushButton("🗑 删除选中")
        btn_delete.setObjectName("btnDanger")
        btn_delete.setCursor(Qt.PointingHandCursor)
        btn_delete.clicked.connect(self._delete_selected)
        act_bar.addWidget(btn_delete)

        btn_delete_all = QPushButton("⚠ 清空全部")
        btn_delete_all.setObjectName("btnDanger")
        btn_delete_all.setCursor(Qt.PointingHandCursor)
        btn_delete_all.clicked.connect(self._delete_all)
        act_bar.addWidget(btn_delete_all)

        btn_refresh = QPushButton("🔄 刷新")
        btn_refresh.setCursor(Qt.PointingHandCursor)
        btn_refresh.clicked.connect(self._load_data)
        act_bar.addWidget(btn_refresh)

        layout.addLayout(act_bar)

    def _load_data(self):
        date_from = self.dt_from.date().toString("yyyy-MM-dd") if self.dt_from.date() != QDate(2000, 1, 1) else None
        date_to = self.dt_to.date().toString("yyyy-MM-dd") if self.dt_to.date() != QDate(2000, 1, 1) else None
        pest_name = self.cb_pest.currentData()

        records = query(date_from=date_from, date_to=date_to, pest_name=pest_name)
        self.table.setRowCount(len(records))
        for i, r in enumerate(records):
            self.table.setItem(i, 0, QTableWidgetItem(str(r["id"])))
            self.table.setItem(i, 1, QTableWidgetItem(r["image_path"]))
            self.table.setItem(i, 2, QTableWidgetItem(r["top1_name"]))
            self.table.setItem(i, 3, QTableWidgetItem(f"{r['top1_conf']:.2%}"))
            self.table.setItem(i, 4, QTableWidgetItem(r["timestamp"]))
            self.table.setItem(i, 5, QTableWidgetItem(r["source"]))
            self.table.setItem(i, 6, QTableWidgetItem(r["top3_json"]))

        self._lbl_count.setText(f"共 {len(records)} 条记录")

    def _export(self):
        path, _ = QFileDialog.getSaveFileName(self, "导出CSV", "pest_history.csv", "CSV (*.csv)")
        if not path:
            return
        date_from = self.dt_from.date().toString("yyyy-MM-dd") if self.dt_from.date() != QDate(2000, 1, 1) else None
        date_to = self.dt_to.date().toString("yyyy-MM-dd") if self.dt_to.date() != QDate(2000, 1, 1) else None
        pest_name = self.cb_pest.currentData()
        records = query(date_from=date_from, date_to=date_to, pest_name=pest_name, limit=10000)
        export_csv(path, records)
        QMessageBox.information(self, "导出成功", f"已导出 {len(records)} 条记录到\n{path}")

    def _delete_selected(self):
        rows = set(idx.row() for idx in self.table.selectedIndexes())
        if not rows:
            QMessageBox.warning(self, "提示", "请先在表格中选中要删除的行")
            return
        ret = QMessageBox.question(self, "确认删除", f"确定删除选中的 {len(rows)} 条记录吗？\n此操作不可撤销。")
        if ret != QMessageBox.Yes:
            return
        for row in sorted(rows, reverse=True):
            rid = int(self.table.item(row, 0).text())
            delete(rid)
        self._load_data()

    def _delete_all(self):
        ret = QMessageBox.question(
            self, "⚠ 确认清空",
            "确定清空全部历史记录吗？\n\n此操作不可撤销！",
        )
        if ret != QMessageBox.Yes:
            return
        from database import delete_all
        delete_all()
        self._load_data()

    def _open_analysis(self):
        self._analysis_win = AnalysisWindow()
        self._analysis_win.show()
