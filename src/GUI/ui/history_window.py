"""History records window with filter, export, and delete."""
import os

from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QTableWidget,
    QTableWidgetItem, QHeaderView, QDateEdit, QComboBox, QLabel,
    QMessageBox, QFileDialog, QAbstractItemView, QLineEdit,
)
from PyQt5.QtCore import Qt, QDate

from database import query, delete, export_csv, init_db
from pest_advisor import get_all_pest_names


class HistoryWindow(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("历史记录")
        self.resize(900, 550)
        self._build_ui()
        self._load_data()

    def _build_ui(self):
        layout = QVBoxLayout(self)

        # Filter bar
        filter_widget = QWidget()
        filter_widget.setObjectName("filter_bar")
        bar = QHBoxLayout(filter_widget)
        bar.setSpacing(8)
        bar.addWidget(QLabel("起始日期:"))
        self.dt_from = QDateEdit()
        self.dt_from.setCalendarPopup(True)
        self.dt_from.setDate(QDate.currentDate().addMonths(-1))
        bar.addWidget(self.dt_from)

        bar.addWidget(QLabel("结束日期:"))
        self.dt_to = QDateEdit()
        self.dt_to.setCalendarPopup(True)
        self.dt_to.setDate(QDate.currentDate())
        bar.addWidget(self.dt_to)

        bar.addWidget(QLabel("害虫名称:"))
        self.cb_pest = QComboBox()
        self.cb_pest.addItem("全部", "")
        for name in get_all_pest_names():
            self.cb_pest.addItem(name, name)
        bar.addWidget(self.cb_pest)

        btn_search = QPushButton("查询")
        btn_search.clicked.connect(self._load_data)
        bar.addWidget(btn_search)
        layout.addWidget(filter_widget)

        # Table
        self.table = QTableWidget()
        self.table.setColumnCount(7)
        self.table.setHorizontalHeaderLabels(["ID", "图片路径", "Top-1名称", "置信度", "时间", "来源", "Top-3详情"])
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSortingEnabled(False)
        self.table.setAlternatingRowColors(True)
        self.table.setColumnWidth(0, 40)
        self.table.setColumnWidth(3, 70)
        self.table.setColumnWidth(4, 150)
        self.table.setColumnWidth(5, 80)
        self.table.setColumnHidden(6, True)  # hide raw JSON
        layout.addWidget(self.table)

        # Action bar
        act_bar = QHBoxLayout()
        btn_export = QPushButton("导出CSV")
        btn_export.setObjectName("btnPrimary")
        btn_export.clicked.connect(self._export)
        act_bar.addWidget(btn_export)

        btn_delete = QPushButton("删除选中")
        btn_delete.setObjectName("btnDanger")
        btn_delete.clicked.connect(self._delete_selected)
        act_bar.addWidget(btn_delete)

        btn_delete_all = QPushButton("清空全部")
        btn_delete_all.setObjectName("btnDanger")
        btn_delete_all.clicked.connect(self._delete_all)
        act_bar.addWidget(btn_delete_all)

        btn_refresh = QPushButton("刷新")
        btn_refresh.clicked.connect(self._load_data)
        act_bar.addWidget(btn_refresh)

        act_bar.addStretch()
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

    def _export(self):
        path, _ = QFileDialog.getSaveFileName(self, "导出CSV", "pest_history.csv", "CSV (*.csv)")
        if not path:
            return
        date_from = self.dt_from.date().toString("yyyy-MM-dd") if self.dt_from.date() != QDate(2000, 1, 1) else None
        date_to = self.dt_to.date().toString("yyyy-MM-dd") if self.dt_to.date() != QDate(2000, 1, 1) else None
        pest_name = self.cb_pest.currentData()
        records = query(date_from=date_from, date_to=date_to, pest_name=pest_name, limit=10000)
        export_csv(path, records)
        QMessageBox.information(self, "成功", f"已导出 {len(records)} 条记录到\n{path}")

    def _delete_selected(self):
        rows = set(idx.row() for idx in self.table.selectedIndexes())
        if not rows:
            QMessageBox.warning(self, "提示", "请先选中要删除的行")
            return
        ret = QMessageBox.question(self, "确认", f"确定删除选中的 {len(rows)} 条记录吗？")
        if ret != QMessageBox.Yes:
            return
        for row in sorted(rows, reverse=True):
            rid = int(self.table.item(row, 0).text())
            delete(rid)
        self._load_data()

    def _delete_all(self):
        ret = QMessageBox.question(self, "确认", "确定清空全部历史记录吗？此操作不可撤销！")
        if ret != QMessageBox.Yes:
            return
        from database import delete_all
        delete_all()
        self._load_data()
