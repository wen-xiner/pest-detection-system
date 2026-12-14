"""Login and registration window — 稻田晨光 warm theme."""
from PyQt5.QtWidgets import (
    QWidget, QVBoxLayout, QLabel, QLineEdit,
    QPushButton, QStackedWidget, QDesktopWidget, QCheckBox,
)
from PyQt5.QtCore import Qt, pyqtSignal, QTimer

from database import init_db, create_user, get_user, verify_user


class AuthWindow(QWidget):
    """Pre-login gate: login or register before entering the main app."""

    login_success = pyqtSignal(str)  # emits username

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("害虫识别系统 - 登录")
        self.setFixedSize(440, 520)
        self.setWindowFlags(Qt.Window | Qt.WindowStaysOnTopHint)
        self._center_on_screen()

        init_db()
        self._build_ui()

    # ── UI construction ──────────────────────────────────────────

    def _build_ui(self):
        root = QVBoxLayout(self)
        root.setContentsMargins(40, 40, 40, 40)
        root.setSpacing(0)

        # Stacked pages
        self.stack = QStackedWidget()
        self.stack.addWidget(self._build_login_page())
        self.stack.addWidget(self._build_register_page())
        self.stack.setCurrentIndex(0)
        root.addWidget(self.stack)

    # ── Login page (index 0) ─────────────────────────────────────

    def _build_login_page(self) -> QWidget:
        page = QWidget()
        page.setStyleSheet("background: transparent;")
        v = QVBoxLayout(page)
        v.setAlignment(Qt.AlignCenter)
        v.setSpacing(12)

        # App icon + title
        icon = QLabel("🌾")
        icon.setAlignment(Qt.AlignCenter)
        icon.setStyleSheet("font-size: 40pt; background: transparent;")
        v.addWidget(icon)

        title = QLabel("害虫识别系统")
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet(
            "font-size: 22pt; font-weight: bold; color: #B87D2A; background: transparent;"
        )
        v.addWidget(title)

        subtitle = QLabel("稻田晨光")
        subtitle.setAlignment(Qt.AlignCenter)
        subtitle.setStyleSheet(
            "font-size: 12pt; color: #8C7D6B; background: transparent; margin-bottom: 8px;"
        )
        v.addWidget(subtitle)

        # Username
        self.login_user = QLineEdit()
        self.login_user.setPlaceholderText("请输入用户名")
        self.login_user.setFixedWidth(280)
        v.addWidget(self.login_user, alignment=Qt.AlignCenter)

        # Password
        self.login_pass = QLineEdit()
        self.login_pass.setPlaceholderText("请输入密码")
        self.login_pass.setEchoMode(QLineEdit.Password)
        self.login_pass.setFixedWidth(280)
        self.login_pass.returnPressed.connect(self._on_login)
        v.addWidget(self.login_pass, alignment=Qt.AlignCenter)

        # Error message
        self.login_error = QLabel("")
        self.login_error.setAlignment(Qt.AlignCenter)
        self.login_error.setStyleSheet(
            "color: #C44536; font-size: 9pt; font-weight: bold; background: transparent;"
        )
        self.login_error.setVisible(False)
        self.login_error.setFixedWidth(280)
        v.addWidget(self.login_error, alignment=Qt.AlignCenter)

        v.addSpacing(6)

        # Login button
        btn_login = QPushButton("登  录")
        btn_login.setObjectName("btnPrimary")
        btn_login.setFixedWidth(280)
        btn_login.setCursor(Qt.PointingHandCursor)
        btn_login.clicked.connect(self._on_login)
        v.addWidget(btn_login, alignment=Qt.AlignCenter)

        v.addSpacing(16)

        # Switch to register
        btn_to_register = QPushButton("没有账号？点此注册")
        btn_to_register.setCursor(Qt.PointingHandCursor)
        btn_to_register.setStyleSheet(_LINK_STYLE)
        btn_to_register.clicked.connect(self._show_register)
        v.addWidget(btn_to_register, alignment=Qt.AlignCenter)

        return page

    # ── Register page (index 1) ──────────────────────────────────

    def _build_register_page(self) -> QWidget:
        page = QWidget()
        page.setStyleSheet("background: transparent;")
        v = QVBoxLayout(page)
        v.setAlignment(Qt.AlignCenter)
        v.setSpacing(12)

        icon = QLabel("🌱")
        icon.setAlignment(Qt.AlignCenter)
        icon.setStyleSheet("font-size: 40pt; background: transparent;")
        v.addWidget(icon)

        title = QLabel("创建新账号")
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet(
            "font-size: 22pt; font-weight: bold; color: #B87D2A; background: transparent;"
        )
        v.addWidget(title)

        subtitle = QLabel("加入稻田晨光，开始识别害虫")
        subtitle.setAlignment(Qt.AlignCenter)
        subtitle.setStyleSheet(
            "font-size: 12pt; color: #8C7D6B; background: transparent; margin-bottom: 8px;"
        )
        v.addWidget(subtitle)

        # Username
        self.reg_user = QLineEdit()
        self.reg_user.setPlaceholderText("请输入用户名（2-20个字符）")
        self.reg_user.setFixedWidth(280)
        v.addWidget(self.reg_user, alignment=Qt.AlignCenter)

        # Password
        self.reg_pass = QLineEdit()
        self.reg_pass.setPlaceholderText("请输入密码（至少6位）")
        self.reg_pass.setEchoMode(QLineEdit.Password)
        self.reg_pass.setFixedWidth(280)
        v.addWidget(self.reg_pass, alignment=Qt.AlignCenter)

        # Confirm password
        self.reg_confirm = QLineEdit()
        self.reg_confirm.setPlaceholderText("请再次输入密码")
        self.reg_confirm.setEchoMode(QLineEdit.Password)
        self.reg_confirm.setFixedWidth(280)
        v.addWidget(self.reg_confirm, alignment=Qt.AlignCenter)

        # Message
        self.reg_msg = QLabel("")
        self.reg_msg.setAlignment(Qt.AlignCenter)
        self.reg_msg.setWordWrap(True)
        self.reg_msg.setFixedWidth(280)
        self.reg_msg.setVisible(False)
        v.addWidget(self.reg_msg, alignment=Qt.AlignCenter)

        v.addSpacing(4)

        # Confirm checkbox
        self.reg_confirm_cb = QCheckBox("我已确认信息无误，同意注册")
        self.reg_confirm_cb.setFixedWidth(280)
        self.reg_confirm_cb.setCursor(Qt.PointingHandCursor)
        self.reg_confirm_cb.setStyleSheet(
            "color: #5C4A32; font-size: 9pt; background: transparent; spacing: 8px;"
        )
        self.reg_confirm_cb.toggled.connect(self._on_confirm_toggled)
        v.addWidget(self.reg_confirm_cb, alignment=Qt.AlignCenter)

        v.addSpacing(4)

        # Register button
        self.btn_register = QPushButton("注  册")
        self.btn_register.setObjectName("btnPrimary")
        self.btn_register.setFixedWidth(280)
        self.btn_register.setCursor(Qt.PointingHandCursor)
        self.btn_register.setEnabled(False)
        self.btn_register.clicked.connect(self._on_register)
        v.addWidget(self.btn_register, alignment=Qt.AlignCenter)

        v.addSpacing(16)

        # Switch to login
        btn_to_login = QPushButton("已有账号？点此登录")
        btn_to_login.setCursor(Qt.PointingHandCursor)
        btn_to_login.setStyleSheet(_LINK_STYLE)
        btn_to_login.clicked.connect(self._show_login)
        v.addWidget(btn_to_login, alignment=Qt.AlignCenter)

        return page

    # ── Actions ──────────────────────────────────────────────────

    def _on_login(self):
        username = self.login_user.text().strip()
        password = self.login_pass.text()

        if not username:
            self._show_error("请输入用户名")
            return
        if not password:
            self._show_error("请输入密码")
            return

        user = verify_user(username, password)
        if user is None:
            if get_user(username) is None:
                self._show_error("用户名不存在")
            else:
                self._show_error("密码错误")
            return

        self.login_error.setVisible(False)
        self.setEnabled(False)
        # Small delay so user sees button press feedback
        QTimer.singleShot(200, lambda: self.login_success.emit(username))

    def _on_register(self):
        username = self.reg_user.text().strip()
        password = self.reg_pass.text()
        confirm = self.reg_confirm.text()

        # Validate
        if not username:
            self._show_reg_msg("请输入用户名", error=True)
            return
        if len(username) < 2 or len(username) > 20:
            self._show_reg_msg("用户名长度应为 2-20 个字符", error=True)
            return
        if not password:
            self._show_reg_msg("请输入密码", error=True)
            return
        if len(password) < 6:
            self._show_reg_msg("密码长度至少为 6 位", error=True)
            return
        if password != confirm:
            self._show_reg_msg("两次输入的密码不一致", error=True)
            return

        ok = create_user(username, password)
        if not ok:
            self._show_reg_msg("该用户名已被注册，请换一个", error=True)
            return

        # Success
        self._show_reg_msg("✅ 注册成功！即将跳转登录…", error=False)
        QTimer.singleShot(1500, lambda: self._auto_switch_to_login(username))

    def _auto_switch_to_login(self, username: str):
        self._show_login()
        self.login_user.setText(username)
        self.login_pass.setFocus()

    # ── Page switching ───────────────────────────────────────────

    def _show_login(self):
        self.stack.setCurrentIndex(0)
        self.login_error.setVisible(False)
        self.reg_msg.setVisible(False)
        self.reg_user.clear()
        self.reg_pass.clear()
        self.reg_confirm.clear()
        self.reg_confirm_cb.setChecked(False)

    def _show_register(self):
        self.stack.setCurrentIndex(1)
        self.login_error.setVisible(False)
        self.login_user.clear()
        self.login_pass.clear()
        self.reg_msg.setVisible(False)
        self.reg_confirm_cb.setChecked(False)

    # ── Checkbox ────────────────────────────────────────────────

    def _on_confirm_toggled(self, checked: bool):
        self.btn_register.setEnabled(checked)

    # ── Message helpers ──────────────────────────────────────────

    def _show_error(self, text: str):
        self.login_error.setText(text)
        self.login_error.setVisible(True)

    def _show_reg_msg(self, text: str, error: bool = True):
        color = "#C44536" if error else "#6B8E4E"
        self.reg_msg.setStyleSheet(
            f"color: {color}; font-size: 9pt; font-weight: bold; background: transparent;"
        )
        self.reg_msg.setText(text)
        self.reg_msg.setVisible(True)

    # ── Utility ──────────────────────────────────────────────────

    def _center_on_screen(self):
        geo = self.frameGeometry()
        center = QDesktopWidget().availableGeometry().center()
        geo.moveCenter(center)
        self.move(geo.topLeft())


# ── Inline style for link-like buttons ───────────────────────────────
_LINK_STYLE = (
    "background: transparent; border: none; color: #D4993C;"
    "font-size: 10pt; text-decoration: underline; padding: 4px;"
)
