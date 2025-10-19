from PyQt5 import QtWidgets, QtCore

class DesktopSubtitleOverlay(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowFlags(
            QtCore.Qt.WindowStaysOnTopHint |
            QtCore.Qt.FramelessWindowHint |
            QtCore.Qt.Tool
        )
        self.setAttribute(QtCore.Qt.WA_TranslucentBackground)
        self.label = QtWidgets.QLabel('', self)
        font = self.label.font()
        font.setPointSize(30)
        font.setBold(True)
        self.label.setFont(font)
        self.label.setStyleSheet('color:#00FF7F; background:rgba(0,0,0,140); padding:14px 22px; border-radius:18px;')
        # 启用 QLabel 内部换行
        self.label.setWordWrap(True)
        # 保存最近一次原始文本
        self._last_text = ''
        # 最大宽度占屏幕比例（可根据需要调节）
        self.max_width_ratio = 0.6
        # 最大行数（超过后保留最后几行）
        self.max_lines = 3
        self.label.setAlignment(QtCore.Qt.AlignCenter)
        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(self.label)
        layout.setContentsMargins(0,0,0,0)
        self._adjust_initial_size()
        self._drag_pos = None

    def set_text(self, text: str):
        if text == self._last_text:
            return
        wrapped = self._wrap_text(text)
        self.label.setText(wrapped)
        self._adjust_height(wrapped)
        self._last_text = text

    # --------- 尺寸与换行辅助 ---------
    def _adjust_initial_size(self):
        screen = QtWidgets.QApplication.primaryScreen()
        if not screen:
            self.resize(680, 120)
            return
        geo = screen.availableGeometry()
        width = int(geo.width() * self.max_width_ratio)
        # 初始高度给足多行空间
        self.resize(width, 160)

    def _current_max_width_px(self):
        screen = QtWidgets.QApplication.primaryScreen()
        if not screen:
            return 680
        geo = screen.availableGeometry()
        return int(geo.width() * self.max_width_ratio)

    def _wrap_text(self, text: str) -> str:
        # 手动按像素宽度换行，避免 QLabel 在长无空格中文或英文长串时不自动折行的问题
        metrics = self.label.fontMetrics()
        max_w = self._current_max_width_px()
        lines = []
        cur = ''
        for ch in text:
            tentative = cur + ch
            if metrics.horizontalAdvance(tentative) > max_w and cur:
                lines.append(cur)
                cur = ch
            else:
                cur = tentative
        if cur:
            lines.append(cur)
        # 若行数超限，只保留最后 max_lines 行
        if len(lines) > self.max_lines:
            lines = lines[-self.max_lines:]
        return '\n'.join(lines)

    def _adjust_height(self, rendered: str):
        # 根据当前行数调整整体高度，避免过多空白或截断
        metrics = self.label.fontMetrics()
        line_spacing = metrics.lineSpacing()
        line_count = rendered.count('\n') + 1 if rendered else 1
        # 计算 padding：样式里上下 padding=14px，合计 28
        padding_v = 28
        height = line_spacing * line_count + padding_v + 20  # 额外留一点富余
        # 保持宽度不变
        self.resize(self.width(), height)

    def mousePressEvent(self, e):
        if e.button() == QtCore.Qt.LeftButton:
            self._drag_pos = e.globalPos() - self.frameGeometry().topLeft()
            e.accept()

    def mouseMoveEvent(self, e):
        if self._drag_pos and e.buttons() & QtCore.Qt.LeftButton:
            self.move(e.globalPos() - self._drag_pos)
            e.accept()

    def mouseReleaseEvent(self, e):
        self._drag_pos = None
