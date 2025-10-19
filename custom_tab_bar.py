from PyQt5.QtWidgets import QTabBar, QStylePainter, QStyleOptionTab, QStyle
from PyQt5.QtCore import QSize, Qt
from PyQt5.QtGui import QFontMetrics

class HorizontalTextTabBar(QTabBar):
    """A left-side (West) positioned tab bar that keeps text horizontal.

    Default QTabWidget with tabPosition=West rotates text vertically.
    We override paintEvent + tabSizeHint so text is drawn horizontally.
    """
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # 防止被压扁: 固定一个推荐宽度，且不自动扩展填充
        self.setExpanding(False)
        self._fixed_width = 130
        self.setMinimumWidth(self._fixed_width)
        self.setMaximumWidth(self._fixed_width)

    def tabSizeHint(self, index: int) -> QSize:
        base = super().tabSizeHint(index)
        fm = QFontMetrics(self.font())
        text = self.tabText(index)
        # Add padding horizontally; height stays base height
        w = max(self._fixed_width - 4, fm.horizontalAdvance(text) + 24)
        # West 方向时 Qt 会把 tabRect 的宽度当作真正宽度，不再旋转，所以我们直接给较大的高度
        h = max(base.height() + 10, 40)
        return QSize(w, h)

    def paintEvent(self, event):
        painter = QStylePainter(self)
        option = QStyleOptionTab()
        # 整体背景
        painter.fillRect(self.rect(), self.palette().base())
        # 右侧分隔线
        painter.setPen(self.palette().mid().color())
        painter.drawLine(self.rect().right(), self.rect().top(), self.rect().right(), self.rect().bottom())
        for index in range(self.count()):
            self.initStyleOption(option, index)
            rect = self.tabRect(index)
            text = option.text
            option.text = ""
            # 选中与未选中背景
            if option.state & QStyle.State_Selected:
                painter.fillRect(rect, self.palette().window())
                highlight_color = self.palette().highlight().color()
                painter.fillRect(rect.adjusted(0, 0, -rect.width()+4, 0), highlight_color)
            else:
                painter.fillRect(rect, self.palette().alternateBase())
            # 绘制边框
            painter.setPen(self.palette().midlight().color())
            painter.drawRect(rect.adjusted(0,0,-1,-1))
            # 绘制文字
            painter.setPen(self.palette().text().color())
            painter.drawText(rect, Qt.AlignCenter, text)

    def minimumTabSizeHint(self, index: int) -> QSize:
        return self.tabSizeHint(index)
