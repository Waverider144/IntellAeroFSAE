"""Light and Dark Qt6 QSS themes for IntellAero-FSAE Studio."""

from __future__ import annotations

LIGHT_QSS = """
QMainWindow, QWidget {
    background-color: #eef0f3;
    color: #1e293b;
    font-family: "Segoe UI", "Noto Sans SC", "Microsoft YaHei", sans-serif;
    font-size: 12px;
}
QMenuBar {
    background-color: #e2e5ea;
    border-bottom: 1px solid #c5cbd3;
}
QMenuBar::item:selected, QMenu::item:selected {
    background-color: #dbeafe;
    color: #0f172a;
}
QMenu {
    background-color: #ffffff;
    border: 1px solid #aeb6c2;
}
QToolBar {
    background-color: #eef0f3;
    border-bottom: 1px solid #c5cbd3;
    spacing: 4px;
    padding: 2px 4px;
}
QPushButton, QToolButton {
    background-color: #ffffff;
    color: #1e293b;
    border: 1px solid #aeb6c2;
    border-radius: 3px;
    padding: 3px 8px;
}
QPushButton:hover, QToolButton:hover {
    background-color: #dbeafe;
    border-color: #2563eb;
}
QPushButton:checked, QToolButton:checked {
    background-color: #bfdbfe;
    border-color: #2563eb;
    font-weight: 600;
}
QDockWidget {
    titlebar-close-icon: none;
}
QDockWidget::title {
    background-color: #e2e5ea;
    border: 1px solid #c5cbd3;
    padding: 4px 6px;
    font-weight: 600;
}
QTreeWidget, QTableWidget, QTextEdit, QPlainTextEdit {
    background-color: #ffffff;
    color: #0f172a;
    border: 1px solid #c5cbd3;
    gridline-color: #e2e8f0;
}
QHeaderView::section {
    background-color: #eef0f3;
    color: #334155;
    border: 1px solid #cbd5e1;
    padding: 3px 6px;
    font-weight: 600;
}
QTabWidget::pane {
    border: 1px solid #aeb6c2;
    background-color: #ffffff;
}
QTabBar::tab {
    background-color: #e2e5ea;
    color: #475569;
    padding: 5px 12px;
    border: 1px solid #c5cbd3;
}
QTabBar::tab:selected {
    background-color: #ffffff;
    color: #0f172a;
    font-weight: 600;
}
QStatusBar {
    background-color: #e2e5ea;
    border-top: 1px solid #c5cbd3;
}
"""

DARK_QSS = """
QMainWindow, QWidget {
    background-color: #1b2029;
    color: #e2e8f0;
    font-family: "Segoe UI", "Noto Sans SC", "Microsoft YaHei", sans-serif;
    font-size: 12px;
}
QMenuBar {
    background-color: #232936;
    border-bottom: 1px solid #2f3747;
}
QMenuBar::item:selected, QMenu::item:selected {
    background-color: #1e3a8a;
    color: #f8fafc;
}
QMenu {
    background-color: #131720;
    border: 1px solid #414b60;
}
QToolBar {
    background-color: #1b2029;
    border-bottom: 1px solid #2f3747;
    spacing: 4px;
    padding: 2px 4px;
}
QPushButton, QToolButton {
    background-color: #232936;
    color: #e2e8f0;
    border: 1px solid #414b60;
    border-radius: 3px;
    padding: 3px 8px;
}
QPushButton:hover, QToolButton:hover {
    background-color: #1e3a8a;
    border-color: #3b82f6;
}
QPushButton:checked, QToolButton:checked {
    background-color: #1d4ed8;
    border-color: #60a5fa;
    font-weight: 600;
}
QDockWidget::title {
    background-color: #232936;
    border: 1px solid #2f3747;
    padding: 4px 6px;
    font-weight: 600;
}
QTreeWidget, QTableWidget, QTextEdit, QPlainTextEdit, QComboBox, QLineEdit, QDoubleSpinBox, QSpinBox {
    background-color: #131720;
    color: #e2e8f0;
    border: 1px solid #323c4e;
    gridline-color: #2a3242;
}
QHeaderView::section {
    background-color: #1f2633;
    color: #cbd5e1;
    border: 1px solid #323c4e;
    padding: 3px 6px;
    font-weight: 600;
}
QTabWidget::pane {
    border: 1px solid #414b60;
    background-color: #131720;
}
QTabBar::tab {
    background-color: #232936;
    color: #94a3b8;
    padding: 5px 12px;
    border: 1px solid #2f3747;
}
QTabBar::tab:selected {
    background-color: #131720;
    color: #f8fafc;
    font-weight: 600;
}
QStatusBar {
    background-color: #232936;
    border-top: 1px solid #2f3747;
}
"""


def get_stylesheet(dark: bool) -> str:
    """Return full Qt QSS stylesheet for dark or light mode."""
    return DARK_QSS if dark else LIGHT_QSS
