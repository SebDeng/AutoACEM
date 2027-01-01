"""How the window looks: its colours and type, in one place.

Light and quiet: white surfaces on a warm paper, hairlines instead of boxes, ink for the words. One
accent, and colour otherwise only where it means something: green inside a limit, amber outside it
or with the beam open, red for what has failed and for Stop. The probe keeps its dark viewport,
because that is an image and not the theme. Numbers are set in a monospaced face so that they do not
shift as they change.
"""

from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtGui import QColor, QFont, QPalette


@dataclass(frozen=True)
class Tokens:
    bg: str = "#F4F4F1"
    surface: str = "#FFFFFF"
    raised: str = "#FAFAF8"
    sunken: str = "#EDEDE9"
    hover: str = "#F1F1EE"
    line: str = "#E4E4DF"
    line_strong: str = "#CFCFC8"
    text: str = "#17181A"
    text2: str = "#55565A"
    text3: str = "#70716E"
    ink: str = "#17181A"
    ink_hover: str = "#2C2E32"
    ink_down: str = "#000000"
    on_ink: str = "#FFFFFF"
    accent: str = "#2B59E0"
    accent_hover: str = "#2149C2"
    accent_soft: str = "#EDF2FE"
    on_accent: str = "#FFFFFF"
    good: str = "#1B7A4C"
    good_soft: str = "#E8F5EE"
    warn: str = "#9A5400"
    warn_soft: str = "#FBF2E3"
    bad: str = "#BF2A2A"
    bad_soft: str = "#FCECEB"
    stop: str = "#D92D20"
    stop_hover: str = "#C4271B"
    stop_down: str = "#A81F15"
    viewport: str = "#000004"
    on_viewport: str = "#F5F6F8"
    on_viewport2: str = "#B7BCC6"


T = Tokens()

_UI = ["Segoe UI Variable Text", "Segoe UI", "SF Pro Text", "Helvetica Neue", "Inter", "Arial"]
_MONO = ["Cascadia Mono", "Consolas", "SF Mono", "Menlo", "JetBrains Mono", "DejaVu Sans Mono"]


def ui_font(px: int = 13, weight: QFont.Weight = QFont.Weight.Normal) -> QFont:
    font = QFont()
    font.setFamilies(_UI)
    font.setPixelSize(px)
    font.setWeight(weight)
    return font


def mono_font(px: int = 12, weight: QFont.Weight = QFont.Weight.Normal) -> QFont:
    font = QFont()
    font.setFamilies(_MONO)
    font.setStyleHint(QFont.StyleHint.Monospace)
    font.setPixelSize(px)
    font.setWeight(weight)
    return font


def caption_font() -> QFont:
    font = ui_font(11, QFont.Weight.Medium)
    font.setCapitalization(QFont.Capitalization.AllUppercase)
    font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 0.8)
    return font


def nice(text: str) -> str:
    """The plain units and words the rest of the package uses, as a person would write them."""
    return text.replace(" um", " µm").replace(" sigma", "σ").replace("+-", "±")


def stylesheet() -> str:
    return f"""
    #root, QDialog, QMessageBox {{ background: {T.bg}; }}
    QLabel {{ background: transparent; color: {T.text}; }}
    QToolTip {{
        background: {T.surface}; color: {T.text}; border: 1px solid {T.line_strong}; padding: 4px 6px;
    }}
    #header {{ background: {T.surface}; border-bottom: 1px solid {T.line}; }}
    #sidebar {{ background: {T.surface}; border-right: 1px solid {T.line}; }}
    #card {{ background: {T.surface}; border: 1px solid {T.line}; border-radius: 12px; }}
    #hairline {{ background: {T.line}; }}

    QPushButton {{
        background: {T.surface}; color: {T.text}; border: 1px solid {T.line_strong};
        border-radius: 7px; padding: 6px 12px;
    }}
    QPushButton:hover {{ background: {T.hover}; }}
    QPushButton:pressed {{ background: {T.sunken}; }}
    QPushButton:disabled {{
        background: {T.raised}; color: {T.text3}; border-color: {T.line};
    }}
    QPushButton#quiet {{
        background: transparent; color: {T.text2}; border: none; padding: 4px 8px;
    }}
    QPushButton#quiet:hover {{ color: {T.text}; background: {T.hover}; }}
    QPushButton#quiet:disabled {{ color: {T.text3}; }}
    QPushButton#primary {{
        background: {T.ink}; color: {T.on_ink}; border: none; border-radius: 9px;
        padding: 11px 12px; font-weight: 600;
    }}
    QPushButton#primary:hover {{ background: {T.ink_hover}; }}
    QPushButton#primary:pressed {{ background: {T.ink_down}; }}
    QPushButton#primary:disabled {{ background: {T.sunken}; color: {T.text3}; }}
    QPushButton#stop {{
        background: {T.stop}; color: white; border: none; border-radius: 9px;
        padding: 9px 30px; font-weight: 600;
    }}
    QPushButton#stop:hover {{ background: {T.stop_hover}; }}
    QPushButton#stop:pressed {{ background: {T.stop_down}; }}
    QPushButton#stop:disabled {{ background: {T.sunken}; color: {T.text3}; }}

    #segmented {{ background: {T.sunken}; border: none; border-radius: 8px; }}
    QPushButton#segment {{
        background: transparent; color: {T.text2}; border: none; border-radius: 6px;
        padding: 5px 6px;
    }}
    QPushButton#segment:hover {{ color: {T.text}; }}
    QPushButton#segment:checked {{
        background: {T.surface}; color: {T.text}; border: 1px solid {T.line_strong};
    }}
    QPushButton#segment:disabled {{ color: {T.text3}; }}
    QPushButton#segment:checked:disabled {{
        background: {T.raised}; color: {T.text3}; border: 1px solid {T.line};
    }}

    #writeRow {{ background: transparent; border: none; border-bottom: 1px solid {T.line}; }}
    #writePending {{
        background: {T.accent_soft}; border: 1px solid {T.accent}; border-radius: 8px;
    }}
    QPushButton#send {{
        background: {T.accent}; color: {T.on_accent}; border: none; border-radius: 6px;
        padding: 5px 14px; font-weight: 600;
    }}
    QPushButton#send:hover {{ background: {T.accent_hover}; }}
    QPushButton#send:disabled {{ background: {T.sunken}; color: {T.text3}; }}

    QScrollArea, QScrollArea > QWidget > QWidget {{ background: transparent; border: none; }}
    QScrollBar:vertical {{ background: transparent; width: 8px; margin: 0; }}
    QScrollBar::handle:vertical {{
        background: {T.line_strong}; border-radius: 4px; min-height: 24px;
    }}
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
    QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background: transparent; }}
    QPlainTextEdit {{
        background: {T.surface}; color: {T.text}; border: 1px solid {T.line}; border-radius: 8px;
        padding: 8px; selection-background-color: {T.accent_soft}; selection-color: {T.text};
    }}
    """


def light_palette() -> QPalette:
    """For what a style sheet does not reach, and so that a dark-mode desktop changes nothing."""
    palette = QPalette()
    roles = {
        QPalette.ColorRole.Window: T.bg,
        QPalette.ColorRole.WindowText: T.text,
        QPalette.ColorRole.Base: T.surface,
        QPalette.ColorRole.AlternateBase: T.raised,
        QPalette.ColorRole.Text: T.text,
        QPalette.ColorRole.Button: T.surface,
        QPalette.ColorRole.ButtonText: T.text,
        QPalette.ColorRole.ToolTipBase: T.surface,
        QPalette.ColorRole.ToolTipText: T.text,
        QPalette.ColorRole.Highlight: T.accent,
        QPalette.ColorRole.HighlightedText: T.on_accent,
    }
    for role, colour in roles.items():
        palette.setColor(role, QColor(colour))
    return palette


def contrast(one: str, other: str) -> float:
    """The WCAG contrast ratio of two colours."""

    def luminance(colour: str) -> float:
        c = QColor(colour)
        out = 0.0
        for value, weight in ((c.redF(), 0.2126), (c.greenF(), 0.7152), (c.blueF(), 0.0722)):
            linear = value / 12.92 if value <= 0.03928 else ((value + 0.055) / 1.055) ** 2.4
            out += weight * linear
        return out

    hi, lo = sorted((luminance(one), luminance(other)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


__all__ = [
    "T",
    "Tokens",
    "caption_font",
    "contrast",
    "light_palette",
    "mono_font",
    "nice",
    "stylesheet",
    "ui_font",
]
