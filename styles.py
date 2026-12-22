# Author: Professor Thiago Santos at UFOP, Brazil
# -*- coding: utf-8 -*-
"""
Centralized styles and colors system for EmoPyLab application.
All colors, fonts and styles are defined here and aligned with the EmoPyLab logo palette.

UTF-8 without BOM - Central style system for EmoPyLab
"""
from dataclasses import dataclass, field
import sys
import re
from pathlib import Path
from typing import Dict, Tuple


def _system_font_family() -> str:
    """Choose a native UI font that Qt resolves reliably on each platform."""
    if sys.platform == "darwin":
        return "SF Pro Text"
    if sys.platform.startswith("win"):
        return "Segoe UI"
    return "Noto Sans"


def _system_mono_font_family() -> str:
    """Choose a native monospace font with a safe Qt fallback per platform."""
    if sys.platform == "darwin":
        return "SF Mono"
    if sys.platform.startswith("win"):
        return "Cascadia Mono"
    return "DejaVu Sans Mono"


_ASSETS = (Path(__file__).resolve().parent / "core" / "ui" / "assets").as_posix()


@dataclass
class ColorPalette:
    """
    Application color palette.
    Accents come from the logo (gold, green, petrol, blue); neutral roles use slate tones.
    
    Main colors:
    - primary: Petrol brand accent
    - background: Cool application canvas
    - surface: White panels
    - text: Slate foreground
    """

    # Brand accent: the petrol blue of the logo, dark enough for white text.
    primary: str = "#0E6577"
    primary_dark: str = "#0A4D5C"
    primary_light: str = "#127D93"
    primary_subtle: str = "#E0F2F5"

    # Legacy token names of the high-emphasis button; values follow the brand accent.
    splash_blue: str = "#0E6577"
    splash_blue_hover: str = "#127D93"
    splash_blue_pressed: str = "#0A4D5C"
    splash_blue_tint: str = "#E0F2F5"
    on_splash_blue: str = "#FFFFFF"

    # Status colors keep their usual meaning and are never the only cue.
    success: str = "#1B7A43"
    warning: str = "#8A5A00"
    warning_gold: str = "#8A5A00"
    danger: str = "#B42318"
    info: str = "#0369A1"

    # Light-theme surfaces.
    background: str = "#FFFFFF"
    surface: str = "#FFFFFF"
    surface_variant: str = "#F1F5F9"
    surface_soft: str = "#F8FAFC"
    surface_active: str = "#E2E8F0"

    # Text and accessible contrast roles.
    text_primary: str = "#0F172A"
    text_secondary: str = "#475569"
    text_muted: str = "#64748B"
    text_disabled: str = "#94A3B8"
    text_on_primary: str = "#FFFFFF"

    # Borders and focus affordances.
    border: str = "#CBD5E1"
    border_light: str = "#E2E8F0"
    divider: str = "#E2E8F0"
    border_focus: str = "#127D93"
    focus_ring: str = "#8FD3DE"

    # Legacy semantic aliases retained for plugin/UI compatibility.
    accent_blue: str = "#0E6577"
    accent_orange: str = "#1F6B45"
    selection_blue: str = "#0E6577"
    selection_orange: str = "#1F6B45"

    # The three stops of the logo, for decoration (never for text).
    logo_gradient: Tuple[str, ...] = ("#E39E15", "#3FB169", "#0EA5E9")

    # Petrol ramp, light-to-dark: magnitudes, never identities.
    brand_scale: Tuple[str, ...] = (
        "#F0FAFC", "#E0F2F5", "#BFE6ED", "#8FD3DE", "#55B8C8", "#2296AB",
        "#127D93", "#0E6577", "#0A4D5C", "#083C48", "#062830",
    )

    # One color per algorithm, in fixed order: petrol, gold, blue, brick, green. Each theme has its own steps,
    # checked for color-vision deficiency (adjacent pairs) and for contrast with the chart surface.
    chart_series: Tuple[str, ...] = ("#00809C", "#C28015", "#4F92E0", "#8D3C24", "#539F73")
    chart_reference_front: str = "#0F172A"
    #: Marks the solution chosen by the decision module: gold, as in the logo.
    chart_highlight: str = "#E39E15"

    # Dark theme roles (black canvas, neutral surfaces, brand accent).
    dark_background: str = "#000000"
    dark_surface: str = "#111214"
    dark_surface_variant: str = "#1C1E21"
    dark_surface_soft: str = "#16181B"
    dark_surface_active: str = "#2A2D31"
    dark_text_primary: str = "#FEFEFE"
    dark_text_secondary: str = "#CBD5E1"
    dark_text_muted: str = "#94A3B8"
    dark_text_disabled: str = "#64748B"
    dark_border: str = "#34383D"
    dark_border_light: str = "#26292D"

    def chart_palette(self) -> Tuple[str, ...]:
        """Return the chart-series palette of the active theme."""
        return self.chart_series

    def to_dict(self) -> Dict[str, str]:
        """Return palette as dictionary for use with qt_material."""
        return {
            "primary": self.primary,
            "primary_dark": self.primary_dark,
            "primary_light": self.primary_light,
            "splash_blue": self.splash_blue,
            "splash_blue_hover": self.splash_blue_hover,
            "splash_blue_pressed": self.splash_blue_pressed,
            "splash_blue_tint": self.splash_blue_tint,
            "on_splash_blue": self.on_splash_blue,
            "success": self.success,
            "warning": self.warning,
            "danger": self.danger,
            "info": self.info,
            "background": self.background,
            "surface": self.surface,
            "text_primary": self.text_primary,
            "text_secondary": self.text_secondary,
        }

@dataclass
class Typography:
    """Typography configuration."""
    
    # Qt accepts one preferred family; choose it from the host OS and fall back
    # to each platform's standard typefaces when it is not installed.
    font_family: str = field(default_factory=_system_font_family)
    font_family_mono: str = field(default_factory=_system_mono_font_family)

    # Compact but readable scientific workstation scale.
    font_size_xs: int = 10
    font_size_sm: int = 11
    font_size_base: int = 13
    font_size_lg: int = 14
    font_size_xl: int = 16
    font_size_2xl: int = 20
    font_size_3xl: int = 24
    font_size_caption: int = 11
    font_size_code: int = 12
    font_size_heading: int = 16
    font_size_display: int = 20
    line_height_base: float = 1.35

    # Semantic aliases useful to widgets that need a text hierarchy.
    body_size: int = 13
    heading_size: int = 16
    display_size: int = 20
    code_size: int = 12
    caption_size: int = 11

    # Font weights
    font_weight_normal: int = 400
    font_weight_medium: int = 500
    font_weight_semibold: int = 600
    font_weight_bold: int = 700


@dataclass
class Spacing:
    """Spacing system."""
    
    xs: int = 4
    sm: int = 6
    md: int = 8
    lg: int = 12
    xl: int = 16
    xxl: int = 24
    xxxl: int = 32


@dataclass
class AnimationSettings:
    """Animation configuration."""
    
    duration_fast: int = 150
    duration_normal: int = 300
    duration_slow: int = 500
    
    # Easing curves (QEasingCurve.Type)
    easing_default: str = "InOutCubic"
    easing_entrance: str = "OutCubic"
    easing_exit: str = "InCubic"


_LIGHT: Dict[str, object] = {
    name: getattr(ColorPalette(), name)
    for name in (
        "background", "surface", "surface_variant", "surface_soft", "surface_active", "text_primary",
        "text_secondary", "text_muted", "text_disabled", "border", "border_light", "divider", "primary",
        "primary_dark", "primary_light", "primary_subtle", "splash_blue", "splash_blue_hover",
        "splash_blue_pressed", "splash_blue_tint", "on_splash_blue", "border_focus", "focus_ring",
        "text_on_primary", "success", "warning", "warning_gold", "danger", "info", "accent_blue", "accent_orange",
        "selection_blue", "selection_orange", "chart_series", "chart_reference_front",
    )
}

_DARK: Dict[str, object] = {
    "background": "#000000", "surface": "#111214", "surface_variant": "#1C1E21", "surface_soft": "#16181B",
    "surface_active": "#2A2D31", "text_primary": "#FEFEFE", "text_secondary": "#CBD5E1", "text_muted": "#94A3B8",
    "text_disabled": "#64748B", "border": "#34383D", "border_light": "#26292D", "divider": "#26292D",
    "primary": "#45B3C7", "primary_dark": "#8FD3DE", "primary_light": "#55B8C8", "primary_subtle": "#0F3A45",
    "splash_blue": "#127D93", "splash_blue_hover": "#1A8DA5", "splash_blue_pressed": "#0E6577",
    "splash_blue_tint": "#0F3A45", "on_splash_blue": "#FFFFFF", "border_focus": "#55B8C8",
    "focus_ring": "#2296AB", "text_on_primary": "#062830", "success": "#4CC38A", "warning": "#F2B93B",
    "warning_gold": "#F2B93B", "danger": "#F97066", "info": "#4DB5F0", "accent_blue": "#45B3C7",
    "accent_orange": "#4CC38A", "selection_blue": "#127D93", "selection_orange": "#2A7F55",
    "chart_series": ("#26A0BA", "#C28A1E", "#5B93EA", "#BB5033", "#45B77D"),
    "chart_reference_front": "#FFFFFF",
}

# Light value -> dark value, by the role the color plays. The same hex can be a surface in one theme and a text in the
# other, so one table for all roles would be ambiguous.
_TEXT_PAIRS: Dict[str, str] = {
    str(_LIGHT[name]): str(_DARK[name])
    for name in ("text_primary", "text_secondary", "text_muted", "text_disabled", "primary", "primary_dark",
                 "primary_light", "success", "warning", "danger", "info")
}
_FILL_PAIRS: Dict[str, str] = {
    "#F8FAFC": "#16181B", "#FFFFFF": "#111214", "#F1F5F9": "#1C1E21", "#E2E8F0": "#2A2D31", "#CBD5E1": "#34383D",
    "#64748B": "#94A3B8", "#E0F2F5": "#0F3A45", "#0E6577": "#127D93", "#127D93": "#1A8DA5", "#0A4D5C": "#0E6577",
    "#1F6B45": "#2A7F55",
}
_LINE_PAIRS: Dict[str, str] = {
    "#E2E8F0": "#26292D", "#CBD5E1": "#34383D", "#127D93": "#55B8C8", "#0E6577": "#45B3C7", "#0A4D5C": "#8FD3DE",
    "#8FD3DE": "#2296AB", "#B42318": "#F97066", "#1B7A43": "#4CC38A", "#8A5A00": "#F2B93B", "#0369A1": "#4DB5F0",
}
# Dark values that styles written while the dark theme is active use in a role the tables above do not produce.
_DARK_FILL_EXTRA = {"#000000": "#FFFFFF", "#45B3C7": "#0E6577", "#55B8C8": "#127D93"}
# The white of the dark theme is #FEFEFE so that it is not taken for the white text of filled buttons.
_DARK_TEXT_EXTRA = {"#062830": "#FFFFFF"}

_DECLARATION = re.compile(r"([\w-]+)(\s*:\s*)([^;{}]+)")
_HEX = re.compile(r"#[0-9A-Fa-f]{6}\b")


def retint(css: str, source: str, target: str) -> str:
    """Translate a widget stylesheet written for one theme to the other.

    Most widgets receive their style once, with the colors of the theme active at that moment. Translating the text
    reaches all of them without rebuilding the interface.
    """
    if source == target:
        return css

    def table(pairs: Dict[str, str], extra: Dict[str, str]) -> Dict[str, str]:
        if target == "dark":
            return pairs
        return {**extra, **{dark: light for light, dark in pairs.items()}}

    text, fill, line = table(_TEXT_PAIRS, _DARK_TEXT_EXTRA), table(_FILL_PAIRS, _DARK_FILL_EXTRA), table(_LINE_PAIRS, {})

    def declaration(match: "re.Match[str]") -> str:
        name = match[1].lower()
        if name in ("color", "selection-color"):
            pairs = text
        elif "border" in name or name in ("gridline-color", "outline"):
            pairs = line
        else:
            pairs = fill
        return match[1] + match[2] + _HEX.sub(lambda m: pairs.get(m[0].upper(), m[0]), match[3])

    return _DECLARATION.sub(declaration, css)


class AppStyles:
    """
    Main styles class for EmoPyLab application.
    Use as single source of truth for all styles.
    
    This class centralizes all colors, fonts and styles
    to ensure visual consistency across the application.
    
    Usage:
        from styles import AppStyles
        
        # Colors
        color = AppStyles.colors.primary
        
        # Stylesheet
        widget.setStyleSheet(f"background: {AppStyles.colors.surface};")
    """
    
    colors = ColorPalette()
    typography = Typography()
    spacing = Spacing()
    animation = AnimationSettings()
    current_theme = "light"

    @classmethod
    def set_theme_mode(cls, mode: str = "light") -> None:
        """Switch the active color tokens between light mode (default, for paper prints) and dark mode."""
        cls.current_theme = "dark" if mode.lower() == "dark" else "light"
        for name, value in (_LIGHT if cls.current_theme == "light" else _DARK).items():
            setattr(cls.colors, name, value)

    @staticmethod
    def get_stylesheet() -> str:
        """
        Return complete CSS stylesheet for the application.
        Complementary to the application theme.
        """
        colors = AppStyles.colors
        typo = AppStyles.typography
        
        return f"""
        /* EmoPyLab scientific workstation design system */
        QMainWindow, QWidget {{
            background-color: {colors.background};
            color: {colors.text_primary};
            font-family: '{typo.font_family}';
            font-size: {typo.font_size_base}px;
        }}
        QWidget:disabled {{ color: {colors.text_disabled}; }}

        QMenuBar {{
            background-color: {colors.surface};
            color: {colors.text_secondary};
            border-bottom: 1px solid {colors.border_light};
            padding: 2px 6px;
        }}
        QMenuBar::item {{ padding: 6px 10px; border-radius: 6px; }}
        QMenuBar::item:selected {{
            background-color: {colors.primary_subtle};
            color: {colors.primary_dark};
        }}
        QMenu {{
            background-color: {colors.surface};
            color: {colors.text_primary};
            border: 1px solid {colors.border_light};
            padding: 5px;
        }}
        QMenu::item {{ padding: 7px 24px 7px 10px; border-radius: 5px; }}
        QMenu::item:selected {{ background-color: {colors.primary_subtle}; color: {colors.primary_dark}; }}

        QScrollArea, QAbstractScrollArea {{ border: 0; background: transparent; }}
        QScrollBar:vertical {{
            background: transparent; width: 10px; margin: 2px 0;
        }}
        QScrollBar::handle:vertical {{
            background: {colors.border}; min-height: 28px; border-radius: 5px;
        }}
        QScrollBar::handle:vertical:hover {{ background: {colors.text_muted}; }}
        QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
        QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background: transparent; height: 0; }}
        QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 0 2px; }}
        QScrollBar::handle:horizontal {{ background: {colors.border}; min-width: 28px; border-radius: 5px; }}
        QScrollBar::handle:horizontal:hover {{ background: {colors.text_muted}; }}
        QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal,
        QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{ background: transparent; width: 0; }}

        QGroupBox {{
            background-color: {colors.surface};
            color: {colors.text_primary};
            border: 1px solid {colors.border_light};
            border-radius: 8px;
            margin-top: 16px;
            padding: 16px 12px 12px 12px;
            font-weight: {typo.font_weight_semibold};
        }}
        QGroupBox::title {{
            subcontrol-origin: margin; subcontrol-position: top left;
            left: 10px; padding: 0 6px; color: {colors.text_primary};
            background: transparent;
        }}
        QLabel {{ color: {colors.text_primary}; background: transparent; }}

        QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {{
            min-height: 30px; padding: 5px 10px;
            border: 1px solid {colors.border}; border-radius: 7px;
            background-color: {colors.surface}; color: {colors.text_primary};
            selection-background-color: {colors.primary}; selection-color: {colors.text_on_primary};
        }}
        QLineEdit:hover, QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover {{ border-color: {colors.primary_light}; }}
        QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{
            border: 2px solid {colors.border_focus};
            background-color: {colors.surface};
        }}
        QLineEdit:disabled, QComboBox:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled {{
            color: {colors.text_disabled}; background-color: {colors.surface_variant}; border-color: {colors.border_light};
        }}
        QLineEdit[readOnly="true"] {{ background-color: {colors.surface_soft}; }}
        QComboBox::drop-down {{ border: 0; width: 26px; }}
        QComboBox::down-arrow {{ image: url("{_ASSETS}/chevron-down.svg"); width: 12px; height: 12px; }}
        QSpinBox, QDoubleSpinBox {{ padding-right: 24px; }}
        QAbstractSpinBox QLineEdit {{ min-height: 0; padding: 0 0 0 8px; border: 0; background: transparent; }}
        QSpinBox::up-button, QDoubleSpinBox::up-button {{
            subcontrol-origin: border; subcontrol-position: top right; width: 22px; border: 0; background: transparent;
        }}
        QSpinBox::down-button, QDoubleSpinBox::down-button {{
            subcontrol-origin: border; subcontrol-position: bottom right; width: 22px; border: 0; background: transparent;
        }}
        QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{ image: url("{_ASSETS}/chevron-up.svg"); width: 10px; height: 10px; }}
        QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{ image: url("{_ASSETS}/chevron-down.svg"); width: 10px; height: 10px; }}
        QComboBox QAbstractItemView {{
            background: {colors.surface}; color: {colors.text_primary};
            border: 1px solid {colors.border_light}; selection-background-color: {colors.primary_subtle};
            selection-color: {colors.primary_dark}; padding: 4px;
        }}

        QPlainTextEdit, QTextEdit {{
            border: 1px solid {colors.border}; border-radius: 8px;
            background-color: {colors.surface}; color: {colors.text_primary}; padding: 8px;
            selection-background-color: {colors.primary}; selection-color: {colors.text_on_primary};
        }}
        QPlainTextEdit:focus, QTextEdit:focus {{ border: 2px solid {colors.border_focus}; }}

        QListWidget {{
            border: 1px solid {colors.border_light}; border-radius: 8px;
            background-color: {colors.surface}; alternate-background-color: {colors.surface_soft};
            outline: 0;
        }}
        QListWidget::item {{ min-height: 26px; padding: 5px 8px; border-radius: 5px; margin: 1px 3px; }}
        QListWidget::item:hover {{ background-color: {colors.surface_variant}; }}
        QListWidget::item:selected {{
            background-color: {colors.primary_subtle}; color: {colors.primary_dark}; font-weight: {typo.font_weight_semibold};
        }}
        QListWidget:focus {{ border: 2px solid {colors.border_focus}; }}

        QPushButton {{
            min-height: 30px; padding: 6px 12px; border: 1px solid {colors.border}; border-radius: 7px;
            background-color: {colors.surface}; color: {colors.text_primary}; font-weight: {typo.font_weight_medium};
        }}
        QPushButton:hover {{ background-color: {colors.splash_blue_tint}; border-color: {colors.splash_blue}; }}
        QPushButton:pressed {{ background-color: {colors.splash_blue_tint}; border-color: {colors.splash_blue_pressed}; }}
        QPushButton:focus {{ border: 2px solid {colors.border_focus}; }}
        QPushButton:disabled {{ background-color: {colors.surface_variant}; color: {colors.text_disabled}; border-color: {colors.border_light}; }}

        QCheckBox, QRadioButton {{ spacing: 7px; color: {colors.text_primary}; }}
        QCheckBox:focus, QRadioButton:focus {{ color: {colors.primary_dark}; }}
        QCheckBox::indicator, QAbstractItemView::indicator {{
            width: 16px; height: 16px; border: 1px solid {colors.text_disabled}; border-radius: 4px;
            background-color: {colors.surface};
        }}
        QCheckBox::indicator:checked, QAbstractItemView::indicator:checked {{
            image: url("{_ASSETS}/check.svg"); border-color: {colors.splash_blue}; background-color: {colors.splash_blue};
        }}
        QCheckBox::indicator:disabled {{ border-color: {colors.border_light}; background-color: {colors.surface_variant}; }}
        QRadioButton::indicator {{ width: 16px; height: 16px; }}

        QProgressBar {{
            min-height: 10px; border: 0; border-radius: 5px; text-align: center;
            background-color: {colors.surface_active}; color: {colors.text_secondary};
        }}
        QProgressBar::chunk {{ background-color: {colors.primary}; border-radius: 5px; }}
        QSplitter::handle {{ background-color: transparent; }}
        QSplitter::handle:hover {{ background-color: {colors.border}; }}

        QTableWidget {{
            border: 1px solid {colors.border_light}; border-radius: 8px;
            background-color: {colors.surface}; gridline-color: {colors.border_light};
            alternate-background-color: {colors.surface_soft};
            selection-background-color: {colors.primary_subtle}; selection-color: {colors.text_primary};
        }}
        QTableWidget::item {{ padding: 5px 7px; border: 0; }}
        QTableWidget:focus {{ border: 2px solid {colors.border_focus}; }}
        QHeaderView::section {{
            background-color: {colors.surface_variant}; color: {colors.text_secondary}; border: 0;
            border-bottom: 1px solid {colors.border_light}; padding: 8px 7px;
            font-weight: {typo.font_weight_semibold};
        }}

        QTabWidget#primaryWorkflowTabs {{ background-color: {colors.background}; }}
        QTabWidget#primaryWorkflowTabs::pane {{ border: 0; border-top: 1px solid {colors.border_light}; background-color: {colors.background}; margin: 0; }}
        QTabWidget#primaryWorkflowTabs::tab-bar {{ alignment: center; background-color: {colors.surface}; }}
        QTabBar#primaryWorkflowTabBar {{ background-color: {colors.surface}; min-height: 64px; border: 0; border-bottom: 1px solid {colors.border_light}; }}
        QTabBar#primaryWorkflowTabBar::tab {{ background: transparent; color: {colors.text_muted}; border: 0; margin: 0; padding: 0; min-height: 64px; }}
        QTabBar#primaryWorkflowTabBar::tab:selected {{ color: {colors.text_primary}; }}
        QToolTip {{ background-color: {colors.surface_variant}; color: {colors.text_primary}; border: 1px solid {colors.border}; padding: 7px 9px; }}
        """

    @staticmethod
    def get_qt_material_theme() -> Dict[str, str]:
        """
        Return extra configuration for qt_material.
        Use with apply_stylesheet(app, extra=AppStyles.get_qt_material_theme())
        """
        return AppStyles.colors.to_dict()

    @staticmethod
    def get_app_shell_stylesheet() -> str:
        """Return the compact top-shell stylesheet contract."""
        colors = AppStyles.colors
        return (
            f"background-color: {colors.surface}; "
            f"border-bottom: 1px solid {colors.border_light};"
        )
    
    @staticmethod
    def get_catalog_list_style(selection_color: str | None = None) -> str:
        """Return a consistent catalog list treatment with a semantic selection color."""
        colors = AppStyles.colors
        selected_foreground = selection_color or colors.warning_gold
        return f"""
            QListWidget {{
                border: 1px solid {colors.border_light};
                border-radius: 8px;
                background: {colors.surface};
            }}
            QListWidget::item {{
                color: {colors.text_primary};
                min-height: 26px;
                padding: 5px 8px;
                margin: 1px 3px;
                border-radius: 5px;
            }}
            QListWidget::item:hover {{ background: {colors.surface_variant}; }}
            QListWidget::item:selected {{
                background: {colors.primary_subtle};
                color: {selected_foreground};
                border: 1px solid {colors.primary_light};
                font-weight: {AppStyles.typography.font_weight_semibold};
            }}
        """

    @staticmethod
    def get_algorithm_list_style() -> str:
        """Return the accented stylesheet for algorithm catalogs."""
        return AppStyles.get_catalog_list_style(AppStyles.colors.warning_gold)

    @staticmethod
    def get_problem_list_style() -> str:
        """Return the accented stylesheet for problem catalogs."""
        return AppStyles.get_catalog_list_style(AppStyles.colors.primary_light)

    @staticmethod
    def get_metric_list_style() -> str:
        """Return the accented stylesheet for metric catalogs."""
        colors = AppStyles.colors
        return AppStyles.get_catalog_list_style(colors.success)

    @staticmethod
    def get_search_input_style() -> str:
        """Return a compact, high-contrast search field treatment."""
        colors = AppStyles.colors
        return (
            f"background: {colors.surface}; color: {colors.text_primary}; "
            f"border: 1px solid {colors.border}; border-radius: 8px; "
            "min-height: 30px; padding: 5px 10px;"
        )

    @staticmethod
    def get_chip_badge_style(variant: str = "neutral") -> str:
        """Return a semantic pill style for counts, filters, and status chips."""
        colors = AppStyles.colors
        variants = {
            "primary": (colors.primary_dark, colors.primary_subtle, colors.focus_ring),
            "success": (colors.success, colors.primary_subtle, colors.focus_ring),
            "warning": (colors.warning, colors.primary_subtle, colors.focus_ring),
            "danger": (colors.danger, colors.primary_subtle, colors.focus_ring),
            "neutral": (colors.text_secondary, colors.surface_soft, colors.border_light),
        }
        foreground, background, border = variants.get(variant, variants["neutral"])
        return (
            f"color: {foreground}; background: {background}; border: 1px solid {border}; "
            f"border-radius: 999px; padding: 2px 7px; font-size: {AppStyles.typography.font_size_caption}px; "
            f"font-weight: {AppStyles.typography.font_weight_semibold};"
        )

    @staticmethod
    def get_kpi_card_style(accent: str | None = None) -> str:
        """Return a restrained summary-card surface for workload and metric totals."""
        colors = AppStyles.colors
        border = accent or colors.primary
        return (
            f"color: {colors.text_primary}; background: {colors.surface}; "
            f"border: 1px solid {colors.border_light}; border-top: 2px solid {border}; "
            "border-radius: 8px; padding: 10px;"
        )

    @staticmethod
    def get_stat_header_style() -> str:
        """Return the table-header style used by statistical result views."""
        colors = AppStyles.colors
        return (
            f"background: {colors.surface_variant}; color: {colors.text_secondary}; "
            f"border-bottom: 1px solid {colors.border_light}; padding: 8px 7px; "
            f"font-weight: {AppStyles.typography.font_weight_semibold};"
        )

    @staticmethod
    def get_metric_row_highlight_style() -> str:
        """Return an accessible best-result highlight without changing data meaning."""
        colors = AppStyles.colors
        return f"background: {colors.primary_subtle}; color: {colors.primary_dark}; font-weight: 600;"

    @staticmethod
    def get_chart_palette() -> Tuple[str, ...]:
        """Return the shared palette of the charts, checked for color-vision deficiency."""
        return AppStyles.colors.chart_palette()

    @staticmethod
    def get_selection_card_style(color: str | None = None) -> str:
        """
        Return stylesheet for selection cards with white text on a brand background.
        """
        colors = AppStyles.colors
        bg_color = color or colors.primary
        return f"""
            background: {bg_color};
            color: #FFFFFF;
            border: 1px solid rgba(14, 101, 119, 0.4);
            border-radius: 8px;
            padding: 8px;
            font-weight: 700;
        """
    
    @staticmethod
    def get_title_style() -> str:
        """Return stylesheet for titles."""
        colors = AppStyles.colors
        return f"color: {colors.accent_blue}; font-weight: 700;"

    @staticmethod
    def get_muted_style() -> str:
        """Return stylesheet for secondary/muted text."""
        colors = AppStyles.colors
        return f"color: {colors.text_secondary};"

    @staticmethod
    def get_helper_text_style() -> str:
        """Return stylesheet for short helper text below dense controls."""
        colors = AppStyles.colors
        typo = AppStyles.typography
        return f"color: {colors.text_secondary}; font-size: {typo.font_size_sm}px;"

    @staticmethod
    def get_section_subtitle_style() -> str:
        """Return stylesheet for section subtitles and explanatory copy."""
        colors = AppStyles.colors
        typo = AppStyles.typography
        return f"color: {colors.text_secondary}; font-size: {typo.font_size_base}px;"

    @staticmethod
    def get_count_badge_style() -> str:
        """Return the neutral chip used for compact catalog counts."""
        return AppStyles.get_chip_badge_style()

    @staticmethod
    def get_panel_hint_style() -> str:
        """Return stylesheet for wrapped hints inside panels."""
        colors = AppStyles.colors
        return (
            f"color: {colors.text_secondary}; "
            f"background: {colors.surface_soft}; "
            f"border: 1px solid {colors.border_light}; "
            f"border-radius: 8px; "
            f"padding: 8px;"
        )

    @staticmethod
    def get_guided_panel_style() -> str:
        """Return a clear review panel without an ornamental accent rail."""
        colors = AppStyles.colors
        typo = AppStyles.typography
        return (
            f"color: {colors.text_primary}; "
            f"font-size: {typo.font_size_base}px; "
            f"background: {colors.primary_subtle}; "
            f"border: 1px solid {colors.focus_ring}; "
            f"border-radius: 8px; "
            f"padding: 9px 10px;"
        )

    @staticmethod
    def get_primary_button_style() -> str:
        """Return the single high-emphasis action treatment."""
        colors = AppStyles.colors
        typo = AppStyles.typography
        return f"""
            QPushButton {{
                min-height: 30px;
                background-color: {colors.splash_blue};
                color: {colors.on_splash_blue};
                border: 1px solid {colors.splash_blue_pressed};
                border-radius: 7px;
                padding: 6px 14px;
                font-weight: {typo.font_weight_semibold};
            }}
            QPushButton:hover {{ background-color: {colors.splash_blue_hover}; }}
            QPushButton:pressed {{ background-color: {colors.splash_blue_pressed}; }}
            QPushButton:focus {{ border: 2px solid {colors.on_splash_blue}; }}
            QPushButton:disabled {{
                background-color: {colors.surface_active}; color: {colors.text_disabled}; border-color: {colors.border_light};
            }}
        """

    @staticmethod
    def get_secondary_button_style() -> str:
        """Return the low-emphasis action treatment."""
        colors = AppStyles.colors
        typo = AppStyles.typography
        return f"""
            QPushButton {{
                min-height: 30px;
                background-color: {colors.surface}; color: {colors.text_primary};
                border: 1px solid {colors.border}; border-radius: 7px;
                padding: 6px 12px; font-weight: {typo.font_weight_medium};
            }}
            QPushButton:hover {{ background-color: {colors.splash_blue_tint}; border-color: {colors.splash_blue}; }}
            QPushButton:pressed {{ background-color: {colors.splash_blue_tint}; border-color: {colors.splash_blue_pressed}; }}
            QPushButton:focus {{ border: 2px solid {colors.border_focus}; }}
            QPushButton:disabled {{
                background-color: {colors.surface_variant}; color: {colors.text_disabled}; border-color: {colors.border_light};
            }}
        """

    @staticmethod
    def get_danger_button_style() -> str:
        """Return a legible destructive-action treatment."""
        colors = AppStyles.colors
        typo = AppStyles.typography
        return f"""
            QPushButton {{
                min-height: 30px;
                background-color: {colors.surface}; color: {colors.danger}; border: 1px solid {colors.border};
                border-radius: 7px; padding: 6px 12px; font-weight: {typo.font_weight_semibold};
            }}
            QPushButton:hover {{ background-color: {colors.surface_variant}; border-color: {colors.danger}; }}
            QPushButton:pressed {{ background-color: {colors.surface_active}; }}
            QPushButton:focus {{ border: 2px solid {colors.danger}; }}
            QPushButton:disabled {{
                background-color: {colors.surface_variant}; color: {colors.text_disabled}; border-color: {colors.border_light};
            }}
        """

    @staticmethod
    def get_status_pill_style(color: str | None = None) -> str:
        """Return compact status-pill styling with an accessible foreground."""
        colors = AppStyles.colors
        fg = color or AppStyles.colors.success
        return (
            f"color: {fg}; background: {colors.surface_soft}; border: 1px solid {colors.border_light}; "
            f"border-radius: 999px; padding: 3px 8px; font-size: {AppStyles.typography.font_size_caption}px; "
            f"font-weight: {AppStyles.typography.font_weight_semibold};"
        )

    @staticmethod
    def get_metric_tile_style(accent: str | None = None) -> str:
        """Return a summary metric tile without decorative accent rails."""
        return AppStyles.get_kpi_card_style(accent=accent)

    @staticmethod
    def get_log_view_style() -> str:
        """Return cross-platform technical log/editor styling."""
        colors = AppStyles.colors
        typo = AppStyles.typography
        return (
            f"font-family: '{typo.font_family_mono}'; font-size: {typo.font_size_code}px; "
            f"color: {colors.text_secondary}; background: {colors.surface_soft}; "
            f"border: 1px solid {colors.border_light}; border-radius: 8px; padding: 8px;"
        )

    @staticmethod
    def get_table_style(object_name: str | None = None) -> str:
        """Return table stylesheet, optionally scoped to an object name."""
        colors = AppStyles.colors
        selector = f"QTableWidget#{object_name}" if object_name else "QTableWidget"
        return f"""
            {selector} {{
                border: 1px solid {colors.border_light};
                border-radius: 8px;
                background-color: {colors.surface};
                gridline-color: {colors.border_light};
                alternate-background-color: {colors.surface_soft};
                selection-background-color: {colors.primary_subtle};
                selection-color: {colors.text_primary};
            }}
            {selector}::item {{
                border: none;
                padding: 5px 7px;
            }}
            {selector}::item:selected,
            {selector}::item:selected:active,
            {selector}::item:selected:!active {{
                background-color: {colors.primary_subtle};
                color: {colors.text_primary};
            }}
            {selector}::item:hover {{
                background-color: {colors.surface_variant};
                color: {colors.text_primary};
            }}
            {selector} QHeaderView::section {{
                background-color: {colors.surface_variant};
                color: {colors.text_secondary};
                border: 0;
                border-bottom: 1px solid {colors.border_light};
                padding: 8px 7px;
                font-weight: {AppStyles.typography.font_weight_semibold};
            }}
        """


# Export for easy import
__all__ = ['AppStyles', 'ColorPalette', 'Typography', 'Spacing', 'AnimationSettings']
