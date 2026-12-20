"""Light Mode design-system regression tests (Arctic Research + Titanium Gold).

Dark Mode must remain visually intact: its palette values are pinned here too.
"""

import re

from app.styles.theme import (
    DARK,
    LIGHT,
    _base_css,
    _vars,
    apply_custom_css,
    init_theme,
)


def test_light_palette_matches_the_approved_design_tokens():
    assert LIGHT["app_bg"] == "#F2F6F9"
    assert LIGHT["surface"] == "#FFFFFF"
    assert LIGHT["surface_elevated"] == "#FFFFFF"
    assert LIGHT["text_primary"] == "#243746"
    assert LIGHT["text_secondary"] == "#668091"
    assert LIGHT["border"] == "#DCE5EB"
    assert LIGHT["accent"] == "#D6B77C"
    assert LIGHT["action"] == "#D6B77C"
    assert LIGHT["action_text"] == "#243746"


def test_only_one_gold_hex_is_used_in_the_brand_palette():
    gold_hexes = {"#D6B77C"}
    values = {str(value).upper() for value in LIGHT.values()}
    matched = {value for value in values if re.fullmatch(r"#[0-9A-F]{6}", value)}
    # Every warm gold tone in the light palette must be the approved gold.
    for value in matched:
        red, green, blue = (int(value[i : i + 2], 16) for i in (1, 3, 5))
        if red > 180 and green > 140 and abs(red - green) < 60 and (green - blue) > 45:
            assert value in gold_hexes, f"unexpected gold tone: {value}"
    assert LIGHT["action"] == LIGHT["accent"] == gold_hexes.pop()


def test_light_vars_derive_gold_states_and_map_streamlit_primary_to_gold():
    variables = _vars(LIGHT)
    assert "--action: #D6B77C;" in variables
    assert "--primary-color: #D6B77C;" in variables
    assert "--action-hover: color-mix(" in variables
    assert "--background-color: #F2F6F9;" in variables
    assert "--text-color: #243746;" in variables
    assert "--border-color: #DCE5EB;" in variables


def test_dark_mode_palette_is_unchanged():
    assert DARK["app_bg"] == "#111820"
    assert DARK["surface"] == "#1B2731"
    assert DARK["primary"] == "#D6B77C"
    assert DARK["primary_text"] == "#111820"
    assert DARK["accent"] == "#D6B77C"
    assert DARK["text_primary"] == "#F5F7FA"


def test_base_css_contains_the_redesigned_component_states():
    css = _base_css()
    # Gold primary buttons with navy text.
    assert "background-color: var(--action) !important;" in css
    assert "color: var(--action-text) !important;" in css
    # Selected sidebar navigation uses a gold rail.
    assert "box-shadow: inset 3px 0 0 var(--action) !important;" in css
    # Tabs and checkboxes follow the single brand gold.
    assert "border-bottom-color: var(--action) !important;" in css
    assert "background-color: var(--action) !important;" in css
    # Thinking indicator with three animated dots and reduced-motion support.
    assert "ra-thinking-dots" in css
    assert "ra-dot-pulse" in css
    assert "prefers-reduced-motion" in css
    # Full-width assistant responses: no narrow fixed column for the message body.
    assert "max-width: 100ch" not in css
    assert "[data-testid=\"stChatMessage\"]," in css
    # Readable prose measure that still lets tables and code use full width.
    assert ".ra-block-paragraph, .ra-summary-text, .ra-callout { max-width: 118ch; }" in css
    # Interactive result cards with a separate details action.
    assert "st-key-resultselect_" in css
    assert "st-key-resultdetails_" in css
    assert "cursor: pointer;" in css
    # Paper details back navigation styling.
    assert "st-key-paper_back_" in css
    # External consent offer and limitation note styles.
    assert "ra-external-offer" in css
    assert "ra-limitation-note" in css
    # Review category tabs style hooks.
    assert "review-category-note" in css
    assert "review-needs-review" in css


def test_theme_init_injects_light_then_dark_custom_properties():
    from streamlit.testing.v1 import AppTest

    script = r'''
import streamlit as st
from app.styles.theme import apply_custom_css, init_theme, toggle_theme

apply_custom_css()
init_theme()
'''
    app = AppTest.from_string(script, default_timeout=30)
    app.session_state["theme"] = "light"
    app.run()
    assert not app.exception
    injected = "\n".join(item.value for item in app.markdown)
    assert "--app-bg: #F2F6F9;" in injected
    assert "--action: #D6B77C;" in injected
    assert "color-scheme: light" in injected

    app2 = AppTest.from_string(script, default_timeout=30)
    app2.session_state["theme"] = "dark"
    app2.run()
    assert not app2.exception
    injected_dark = "\n".join(item.value for item in app2.markdown)
    assert "--app-bg: #111820;" in injected_dark
    assert "color-scheme: dark" in injected_dark


def test_css_brace_balance_and_no_unclosed_style_block():
    css = _base_css()
    assert css.count("{") == css.count("}")
    assert css.count("<style>") == css.count("</style>")
