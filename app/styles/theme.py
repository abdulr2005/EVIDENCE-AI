"""Custom CSS and theme configuration for EVIDENCE-AI Streamlit interface."""

import html

import streamlit as st


# ---------------------------------------------------------------------------
# Theme palettes
# ---------------------------------------------------------------------------

# Arctic Research + Titanium Gold light identity.
# Approved palette: background #F2F6F9, surfaces #FFFFFF, primary text
# #243746, secondary text #668091, borders #DCE5EB, brand gold #D6B77C.
LIGHT = {
    "app_bg": "#F2F6F9",
    "surface": "#FFFFFF",
    "surface_secondary": "#F0F5F9",
    "surface_elevated": "#FFFFFF",
    "sidebar_bg": "#FFFFFF",
    "chat_user_bg": "#E9F1F6",
    "chat_assistant_bg": "#FFFFFF",
    "primary": "#243746",
    "primary_hover": "#1A2A37",
    "primary_text": "#FFFFFF",
    "text_primary": "#243746",
    "text_secondary": "#668091",
    "text_muted": "#74889A",
    "border": "#DCE5EB",
    "border_strong": "#C3D1DB",
    "accent": "#D6B77C",
    # Gold is the single action color: gold surfaces always pair with navy
    # text for readability. Hover shades are derived from the same gold.
    "action": "#D6B77C",
    "action_soft": "#F4E9D6",
    "action_text": "#243746",
    "focus_ring": "#243746",
    "success": "#1F6B4D",
    "warning": "#8A5A12",
    "danger": "#B42318",
}

DARK = {
    "app_bg": "#111820",
    "surface": "#1B2731",
    "surface_secondary": "#243440",
    "surface_elevated": "#263945",
    "sidebar_bg": "#111820",
    "chat_user_bg": "#263945",
    "chat_assistant_bg": "#1B2731",
    "primary": "#D6B77C",
    "primary_hover": "#E4C994",
    "primary_text": "#111820",
    "text_primary": "#F5F7FA",
    "text_secondary": "#B5C6D3",
    "text_muted": "#91A3B0",
    "border": "#344653",
    "border_strong": "#526472",
    "accent": "#D6B77C",
    "action": "#D6B77C",
    "action_soft": "#2E2A21",
    "action_text": "#111820",
    "focus_ring": "#D6B77C",
    "success": "#66C49A",
    "warning": "#E6B85C",
    "danger": "#FF8C82",
}

PALETTES = {"light": LIGHT, "dark": DARK}

BRAND_NAME = "Verity Research"
BRAND_TAGLINE = "Evidence-Based Research Intelligence"
BRAND_LOGO_SVG = (
    '<svg class="brand-mark" viewBox="0 0 40 40" fill="none" '
    'xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
    '<circle cx="17.5" cy="17.5" r="10.5" stroke="currentColor" stroke-width="2.4"/>'
    '<path d="M25.4 25.4L34 34" stroke="currentColor" stroke-width="2.8" '
    'stroke-linecap="round"/>'
    '<path d="M12.2 17.6L16 21.4L23.1 14" stroke="currentColor" stroke-width="2.4" '
    'stroke-linecap="round" stroke-linejoin="round"/>'
    "</svg>"
)


def brand_lockup_html(extra_class: str = "") -> str:
    """Render the inline SVG mark beside the product wordmark."""
    classes = f"brand-lockup {extra_class}".strip()
    return (
        f'<div class="{classes}">{BRAND_LOGO_SVG}'
        f'<div class="brand-text"><span class="brand-name">{BRAND_NAME}</span>'
        f'<span class="brand-tagline">{BRAND_TAGLINE}</span></div></div>'
    )


def _vars(palette: dict) -> str:
    """Build the CSS custom property declarations for a palette."""
    lines = [f"--{key.replace('_', '-')}: {value};" for key, value in palette.items()]
    hover_surface = (
        palette["surface_elevated"]
        if palette["app_bg"] == DARK["app_bg"]
        else palette["surface_secondary"]
    )
    lines.extend(
        [
            f"--surface-hover: {hover_surface};",
            "--focus-ring-soft: color-mix(in srgb, var(--focus-ring) 22%, transparent);",
            # Derived gold states so only one gold hex exists per palette.
            "--action-hover: color-mix(in srgb, var(--action) 84%, var(--text-primary));",
            "--action-border: color-mix(in srgb, var(--action) 72%, var(--border-strong));",
        ]
    )
    # Streamlit's own theme variables, so native widgets follow the palette.
    lines += [
        f"--background-color: {palette['app_bg']};",
        f"--secondary-background-color: {palette['surface']};",
        f"--text-color: {palette['text_primary']};",
        f"--primary-color: {palette['action']};",
        f"--border-color: {palette['border']};",
        f"--font: var(--font-sans);",
    ]
    return "\n".join(lines)


def _base_css() -> str:
    """Static stylesheet. Colors come from CSS custom properties."""
    return """
    <style>
    :root {
        --font-sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto,
            "Helvetica Neue", Arial, sans-serif;
        --font-mono: ui-monospace, SFMono-Regular, "SF Mono", Menlo,
            Consolas, monospace;
        --radius-sm: 4px;
        --radius-md: 6px;
        --radius-lg: 8px;
        --sidebar-width: 17.5rem;
    }

    /* ---------- Base ---------- */
    .stApp {
        background-color: var(--app-bg) !important;
        color: var(--text-primary) !important;
        font-family: var(--font-sans);
        font-size: 15.5px;
        line-height: 1.55;
        -webkit-font-smoothing: antialiased;
        color-scheme: light;
    }

    #MainMenu, footer { visibility: hidden; }
    /* Keep Streamlit's header toolbar mounted: it holds the native
       sidebar-restore button when the sidebar is collapsed. */
    header[data-testid="stHeader"] {
        background: transparent !important;
        height: 0 !important;
        min-height: 0 !important;
        overflow: visible !important;
    }
    header[data-testid="stHeader"] [data-testid="stToolbar"] {
        display: flex !important;
        background: transparent !important;
        padding: 0 !important;
        overflow: visible !important;
    }
    [data-testid="stAppDeployButton"],
    [data-testid="stToolbarActions"],
    #MainMenu { display: none !important; }
    [data-testid="stExpandSidebarButton"] {
        position: fixed !important;
        top: 0.55rem !important;
        left: 0.65rem !important;
        z-index: 1001 !important;
        background-color: var(--surface) !important;
        border: 1px solid var(--border-strong) !important;
        border-radius: var(--radius-md) !important;
        color: var(--text-secondary) !important;
        width: 2.5rem !important;
        height: 2.5rem !important;
        min-height: 2.5rem !important;
        margin: 0 !important;
        padding: 0 !important;
        box-shadow: 0 1px 3px color-mix(in srgb, var(--text-primary) 8%, transparent) !important;
    }
    [data-testid="stExpandSidebarButton"] span {
        color: var(--text-secondary) !important;
    }
    [data-testid="stExpandSidebarButton"]:hover {
        background-color: var(--surface-hover) !important;
        color: var(--text-primary) !important;
    }
    [data-testid="stExpandSidebarButton"] button:hover {
        background-color: var(--surface-hover) !important;
        color: var(--text-primary) !important;
    }
    [data-testid="stExpandSidebarButton"] [data-testid="stIconMaterial"] {
        color: inherit !important;
        font-size: 1.1rem !important;
    }
    /* Only reserve room for the restored-sidebar control while it exists. */
    body:has([data-testid="stExpandSidebarButton"]) [data-testid="stMainBlockContainer"] {
        padding-top: 3.4rem !important;
    }
    /* Reclaim the sidebar's layout column once it is collapsed. */
    body:has([data-testid="stExpandSidebarButton"]) [data-testid="stSidebar"] {
        flex: 0 0 0 !important;
        width: 0 !important;
        min-width: 0 !important;
        max-width: 0 !important;
        padding-left: 0 !important;
        padding-right: 0 !important;
        border-right-width: 0 !important;
    }
    body:has([data-testid="stExpandSidebarButton"]) [data-testid="stMain"] {
        flex: 1 1 auto !important;
        width: auto !important;
        min-width: 0 !important;
    }

    .main .block-container,
    [data-testid="stMainBlockContainer"] {
        width: 100% !important;
        max-width: 100% !important;
        margin-left: 0 !important;
        margin-right: 0 !important;
        padding: 1.15rem 2.5rem 2.75rem 2.5rem !important;
    }

    div[data-testid="stVerticalBlock"] { gap: 0.7rem; }

    /* ---------- Typography ---------- */
    [data-testid="stMarkdownContainer"] {
        color: var(--text-primary) !important;
        font-size: 0.9375rem;
    }
    /* Streamlit wraps heading text in a span; let the heading define its type scale. */
    [data-testid="stMarkdownContainer"] h1 span[data-heading-text],
    [data-testid="stMarkdownContainer"] h2 span[data-heading-text],
    [data-testid="stMarkdownContainer"] h3 span[data-heading-text] {
        font-size: inherit !important;
        font-weight: inherit !important;
        line-height: inherit !important;
        color: inherit !important;
    }
    [data-testid="stMarkdownContainer"] strong { font-weight: 600; }
    [data-testid="stMarkdownContainer"] a {
        color: var(--primary);
        text-decoration: none;
    }
    [data-testid="stMarkdownContainer"] a:hover { text-decoration: underline; }
    [data-testid="stMarkdownContainer"] hr {
        border: none;
        border-top: 1px solid var(--border);
        margin: 0.9rem 0;
    }

    [data-testid="stWidgetLabel"] p {
        color: var(--text-secondary) !important;
        font-size: 0.875rem !important;
        font-weight: 500 !important;
        margin-bottom: 0.3rem !important;
    }

    .page-title {
        font-size: 2rem;
        font-weight: 600;
        color: var(--text-primary);
        margin: 0 0 0.25rem 0;
        line-height: 1.2;
        letter-spacing: -0.02em;
    }
    .page-description {
        font-size: 1rem;
        color: var(--text-secondary);
        margin: 0 0 0.85rem 0;
        line-height: 1.55;
        max-width: 78ch;
    }
    .page-header {
        padding-bottom: 0.9rem;
        border-bottom: 1px solid var(--border-strong);
    }
    .page-header .page-description { margin-bottom: 0 !important; }
    .workspace-header {
        display: flex;
        flex-direction: column;
        gap: 0.15rem;
    }
    .workspace-brand-row {
        display: flex;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.3rem 0.55rem;
        margin-bottom: 0.3rem;
        min-width: 0;
    }
    .workspace-brand-row .brand-mark {
        width: 1.55rem;
        height: 1.55rem;
        color: var(--primary);
    }
    .workspace-wordmark {
        font-size: 0.82rem;
        font-weight: 700;
        letter-spacing: 0.09em;
        text-transform: uppercase;
        color: var(--text-primary);
        white-space: nowrap;
    }
    .workspace-brand-tagline {
        font-size: 0.72rem;
        line-height: 1.35;
        color: var(--text-muted);
        padding-left: 0.65rem;
        border-left: 1px solid var(--border-strong);
    }
    .section-title {
        font-size: 1.2rem;
        font-weight: 600;
        letter-spacing: -0.01em;
        color: var(--text-primary);
        margin: 1.2rem 0 0.7rem 0;
        padding-bottom: 0.4rem;
        border-bottom: 1px solid var(--border-strong);
        line-height: 1.3;
    }
    .subsection-title {
        font-size: 1.05rem;
        font-weight: 600;
        color: var(--text-primary);
        margin: 0.9rem 0 0.45rem 0;
    }
    .body-text {
        font-size: 1rem;
        color: var(--text-primary);
        line-height: 1.65;
    }
    .caption-text {
        font-size: 0.8125rem;
        color: var(--text-muted);
        line-height: 1.5;
    }
    .link-text { color: var(--primary); text-decoration: none; font-weight: 500; }
    .link-text:hover { text-decoration: underline; }

    /* Streamlit's markdown headings are element-scoped, so raise specificity. */
    [data-testid="stMarkdownContainer"] h1.page-title,
    [data-testid="stMarkdownContainer"] .page-title {
        font-size: 2rem !important;
        font-weight: 600 !important;
        line-height: 1.2 !important;
        margin: 0 0 0.25rem 0 !important;
        padding: 0 !important;
        color: var(--text-primary) !important;
        letter-spacing: -0.02em;
    }
    [data-testid="stMarkdownContainer"] h2.section-title,
    [data-testid="stMarkdownContainer"] .section-title {
        font-size: 1.2rem !important;
        font-weight: 600 !important;
        line-height: 1.3 !important;
        letter-spacing: -0.01em;
        color: var(--text-primary) !important;
        margin: 1.2rem 0 0.7rem 0 !important;
        padding: 0 0 0.4rem 0 !important;
        border-bottom: 1px solid var(--border-strong);
    }
    [data-testid="stMarkdownContainer"] h3.subsection-title,
    [data-testid="stMarkdownContainer"] .subsection-title {
        font-size: 1.05rem !important;
        font-weight: 600 !important;
        line-height: 1.35 !important;
        color: var(--text-primary) !important;
        margin: 0.85rem 0 0.35rem 0 !important;
        padding: 0 !important;
    }
    [data-testid="stMarkdownContainer"] h1.paper-title,
    [data-testid="stMarkdownContainer"] .paper-title {
        font-size: 1.9rem !important;
        font-weight: 600 !important;
        line-height: 1.3 !important;
        margin: 0.1rem 0 0.45rem 0 !important;
        padding: 0 !important;
        color: var(--text-primary) !important;
        letter-spacing: -0.015em;
    }

    /* ---------- Breadcrumb / top bar ---------- */
    .breadcrumb {
        display: flex;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.4rem;
        font-size: 0.8125rem;
        color: var(--text-muted);
        margin: 0 0 0.5rem 0;
    }
    .breadcrumb-item { color: var(--text-muted); }
    .breadcrumb-item.active { color: var(--text-primary); font-weight: 500; }
    .breadcrumb-separator { color: var(--border-strong); }

    .topbar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1rem;
        padding-bottom: 0.5rem;
        border-bottom: 1px solid var(--border);
        margin-bottom: 0.85rem;
        font-size: 0.8125rem;
        color: var(--text-muted);
    }
    .topbar-left { font-weight: 500; color: var(--text-secondary); }
    .topbar-right { color: var(--text-muted); }

    /* ---------- Sidebar ---------- */
    section[data-testid="stSidebar"] {
        background-color: var(--sidebar-bg) !important;
        border-right: 2px solid var(--border-strong) !important;
        box-sizing: border-box !important;
        height: 100vh !important;
        min-height: 100vh !important;
        width: var(--sidebar-width) !important;
        min-width: var(--sidebar-width) !important;
        max-width: var(--sidebar-width) !important;
        overflow-x: hidden !important;
    }
    section[data-testid="stSidebar"] > div {
        background-color: var(--sidebar-bg) !important;
        padding: 1rem 0.9rem 0.9rem 0.9rem !important;
        width: 100% !important;
        max-width: 100% !important;
        box-sizing: border-box !important;
    }
    section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
        background-color: var(--sidebar-bg) !important;
        width: 100% !important;
        max-width: 100% !important;
        box-sizing: border-box !important;
        overflow-x: hidden !important;
    }
    section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] {
        padding: 0 !important;
        padding-bottom: 1rem !important;
        width: 100% !important;
        box-sizing: border-box !important;
    }
    section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] button,
    section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] button span {
        color: var(--text-secondary) !important;
        background-color: transparent !important;
    }
    section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] button:hover,
    section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] button:hover span {
        color: var(--text-primary) !important;
    }
    section[data-testid="stSidebar"] div[class*="st-key-sidebar_bottom"] {
        position: sticky;
        bottom: 0;
        z-index: 20;
        padding: 0.2rem 0 0.4rem 0;
        background-color: var(--sidebar-bg);
        width: 100%;
        box-sizing: border-box;
    }
    section[data-testid="stSidebar"] div[data-testid="stVerticalBlock"] {
        gap: 0.45rem;
    }

    .brand-lockup {
        display: flex;
        align-items: center;
        gap: 0.65rem;
        min-width: 0;
        width: 100%;
        box-sizing: border-box;
    }
    .sidebar-brand-lockup {
        padding: 0.15rem 0.25rem 0.85rem 0.25rem;
        border-bottom: 1px solid var(--border-strong);
        margin-bottom: 0.35rem;
    }
    .brand-mark {
        display: block;
        width: 2.1rem;
        height: 2.1rem;
        flex: 0 0 auto;
        color: var(--primary);
    }
    .brand-text {
        display: flex;
        flex-direction: column;
        gap: 0.12rem;
        min-width: 0;
        flex: 1 1 auto;
    }
    .brand-name {
        font-size: 1.05rem;
        font-weight: 700;
        letter-spacing: 0.01em;
        line-height: 1.15;
        color: var(--text-primary);
        white-space: nowrap;
    }
    .brand-tagline {
        font-size: 0.62rem;
        font-weight: 600;
        line-height: 1.35;
        letter-spacing: 0.055em;
        text-transform: uppercase;
        color: var(--text-muted);
        overflow-wrap: anywhere;
    }
    .sidebar-label {
        display: block;
        font-size: 0.7rem;
        font-weight: 600;
        letter-spacing: 0.09em;
        text-transform: uppercase;
        color: var(--text-muted);
        padding: 0 0.4rem;
        margin: 0.45rem 0 0.35rem 0;
        line-height: 1.45;
    }
    .sidebar-divider {
        height: 1px;
        background-color: var(--border-strong);
        margin: 0.6rem 0;
    }
    .sidebar-status {
        font-size: 0.8rem;
        color: var(--text-muted);
        padding: 0.15rem 0.4rem;
        display: flex;
        align-items: center;
        gap: 0.45rem;
        line-height: 1.5;
        margin: 0.08rem 0;
    }
    .sidebar-status-dot {
        width: 6px;
        height: 6px;
        border-radius: 50%;
        background-color: var(--success);
        flex-shrink: 0;
    }
    .sidebar-status-dot.off { background-color: var(--warning); }
    .status-text { font-size: 0.8125rem; font-weight: 500; }
    .status-available { color: var(--success); }
    .status-preview { color: var(--text-secondary); }
    .status-planned { color: var(--warning); }

    /* Streamlit's markdown body wrapper clamps multi-line HTML; let it grow. */
    section[data-testid="stSidebar"] div[class*="st-key-sidebar_bottom"]
        div:has(> [data-testid="stMarkdownContainer"] .sidebar-status) {
        height: auto !important;
        min-height: 0 !important;
    }
    section[data-testid="stSidebar"] div[class*="st-key-sidebar_bottom"]
        [data-testid="stMarkdownContainer"]:has(.sidebar-status) {
        margin-bottom: 0.35rem !important;
    }

    section[data-testid="stSidebar"] [data-testid="stButton"] button {
        background: transparent !important;
        border: 1px solid transparent !important;
        color: var(--text-secondary) !important;
        box-shadow: none !important;
        justify-content: flex-start !important;
        text-align: left !important;
        width: 100% !important;
        min-height: 2.55rem !important;
        height: auto !important;
        padding: 0.5rem 0.55rem !important;
        margin: 0 !important;
        border-radius: var(--radius-md) !important;
        font-size: 0.9rem !important;
        font-weight: 500 !important;
        line-height: 1.3 !important;
    }
    section[data-testid="stSidebar"] [data-testid="stButton"] button:hover {
        background: var(--surface-hover) !important;
        color: var(--text-primary) !important;
    }
    section[data-testid="stSidebar"] [data-testid="stButton"] button > div {
        justify-content: flex-start !important;
        width: 100% !important;
    }
    section[data-testid="stSidebar"] [data-testid="stButton"] button p {
        text-align: left !important;
        font-size: 0.9rem !important;
        font-weight: 500 !important;
        color: var(--text-secondary) !important;
    }
    section[data-testid="stSidebar"] [data-testid="stButton"] button:hover p {
        color: var(--text-primary) !important;
    }
    section[data-testid="stSidebar"] [data-testid="stButton"] button[kind="primary"],
    section[data-testid="stSidebar"] [data-testid="stBaseButton-primary"] {
        background: color-mix(in srgb, var(--action) 20%, var(--surface)) !important;
        color: var(--text-primary) !important;
        border-color: transparent !important;
        box-shadow: inset 3px 0 0 var(--action) !important;
    }
    section[data-testid="stSidebar"] [data-testid="stButton"] button[kind="primary"]:hover {
        background: color-mix(in srgb, var(--action) 30%, var(--surface)) !important;
        color: var(--text-primary) !important;
    }
    section[data-testid="stSidebar"] [data-testid="stButton"] button[kind="primary"] p,
    section[data-testid="stSidebar"] [data-testid="stBaseButton-primary"] p {
        color: var(--text-primary) !important;
        font-weight: 600 !important;
    }
    section[data-testid="stSidebar"] div[class*="st-key-workspace_new_chat"]
        [data-testid="stBaseButton-primary"] {
        background: var(--action) !important;
        border-color: var(--action) !important;
        color: var(--action-text) !important;
    }
    section[data-testid="stSidebar"] div[class*="st-key-workspace_new_chat"]
        [data-testid="stBaseButton-primary"] p,
    section[data-testid="stSidebar"] div[class*="st-key-workspace_new_chat"]
        [data-testid="stBaseButton-primary"] span {
        color: var(--action-text) !important;
    }
    section[data-testid="stSidebar"] div[class*="st-key-workspace_new_chat"]
        [data-testid="stBaseButton-primary"]:hover {
        background: var(--action-hover) !important;
        border-color: var(--action-hover) !important;
        color: var(--action-text) !important;
    }
    section[data-testid="stSidebar"] div[class*="st-key-workspace_new_chat"]
        [data-testid="stBaseButton-primary"]:hover p,
    section[data-testid="stSidebar"] div[class*="st-key-workspace_new_chat"]
        [data-testid="stBaseButton-primary"]:hover span {
        color: var(--action-text) !important;
    }
    section[data-testid="stSidebar"] button[data-testid="stBaseButton-headerNoPadding"] {
        color: var(--text-muted) !important;
    }
    section[data-testid="stSidebar"] [data-testid="stIconMaterial"] {
        font-size: 1rem !important;
        color: inherit !important;
        margin-right: 0.1rem;
    }
    section[data-testid="stSidebar"] div[class*="st-key-workspace_select_chat_"] button p {
        overflow: hidden;
        text-overflow: ellipsis;
        white-space: nowrap;
    }
    section[data-testid="stSidebar"] div[class*="st-key-workspace_delete_chat_"] button {
        justify-content: center !important;
        padding: 0.35rem !important;
        color: var(--text-muted) !important;
    }

    /* ---------- Buttons ---------- */
    .stButton > button,
    [data-testid="stBaseButton-secondary"],
    [data-testid="stBaseButton-primary"],
    [data-testid="stBaseButton-tertiary"],
    [data-testid="stBaseLinkButton-secondary"],
    [data-testid="stBaseLinkButton-primary"],
    [data-testid="stBaseLinkButton-tertiary"],
    [data-testid="stLinkButton"] > a {
        border-radius: var(--radius-md) !important;
        font-family: var(--font-sans) !important;
        font-size: 0.9375rem !important;
        font-weight: 500 !important;
        min-height: 2.85rem !important;
        height: auto !important;
        padding: 0.55rem 1rem !important;
        box-shadow: none !important;
        text-decoration: none !important;
        transition: background-color 120ms ease, border-color 120ms ease;
    }
    [data-testid="stBaseButton-primary"],
    [data-testid="stBaseLinkButton-primary"] {
        background-color: var(--action) !important;
        border: 1px solid var(--action) !important;
        color: var(--action-text) !important;
    }
    [data-testid="stBaseButton-primary"]:hover,
    [data-testid="stBaseLinkButton-primary"]:hover {
        background-color: var(--action-hover) !important;
        border-color: var(--action-hover) !important;
        color: var(--action-text) !important;
    }
    [data-testid="stBaseButton-primary"] p,
    [data-testid="stBaseButton-primary"] span,
    [data-testid="stBaseLinkButton-primary"] p,
    [data-testid="stBaseLinkButton-primary"] span {
        color: var(--action-text) !important;
        font-size: inherit !important;
    }
    [data-testid="stBaseButton-secondary"],
    [data-testid="stBaseButton-tertiary"],
    [data-testid="stBaseLinkButton-secondary"],
    [data-testid="stBaseLinkButton-tertiary"],
    [data-testid="stLinkButton"] > a {
        background-color: var(--surface-secondary) !important;
        border: 1px solid var(--border-strong) !important;
        color: var(--text-primary) !important;
    }
    [data-testid="stBaseButton-secondary"]:hover,
    [data-testid="stBaseButton-tertiary"]:hover,
    [data-testid="stBaseLinkButton-secondary"]:hover,
    [data-testid="stBaseLinkButton-tertiary"]:hover,
    [data-testid="stLinkButton"] > a:hover {
        background-color: var(--surface-hover) !important;
        border-color: var(--action-border) !important;
        color: var(--text-primary) !important;
        text-decoration: none !important;
    }
    [data-testid="stBaseButton-secondary"] p,
    [data-testid="stBaseButton-tertiary"] p,
    [data-testid="stBaseButton-secondary"] span,
    [data-testid="stBaseButton-tertiary"] span,
    [data-testid="stBaseLinkButton-secondary"] p,
    [data-testid="stBaseLinkButton-tertiary"] p,
    [data-testid="stBaseLinkButton-secondary"] span,
    [data-testid="stBaseLinkButton-tertiary"] span,
    [data-testid="stLinkButton"] > a p,
    [data-testid="stLinkButton"] > a span {
        color: var(--text-primary) !important;
        font-size: inherit !important;
    }
    .stButton > button:focus,
    [data-testid="stBaseButton-primary"]:focus,
    [data-testid="stBaseButton-secondary"]:focus {
        outline: none !important;
        box-shadow: 0 0 0 3px var(--focus-ring-soft) !important;
    }
    .stButton > button:disabled,
    [data-testid="stBaseButton-primary"]:disabled,
    [data-testid="stBaseButton-secondary"]:disabled {
        opacity: 1 !important;
        background-color: var(--surface-secondary) !important;
        border-color: var(--border) !important;
        color: var(--text-muted) !important;
        cursor: not-allowed !important;
    }
    .stButton > button:disabled p,
    [data-testid="stBaseButton-primary"]:disabled p,
    [data-testid="stBaseButton-secondary"]:disabled p {
        color: var(--text-muted) !important;
    }
    button:focus-visible,
    a:focus-visible,
    [role="button"]:focus-visible {
        outline: 2px solid var(--focus-ring) !important;
        outline-offset: 2px !important;
    }
    .stButton > button:focus-visible,
    [data-testid="stBaseButton-primary"]:focus-visible,
    [data-testid="stBaseButton-secondary"]:focus-visible,
    [data-testid="stBaseButton-tertiary"]:focus-visible {
        outline: 2px solid var(--focus-ring) !important;
        outline-offset: 2px !important;
        box-shadow: none !important;
    }

    /* ---------- Inputs ---------- */
    [data-testid="stTextInputRootElement"],
    [data-testid="stTextAreaRootElement"],
    [data-testid="stNumberInputRootElement"] {
        background-color: var(--surface-elevated) !important;
        border-color: var(--border-strong) !important;
        border-radius: var(--radius-md) !important;
        box-shadow: none !important;
    }
    [data-testid="stTextInputRootElement"]:focus-within,
    [data-testid="stTextAreaRootElement"]:focus-within,
    [data-testid="stNumberInputRootElement"]:focus-within {
        border-color: var(--primary) !important;
        box-shadow: 0 0 0 3px var(--focus-ring-soft) !important;
    }
    [data-testid="stTextInput"] div[data-baseweb="input"],
    [data-testid="stTextArea"] div[data-baseweb="textarea"],
    [data-testid="stNumberInput"] div[data-baseweb="input"] {
        background-color: var(--surface-elevated) !important;
        border: 1px solid var(--border-strong) !important;
        border-radius: var(--radius-md) !important;
        box-shadow: none !important;
        min-height: 2.85rem !important;
    }
    [data-testid="stTextArea"] div[data-baseweb="textarea"] {
        padding: 0.55rem 0.7rem !important;
    }
    [data-testid="stTextInput"] div[data-baseweb="input"]:focus-within,
    [data-testid="stTextArea"] div[data-baseweb="textarea"]:focus-within,
    [data-testid="stNumberInput"] div[data-baseweb="input"]:focus-within {
        border-color: var(--primary) !important;
        box-shadow: 0 0 0 3px var(--focus-ring-soft) !important;
    }
    [data-testid="stTextInput"] div[data-baseweb="base-input"],
    [data-testid="stTextArea"] div[data-baseweb="base-input"],
    [data-testid="stNumberInput"] div[data-baseweb="base-input"] {
        background-color: transparent !important;
    }
    [data-testid="stTextInput"] input,
    [data-testid="stTextArea"] textarea,
    [data-testid="stNumberInput"] input {
        background-color: transparent !important;
        color: var(--text-primary) !important;
        -webkit-text-fill-color: var(--text-primary) !important;
        caret-color: var(--primary) !important;
        font-size: 1rem !important;
        line-height: 1.55 !important;
        font-family: var(--font-sans) !important;
    }
    [data-testid="stTextInput"] input {
        min-height: 2.7rem !important;
        padding: 0.35rem 0.15rem !important;
    }
    [data-testid="stTextArea"] textarea {
        padding: 0 !important;
    }
    [data-testid="stTextInput"] input::placeholder,
    [data-testid="stTextArea"] textarea::placeholder {
        color: var(--text-muted) !important;
        opacity: 1 !important;
    }
    [data-testid="stNumberInput"] button {
        background-color: transparent !important;
        border-color: var(--border) !important;
        color: var(--text-secondary) !important;
    }

    [data-testid="stSelectbox"] div[data-baseweb="select"] > div {
        background-color: var(--surface-elevated) !important;
        border: 1px solid var(--border-strong) !important;
        border-radius: var(--radius-md) !important;
        color: var(--text-primary) !important;
        min-height: 2.85rem !important;
        font-size: 0.9375rem !important;
    }
    /* Streamlit 1.65 renders select boxes with react-aria, not BaseWeb. */
    [data-testid="stSelectbox"] div[role="group"] {
        background-color: var(--surface-elevated) !important;
        border: 1px solid var(--border-strong) !important;
        border-radius: var(--radius-md) !important;
        min-height: 2.85rem !important;
    }
    [data-testid="stSelectbox"] div[role="group"]:focus-within {
        border-color: var(--primary) !important;
        box-shadow: 0 0 0 3px var(--focus-ring-soft) !important;
    }
    [data-testid="stSelectbox"] input[role="combobox"] {
        color: var(--text-primary) !important;
        -webkit-text-fill-color: var(--text-primary) !important;
        caret-color: var(--primary) !important;
        font-size: 0.9375rem !important;
        padding: 0.4rem 0.15rem !important;
    }
    [data-testid="stSelectbox"] button {
        color: var(--text-secondary) !important;
        background-color: transparent !important;
    }
    [data-testid="stSelectbox"] button svg {
        fill: currentColor !important;
    }
    div[data-baseweb="popover"],
    div[data-baseweb="popover"] > div,
    ul[role="listbox"],
    div[role="listbox"] {
        background-color: var(--surface) !important;
        color: var(--text-primary) !important;
        border-color: var(--border) !important;
    }
    li[role="option"],
    div[role="option"] {
        background-color: var(--surface) !important;
        color: var(--text-primary) !important;
    }
    li[role="option"]:hover,
    li[aria-selected="true"],
    div[role="option"]:hover,
    div[role="option"][aria-selected="true"] {
        background-color: var(--surface-secondary) !important;
        color: var(--text-primary) !important;
    }

    /* ---------- File uploader ---------- */
    [data-testid="stFileUploader"] {
        background: transparent !important;
    }
    [data-testid="stFileUploaderDropzone"] {
        background-color: var(--surface-secondary) !important;
        border: 1px dashed var(--border-strong) !important;
        border-radius: var(--radius-md) !important;
        padding: 0.9rem 1rem !important;
        min-height: 5.4rem !important;
    }
    [data-testid="stFileUploaderDropzone"]:hover {
        border-color: var(--primary) !important;
        background-color: var(--surface-secondary) !important;
    }
    [data-testid="stFileUploaderDropzone"] * { color: var(--text-secondary) !important; }
    [data-testid="stFileUploaderDropzoneInstructions"] > div > span {
        font-size: 0.9375rem !important;
        font-weight: 500 !important;
    }
    [data-testid="stFileUploaderDropzoneInstructions"] > div > small {
        color: var(--text-muted) !important;
        font-size: 0.8125rem !important;
    }
    [data-testid="stFileUploaderDropzone"] button {
        background-color: var(--surface-secondary) !important;
        border: 1px solid var(--border-strong) !important;
        color: var(--text-primary) !important;
        font-size: 0.9rem !important;
        min-height: 2.5rem !important;
        padding: 0.35rem 0.85rem !important;
        border-radius: var(--radius-md) !important;
    }
    [data-testid="stFileUploaderDropzone"] button:hover {
        border-color: var(--primary) !important;
        background-color: var(--surface-hover) !important;
    }
    [data-testid="stFileUploaderFile"] {
        background-color: var(--surface-secondary) !important;
        border: 1px solid var(--border) !important;
        color: var(--text-primary) !important;
        border-radius: var(--radius-md) !important;
        padding: 0.55rem 0.65rem !important;
    }
    [data-testid="stFileUploaderFile"] * {
        color: var(--text-primary) !important;
        font-size: 0.9rem !important;
    }
    [data-testid="stFileUploaderFile"] svg { fill: var(--text-muted) !important; }

    /* ---------- Expanders ---------- */
    [data-testid="stExpander"] {
        border: none !important;
        background: transparent !important;
    }
    [data-testid="stExpander"] details {
        background-color: var(--surface) !important;
        border: 1px solid var(--border) !important;
        border-radius: var(--radius-md) !important;
        overflow: hidden;
    }
    [data-testid="stExpander"] summary {
        background-color: var(--surface) !important;
        color: var(--text-primary) !important;
        padding: 0.7rem 0.85rem !important;
        font-size: 0.9375rem !important;
    }
    [data-testid="stExpander"] summary:hover {
        background-color: var(--surface-hover) !important;
    }
    [data-testid="stExpander"] summary p,
    [data-testid="stExpander"] summary span {
        color: var(--text-primary) !important;
        font-size: 0.9375rem !important;
    }
    [data-testid="stExpander"] summary svg { fill: var(--text-secondary) !important; }
    [data-testid="stExpanderDetails"] {
        background-color: var(--surface) !important;
        color: var(--text-primary) !important;
    }

    /* ---------- Tabs (Streamlit 1.65 uses react-aria, not BaseWeb) ---------- */
    [data-testid="stTabs"] [role="tablist"] {
        gap: 1.6rem;
        background-color: transparent !important;
        border-bottom: 1px solid var(--border) !important;
        padding: 0 !important;
    }
    [data-testid="stTabs"] [data-testid="stTab"] {
        background-color: transparent !important;
        color: var(--text-muted) !important;
        font-size: 0.9375rem !important;
        font-weight: 500 !important;
        padding: 0.7rem 0.15rem !important;
        border: none !important;
        border-bottom: 2px solid transparent !important;
        border-radius: 0 !important;
        cursor: pointer;
    }
    [data-testid="stTabs"] [data-testid="stTab"]:hover {
        color: var(--text-primary) !important;
    }
    [data-testid="stTabs"] [data-testid="stTab"][aria-selected="true"] {
        color: var(--text-primary) !important;
        border-bottom-color: var(--action) !important;
        font-weight: 600 !important;
    }
    [data-testid="stTabs"] [data-testid="stTab"] p {
        color: inherit !important;
        font-size: 0.9375rem !important;
        font-weight: 500 !important;
    }
    [data-testid="stTabs"] [data-testid="stTab"] [data-testid="stMarkdownContainer"] {
        color: inherit !important;
        background-color: transparent !important;
    }
    [data-testid="stTabs"] .react-aria-SelectionIndicator {
        display: none !important;
    }
    [data-testid="stTabs"] [role="tabpanel"] {
        padding-top: 0.9rem;
    }

    /* ---------- Code ---------- */
    code {
        font-family: var(--font-mono);
        font-size: 0.78em;
        background-color: var(--surface-secondary) !important;
        color: var(--text-primary) !important;
        padding: 0.1rem 0.3rem;
        border-radius: var(--radius-sm);
    }
    [data-testid="stCode"],
    [data-testid="stCode"] pre,
    pre {
        background-color: var(--surface-secondary) !important;
        border: 1px solid var(--border);
        border-radius: var(--radius-md);
        color: var(--text-primary) !important;
        font-size: 0.78rem;
        line-height: 1.5;
    }
    [data-testid="stCode"] code { background: transparent !important; }

    /* ---------- Alerts / status ---------- */
    [data-testid="stAlert"] {
        background-color: var(--surface-secondary) !important;
        border: 1px solid var(--border) !important;
        color: var(--text-primary) !important;
        border-radius: var(--radius-md) !important;
    }
    [data-testid="stAlert"] p,
    [data-testid="stAlert"] div,
    [data-testid="stAlert"] span {
        color: var(--text-primary) !important;
    }
    [data-testid="stAlert"][kind="error"],
    [data-testid="stAlert"][data-kind="error"] {
        border-color: var(--danger) !important;
        border-left: 3px solid var(--danger) !important;
    }
    [data-testid="stAlert"]:has([data-testid="stAlertContentError"]) {
        border-color: var(--danger) !important;
        border-left: 3px solid var(--danger) !important;
    }
    [data-testid="stAlert"][kind="error"] [data-testid="stIconMaterial"],
    [data-testid="stAlert"][data-kind="error"] [data-testid="stIconMaterial"],
    [data-testid="stAlert"]:has([data-testid="stAlertContentError"]) [data-testid="stIconMaterial"] {
        color: var(--danger) !important;
    }
    [data-testid="stSpinner"] {
        display: flex !important;
        align-items: center !important;
        color: var(--text-primary) !important;
        padding: 0.5rem 0 !important;
    }
    [data-testid="stSpinner"] > div {
        display: flex !important;
        align-items: center !important;
        gap: 0.65rem !important;
        color: var(--text-primary) !important;
    }
    [data-testid="stSpinner"] [data-testid="stSpinnerIcon"] {
        width: 22px !important;
        height: 22px !important;
        min-width: 22px !important;
        min-height: 22px !important;
        border: 3px solid color-mix(in srgb, var(--border-strong) 80%, transparent) !important;
        border-top-color: var(--action) !important;
        border-radius: 50% !important;
        background: transparent !important;
        animation: cv-spin 0.8s linear infinite !important;
    }
    .cv-loading-box {
        display: inline-flex;
        align-items: center;
        gap: 0.75rem;
        min-height: 2.85rem;
        padding: 0.55rem 0.95rem;
        margin: 0.25rem 0 0.1rem 0;
        border: 1px solid var(--border-strong);
        border-left: 3px solid var(--action);
        border-radius: var(--radius-md);
        background-color: var(--surface-secondary);
        color: var(--text-primary);
        font-size: 0.9375rem;
        font-weight: 500;
        line-height: 1.4;
    }
    .cv-loading-spinner {
        width: 20px;
        height: 20px;
        min-width: 20px;
        min-height: 20px;
        border: 3px solid color-mix(in srgb, var(--border-strong) 85%, transparent);
        border-top-color: var(--action);
        border-radius: 50%;
        animation: cv-spin 0.8s linear infinite;
        flex-shrink: 0;
    }
    @keyframes cv-spin {
        from { transform: rotate(0deg); }
        to { transform: rotate(360deg); }
    }
    @media (prefers-reduced-motion: reduce) {
        .cv-loading-spinner,
        [data-testid="stSpinner"] [data-testid="stSpinnerIcon"] {
            animation-duration: 2.4s;
        }
    }
    [data-testid="stStatusWidget"] {
        background-color: var(--surface-secondary) !important;
        border: 1px solid var(--border) !important;
        color: var(--text-primary) !important;
    }
    [data-testid="stMetricValue"] { color: var(--text-primary) !important; }
    [data-testid="stMetricLabel"] p { color: var(--text-muted) !important; }

    /* ---------- Notices ---------- */
    .notice {
        padding: 0.8rem 0.95rem;
        border-radius: var(--radius-md);
        border: 1px solid var(--border);
        border-left: 3px solid var(--accent);
        margin: 0.65rem 0;
        font-size: 0.9375rem;
        line-height: 1.6;
        color: var(--text-primary);
        background-color: var(--surface-secondary);
    }
    .notice-info {
        background-color: var(--surface-secondary);
        border-left-color: var(--primary);
    }
    .notice-warning {
        background-color: var(--surface-secondary);
        border-color: var(--warning);
        border-left-color: var(--warning);
        color: var(--warning);
    }
    .notice-success {
        background-color: var(--surface-secondary);
        border-color: var(--success);
        border-left-color: var(--success);
        color: var(--success);
    }
    .notice-danger {
        background-color: var(--surface-secondary);
        border-color: var(--danger);
        border-left-color: var(--danger);
        color: var(--danger);
    }
    .verification-status {
        display: inline-flex;
        align-items: center;
        border: 1px solid currentColor;
        border-radius: 999px;
        padding: 0.1rem 0.55rem;
        margin-right: 0.4rem;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 0.04em;
        line-height: 1.4;
        vertical-align: baseline;
    }
    .verification-support { color: var(--success); }
    .verification-contradict { color: var(--danger); }
    .verification-nei { color: var(--warning); }
    .verification-confidence { color: var(--text-secondary); font-weight: 500; }
    .review-result-heading {
        font-size: 1.05rem;
        font-weight: 600;
        line-height: 1.4;
        margin: 1rem 0 0.35rem;
    }
    .review-accepted { color: var(--success); }
    .review-rejected { color: var(--danger); }
    .notice ul { margin: 0.4rem 0 0 1.2rem; padding: 0; }
    .notice li { margin: 0.15rem 0; font-size: 0.9375rem; }
    .notice strong { font-weight: 600; }

    /* ---------- Dividers ---------- */
    .divider {
        height: 1px;
        background-color: var(--border-strong);
        margin: 0.9rem 0;
        border: none;
    }

    /* ---------- Empty states ---------- */
    .empty-state {
        text-align: left;
        padding: 1rem 0;
        color: var(--text-muted);
    }
    .empty-state-title {
        font-size: 0.875rem;
        font-weight: 500;
        color: var(--text-secondary);
        margin-bottom: 0.15rem;
    }
    .empty-state-text { font-size: 0.8125rem; }

    /* ---------- Stats ---------- */
    .stat-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
        gap: 0.7rem;
        margin: 0.7rem 0;
    }
    .stat-item {
        background-color: var(--surface);
        border: 1px solid var(--border);
        border-radius: var(--radius-md);
        padding: 0.75rem 0.9rem;
    }
    .stat-value {
        font-size: 1.35rem;
        font-weight: 600;
        color: var(--text-primary);
        line-height: 1.3;
        word-break: break-word;
    }
    .stat-label {
        font-size: 0.8rem;
        color: var(--text-muted);
        margin-top: 0.15rem;
    }

    /* ---------- Chat ---------- */
    .chat-container { display: flex; flex-direction: column; gap: 0.9rem; }
    .chat-message { display: flex; flex-direction: column; max-width: 88%; }
    .chat-message.user { align-self: flex-end; align-items: flex-end; }
    .chat-message.assistant { align-self: flex-start; align-items: flex-start; }
    .chat-message-header {
        margin-bottom: 0.3rem;
        font-size: 0.75rem;
        font-weight: 600;
        color: var(--text-muted);
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }
    .chat-message-bubble {
        padding: 0.8rem 1rem;
        border-radius: var(--radius-md);
        line-height: 1.6;
        font-size: 0.9375rem;
    }
    .chat-message.user .chat-message-bubble {
        background-color: var(--chat-user-bg);
        color: var(--text-primary);
        border-bottom-right-radius: 2px;
    }
    .chat-message.assistant .chat-message-bubble {
        background-color: var(--surface);
        color: var(--text-primary);
        border: 1px solid var(--border);
        border-bottom-left-radius: 2px;
    }
    .chat-sources {
        margin-top: 0.5rem;
        padding: 0.55rem 0.7rem;
        background-color: var(--surface);
        border: 1px solid var(--border);
        border-radius: var(--radius-md);
        font-size: 0.78rem;
    }
    .chat-sources-title {
        font-weight: 600;
        color: var(--text-secondary);
        margin-bottom: 0.3rem;
        font-size: 0.66rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }
    .chat-source-item {
        padding: 0.25rem 0;
        border-bottom: 1px solid var(--border);
    }
    .chat-source-item:last-child { border-bottom: none; }
    .chat-source-title { font-weight: 500; color: var(--text-primary); }
    .chat-source-meta { color: var(--text-muted); font-size: 0.72rem; }
    .chat-evidence { margin-top: 0.4rem; width: 100%; }
    .chat-evidence-item {
        padding: 0.6rem 0.7rem;
        background-color: var(--surface-secondary);
        border: 1px solid var(--border);
        border-radius: var(--radius-md);
        margin-bottom: 0.4rem;
        font-size: 0.78rem;
    }
    .chat-evidence-header {
        display: flex;
        align-items: baseline;
        justify-content: space-between;
        gap: 0.75rem;
        margin-bottom: 0.3rem;
        font-size: 0.72rem;
        color: var(--text-muted);
    }
    .chat-evidence-score {
        background-color: var(--surface-secondary);
        color: var(--text-secondary);
        padding: 0.05rem 0.35rem;
        border-radius: var(--radius-sm);
        font-weight: 600;
        font-size: 0.68rem;
        white-space: nowrap;
    }
    .chat-evidence-text { color: var(--text-primary); line-height: 1.55; }

    /* ---------- Search results ---------- */
    .result-item {
        background-color: var(--surface);
        border: 1px solid var(--border);
        border-radius: var(--radius-md);
        padding: 0.8rem 0.9rem;
    }
    .result-item.selected {
        border-color: var(--primary);
        box-shadow: inset 2px 0 0 var(--accent);
    }
    .result-header {
        display: flex;
        align-items: flex-start;
        justify-content: space-between;
        gap: 0.9rem;
        margin-bottom: 0.3rem;
    }
    .result-title {
        font-size: 1rem;
        font-weight: 600;
        color: var(--text-primary);
        line-height: 1.4;
    }
    .result-score {
        background-color: var(--surface-secondary);
        color: var(--primary);
        padding: 0.1rem 0.45rem;
        border-radius: var(--radius-sm);
        font-size: 0.78rem;
        font-weight: 600;
        white-space: nowrap;
    }
    .result-meta {
        display: flex;
        flex-wrap: wrap;
        gap: 0.4rem 1rem;
        margin-bottom: 0.5rem;
        font-size: 0.8125rem;
        color: var(--text-muted);
    }
    .result-text {
        font-size: 0.9rem;
        color: var(--text-secondary);
        line-height: 1.6;
        white-space: pre-wrap;
    }

    /* Selectable result containers (keyed Streamlit containers).
       The whole card is one click target: an invisible full-card button sits
       above the content (z-index 2) while the separate "View Paper Details"
       action stays reachable above it (z-index 3). */
    div[class*="st-key-result_"][data-testid="stVerticalBlock"] {
        position: relative;
        background-color: var(--surface);
        border: 1px solid var(--border);
        border-radius: var(--radius-md);
        padding: 0.85rem 0.95rem 0.75rem 0.95rem;
        margin-bottom: 0.55rem;
        cursor: pointer;
        transition: border-color 120ms ease, box-shadow 120ms ease,
            background-color 120ms ease;
    }
    div[class*="st-key-result_"][data-testid="stVerticalBlock"]:hover {
        border-color: var(--action-border);
        background-color: color-mix(in srgb, var(--action) 6%, var(--surface));
        box-shadow: 0 2px 10px color-mix(in srgb, var(--text-primary) 7%, transparent);
    }
    div[class*="st-key-result_"][data-testid="stVerticalBlock"][class*="_sel"] {
        border-color: var(--action-border) !important;
        box-shadow: inset 3px 0 0 var(--action);
        background-color: color-mix(in srgb, var(--action) 8%, var(--surface));
    }
    div[class*="st-key-resultselect_"] {
        position: absolute !important;
        inset: 0 !important;
        z-index: 2 !important;
        margin: 0 !important;
        height: 100% !important;
        min-height: 0 !important;
    }
    div[class*="st-key-resultselect_"] [data-testid="stButton"],
    div[class*="st-key-resultselect_"] [data-testid="stButton"] button {
        width: 100% !important;
        height: 100% !important;
        min-height: 0 !important;
        margin: 0 !important;
    }
    div[class*="st-key-resultselect_"] button {
        background: transparent !important;
        border: none !important;
        box-shadow: none !important;
        color: transparent !important;
        padding: 0 !important;
    }
    div[class*="st-key-resultselect_"] button p {
        color: transparent !important;
        font-size: 0 !important;
    }
    div[class*="st-key-resultselect_"] button:focus-visible {
        outline: 2px solid var(--focus-ring) !important;
        outline-offset: -2px !important;
        background: color-mix(in srgb, var(--action) 10%, transparent) !important;
    }
    div[class*="st-key-resultselect_"] button:hover {
        background: transparent !important;
    }
    div[class*="st-key-resultdetails_"] {
        position: relative !important;
        z-index: 3 !important;
    }
    div[class*="st-key-resultdetails_"] button {
        background-color: transparent !important;
        border: 1px solid var(--border-strong) !important;
        color: var(--text-secondary) !important;
        font-size: 0.8125rem !important;
        font-weight: 600 !important;
        min-height: 2.1rem !important;
        height: auto !important;
        padding: 0.25rem 0.7rem !important;
        border-radius: var(--radius-md) !important;
    }
    div[class*="st-key-resultdetails_"] button:hover {
        border-color: var(--action-border) !important;
        background-color: color-mix(in srgb, var(--action) 10%, transparent) !important;
        color: var(--text-primary) !important;
    }
    div[class*="st-key-resultdetails_"] button p {
        color: inherit !important;
        font-size: 0.8125rem !important;
        font-weight: 600 !important;
    }
    div[class*="st-key-result_"] [data-testid="stMarkdownContainer"] p {
        margin-bottom: 0.15rem;
    }
    div[class*="st-key-result_"] .result-title {
        font-size: 1rem;
        font-weight: 600;
        color: var(--text-primary);
        line-height: 1.4;
    }

    /* ---------- Evidence inspector ---------- */
    .evidence-panel {
        background-color: var(--surface);
        border: 1px solid var(--border);
        border-radius: var(--radius-md);
        padding: 0.95rem 1rem;
        height: fit-content;
    }
    .evidence-panel-title {
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.07em;
        text-transform: uppercase;
        color: var(--text-muted);
        margin-bottom: 0.7rem;
        padding-bottom: 0.55rem;
        border-bottom: 1px solid var(--border);
    }
    .evidence-field { margin-bottom: 0.7rem; }
    .evidence-field:last-child { margin-bottom: 0; }
    .evidence-field-label {
        font-size: 0.72rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: var(--text-muted);
        margin-bottom: 0.15rem;
    }
    .evidence-field-value {
        font-size: 0.9rem;
        color: var(--text-primary);
        line-height: 1.5;
        word-break: break-word;
    }
    .evidence-excerpt {
        background-color: var(--surface-secondary);
        border: 1px solid var(--border);
        border-radius: var(--radius-sm);
        padding: 0.65rem 0.75rem;
        font-size: 0.875rem;
        color: var(--text-secondary);
        line-height: 1.6;
        white-space: pre-wrap;
        max-height: 18rem;
        overflow-y: auto;
    }
    .evidence-panel-empty {
        background-color: var(--surface-secondary);
        border: 1px dashed var(--border-strong);
        border-radius: var(--radius-md);
        padding: 1.1rem 1rem;
        color: var(--text-muted);
        font-size: 0.9rem;
        line-height: 1.55;
    }

    /* ---------- Workspace dashboard ---------- */
    .st-key-workspace_dashboard {
        gap: 24px !important;
        min-height: clamp(32rem, calc(100vh - 13rem), 46rem);
        align-items: stretch !important;
    }
    .st-key-workspace_dashboard > [data-testid="stLayoutWrapper"] {
        flex: 1 1 auto !important;
        display: flex !important;
        flex-direction: column !important;
        min-height: 0 !important;
    }
    .st-key-workspace_dashboard > [data-testid="stLayoutWrapper"] >
        [data-testid="stHorizontalBlock"] {
        flex: 1 1 auto !important;
        display: flex !important;
        flex-direction: row !important;
        gap: 24px !important;
        align-items: stretch !important;
        min-height: 0 !important;
    }
    .st-key-workspace_dashboard > [data-testid="stLayoutWrapper"] >
        [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
        display: flex !important;
        flex-direction: column !important;
        min-height: 0 !important;
        min-width: 0 !important;
    }
    .st-key-workspace_dashboard > [data-testid="stLayoutWrapper"] >
        [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] >
        [data-testid="stVerticalBlock"] {
        flex: 1 1 auto !important;
        display: flex !important;
        flex-direction: column !important;
        height: 100% !important;
        min-height: 0 !important;
    }
    .st-key-workspace_dashboard [data-testid="stColumn"] > [data-testid="stVerticalBlock"] >
        [data-testid="stLayoutWrapper"] {
        flex: 1 1 auto !important;
        display: flex !important;
        flex-direction: column !important;
        min-height: 0 !important;
    }
    .st-key-workspace_tools_grid {
        gap: 20px !important;
        align-items: stretch !important;
        flex: 1 1 auto !important;
        height: 100% !important;
        min-height: 0 !important;
    }
    .st-key-workspace_tools_grid > [data-testid="stLayoutWrapper"] {
        flex: 1 1 0 !important;
        display: flex !important;
        flex-direction: column !important;
        min-height: 0 !important;
    }
    .st-key-workspace_tools_grid > [data-testid="stLayoutWrapper"] >
        [data-testid="stHorizontalBlock"] {
        flex: 1 1 auto !important;
        display: flex !important;
        gap: 20px !important;
        align-items: stretch !important;
        min-height: 0 !important;
    }
    .st-key-workspace_tools_grid [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
        display: flex !important;
        flex-direction: column !important;
        min-height: 0 !important;
    }
    .st-key-workspace_tools_grid [data-testid="stColumn"] > [data-testid="stVerticalBlock"],
    .st-key-workspace_tools_grid
        [data-testid="stColumn"] > [data-testid="stVerticalBlock"] > [data-testid="stLayoutWrapper"] {
        flex: 1 1 auto !important;
        display: flex !important;
        flex-direction: column !important;
        min-height: 0 !important;
    }
    div[class*="st-key-workspace_tool_card_"] {
        display: flex !important;
        flex-direction: column !important;
        align-items: stretch !important;
        background-color: var(--surface) !important;
        border: 2px solid var(--border-strong) !important;
        border-radius: 12px !important;
        padding: 22px !important;
        min-height: 180px !important;
        height: 100% !important;
        box-sizing: border-box !important;
        transition: border-color 120ms ease;
    }
    div[class*="st-key-workspace_tool_card_"]:hover {
        border-color: var(--primary) !important;
    }
    div[class*="st-key-workspace_tool_card_"] [data-testid="stHeading"] h3 {
        font-size: 1.2rem !important;
        font-weight: 600 !important;
        line-height: 1.3 !important;
        color: var(--text-primary) !important;
        margin: 0 !important;
        padding: 0 !important;
    }
    div[class*="st-key-workspace_tool_card_"] [data-testid="stMarkdownContainer"] p {
        font-size: 0.9375rem !important;
        line-height: 1.55 !important;
        color: var(--text-secondary) !important;
        margin: 0 !important;
    }
    div[class*="st-key-workspace_tool_card_"] > [data-testid="stElementContainer"]:last-child {
        margin-top: auto !important;
    }
    .st-key-workspace_recent_container {
        display: flex !important;
        flex-direction: column !important;
        align-items: stretch !important;
        flex: 1 1 auto !important;
        gap: 0.75rem !important;
        background-color: var(--surface) !important;
        border: 2px solid var(--border-strong) !important;
        border-radius: 12px !important;
        padding: 22px !important;
        box-sizing: border-box !important;
        height: 100% !important;
        min-height: 0 !important;
    }
    .st-key-workspace_recent_container .section-title {
        margin-top: 0 !important;
    }
    .st-key-workspace_recent_container > [data-testid="stLayoutWrapper"]:has(
            .st-key-workspace_empty_state
        ) {
        flex: 1 1 auto !important;
        display: flex !important;
        flex-direction: column !important;
        min-height: 0 !important;
    }
    .st-key-workspace_empty_state {
        display: flex !important;
        flex-direction: column !important;
        align-items: center !important;
        justify-content: center !important;
        flex: 1 1 auto !important;
        gap: 0.65rem !important;
        text-align: center;
        min-height: 0 !important;
        padding: 0.25rem 0;
    }
    .workspace-empty-state {
        display: flex;
        flex-direction: column;
        align-items: center;
        gap: 0.45rem;
        text-align: center;
    }
    .workspace-empty-logo {
        display: flex;
        align-items: center;
        justify-content: center;
        width: 5.25rem;
        height: 5.25rem;
        border-radius: 50%;
        border: 2px solid var(--border-strong);
        background-color: var(--surface-secondary);
        color: var(--primary);
        margin-bottom: 0.25rem;
    }
    .workspace-empty-logo .brand-mark {
        width: 2.6rem;
        height: 2.6rem;
    }
    .workspace-empty-state p { margin: 0 !important; }
    .workspace-empty-title {
        font-size: 1.05rem !important;
        font-weight: 600 !important;
        color: var(--text-primary) !important;
    }
    .workspace-empty-text {
        font-size: 0.9rem !important;
        line-height: 1.55 !important;
        color: var(--text-secondary) !important;
        max-width: 30ch;
    }
    .st-key-workspace_empty_state [data-testid="stButton"] {
        width: auto !important;
    }
    .st-key-workspace_empty_state [data-testid="stBaseButton-primary"] {
        background-color: transparent !important;
        border: 1px solid transparent !important;
        color: var(--primary) !important;
        min-height: 0 !important;
        height: auto !important;
        padding: 0.35rem 0.6rem !important;
        font-weight: 600 !important;
        text-decoration: underline;
        text-underline-offset: 3px;
    }
    .st-key-workspace_empty_state [data-testid="stBaseButton-primary"] p,
    .st-key-workspace_empty_state [data-testid="stBaseButton-primary"] span {
        color: var(--primary) !important;
        font-weight: 600 !important;
    }
    .st-key-workspace_empty_state [data-testid="stBaseButton-primary"]:hover {
        background-color: var(--surface-secondary) !important;
        color: var(--primary) !important;
    }
    div[class*="st-key-workspace_recent_card_"] {
        background-color: var(--surface-secondary) !important;
        border: 2px solid var(--border-strong) !important;
        border-radius: 10px !important;
        padding: 16px !important;
        box-sizing: border-box !important;
    }

    /* ---------- Workspace empty state ---------- */
    div[class*="st-key-assistant_suggestion_"] [data-testid="stButton"] button {
        background-color: var(--surface-secondary) !important;
        min-height: 2.7rem !important;
        height: auto !important;
        justify-content: flex-start !important;
        text-align: left !important;
        padding: 0.7rem 0.85rem !important;
        background: var(--surface) !important;
        border-color: var(--border) !important;
        color: var(--text-secondary) !important;
        font-weight: 400 !important;
        box-shadow: none !important;
    }
    div[class*="st-key-assistant_suggestion_"] [data-testid="stButton"] button:hover {
        border-color: var(--border-strong) !important;
        background: var(--surface-hover) !important;
        color: var(--text-primary) !important;
    }
    div[class*="st-key-assistant_suggestion_"] [data-testid="stButton"] button p {
        white-space: normal !important;
        text-align: left !important;
    }
    .input-label {
        font-size: 0.875rem;
        font-weight: 600;
        color: var(--text-secondary);
        margin: 0.2rem 0 0.3rem 0;
    }

    /* ---------- Research Assistant ---------- */
    .st-key-assistant_active_document {
        background-color: var(--surface);
        border-color: var(--border-strong) !important;
        border-radius: var(--radius-lg) !important;
        padding: 0.65rem 0.85rem !important;
        margin: 0.4rem 0 0.8rem 0;
    }
    .settings-row {
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        gap: 1rem;
        padding: 0.65rem 0;
        border-bottom: 1px solid var(--border);
    }
    .settings-row:last-child { border-bottom: 0; }
    .settings-key { color: var(--text-secondary); font-weight: 500; }
    .settings-value {
        color: var(--text-primary);
        text-align: right;
        overflow-wrap: anywhere;
    }
    [data-testid="stCheckbox"] p,
    [data-testid="stCheckbox"] label {
        font-size: 0.9rem !important;
        line-height: 1.5 !important;
        color: var(--text-secondary) !important;
    }
    [data-testid="stCheckbox"] label > div:first-of-type {
        background-color: var(--surface-elevated) !important;
        border-color: var(--border-strong) !important;
    }
    [data-testid="stCheckbox"][data-selected="true"] label > div:first-of-type {
        background-color: var(--action) !important;
        border-color: var(--action-border) !important;
    }
    [data-testid="stCheckbox"] label > div:first-of-type svg polyline {
        stroke: var(--action-text) !important;
    }
    [data-testid="stCheckbox"]:hover label > div:first-of-type {
        border-color: var(--action-border) !important;
    }
    [data-testid="stChatMessage"] {
        background-color: var(--chat-assistant-bg);
        border: 1px solid var(--border);
        border-radius: var(--radius-lg);
        padding: 0.9rem 1rem;
        margin: 0.35rem 0;
    }
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
        background-color: var(--chat-user-bg);
    }
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p {
        font-size: 0.9375rem;
        line-height: 1.65;
    }
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] h1,
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] h2 {
        font-size: 1.2rem !important;
        font-weight: 600 !important;
        line-height: 1.35 !important;
        margin: 1.15rem 0 0.45rem 0 !important;
        padding: 0 !important;
    }
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] h3 {
        font-size: 1.05rem !important;
        font-weight: 600 !important;
        line-height: 1.4 !important;
        margin: 1rem 0 0.35rem 0 !important;
        padding: 0 !important;
    }
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] li {
        font-size: 0.9375rem;
        line-height: 1.65;
        margin-bottom: 0.3rem;
    }
    [data-testid="stChatMessage"],
    [data-testid="stChatMessageContent"] {
        width: 100% !important;
        max-width: 100% !important;
        min-width: 0 !important;
    }
    [data-testid="stChatMessageContent"] [data-testid="stMarkdownContainer"] {
        max-width: 100%;
    }
    [data-testid="stChatMessageAvatarUser"] {
        background-color: var(--surface-secondary) !important;
        border: 1px solid var(--border) !important;
        color: var(--text-secondary) !important;
    }
    [data-testid="stChatMessageAvatarAssistant"] {
        background-color: color-mix(in srgb, var(--action) 28%, var(--surface)) !important;
        border: 1px solid var(--action-border) !important;
        color: var(--action-text) !important;
    }
    [data-testid="stChatMessageAvatarUser"] [data-testid="stIconMaterial"] {
        color: var(--text-secondary) !important;
    }
    [data-testid="stChatMessageAvatarAssistant"] [data-testid="stIconMaterial"] {
        color: var(--action-text) !important;
    }
    [data-testid="stBottom"],
    [data-testid="stBottomBlockContainer"] {
        background-color: var(--app-bg) !important;
    }
    /* Streamlit puts a full-width wrapper between stBottom and its content;
       style it too so the native sticky area has one continuous canvas. */
    [data-testid="stBottom"] > div {
        background-color: var(--app-bg) !important;
    }
    [data-testid="stBottomBlockContainer"] {
        width: 100% !important;
        max-width: 100% !important;
        box-sizing: border-box !important;
        margin-left: 0 !important;
        margin-right: 0 !important;
        padding-left: 2.5rem !important;
        padding-right: 2.5rem !important;
    }
    [data-testid="stChatInput"] {
        background-color: var(--surface-elevated) !important;
        border: 1px solid var(--border-strong) !important;
        border-radius: var(--radius-lg) !important;
        min-height: 3.2rem !important;
        box-shadow: 0 4px 14px color-mix(in srgb, var(--text-primary) 6%, transparent);
    }
    [data-testid="stChatInput"]:focus-within {
        border-color: var(--action-border) !important;
        box-shadow: 0 0 0 3px var(--focus-ring-soft) !important;
    }
    /* Streamlit's inner chat wrapper uses the default red focus border. */
    [data-testid="stChatInput"] > div {
        background-color: transparent !important;
        border-color: transparent !important;
        box-shadow: none !important;
    }
    [data-testid="stChatInput"]:focus-within > div {
        border-color: transparent !important;
    }
    [data-testid="stChatInput"] textarea {
        background-color: transparent !important;
        color: var(--text-primary) !important;
        -webkit-text-fill-color: var(--text-primary) !important;
        font-size: 1rem !important;
        line-height: 1.5 !important;
        min-height: 2.4rem !important;
        padding: 0.65rem 0.35rem !important;
    }
    [data-testid="stChatInput"] textarea:disabled {
        -webkit-text-fill-color: var(--text-muted) !important;
        opacity: 1 !important;
    }
    [data-testid="stChatInput"] textarea::placeholder {
        color: var(--text-muted) !important;
        -webkit-text-fill-color: var(--text-muted) !important;
        opacity: 1 !important;
    }
    [data-testid="stChatInput"] button {
        color: var(--action-text) !important;
        background-color: var(--action) !important;
        border-radius: var(--radius-md) !important;
        min-height: 2.4rem !important;
        min-width: 2.4rem !important;
    }
    [data-testid="stChatInput"] button:hover {
        background-color: var(--action-hover) !important;
        color: var(--action-text) !important;
    }
    [data-testid="stChatInput"] button svg {
        fill: var(--action-text) !important;
        color: var(--action-text) !important;
    }

    /* ---------- Activity list ---------- */
    .activity-list { margin: 0; padding: 0; }
    .activity-item {
        display: flex;
        align-items: flex-start;
        gap: 0.7rem;
        padding: 0.5rem 0;
        border-bottom: 1px solid var(--border);
    }
    .activity-item:last-child { border-bottom: none; }
    .activity-mark {
        width: 6px;
        height: 6px;
        border-radius: 50%;
        background-color: var(--accent);
        margin-top: 0.42rem;
        flex-shrink: 0;
        opacity: 0.75;
    }
    .activity-content { flex: 1; min-width: 0; }
    .activity-title {
        font-size: 0.9375rem;
        font-weight: 500;
        color: var(--text-primary);
        margin-bottom: 0.1rem;
    }
    .activity-meta {
        font-size: 0.8125rem;
        color: var(--text-muted);
    }

    /* ---------- Paper details ---------- */
    .paper-title {
        font-size: 1.9rem;
        font-weight: 600;
        color: var(--text-primary);
        line-height: 1.3;
        letter-spacing: -0.015em;
        margin: 0.1rem 0 0.45rem 0;
    }
    .paper-meta-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.35rem 1.4rem;
        font-size: 0.875rem;
        color: var(--text-secondary);
        margin-bottom: 0.25rem;
    }
    .paper-meta-row strong {
        color: var(--text-muted);
        font-weight: 600;
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        margin-right: 0.35rem;
    }
    .meta-panel {
        background-color: var(--surface);
        border: 1px solid var(--border);
        border-radius: var(--radius-md);
        padding: 0.95rem 1rem;
    }
    .meta-panel-title {
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.07em;
        text-transform: uppercase;
        color: var(--text-muted);
        margin-bottom: 0.6rem;
    }
    .meta-row {
        display: flex;
        justify-content: space-between;
        gap: 0.9rem;
        padding: 0.4rem 0;
        border-bottom: 1px solid var(--border);
        font-size: 0.9rem;
    }
    .meta-row.meta-row-wide {
        flex-direction: column;
        gap: 0.2rem;
    }
    .meta-row:last-child { border-bottom: none; }
    .meta-key { color: var(--text-muted); flex-shrink: 0; }
    .meta-value {
        color: var(--text-primary);
        text-align: right;
        word-break: break-word;
    }
    .meta-row.meta-row-wide .meta-value {
        text-align: left;
        word-break: break-all;
        font-size: 0.82rem;
        line-height: 1.45;
    }
    .section-passage {
        border-left: 2px solid var(--border);
        padding: 0.2rem 0 0.2rem 0.85rem;
        margin: 0.6rem 0 0.85rem 0;
    }
    .section-passage-label {
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: var(--text-muted);
        margin-bottom: 0.2rem;
    }
    .section-passage-text {
        font-size: 0.9375rem;
        color: var(--text-secondary);
        line-height: 1.65;
        white-space: pre-wrap;
    }

    /* ---------- Scrollbar ---------- */
    ::-webkit-scrollbar { width: 8px; height: 8px; }
    ::-webkit-scrollbar-track { background: transparent; }
    ::-webkit-scrollbar-thumb {
        background-color: var(--border-strong);
        border-radius: 4px;
    }
    ::-webkit-scrollbar-thumb:hover { background-color: var(--text-muted); }

    /* ---------- Responsive ---------- */
    @media (max-width: 900px) {
        .main .block-container,
        [data-testid="stMainBlockContainer"] {
            padding-left: 1rem !important;
            padding-right: 1rem !important;
        }
        [data-testid="stBottomBlockContainer"] {
            padding-left: 1rem !important;
            padding-right: 1rem !important;
        }
        .page-title { font-size: 1.7rem; }
        .paper-title { font-size: 1.55rem; }
        .settings-row { flex-direction: column; gap: 0.2rem; }
        .settings-value { text-align: left; }
        [data-testid="stHorizontalBlock"] { flex-wrap: wrap; }
        [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
            min-width: min(100%, 20rem);
        }
        .st-key-workspace_dashboard { min-height: 0 !important; }
        .st-key-workspace_dashboard > [data-testid="stLayoutWrapper"] >
            [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
            flex: 1 1 100% !important;
            width: 100% !important;
        }
        .st-key-workspace_recent_container { min-height: 24rem !important; }
        .workspace-brand-tagline { border-left: none; padding-left: 0; }
    }

    /* ---------- Research Assistant 2.0 ---------- */
    .ra-page-header { margin-bottom: 0.85rem; }
    .ra-eyebrow {
        font-size: 0.68rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.1em;
        color: var(--text-muted);
        margin-bottom: 0.2rem;
    }
    .ra-page-title {
        font-size: 1.55rem;
        font-weight: 650;
        letter-spacing: -0.015em;
        line-height: 1.25;
        color: var(--text-primary);
    }
    .ra-page-subtitle {
        margin-top: 0.25rem;
        font-size: 0.875rem;
        color: var(--text-secondary);
    }
    .ra-scope-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.35rem;
        margin-top: 0.55rem;
    }
    .ra-scope-chip {
        display: inline-flex;
        align-items: center;
        gap: 0.3rem;
        padding: 0.15rem 0.55rem;
        border-radius: 999px;
        border: 1px solid var(--border);
        background: var(--surface);
        color: var(--text-secondary);
        font-size: 0.72rem;
        font-weight: 600;
    }
    .ra-scope-chip.active {
        border-color: var(--action-border);
        background: color-mix(in srgb, var(--action) 16%, var(--surface));
        color: var(--text-primary);
    }
    .chat-welcome {
        padding: 1.25rem 1.35rem;
        border: 1px dashed var(--border-strong);
        border-radius: var(--radius-lg);
        background-color: var(--surface);
        margin-bottom: 0.75rem;
    }
    .chat-welcome-title {
        font-size: 1.1rem;
        font-weight: 650;
        color: var(--text-primary);
    }
    .chat-welcome-copy {
        margin-top: 0.25rem;
        font-size: 0.875rem;
        color: var(--text-secondary);
    }
    .ra-user-bubble {
        line-height: 1.6;
        font-size: 0.9375rem;
        color: var(--text-primary);
        overflow-wrap: anywhere;
    }
    .ra-user-bubble[dir="rtl"] { text-align: right; }
    .ra-response {
        display: flex;
        flex-direction: column;
        gap: 0.55rem;
        line-height: 1.62;
        font-size: 0.9375rem;
        color: var(--text-primary);
        overflow-wrap: anywhere;
        width: 100%;
    }
    .ra-response[dir="rtl"] { text-align: right; }
    .ra-response[dir="ltr"] { text-align: left; }
    .ra-summary {
        background-color: var(--surface-secondary);
        border-left: 3px solid var(--accent);
        border-radius: var(--radius-md);
        padding: 0.7rem 0.9rem;
    }
    .ra-response[dir="rtl"] .ra-summary {
        border-left: none;
        border-right: 3px solid var(--accent);
    }
    .ra-summary-label {
        font-size: 0.66rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        color: var(--text-muted);
        margin-bottom: 0.25rem;
    }
    .ra-summary-text { margin: 0; }
    .ra-block-heading {
        margin: 0.3rem 0 0.05rem;
        font-weight: 650;
        line-height: 1.35;
        color: var(--text-primary);
    }
    .ra-heading-1 { font-size: 1.1rem; }
    .ra-heading-2 { font-size: 1.02rem; }
    .ra-heading-3 { font-size: 0.95rem; }
    .ra-heading-4 { font-size: 0.9rem; }
    .ra-block-paragraph { margin: 0; white-space: pre-wrap; }
    .ra-block-list {
        margin: 0;
        padding-inline-start: 1.25rem;
        display: flex;
        flex-direction: column;
        gap: 0.25rem;
    }
    .ra-block-list-item { margin: 0; }
    .ra-table-wrap {
        overflow-x: auto;
        border: 1px solid var(--border);
        border-radius: var(--radius-md);
        background-color: var(--surface);
    }
    .ra-table { width: 100%; border-collapse: collapse; font-size: 0.85rem; }
    .ra-table th, .ra-table td {
        padding: 0.5rem 0.65rem;
        border-bottom: 1px solid var(--border);
        text-align: left;
        vertical-align: top;
    }
    .ra-table th {
        background-color: var(--surface-secondary);
        font-weight: 600;
        color: var(--text-secondary);
    }
    .ra-table tr:last-child td { border-bottom: none; }
    .ra-table-caption {
        caption-side: top;
        text-align: left;
        padding: 0.5rem 0.65rem 0;
        color: var(--text-muted);
        font-size: 0.78rem;
    }
    .ra-code-wrap {
        border: 1px solid var(--border);
        border-radius: var(--radius-md);
        overflow: hidden;
        background-color: var(--surface-secondary);
    }
    .ra-code-label {
        font-size: 0.66rem;
        text-transform: uppercase;
        letter-spacing: 0.07em;
        color: var(--text-muted);
        padding: 0.35rem 0.7rem;
        border-bottom: 1px solid var(--border);
    }
    .ra-code {
        margin: 0;
        padding: 0.75rem 0.85rem;
        overflow-x: auto;
        font-family: var(--font-mono);
        font-size: 0.82rem;
        line-height: 1.5;
        color: var(--text-primary);
        background: transparent;
    }
    .ra-inline-code {
        font-family: var(--font-mono);
        font-size: 0.85em;
        background-color: var(--surface-secondary);
        border: 1px solid var(--border);
        border-radius: var(--radius-sm);
        padding: 0.05rem 0.25rem;
        direction: ltr;
        unicode-bidi: isolate;
    }
    .ra-math {
        border: 1px solid var(--border);
        border-radius: var(--radius-md);
        background-color: var(--surface-secondary);
        padding: 0.6rem 0.8rem;
        display: flex;
        flex-direction: column;
        gap: 0.25rem;
    }
    .ra-math-label {
        font-size: 0.64rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.07em;
        color: var(--text-muted);
    }
    .ra-math-code {
        font-family: var(--font-mono);
        font-size: 0.85rem;
        white-space: pre-wrap;
        color: var(--text-primary);
    }
    .ra-callout {
        padding: 0.6rem 0.8rem;
        border-radius: var(--radius-md);
        border-left: 3px solid var(--border-strong);
        background-color: var(--surface-secondary);
    }
    .ra-callout-info { border-left-color: var(--primary); }
    .ra-callout-warning { border-left-color: var(--warning); }
    .ra-callout-success { border-left-color: var(--success); }
    .ra-response[dir="rtl"] .ra-callout {
        border-left: none;
        border-right: 3px solid var(--border-strong);
    }
    .ra-response[dir="rtl"] .ra-callout-info { border-right-color: var(--primary); }
    .ra-response[dir="rtl"] .ra-callout-warning { border-right-color: var(--warning); }
    .ra-response[dir="rtl"] .ra-callout-success { border-right-color: var(--success); }
    .ra-error-note {
        padding: 0.65rem 0.85rem;
        border-radius: var(--radius-md);
        border: 1px solid color-mix(in srgb, var(--danger) 35%, var(--border));
        background-color: color-mix(in srgb, var(--danger) 8%, var(--surface));
        color: var(--text-primary);
        line-height: 1.55;
    }
    .cite-chip {
        display: inline-flex;
        align-items: center;
        padding: 0 0.32rem;
        margin: 0 0.1rem;
        border-radius: 999px;
        font-size: 0.72em;
        font-weight: 650;
        background-color: var(--surface-secondary);
        border: 1px solid var(--border-strong);
        color: var(--text-secondary);
        vertical-align: baseline;
        unicode-bidi: isolate;
    }
    .ra-inline-link {
        color: var(--primary);
        text-decoration: underline;
        text-underline-offset: 2px;
    }
    .source-card-list { display: flex; flex-direction: column; gap: 0.6rem; }
    .source-card {
        border: 1px solid var(--border);
        border-radius: var(--radius-md);
        background-color: var(--surface);
        padding: 0.7rem 0.8rem;
    }
    .source-card-head {
        display: flex;
        align-items: flex-start;
        gap: 0.45rem;
        margin-bottom: 0.25rem;
    }
    .source-id {
        flex: 0 0 auto;
        display: inline-flex;
        align-items: center;
        font-family: var(--font-mono);
        font-size: 0.7rem;
        font-weight: 700;
        color: var(--text-secondary);
        background-color: var(--surface-secondary);
        border: 1px solid var(--border-strong);
        border-radius: var(--radius-sm);
        padding: 0.05rem 0.3rem;
    }
    .source-title {
        font-weight: 600;
        font-size: 0.9rem;
        line-height: 1.35;
        color: var(--text-primary);
        overflow-wrap: anywhere;
    }
    .source-meta {
        font-size: 0.78rem;
        color: var(--text-secondary);
        margin-bottom: 0.3rem;
    }
    .source-badges {
        display: flex;
        flex-wrap: wrap;
        gap: 0.3rem;
        margin-bottom: 0.3rem;
    }
    .source-badge {
        display: inline-flex;
        align-items: center;
        padding: 0.08rem 0.45rem;
        border-radius: 999px;
        border: 1px solid var(--border);
        background-color: var(--surface-secondary);
        color: var(--text-secondary);
        font-size: 0.68rem;
        font-weight: 600;
    }
    .source-badge-origin { border-color: var(--accent); }
    .source-badge-availability.source-metadata_only {
        border-style: dashed;
        color: var(--text-muted);
    }
    .source-details {
        display: flex;
        flex-wrap: wrap;
        gap: 0.35rem 0.5rem;
        font-size: 0.72rem;
        color: var(--text-muted);
        margin-bottom: 0.3rem;
    }
    .source-excerpt {
        margin: 0.25rem 0 0;
        padding: 0.45rem 0.6rem;
        border-left: 2px solid var(--border-strong);
        background-color: var(--surface-secondary);
        border-radius: var(--radius-sm);
        font-size: 0.8rem;
        color: var(--text-secondary);
        white-space: pre-wrap;
    }
    .source-card[dir="rtl"] .source-excerpt {
        border-left: none;
        border-right: 2px solid var(--border-strong);
    }
    .source-links { margin-top: 0.35rem; }
    .source-link {
        font-size: 0.78rem;
        font-weight: 600;
        color: var(--primary);
        text-decoration: none;
        border-bottom: 1px solid currentColor;
    }
    .st-key-ra_live_stream_rtl { direction: rtl; text-align: right; }
    .st-key-ra_live_stream_ltr { direction: ltr; text-align: left; }
    .ra-response.ra-rtl .ra-block-list { padding-inline-start: 0; padding-inline-end: 1.25rem; }
    .ra-response.ra-rtl .ra-table th,
    .ra-response.ra-rtl .ra-table td { text-align: right; }
    /* Readable measure for prose only: tables, code, and cards use the full width. */
    .ra-block-paragraph, .ra-summary-text, .ra-callout { max-width: 118ch; }
    .ra-response { max-width: 100%; }

    /* ---------- Thinking indicator (three dots) ---------- */
    .ra-thinking {
        display: inline-flex;
        align-items: center;
        gap: 0.6rem;
        padding: 0.55rem 0.85rem;
        border-radius: 999px;
        border: 1px solid var(--border);
        background-color: var(--surface-secondary);
        color: var(--text-secondary);
        font-size: 0.875rem;
        line-height: 1.4;
        margin: 0.25rem 0;
    }
    .ra-thinking-message { color: var(--text-secondary); }
    .ra-thinking-dots {
        display: inline-flex;
        align-items: center;
        gap: 0.25rem;
    }
    .ra-thinking-dots span {
        width: 6px;
        height: 6px;
        border-radius: 50%;
        background-color: var(--action);
        opacity: 0.35;
        animation: ra-dot-pulse 1.2s ease-in-out infinite;
    }
    .ra-thinking-dots span:nth-child(2) { animation-delay: 0.18s; }
    .ra-thinking-dots span:nth-child(3) { animation-delay: 0.36s; }
    @keyframes ra-dot-pulse {
        0%, 60%, 100% { opacity: 0.30; transform: translateY(0); }
        30% { opacity: 1; transform: translateY(-2px); }
    }
    @media (prefers-reduced-motion: reduce) {
        .ra-thinking-dots span { animation: none; opacity: 0.7; }
    }

    /* ---------- External consent offer ---------- */
    .ra-external-offer {
        border: 1px solid var(--border);
        border-left: 3px solid var(--action);
        border-radius: var(--radius-md);
        background-color: var(--surface);
        padding: 0.85rem 1rem;
        margin: 0.4rem 0;
    }
    .ra-external-offer-title {
        font-size: 0.9375rem;
        font-weight: 650;
        color: var(--text-primary);
        margin-bottom: 0.2rem;
    }
    .ra-external-offer-copy {
        font-size: 0.875rem;
        line-height: 1.6;
        color: var(--text-secondary);
    }
    .ra-limitation-note {
        padding: 0.6rem 0.8rem;
        border-radius: var(--radius-md);
        border: 1px solid color-mix(in srgb, var(--warning) 30%, var(--border));
        border-left: 3px solid var(--warning);
        background-color: color-mix(in srgb, var(--warning) 7%, var(--surface));
        color: var(--text-primary);
        font-size: 0.875rem;
        line-height: 1.55;
        margin-bottom: 0.5rem;
    }

    /* ---------- Paper details back navigation ---------- */
    div[class*="st-key-paper_back_"] [data-testid="stBaseButton-secondary"] {
        background: transparent !important;
        border-color: transparent !important;
        color: var(--text-secondary) !important;
        font-weight: 600 !important;
        min-height: 2.2rem !important;
        padding: 0.3rem 0.55rem !important;
    }
    div[class*="st-key-paper_back_"] [data-testid="stBaseButton-secondary"]:hover {
        color: var(--text-primary) !important;
        background: var(--surface-secondary) !important;
        border-color: var(--border) !important;
    }
    div[class*="st-key-paper_back_"] [data-testid="stBaseButton-secondary"] p {
        color: inherit !important;
        font-weight: 600 !important;
    }

    /* ---------- Review My Research category tabs ---------- */
    .review-category-meta {
        display: flex;
        flex-wrap: wrap;
        gap: 0.35rem 0.9rem;
        font-size: 0.8125rem;
        color: var(--text-muted);
        margin: 0.2rem 0 0.6rem 0;
    }
    .review-category-note {
        font-size: 0.8125rem;
        color: var(--text-secondary);
        line-height: 1.55;
        margin-bottom: 0.5rem;
    }
    .review-empty {
        padding: 0.9rem 1rem;
        border: 1px dashed var(--border-strong);
        border-radius: var(--radius-md);
        color: var(--text-secondary);
        font-size: 0.875rem;
    }
    .review-needs-review { color: var(--warning); }
    .review-category-chip {
        display: inline-flex;
        align-items: center;
        padding: 0.05rem 0.45rem;
        border-radius: 999px;
        border: 1px solid var(--border);
        background-color: var(--surface-secondary);
        color: var(--text-secondary);
        font-size: 0.72rem;
        font-weight: 600;
        margin-left: 0.4rem;
    }
    </style>
    """


def apply_custom_css():
    """Apply the static stylesheet."""
    st.markdown(_base_css(), unsafe_allow_html=True)


def init_theme():
    """Apply the active palette and persist the choice in session state.

    Palettes are injected as CSS custom properties so the theme changes without
    relying on client-side script execution.
    """
    if "theme" not in st.session_state:
        st.session_state.theme = "light"

    theme = st.session_state.theme if st.session_state.theme in PALETTES else "light"
    palette = PALETTES[theme]
    st.markdown(
        f"<style>:root {{ {_vars(palette)} }} "
        f".stApp {{ color-scheme: {'dark' if theme == 'dark' else 'light'}; }}</style>",
        unsafe_allow_html=True,
    )


def toggle_theme():
    """Flip the active theme and rerun."""
    st.session_state.theme = "dark" if st.session_state.get("theme", "light") == "light" else "light"
    st.rerun()


# ---------------------------------------------------------------------------
# Content renderers
# ---------------------------------------------------------------------------

def render_page_header(title: str, description: str = None):
    """Render a compact page header."""
    description_html = (
        f'<p class="page-description">{html.escape(description)}</p>' if description else ""
    )
    st.markdown(
        f'<div class="page-header"><h1 class="page-title">{html.escape(title)}</h1>'
        f"{description_html}</div>",
        unsafe_allow_html=True,
    )


def render_workspace_header(title: str, description: str = None):
    """Render the Workspace header with the product mark and wordmark."""
    description_html = (
        f'<p class="page-description">{html.escape(description)}</p>' if description else ""
    )
    st.markdown(
        f'<div class="page-header workspace-header">'
        f'<div class="workspace-brand-row">{BRAND_LOGO_SVG}'
        f'<span class="workspace-wordmark">{BRAND_NAME}</span>'
        f'<span class="workspace-brand-tagline">{BRAND_TAGLINE}</span></div>'
        f'<h1 class="page-title">{html.escape(title)}</h1>'
        f"{description_html}</div>",
        unsafe_allow_html=True,
    )


def render_topbar(left: str, right: str = ""):
    """Render a small top navigation/status bar."""
    right_html = f'<span class="topbar-right">{html.escape(right)}</span>' if right else ""
    st.markdown(
        f'<div class="topbar"><span class="topbar-left">{html.escape(left)}</span>'
        f'{right_html}</div>',
        unsafe_allow_html=True,
    )


def render_breadcrumb(items: list):
    """Render breadcrumb navigation.

    Args:
        items: List of (label, is_active) tuples.
    """
    parts = []
    for i, (label, is_active) in enumerate(items):
        if i > 0:
            parts.append('<span class="breadcrumb-separator">/</span>')
        cls = "breadcrumb-item active" if is_active else "breadcrumb-item"
        parts.append(f'<span class="{cls}">{html.escape(str(label))}</span>')
    st.markdown(
        f'<nav class="breadcrumb" aria-label="Breadcrumb">{"".join(parts)}</nav>',
        unsafe_allow_html=True,
    )


def render_section_header(title: str):
    """Render a small uppercase section label."""
    st.markdown(f'<h2 class="section-title">{html.escape(title)}</h2>', unsafe_allow_html=True)


def render_subsection_header(title: str):
    """Render a subsection heading."""
    st.markdown(f'<h3 class="subsection-title">{html.escape(title)}</h3>', unsafe_allow_html=True)


def render_divider():
    """Render a thin divider."""
    st.markdown('<hr class="divider">', unsafe_allow_html=True)


def render_notice(message: str, notice_type: str = "info"):
    """Render a notice box. Message may contain simple HTML markup."""
    type_class = {
        "info": "notice-info",
        "warning": "notice-warning",
        "success": "notice-success",
        "danger": "notice-danger",
        "error": "notice-danger",
    }.get(notice_type, "notice-info")
    st.markdown(f'<div class="notice {type_class}">{message}</div>', unsafe_allow_html=True)


def render_stat_item(label: str, value: str):
    """Render a single stat item."""
    st.markdown(
        f'<div class="stat-item"><div class="stat-value">{html.escape(str(value))}</div>'
        f'<div class="stat-label">{html.escape(str(label))}</div></div>',
        unsafe_allow_html=True,
    )


def render_empty_state(title: str, message: str = None):
    """Render a compact empty state."""
    msg_html = f'<p class="empty-state-text">{html.escape(message)}</p>' if message else ""
    st.markdown(
        f'<div class="empty-state"><p class="empty-state-title">{html.escape(title)}</p>'
        f"{msg_html}</div>",
        unsafe_allow_html=True,
    )


def render_loading(message: str = "Loading..."):
    """Render a lightweight loading line."""
    st.markdown(
        f'<p class="caption-text" style="padding: 0.5rem 0;">{html.escape(message)}</p>',
        unsafe_allow_html=True,
    )


def render_result_item(result: dict, index: int, is_selected: bool = False):
    """Render a compact read-only search result (used by Claim Verification)."""
    title = result.get("title", "Untitled")
    doc_id = result.get("doc_id", "Not available")
    doi = result.get("doi") or "Not available"
    section = result.get("section") or "Not available"
    year = result.get("publication_year") or "Not available"
    score = result.get("similarity_score", 0)
    text = result.get("text", "")
    preview = text[:320] + ("..." if len(text) > 320 else "")
    selected_class = " selected" if is_selected else ""

    st.markdown(
        f"""
        <div class="result-item{selected_class}">
            <div class="result-header">
                <div class="result-title">{html.escape(str(index))}. {html.escape(str(title))}</div>
                <span class="result-score">{float(score):.3f}</span>
            </div>
            <div class="result-meta">
                <span>Year: {html.escape(str(year))}</span>
                <span>Section: {html.escape(str(section))}</span>
                <span>Doc ID: {html.escape(str(doc_id))}</span>
                <span>DOI: {html.escape(str(doi))}</span>
            </div>
            <div class="result-text">{html.escape(preview)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if len(text) > 320:
        with st.expander("View full passage"):
            st.write(text)


def render_evidence_panel(result: dict):
    """Render the selected evidence inspector."""
    title = result.get("title", "Untitled")
    doc_id = result.get("doc_id") or "Not available"
    doi = result.get("doi") or "Not available"
    section = result.get("section") or "Not available"
    year = result.get("publication_year") or "Not available"
    score = result.get("similarity_score", 0)
    text = result.get("text", "")
    subject_areas = result.get("subject_areas") or []
    chunk_id = result.get("chunk_id") or "Not available"
    source_type = result.get("source_type") or "Not available"

    fields = [
        ("Similarity", f"{float(score):.4f}"),
        ("Publication year", str(year)),
        ("Section", str(section)),
        ("Evidence source", str(source_type)),
        ("Document ID", str(doc_id)),
        ("Chunk ID", str(chunk_id)),
    ]
    if doi != "Not available":
        fields.append(("DOI", str(doi)))
    if subject_areas:
        fields.append(("Subject areas", ", ".join(subject_areas)))

    fields_html = "".join(
        f'<div class="evidence-field"><div class="evidence-field-label">{html.escape(k)}</div>'
        f'<div class="evidence-field-value">{html.escape(v)}</div></div>'
        for k, v in fields
    )

    st.markdown(
        f"""
        <div class="evidence-panel">
            <div class="evidence-panel-title">Selected Evidence</div>
            <div class="evidence-field">
                <div class="evidence-field-label">Title</div>
                <div class="evidence-field-value">{html.escape(str(title))}</div>
            </div>
            {fields_html}
            <div class="evidence-field">
                <div class="evidence-field-label">Relevant excerpt</div>
                <div class="evidence-excerpt">{html.escape(text)}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if doi != "Not available":
        st.markdown(
            f'<p style="margin:0.35rem 0 0 0;"><a class="link-text" '
            f'href="https://doi.org/{html.escape(str(doi))}" target="_blank" '
            f'rel="noopener">Open DOI</a></p>',
            unsafe_allow_html=True,
        )


def render_evidence_placeholder():
    """Render the empty evidence inspector."""
    st.markdown(
        '<div class="evidence-panel-empty">Select a result to inspect its metadata, '
        "evidence source, and excerpt.</div>",
        unsafe_allow_html=True,
    )


def render_activity_item(title: str, description: str, timestamp: str):
    """Render a simple activity row."""
    st.markdown(
        f'<div class="activity-item"><span class="activity-mark"></span>'
        f'<div class="activity-content"><div class="activity-title">{html.escape(str(title))}</div>'
        f'<div class="activity-meta">{html.escape(str(description))}'
        f'{" &middot; " + html.escape(str(timestamp)) if timestamp else ""}</div></div></div>',
        unsafe_allow_html=True,
    )


def render_chat_message_text(content_html: str):
    """Render trusted assistant report HTML inside a chat bubble."""
    st.markdown(
        f'<div class="chat-message assistant"><div class="chat-message-header">{BRAND_NAME}</div>'
        f'<div class="chat-message-bubble">{content_html}</div></div>',
        unsafe_allow_html=True,
    )


def render_chat_message(role: str, content: str, sources: list = None, evidence: list = None):
    """Render a chat message with optional sources and evidence."""
    alignment = "user" if role == "user" else "assistant"
    label = "You" if role == "user" else BRAND_NAME

    if role == "user":
        body = html.escape(content).replace("\n", "<br>")
    else:
        body = content if "<" in content else html.escape(content).replace("\n", "<br>")

    msg = (
        f'<div class="chat-message {alignment}"><div class="chat-message-header">{label}</div>'
        f'<div class="chat-message-bubble">{body}</div>'
    )

    if sources:
        msg += '<div class="chat-sources"><div class="chat-sources-title">Sources</div>'
        for i, source in enumerate(sources, 1):
            msg += (
                f'<div class="chat-source-item"><div class="chat-source-title">{i}. '
                f'{html.escape(str(source.get("title", "Untitled")))}</div>'
                f'<div class="chat-source-meta">Doc ID: {html.escape(str(source.get("doc_id", "Not available")))}'
                f' &middot; DOI: {html.escape(str(source.get("doi") or "Not available"))}</div></div>'
            )
        msg += "</div>"

    if evidence:
        msg += '<div class="chat-evidence">'
        for i, item in enumerate(evidence, 1):
            text = item.get("text", "")
            preview = text[:300] + ("..." if len(text) > 300 else "")
            label_text = item.get("label")
            label_html = (
                f'<span class="chat-evidence-score">{html.escape(str(label_text))}</span>'
                if label_text else ""
            )
            msg += (
                f'<div class="chat-evidence-item"><div class="chat-evidence-header">'
                f'<span><strong>{i}. {html.escape(str(item.get("title", "Untitled")))}</strong> '
                f'{label_html}</span>'
                f'<span class="chat-evidence-score">Score: {float(item.get("similarity_score", 0)):.3f}</span>'
                f"</div>"
                f'<div class="chat-source-meta">Section: {html.escape(str(item.get("section") or "Not available"))}'
                f' &middot; Year: {html.escape(str(item.get("publication_year") or "Not available"))}'
                f' &middot; Doc ID: {html.escape(str(item.get("doc_id") or "Not available"))}</div>'
                f'<div class="chat-evidence-text">{html.escape(preview)}</div></div>'
            )
        msg += "</div>"

    msg += "</div>"
    st.markdown(msg, unsafe_allow_html=True)


def render_link(text: str, href: str = None):
    """Render a text link."""
    if href:
        st.markdown(
            f'<a class="link-text" href="{html.escape(href)}" target="_blank" '
            f'rel="noopener">{html.escape(text)}</a>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(f'<span class="link-text">{html.escape(text)}</span>', unsafe_allow_html=True)


def render_paper_header(paper: dict):
    """Render the paper title and available metadata."""
    authors = paper.get("authors") or []
    year = paper.get("publication_year") or "Not available"
    doi = paper.get("doi") or "Not available"
    doc_id = paper.get("doc_id") or "Not available"

    st.markdown(f'<h1 class="paper-title">{html.escape(str(paper.get("title", "Untitled")))}</h1>',
                unsafe_allow_html=True)
    st.markdown(
        f'<div class="paper-meta-row">'
        f'<span><strong>Authors</strong>{html.escape(", ".join(authors) if authors else "Not available")}</span>'
        f'<span><strong>Year</strong>{html.escape(str(year))}</span>'
        f'<span><strong>DOI</strong>{html.escape(str(doi))}</span>'
        f'<span><strong>Doc ID</strong>{html.escape(str(doc_id))}</span>'
        f"</div>",
        unsafe_allow_html=True,
    )


def render_meta_panel(title: str, rows: list):
    """Render a compact metadata panel.

    Args:
        title: Panel heading.
        rows: List of (key, value) pairs. Values are escaped.
    """
    body = "".join(
        f'<div class="meta-row{" meta-row-wide" if len(str(v)) > 26 else ""}">'
        f'<span class="meta-key">{html.escape(str(k))}</span>'
        f'<span class="meta-value">{html.escape(str(v))}</span></div>'
        for k, v in rows
    )
    st.markdown(
        f'<div class="meta-panel"><div class="meta-panel-title">{html.escape(title)}</div>'
        f"{body}</div>",
        unsafe_allow_html=True,
    )


def render_passage(section: str, text: str):
    """Render a labeled paper passage."""
    st.markdown(
        f'<div class="section-passage"><div class="section-passage-label">'
        f'{html.escape(str(section))}</div>'
        f'<div class="section-passage-text">{html.escape(text)}</div></div>',
        unsafe_allow_html=True,
    )
