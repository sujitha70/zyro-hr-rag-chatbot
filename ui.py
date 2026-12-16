"""Look and feel.

One CSS block plus a few small HTML helpers, so app.py stays about behaviour.
Nothing in here computes anything: the hero, the cards, the citation chips and
the section headers are just markup with a class name that the CSS styles.

Every value that comes from outside (a PDF file name, a page number) is HTML
escaped before it is put in the markup.
"""

from __future__ import annotations

import html

ACCENT = "#4f46e5"

CSS = """
<style>
:root{
  --ink:#0f172a; --muted:#5b6478; --line:#e5e7ef; --bg:#f5f6fb;
  --accent:#4f46e5; --accent-2:#7c3aed; --soft:#eef0ff;
  --ok:#0f766e; --warn:#b45309; --bad:#b91c1c;
}
html, body, [data-testid="stAppViewContainer"]{ background:var(--bg); }
html, body, [class*="st-"], p, li, label, input, textarea, button{
  font-family: ui-sans-serif, -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
}
body{ color:var(--ink); }
#MainMenu, footer, [data-testid="stStatusWidget"], [data-testid="stToolbar"]{ visibility:hidden; }
/* The page list Streamlit adds for the second page is hidden: the only
   navigation is the one quiet link in the top-right corner (.zyro-nav). */
[data-testid="stSidebarNav"]{ display:none; }
/* Streamlit's owner-only "Manage app" button sits over the message box on a
   phone. A visitor never sees it, so hide it and let the recording match. */
[data-testid="stAppDeployButton"], #manage-app-button{ display:none !important; }
.zyro-navwrap{ display:flex; justify-content:flex-end; margin:-4px 0 4px 0; }
.zyro-nav{ font-size:.9rem; color:#1d4ed8; text-decoration:none; padding:7px 14px;
  border:1px solid #e5e7eb; border-radius:999px; background:#ffffff; }
.zyro-nav:hover{ background:#f8fafc; border-color:#cbd5e1; }
[data-testid="stHeader"]{ background:transparent; }
.block-container{ max-width:1120px; padding-top:1.6rem; padding-bottom:6.5rem; }

/* ---------- hero ---------- */
.zyro-hero{
  position:relative; overflow:hidden; border-radius:20px;
  background:linear-gradient(135deg,#1e1b4b 0%,#312e81 48%,#4338ca 100%);
  color:#fff; padding:34px 34px 30px; margin-bottom:20px;
  box-shadow:0 26px 50px -28px rgba(49,46,129,.6);
}
.zyro-hero:after{
  content:""; position:absolute; right:-70px; top:-90px; width:280px; height:280px;
  background:radial-gradient(circle,rgba(129,140,248,.55),transparent 65%);
}
.zyro-eyebrow{ font-size:.7rem; letter-spacing:.16em; text-transform:uppercase; color:#c7d2fe; font-weight:700; }
.zyro-hero h1{
  margin:.4rem 0 .55rem; font-size:clamp(1.55rem,3.3vw,2.3rem); line-height:1.14;
  font-weight:800; letter-spacing:-.022em;
}
.zyro-hero p{ margin:0; max-width:60ch; color:#e0e7ff; font-size:1.02rem; line-height:1.55; }
.zyro-badges{ display:flex; flex-wrap:wrap; gap:8px; margin-top:18px; }
.zyro-badge{
  background:rgba(255,255,255,.12); border:1px solid rgba(255,255,255,.22);
  color:#eef2ff; padding:5px 11px; border-radius:999px; font-size:.75rem; font-weight:600;
}

/* ---------- text colour ----------
   Only the headings needed fixing: Streamlit's container styles were washing
   the section and card headings out to a pale grey. Headings on a light
   background go near-black; the white heading on the dark hero stays white.
   Body text keeps the colour it already had. */
[data-testid="stMarkdownContainer"] h1,
[data-testid="stMarkdownContainer"] h2,
[data-testid="stMarkdownContainer"] h3,
[data-testid="stMarkdownContainer"] h4,
[data-testid="stMarkdownContainer"] h5,
[data-testid="stMarkdownContainer"] h6,
[data-testid="stMarkdownContainer"] strong,
[data-testid="stMarkdownContainer"] b{ color:#0b1220; }
/* the hero sits on the dark gradient, so its text must stay light */
.zyro-hero h1, .zyro-hero h2, .zyro-hero strong, .zyro-hero b{ color:#ffffff; }
.zyro-hero p{ color:#e0e7ff; }
.zyro-eyebrow{ color:#c7d2fe; }
[data-testid="stExpander"] summary p{ color:#0b1220; font-weight:600; }
[data-testid="stCaptionContainer"]{ color:#475569; }

/* Chat bubbles: the message body Streamlit renders was a pale grey that
 washes out on a bright screen and on video. Body text inside a message goes
 near-black; the caption and guardrail lines under it stay the softer grey
 they were designed as, and the citation chips keep their own colours. */
[data-testid="stChatMessage"] [data-testid="stChatMessageContent"],
[data-testid="stChatMessage"] [data-testid="stChatMessageContent"] p,
[data-testid="stChatMessage"] [data-testid="stChatMessageContent"] li{ color:#1b1f27; }
[data-testid="stChatMessage"] [data-testid="stCaptionContainer"],
[data-testid="stChatMessage"] [data-testid="stCaptionContainer"] p{ color:#475569; }

/* ---------- sections and cards ---------- */
.zyro-section{ display:flex; align-items:center; gap:10px; margin:26px 0 6px; }
.zyro-section .dot{ width:9px; height:9px; border-radius:50%; background:var(--accent); flex:0 0 auto; }
.zyro-section h2{ margin:0; font-size:1.1rem; font-weight:750; letter-spacing:-.01em; color:#0b1220; }
.zyro-lead{ color:var(--muted); font-size:.92rem; line-height:1.55; margin:0 0 14px; max-width:74ch; }
.zyro-card{
  background:#fff; border:1px solid var(--line); border-radius:16px; padding:16px 18px;
  box-shadow:0 1px 2px rgba(15,23,42,.05), 0 12px 30px -22px rgba(15,23,42,.3); margin-bottom:14px;
}
.zyro-card .zyro-card-h{ color:#0b1220; font-weight:750; font-size:.96rem; margin-bottom:4px; }
.zyro-card .zyro-card-b{ color:var(--muted); font-size:.9rem; line-height:1.55; margin:0; }

/* ---------- chat ---------- */
[data-testid="stChatMessage"]{
  background:#fff; border:1px solid var(--line); border-radius:18px;
  padding:.85rem 1.05rem; margin-bottom:.8rem;
  box-shadow:0 1px 2px rgba(15,23,42,.04), 0 14px 30px -26px rgba(15,23,42,.4);
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]){
  background:linear-gradient(180deg,#f8f9ff,#eef0ff); border-color:#dfe2fb;
}
[data-testid="stChatMessage"] [data-testid="stChatMessageContent"] p,
[data-testid="stChatMessage"] [data-testid="stChatMessageContent"] li{
  font-size:.97rem; line-height:1.65; max-width:70ch;
}
.zyro-role{
  display:inline-block; font-size:.66rem; font-weight:800; letter-spacing:.12em;
  text-transform:uppercase; color:var(--accent); margin-bottom:.1rem;
}

/* ---------- citation chips ---------- */
.zyro-chips{ display:flex; flex-wrap:wrap; gap:6px; margin-top:.6rem; }
.zyro-chip{
  display:inline-flex; align-items:center; gap:7px; background:var(--soft);
  border:1px solid #dfe2fb; color:#3730a3; border-radius:999px;
  padding:3px 10px; font-size:.74rem; font-weight:600; max-width:100%;
}
.zyro-chip .doc{ overflow:hidden; text-overflow:ellipsis; white-space:nowrap; max-width:32ch; }
.zyro-chip .page{ background:#fff; border-radius:999px; padding:1px 7px; color:#4338ca; font-weight:700; }

/* ---------- voice bar ---------- */
.zyro-voicebar{
  background:#fff; border:1px solid var(--line); border-radius:18px;
  padding:.75rem 1rem .4rem; margin:0 0 .55rem;
  box-shadow:0 1px 2px rgba(15,23,42,.04), 0 14px 30px -26px rgba(15,23,42,.4);
}
.zyro-voicebar .vh{ display:flex; align-items:center; gap:8px; font-weight:700; font-size:.86rem; white-space:nowrap; }
.zyro-voicebar .vh .hint{ font-weight:500; color:var(--muted); font-size:.8rem; }
/* On a phone the label and its hint stack instead of squeezing the label. */
@media (max-width:640px){
  .zyro-voicebar .vh{ flex-direction:column; align-items:flex-start; gap:2px; white-space:normal; }
}
[data-testid="stAudioInput"]{ background:#f8f9ff; border:1px solid #e3e6f7; border-radius:14px; }

/* ---------- sidebar ---------- */
[data-testid="stSidebar"]{ background:#fff; border-right:1px solid var(--line); }
[data-testid="stSidebar"] .block-container{ padding-top:1.3rem; }
.zyro-side-title{ font-weight:800; font-size:1.02rem; letter-spacing:-.01em; margin-bottom:.3rem; }
.zyro-emptyhint{ text-align:center; color:#64748b; font-size:.86rem; margin:.2rem 0 .5rem; }
.zyro-side-note{ color:#475569; font-size:.86rem; line-height:1.55; margin:0; }
.zyro-side-h{
  font-size:.68rem; letter-spacing:.13em; text-transform:uppercase; color:#475569;
  font-weight:800; margin:1.15rem 0 .45rem;
}
.zyro-side-list{ margin:0; padding-left:1.05rem; color:#374151; font-size:.87rem; line-height:1.5; }
.zyro-side-list li{ margin-bottom:.4rem; }

/* ---------- controls ---------- */
.stButton>button{
  border-radius:12px; border:1px solid #dfe2fb; background:#fff; color:#3730a3;
  font-weight:600; padding:.4rem .9rem;
}
.stButton>button:hover{ background:var(--soft); border-color:#c7ccf7; color:#312e81; }
/* tabs: Streamlit 1.5x uses react-aria (role=tablist / role=tab) */
[data-testid="stTabs"] [role="tablist"]{
  gap:6px; background:#eceef7; padding:5px; border-radius:14px;
  flex-wrap:wrap; border:none;
}
[data-testid="stTabs"] [role="tab"]{
  border-radius:10px; padding:.45rem .85rem; font-weight:600; font-size:.86rem;
  color:#374151; background:transparent; border:none; box-shadow:none;
}
[data-testid="stTabs"] [role="tab"][aria-selected="true"]{
  background:#fff; color:var(--accent);
  box-shadow:0 1px 2px rgba(15,23,42,.08), 0 6px 14px -10px rgba(15,23,42,.4);
}
[data-testid="stTabs"] [data-baseweb="tab-highlight"],
[data-testid="stTabs"] [role="tablist"] > div[class*="highlight"]{ display:none; }
/* older Streamlit (baseweb) fallback */
[data-testid="stTabs"] [data-baseweb="tab-list"]{ gap:6px; background:#eceef7; padding:5px; border-radius:14px; }
[data-testid="stTabs"] [data-baseweb="tab"]{ border-radius:10px; padding:.45rem .85rem; font-weight:600; }
[data-testid="stCode"] pre, pre{ border-radius:12px; }
[data-testid="stChatInput"]{ border-radius:16px; }

/* ---------- mobile ---------- */
@media (max-width: 640px){
  .block-container{ padding-left:.85rem; padding-right:.85rem; padding-top:.6rem; }
  .zyro-hero{ padding:22px 18px; border-radius:16px; }
  .zyro-hero p{ font-size:.95rem; }
  .zyro-badge{ font-size:.7rem; padding:4px 9px; }
  [data-testid="stChatMessage"]{ padding:.7rem .8rem; border-radius:14px; }
  [data-testid="stChatMessage"] [data-testid="stChatMessageContent"] p{ font-size:.94rem; }
  .zyro-chip{ font-size:.7rem; }
  .zyro-chip .doc{ max-width:18ch; }
  .zyro-voicebar{ padding:.65rem .75rem .3rem; border-radius:14px; }
  .zyro-section{ margin-top:20px; }
}
</style>
"""


def hero(title: str, pitch: str, badges=None) -> str:
    """The header: product name and one line. Badges are optional."""
    chips = "".join(f'<span class="zyro-badge">{html.escape(str(b))}</span>' for b in (badges or []))
    badge_row = f'<div class="zyro-badges">{chips}</div>' if chips else ""
    return f"""
<div class="zyro-hero">
  <h1>{html.escape(title)}</h1>
  <p>{html.escape(pitch)}</p>
  {badge_row}
</div>
"""


def section(title: str) -> str:
    return f'<div class="zyro-section"><span class="dot"></span><h2>{html.escape(title)}</h2></div>'


def lead(text: str) -> str:
    return f'<p class="zyro-lead">{html.escape(text)}</p>'


def card(heading: str, body: str) -> str:
    return (
        f'<div class="zyro-card"><div class="zyro-card-h">{html.escape(heading)}</div>'
        f'<p class="zyro-card-b">{html.escape(body)}</p></div>'
    )


def role(label: str) -> str:
    return f'<div class="zyro-role">{html.escape(label)}</div>'


def chips(sources) -> str:
    """Citation chips: one pill per source, PDF name plus page number."""
    pills = []
    for source in sources:
        doc = html.escape(str(source.get("document", "?")))
        page = html.escape(str(source.get("page", "?")))
        pills.append(
            f'<span class="zyro-chip"><span class="doc">{doc}</span>'
            f'<span class="page">p.{page}</span></span>'
        )
    return f'<div class="zyro-chips">{"".join(pills)}</div>'


def sidebar_list(items) -> str:
    lis = "".join(f"<li>{html.escape(str(item))}</li>" for item in items)
    return f'<ul class="zyro-side-list">{lis}</ul>'


def sidebar_note(text: str) -> str:
    return f'<p class="zyro-side-note">{html.escape(text)}</p>'


def top_nav(active: str) -> str:
    """The app's only navigation: one quiet pill in the top-right corner.

    "chat" points at the How it works page, "how" points back at the chat.
    Plain links, because the two pages are real Streamlit pages.
    """
    if active == "chat":
        label, href = "How it works", "/How_it_works"
    else:
        label, href = "\u2190 Back to chat", "/"
    return f'<div class="zyro-navwrap"><a class="zyro-nav" href="{href}">{label}</a></div>'
