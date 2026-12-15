"""How it works: the three safety layers, with live demos.

This page holds everything that used to crowd the chat page. The chat stays
the landing page; this is one click away in the sidebar.
"""

import sys
from pathlib import Path

import streamlit as st

# The app's modules live in the repo root, one level up from this page.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import demo_panel  # noqa: E402
import ui  # noqa: E402

st.set_page_config(
    page_title="How it works · Zyro HR Assistant",
    page_icon="🛡️",
    initial_sidebar_state="auto",
)
st.markdown(ui.CSS, unsafe_allow_html=True)
# the single quiet link that swaps the two pages
st.markdown(ui.top_nav("how"), unsafe_allow_html=True)

st.markdown(
    ui.hero(
        "How it works",
        "Three safety layers sit between an employee's question and the answer: "
        "an injection screen, a PII mask and an allowlisted database. Each one is "
        "live below, so you can trigger it yourself.",
    ),
    unsafe_allow_html=True,
)

st.markdown(ui.section("What each layer does"), unsafe_allow_html=True)
left, right = st.columns(2)
with left:
    st.markdown(
        ui.card(
            "1. Injection screen and PII mask",
            "The message is checked for instructions that try to override the rules, "
            "and personal data is masked, before the model sees anything.",
        ),
        unsafe_allow_html=True,
    )
    st.markdown(
        ui.card(
            "3. Blocked-attempt log",
            "Every blocked or masked event is written down, newest first, with the "
            "personal data already stripped out.",
        ),
        unsafe_allow_html=True,
    )
with right:
    st.markdown(
        ui.card(
            "2. Tool-call validation",
            "The database sits behind an MCP server with three read-only tools. A call "
            "must be on the session allowlist and match its JSON schema before it runs.",
        ),
        unsafe_allow_html=True,
    )

st.markdown(ui.section("Try the layers yourself"), unsafe_allow_html=True)
demo_panel.render()
