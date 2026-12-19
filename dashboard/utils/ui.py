import streamlit as st
from pathlib import Path

CSS = """
<style>
.block-container {padding-top: 2rem; max-width: 1150px;}
[data-testid="stMetric"] {background:#F3F4F9; border-radius:10px; padding:14px 16px;}
[data-testid="stMetricLabel"] p {font-size:0.85rem; color:#5B6178;}
h1 {letter-spacing:-0.5px;}
.empty-box {border:1.5px dashed #C5C9DA; border-radius:10px; padding:18px 20px; color:#4A5068; background:#FAFAFD;}
.empty-box code {background:#ECEEF7; padding:1px 6px; border-radius:4px;}
</style>
"""

def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)

def empty_state(title: str, how_to: str):
    st.markdown(f'<div class="empty-box"><b>{title}</b><br>{how_to}</div>', unsafe_allow_html=True)

def find_images(folder: Path):
    if not folder.exists():
        return []
    exts = {".png", ".jpg", ".jpeg", ".webp"}
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in exts)

def caption_from(path: Path) -> str:
    return path.stem.replace("_", " ").replace("-", " ").strip().capitalize()

def show_images(paths, cols=2):
    grid = st.columns(cols)
    for i, p in enumerate(paths):
        with grid[i % cols]:
            st.image(str(p), caption=caption_from(p), width="stretch")

def read_text(path: Path):
    return path.read_text(encoding="utf-8") if path.exists() else None
