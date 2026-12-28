"""Cloud entry point. Restore an administrator-approved bundle before loading models."""

from pathlib import Path
import os
import sys

import streamlit as st

project = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(project), str(project / "src")]
os.environ["FINTECH_RUNTIME"] = "hosted"
from support.bundle import restore
from runtime_paths import ROOT


@st.cache_resource(show_spinner="Verifying the knowledge base…")
def provision():
    restore(st.secrets["artifacts"]["url"], st.secrets["artifacts"]["sha256"], ROOT)
    from support import service

    service.check_files()
    service.engine()
    return True


try:
    provision()
except Exception:
    st.error(
        "The knowledge base is unavailable. Please ask the administrator to check the deployment artifacts."
    )
    st.stop()

from app import main

main()
