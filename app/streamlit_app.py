"""Compatibility entry point for Streamlit Community Cloud.

All frontend UI code lives in `frontend/streamlit_app.py` and all AI/RAG/
parsing/search/safety logic lives in `backend/`. This thin shim keeps the
existing deployed Streamlit URL (`app/streamlit_app.py`) working seamlessly.
"""

import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

runpy.run_path(str(ROOT / "frontend" / "streamlit_app.py"), run_name="__main__")
