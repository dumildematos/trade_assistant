from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from src.web_ui import render_app


def _is_streamlit_context() -> bool:
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        return get_script_run_ctx() is not None
    except Exception:
        return False


def _run_via_streamlit() -> int:
    app_path = Path(__file__).resolve()
    command = [sys.executable, "-m", "streamlit", "run", str(app_path)]
    return subprocess.call(command)


def main() -> None:
    if _is_streamlit_context():
        render_app()
    else:
        raise SystemExit(_run_via_streamlit())


if __name__ == "__main__":
    main()
