import json
import os
import shutil
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

HAS_NODE = shutil.which("node") is not None
HAS_FFMPEG = shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None

needs_node = pytest.mark.skipif(not HAS_NODE, reason="precisa do Node.js para comparar com o site")
needs_ffmpeg = pytest.mark.skipif(not HAS_FFMPEG, reason="precisa do FFmpeg")


def run_node(code: str, env=None) -> str:
    """Roda um trecho de JavaScript com o core.js do site carregado (window.VP)."""
    prelude = ("global.window = {};\n"
               f"require({json.dumps(os.path.join(ROOT, 'docs/js/core.js'))});\n"
               "const VP = window.VP;\n")
    e = dict(os.environ)
    e.update(env or {})
    return subprocess.run(["node", "-e", prelude + code], capture_output=True, text=True, check=True, env=e).stdout


@pytest.fixture
def example_pkg():
    from visionengine.channel import package
    return package.from_dict(package.example())


@pytest.fixture
def torch():
    return pytest.importorskip("torch")
