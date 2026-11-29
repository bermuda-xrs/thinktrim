"""pytest setup: CPU tests only. Nothing here touches a GPU or the network."""
import os
import sys
import types

os.environ.setdefault("TT_ALLOW_UNSANDBOXED", "1")   # R5: tests run tiny trusted snippets without the Linux sandbox
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

try:                                                   # reasoning-gym imports pycosat, which needs a C compiler on Windows.
    import pycosat  # noqa: F401
except ImportError:                                    # Local test shim only; the instance installs the real package.
    sys.modules["pycosat"] = types.ModuleType("pycosat")
