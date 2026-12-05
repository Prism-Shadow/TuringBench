"""Run the bundled XLSX formatter without changing its installation.

Windows lacks POSIX fchmod. The new workbook is owned by this process; skip only
that POSIX mode-copy operation, retaining the tool's XML and atomic-save logic.
"""
import os
from pathlib import Path
import runpy
import sys

formatter=Path(sys.argv[1]).resolve()
sys.argv=[str(formatter),*sys.argv[2:]]
sys.path.insert(0,str(formatter.parent))
if os.name=='nt' and not hasattr(os,'fchmod'):
    os.fchmod=lambda descriptor,mode: None
runpy.run_path(str(formatter),run_name='__main__')
