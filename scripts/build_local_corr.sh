#!/usr/bin/env bash
set -euo pipefail

pip install --upgrade --no-deps ninja fused-local-corr
python - <<'PYEOF'
import glob, importlib.util, os, shutil, sysconfig
from torch.utils.cpp_extension import load

spec = importlib.util.find_spec("local_corr")
if spec is None or not spec.origin:
    raise RuntimeError("local_corr package not found after pip install")

pkg_dir = os.path.dirname(spec.origin)
csrc_dir = os.path.join(pkg_dir, "csrc")
sources = sorted(set(
    glob.glob(os.path.join(csrc_dir, "**", "*.cpp"), recursive=True)
    + glob.glob(os.path.join(csrc_dir, "**", "*.cu"), recursive=True)
))
ext = load(name="_C", sources=sources, extra_include_paths=[csrc_dir])
ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
shutil.copy2(ext.__file__, os.path.join(pkg_dir, f"_C{ext_suffix}"))
PYEOF
python -c "import local_corr; print('local_corr ready:', local_corr.__file__)"
