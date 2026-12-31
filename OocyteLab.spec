# -*- mode: python ; coding: utf-8 -*-
from pathlib import Path
import torchvision
from PyInstaller.utils.hooks import collect_all, collect_submodules

datas = [
    ("frontend/dist", "frontend/dist"),
]
binaries = []
hiddenimports = [
    "uvicorn.logging",
    "uvicorn.loops",
    "uvicorn.loops.auto",
    "uvicorn.protocols",
    "uvicorn.protocols.http",
    "uvicorn.protocols.http.auto",
    "uvicorn.protocols.websockets",
    "uvicorn.protocols.websockets.auto",
    "uvicorn.lifespan",
    "uvicorn.lifespan.on",
    "multipart",
    "python_multipart",
    "openpyxl",
    "tifffile",
    "joblib",
    "fastremap",
    "fill_voids",
    "roifile",
    "numpy._core._simd",
    "numpy.linalg.lapack_lite",
    "PIL._imagingmath",
    "PIL._imagingmorph",
]

for pkg in ("webview", "clr_loader", "pythonnet", "torchvision", "cellpose", "segment_anything", "imagecodecs"):
    d, b, h = collect_all(pkg)
    datas += d
    binaries += b
    hiddenimports += h

# Explicitly bundle torchvision's stable-ABI .pyd and .dll binaries next to torchvision/extension.py
_tv_dir = Path(torchvision.__file__).resolve().parent
_seen_binaries = {
    (str(Path(src).resolve()).lower(), dest.replace("\\", "/").strip("/"))
    for src, dest in binaries
}
for _pattern in ("*.pyd", "*.dll"):
    for _bin_file in sorted(_tv_dir.glob(_pattern)):
        _key = (str(_bin_file.resolve()).lower(), "torchvision")
        if _key not in _seen_binaries:
            binaries.append((str(_bin_file), "torchvision"))
            _seen_binaries.add(_key)

for pkg in ("sklearn", "skimage", "scipy", "uvicorn"):
    hiddenimports += collect_submodules(pkg)

a = Analysis(
    ["desktop_app.py"],
    pathex=["."],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["tkinter", "matplotlib", "IPython", "jupyter", "pytest"],
    noarchive=False,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="OocyteLab",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="OocyteLab",
)
