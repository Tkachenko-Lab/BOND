# Installation Guide

This guide installs the package and creates the `adndp`, `adndp-gui`, and
`active-space-gui` commands.

## Recommended Conda Installation

Use one dedicated environment for the package and PySide6. Mixing `pip` from
one Python with a GUI command from another Python is the most common source of
installation problems.

```powershell
conda create -n bond python=3.12 -y
conda activate bond
python --version
python -m pip --version
```

Clone or download the repository, enter its root directory (the one
containing `pyproject.toml`), and install it:

```powershell
cd D:\path\to\BOND
python -m pip install --upgrade pip
python -m pip install -e ".[gui]"
```

For development and tests:

```powershell
python -m pip install -e ".[dev]"
```

## Launching the Applications

```powershell
adndp-gui
active-space-gui
```

Optional startup files can be supplied directly:

```powershell
adndp-gui D:\calculations\molecule.out
active-space-gui D:\analysis\workflow.json
```

The correct command is `active-space-gui` (without an extra `c`).

## Verify the Entry Points

On Windows:

```powershell
where.exe adndp
where.exe adndp-gui
where.exe active-space-gui
python -c "import adndp; print(adndp.__version__)"
```

All paths printed by `where.exe` should belong to the currently activated
Conda environment.

## Installing PySide6 With Conda

If the pip PySide6 wheel reports a Qt DLL error, reinstall Qt in the same Conda
environment:

```powershell
conda activate bond
python -m pip uninstall -y PySide6 PySide6-Addons PySide6-Essentials shiboken6
conda install -c conda-forge pyside6
python -m pip install -e ".[gui]"
```

Do not install PySide6 into `base` and the package into another environment.

## Running the GUI Under WSL

PySide6 requires Linux graphics libraries that cannot be installed through
`pip`. On Ubuntu under WSL, install the Qt EGL and XCB runtime libraries:

```bash
sudo apt-get update
sudo apt-get install -y libegl1 libgl1 libxkbcommon-x11-0 libxcb-cursor0 \
  libxcb-icccm4 libxcb-keysyms1 libxcb-render-util0 libxcb-xinerama0 \
  libgl1-mesa-dri libglu1-mesa mesa-utils
```

If Qt reports that it cannot create `wl_display`, try the WSLg X11 fallback:

```bash
unset QT_QPA_PLATFORM
QT_QPA_PLATFORM=xcb adndp-gui
```

If the window opens but the molecule viewer reports errors while drawing
`GLMeshItem` or `GLLinePlotItem`, test the Mesa renderer with `glxinfo -B` and
launch once with software OpenGL:

```bash
glxinfo -B
LIBGL_ALWAYS_SOFTWARE=1 QT_OPENGL=software QT_QPA_PLATFORM=xcb \
  QT_XCB_GL_INTEGRATION=xcb_glx PYOPENGL_PLATFORM=glx adndp-gui
```

Software rendering is slower but is adequate for ordinary molecular and
orbital inspection. Remove `LIBGL_ALWAYS_SOFTWARE=1` when WSLg hardware
acceleration works correctly.

If the application still cannot connect to a display, update and restart WSL
from Windows PowerShell, not from the Linux shell:

```powershell
wsl --update
wsl --shutdown
```

Open a new WSL terminal and check that WSLg is available:

```bash
echo "$DISPLAY"
echo "$WAYLAND_DISPLAY"
ls /mnt/wslg
```

Current Windows 11 WSL2 installations normally provide WSLg automatically.
If `/mnt/wslg` is absent, use BOND from a native Windows Conda environment or
configure a separate X server. `QT_QPA_PLATFORM=offscreen` is suitable for
automated tests only; it does not create a visible GUI.

## Get the source

```console
git clone https://github.com/Tkachenko-Lab/BOND.git
cd BOND
python -m pip install ".[gui]"
```

Use `pip install -e ".[dev]"` if you plan to edit the source.

## Running Tests

```powershell
conda activate bond
cd D:\path\to\BOND
python -m pip install -e ".[dev]"
$env:QT_QPA_PLATFORM = "offscreen"
python -m pytest -q
```

## Building a Distribution

Build the wheel and source distribution from the repository root:

```powershell
python -m pip install build twine
python -m build
python -m twine check dist\*
```
