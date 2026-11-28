# Contributing

Changes to orbital construction or file formats should include a numerical check against a reference calculation.

## Development Setup

```powershell
conda activate bond
python -m pip install -e ".[dev]"
$env:QT_QPA_PLATFORM = "offscreen"
python -m pytest -q
```

## Change Rules

- Do not commit calculation directories, structures, or generated orbital files.
- Add compact, anonymized fixtures under `tests/data/` only when a synthetic
  fixture cannot reproduce a parser regression.
- Document basis conventions, spin conventions, matrix orientation, and
  depletion order when modifying scientific code.
- Add a regression test before changing LD, FC, LDFC, core-cut, direct-search,
  projection, orthogonalization, or export behavior.
- Avoid comments that merely restate code. Comments should explain scientific
  assumptions, non-obvious matrix dimensions, or compatibility constraints.

## Pull Request Checklist

- `python -m pytest -q` passes.
- New behavior has focused tests.
- Parser changes have restricted and unrestricted coverage where applicable.
- Density traces and orbital dimensions are checked.
- GUI changes work with `QT_QPA_PLATFORM=offscreen` tests.
- User-facing behavior is reflected in `README.md` or `INSTALL.md`.
- Scientific changes are reflected in `docs/scientific_review_checklist.md`.
