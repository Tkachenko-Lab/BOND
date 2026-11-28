"""Helpers for loading completed runs into the active-space builder."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from adndp.api import parse_path
from adndp.core.basis import BasisFunction, BasisPrimitive, BasisSetInfo, BasisShell
from adndp.core.density import DensityChannel, NboData
from adndp.core.enums import BackendKind, SpinMode
from adndp.core.molecule import Atom, Molecule
from adndp.core.orbitals import OrbitalChannel, OrbitalSet
from adndp.core.results import BondResult, ParsedJob


@dataclass(slots=True)
class ActiveSpaceRunData:
    """Run metadata and parsed objects needed by the active-space GUI."""

    run_dir: Path
    results_path: Path
    workflow_path: Path | None = None
    input_path: Path | None = None
    parsed_job: ParsedJob | None = None
    results: list[BondResult] = field(default_factory=list)
    workflow: dict[str, object] = field(default_factory=dict)
    results_payload: dict[str, object] = field(default_factory=dict)
    summary: dict[str, object] = field(default_factory=dict)


def _as_path(path: str | Path) -> Path:
    return Path(path).expanduser().resolve()


def _resolve_run_paths(path: str | Path) -> tuple[Path, Path | None, Path]:
    selected = _as_path(path)
    if selected.is_dir():
        run_dir = selected
        workflow_path = run_dir / 'workflow.json'
        results_path = run_dir / 'results.json'
    elif selected.is_file() and selected.name.lower() == 'workflow.json':
        workflow_path = selected
        run_dir = selected.parent
        results_path = run_dir / 'results.json'
    elif selected.is_file() and selected.name.lower() == 'results.json':
        results_path = selected
        run_dir = selected.parent
        workflow_path = run_dir / 'workflow.json'
    else:
        raise ValueError('Choose a run directory, workflow.json, or results.json file.')

    if not results_path.exists():
        raise ValueError(f'Could not find results.json in {run_dir}.')
    if workflow_path is not None and not workflow_path.exists():
        workflow_path = None
    return run_dir, workflow_path, results_path


def _bond_result_from_payload(payload: dict[str, object]) -> BondResult:
    centers_payload = payload.get('centers', []) if isinstance(payload, dict) else []
    metadata = payload.get('metadata', {}) if isinstance(payload, dict) else {}
    return BondResult(
        centers=tuple(int(center) for center in centers_payload if isinstance(center, (int, float))),
        occupancy=float(payload.get('occupancy', 0.0) or 0.0),
        spin_label=str(payload.get('spin_label', 'total') or 'total'),
        nao_coefficients=[float(value) for value in payload.get('nao_coefficients', [])],
        ao_coefficients=[float(value) for value in payload.get('ao_coefficients', [])],
        metadata=dict(metadata) if isinstance(metadata, dict) else {},
    )


def _parsed_job_from_payload(payload: dict) -> ParsedJob:
    """Restore the snapshot saved alongside the accepted bonds."""
    molecule_fields = dict(payload['molecule'])
    molecule_fields['atoms'] = [Atom(**atom) for atom in molecule_fields.get('atoms', [])]
    basis_fields = dict(payload['basis'])
    basis_fields['functions'] = [
        BasisFunction(**function) for function in basis_fields.get('functions', [])
    ]
    basis_fields['shells'] = [
        BasisShell(**{**shell, 'primitives': [BasisPrimitive(**p) for p in shell['primitives']]})
        for shell in basis_fields.get('shells', [])
    ]

    orbitals = None
    orbital_fields = payload.get('orbitals')
    if orbital_fields is not None:
        orbital_fields = dict(orbital_fields)
        orbital_fields['spin_mode'] = SpinMode(orbital_fields['spin_mode'])
        for channel in ('restricted', 'alpha', 'beta'):
            if orbital_fields.get(channel) is not None:
                orbital_fields[channel] = OrbitalChannel(**orbital_fields[channel])
        orbitals = OrbitalSet(**orbital_fields)

    nbo = None
    density_fields = payload.get('nbo')
    if density_fields is not None:
        density_fields = dict(density_fields)
        for channel in ('total_density', 'alpha_density', 'beta_density'):
            if density_fields.get(channel) is not None:
                density_fields[channel] = DensityChannel(**density_fields[channel])
        nbo = NboData(**density_fields)

    return ParsedJob(
        source_path=payload.get('source_path', ''),
        backend=BackendKind(payload['backend']),
        molecule=Molecule(**molecule_fields),
        basis=BasisSetInfo(**basis_fields),
        orbitals=orbitals,
        nbo=nbo,
        metadata=payload.get('metadata', {}),
    )


def load_active_space_run(path: str | Path) -> ActiveSpaceRunData:
    """Load a completed run from disk for the active-space GUI."""

    run_dir, workflow_path, results_path = _resolve_run_paths(path)
    workflow_payload: dict[str, object] = {}
    if workflow_path is not None:
        workflow_payload = json.loads(workflow_path.read_text(encoding='utf-8'))

    results_payload = json.loads(results_path.read_text(encoding='utf-8'))
    input_path_text = ''
    if isinstance(workflow_payload, dict):
        input_path_text = str(workflow_payload.get('input_path') or '').strip()
    if not isinstance(results_payload, dict):
        raise ValueError('results.json must contain a run object.')
    parsed_job_payload = results_payload.get('parsed_job')
    if not input_path_text and isinstance(parsed_job_payload, dict):
        input_path_text = str(parsed_job_payload.get('source_path') or '').strip()
    input_path = Path(input_path_text).expanduser() if input_path_text else None
    if isinstance(parsed_job_payload, dict) and {'backend', 'molecule', 'basis'} <= parsed_job_payload.keys():
        try:
            parsed_job = _parsed_job_from_payload(parsed_job_payload)
        except (TypeError, ValueError, KeyError) as exc:
            raise ValueError(f'Invalid calculation snapshot in results.json: {exc}') from exc
    elif input_path and input_path.is_file():
        parsed_job = parse_path(input_path)
    else:
        raise ValueError('This run has no calculation snapshot and its original output could not be found.')
    result_payloads = results_payload.get('results', []) if isinstance(results_payload, dict) else []
    if not isinstance(result_payloads, list):
        raise ValueError('results.json is missing the results list.')
    results = [_bond_result_from_payload(payload) for payload in result_payloads if isinstance(payload, dict)]
    summary = results_payload.get('summary', {}) if isinstance(results_payload, dict) else {}
    if not isinstance(summary, dict):
        summary = {}

    return ActiveSpaceRunData(
        run_dir=run_dir,
        results_path=results_path,
        workflow_path=workflow_path,
        input_path=input_path,
        parsed_job=parsed_job,
        results=results,
        workflow=workflow_payload if isinstance(workflow_payload, dict) else {},
        results_payload=results_payload if isinstance(results_payload, dict) else {},
        summary=summary,
    )
