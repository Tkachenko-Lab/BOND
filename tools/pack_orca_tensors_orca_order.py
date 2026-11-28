#!/usr/bin/env python3
"""
Pack ORCA/Molden tensors and basis information into a pickle bundle.

This script is designed for the workflow:
  - projected_orbitals.molden : localized/projected orbitals in AO basis
  - test.out                  : canonical MOs printed by ORCA in AO basis
  - test.json                 : ORCA orca_2json output containing at least
                                AO overlap and MO-basis integrals

The output pickle stores raw tensors plus a few derived quantities so that
one can later build second-quantized Hamiltonians in canonical or localized
bases.

Main conventions used in the bundle
-----------------------------------
Spatial-orbital coefficients are stored column-wise:
    |phi_p> = sum_mu C_ao[mu, p] |chi_mu>

where mu labels AO basis functions and p labels spatial orbitals.

The MO-basis ERI tensor is assumed to be in chemists' notation from ORCA
MO_PQRS, i.e.
    eri[p, q, r, s] = (pq|rs)

All NumPy arrays use Python zero-based indexing.
"""

from __future__ import annotations

import argparse
import json
import pickle
import re
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / 'src'
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from adndp.exporters.molden_export import _molden_permutation
from adndp.parsers.orca_nbo import OrcaNboParser


# ----------------------------- parsing utilities -----------------------------

def parse_molden_mos(path: Path) -> Dict[str, Any]:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    try:
        start = next(i for i, line in enumerate(lines) if line.strip().lower() == "[mo]") + 1
    except StopIteration as exc:
        raise ValueError(f"Could not find [MO] section in {path}") from exc

    syms: List[str] = []
    enes: List[float] = []
    spins: List[str] = []
    occs: List[float] = []
    coeffs: List[np.ndarray] = []

    i = start
    n_ao: Optional[int] = None
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue
        if line.startswith("["):
            break
        if not line.startswith("Sym="):
            i += 1
            continue

        sym = line.split("=", 1)[1].strip()
        ene = float(lines[i + 1].split("=", 1)[1].strip())
        spin = lines[i + 2].split("=", 1)[1].strip()
        occ = float(lines[i + 3].split("=", 1)[1].strip())
        i += 4

        pairs: List[Tuple[int, float]] = []
        while i < len(lines):
            cur = lines[i].strip()
            if not cur:
                i += 1
                continue
            if cur.startswith("Sym=") or cur.startswith("["):
                break
            toks = cur.split()
            if len(toks) >= 2 and re.fullmatch(r"[+-]?\d+", toks[0]):
                idx = int(toks[0])
                val = float(toks[1])
                pairs.append((idx, val))
            i += 1

        if not pairs:
            raise ValueError(f"Found an MO header in {path}, but no coefficients after orbital '{sym}'")

        max_idx = max(idx for idx, _ in pairs)
        if n_ao is None:
            n_ao = max_idx
        elif max_idx != n_ao:
            raise ValueError(f"Inconsistent number of AO coefficients in {path}: got {max_idx}, expected {n_ao}")

        vec = np.zeros(n_ao, dtype=float)
        for idx, val in pairs:
            vec[idx - 1] = val  # Molden indices are 1-based

        syms.append(sym)
        enes.append(ene)
        spins.append(spin)
        occs.append(occ)
        coeffs.append(vec)

    if n_ao is None or not coeffs:
        raise ValueError(f"No Molden orbitals were parsed from {path}")

    C = np.column_stack(coeffs)
    return {
        "coefficients_ao": C,
        "sym_labels": syms,
        "energies": np.array(enes, dtype=float),
        "spins": spins,
        "occupancies": np.array(occs, dtype=float),
        "n_ao": int(n_ao),
        "n_orb": int(C.shape[1]),
    }


def _is_int_token(tok: str) -> bool:
    return re.fullmatch(r"[+-]?\d+", tok) is not None


def _is_float_token(tok: str) -> bool:
    try:
        float(tok)
        return True
    except ValueError:
        return False


def parse_orca_output_mos(path: Path) -> Dict[str, Any]:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    try:
        start = next(i for i, line in enumerate(lines) if "MOLECULAR ORBITALS" in line) + 1
    except StopIteration as exc:
        raise ValueError(f"Could not find 'MOLECULAR ORBITALS' section in {path}") from exc

    i = start
    while i < len(lines) and (not lines[i].strip() or set(lines[i].strip()) == {"-"}):
        i += 1

    blocks: List[Tuple[List[int], List[float], List[float], List[str], np.ndarray]] = []
    ao_labels_ref: Optional[List[str]] = None

    while i < len(lines):
        while i < len(lines):
            stripped = lines[i].strip()
            toks = stripped.split()
            if toks and all(_is_int_token(tok) for tok in toks):
                break
            i += 1
        if i >= len(lines):
            break

        idx_line = lines[i].split()
        orb_idx = [int(tok) for tok in idx_line]
        i += 1
        if i + 2 >= len(lines):
            raise ValueError(f"Unexpected end of file while reading MO block in {path}")

        energies = [float(tok) for tok in lines[i].split()]
        i += 1
        occs = [float(tok) for tok in lines[i].split()]
        i += 1
        i += 1  # separator

        ncols = len(orb_idx)
        ao_labels: List[str] = []
        coeff_rows: List[List[float]] = []

        while i < len(lines):
            stripped = lines[i].strip()
            if not stripped:
                i += 1
                continue
            toks = lines[i].split()
            if toks and all(_is_int_token(tok) for tok in toks):
                break
            if len(toks) < ncols + 1 or not all(_is_float_token(tok) for tok in toks[-ncols:]):
                if coeff_rows:
                    break
                i += 1
                continue

            label = " ".join(toks[:-ncols])
            vals = [float(tok) for tok in toks[-ncols:]]
            ao_labels.append(label)
            coeff_rows.append(vals)
            i += 1

        if not coeff_rows:
            break

        coeff_block = np.array(coeff_rows, dtype=float)
        blocks.append((orb_idx, energies, occs, ao_labels, coeff_block))

        if ao_labels_ref is None:
            ao_labels_ref = ao_labels
        elif ao_labels != ao_labels_ref:
            raise ValueError("AO labels differ between MO blocks in ORCA output; cannot assemble coefficient matrix robustly.")

    if not blocks or ao_labels_ref is None:
        raise ValueError(f"No MO coefficient blocks were parsed from {path}")

    n_ao = len(ao_labels_ref)
    n_mo = max(max(idx) for idx, _, _, _, _ in blocks) + 1
    C = np.zeros((n_ao, n_mo), dtype=float)
    eps = np.zeros(n_mo, dtype=float)
    occ = np.zeros(n_mo, dtype=float)

    for orb_idx, energies, occs, _, coeff_block in blocks:
        if len(energies) != len(orb_idx) or len(occs) != len(orb_idx):
            raise ValueError("Malformed MO block: number of orbital indices, energies, and occupations differ.")
        for j, p in enumerate(orb_idx):
            C[:, p] = coeff_block[:, j]
            eps[p] = energies[j]
            occ[p] = occs[j]

    version = None
    for line in lines[:200]:
        m = re.search(r"Program Version\s+([^\s]+)", line)
        if m:
            version = m.group(1)
            break

    return {
        "coefficients_ao": C,
        "ao_labels": ao_labels_ref,
        "orbital_energies": eps,
        "occupancies": occ,
        "n_ao": int(n_ao),
        "n_mo": int(n_mo),
        "orca_version": version,
    }


def reorder_projected_molden_to_orca_ao_order(coefficients_ao: np.ndarray, out_path: Path) -> Tuple[np.ndarray, List[int], List[int]]:
    parsed_job = OrcaNboParser.parse(out_path)
    permutation = _molden_permutation(parsed_job.basis)
    if len(permutation) != coefficients_ao.shape[0]:
        raise ValueError(
            f"Molden permutation size mismatch for {out_path}: expected {coefficients_ao.shape[0]} AO coefficients, got {len(permutation)}"
        )
    inverse_permutation = np.argsort(np.asarray(permutation, dtype=int))
    reordered = coefficients_ao[inverse_permutation, :]
    return reordered, list(permutation), inverse_permutation.tolist()


# ----------------------------- JSON tensor logic -----------------------------

def _normalize_key(key: Any) -> str:
    return str(key).strip().lower().replace("_", "").replace("-", "").replace(" ", "")


def _is_scalar_number(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _looks_numeric_tree(x: Any) -> bool:
    if _is_scalar_number(x):
        return True
    if isinstance(x, list):
        return all(_looks_numeric_tree(v) for v in x)
    return False


def walk_json_nodes(obj: Any, path: Tuple[str, ...] = ()) -> Iterable[Tuple[Tuple[str, ...], Any]]:
    if isinstance(obj, dict):
        for key, val in obj.items():
            new_path = path + (str(key),)
            yield new_path, val
            yield from walk_json_nodes(val, new_path)
    elif isinstance(obj, list):
        if _looks_numeric_tree(obj):
            yield path, obj
        else:
            for idx, val in enumerate(obj):
                yield from walk_json_nodes(val, path + (str(idx),))


def _to_ndarray(val: Any) -> Optional[np.ndarray]:
    try:
        arr = np.asarray(val, dtype=float)
    except Exception:
        return None
    if arr.dtype == object:
        return None
    return arr


def _reshape_candidate(arr: np.ndarray, rank: int, dim: int) -> Optional[np.ndarray]:
    if arr is None:
        return None
    if arr.ndim == rank and all(s == dim for s in arr.shape):
        return arr
    if arr.ndim == 1 and arr.size == dim ** rank:
        return arr.reshape((dim,) * rank)
    if rank == 2 and arr.ndim == 1 and arr.size == dim * dim:
        return arr.reshape(dim, dim)
    if rank == 4:
        if arr.ndim == 2 and arr.shape == (dim * dim, dim * dim):
            return arr.reshape(dim, dim, dim, dim)
        if arr.ndim == 2 and arr.size == dim ** 4:
            return arr.reshape(dim, dim, dim, dim)
    return None


def _score_path(path: Tuple[str, ...], key_hints: Sequence[str]) -> int:
    norm_parts = [_normalize_key(p) for p in path]
    joined = "/".join(norm_parts)
    score = 0
    for hint in key_hints:
        nh = _normalize_key(hint)
        if norm_parts and norm_parts[-1] == nh:
            score += 100
        if nh in norm_parts:
            score += 30
        if nh in joined:
            score += 10
    return score


def find_tensor_in_json(
    data: Any,
    key_hints: Sequence[str],
    rank: int,
    dims_to_try: Sequence[int],
) -> Tuple[np.ndarray, str]:
    candidates: List[Tuple[int, Tuple[str, ...], np.ndarray]] = []
    for path, val in walk_json_nodes(data):
        arr = _to_ndarray(val)
        if arr is None:
            continue
        for dim in dims_to_try:
            reshaped = _reshape_candidate(arr, rank=rank, dim=dim)
            if reshaped is not None:
                score = _score_path(path, key_hints)
                if score > 0:
                    candidates.append((score, path, reshaped))
                break

    if not candidates:
        raise KeyError(
            f"Could not auto-detect a rank-{rank} tensor for hints {list(key_hints)}. "
            f"Inspect the JSON structure and add a more specific extractor if needed."
        )

    candidates.sort(key=lambda x: (-x[0], len(x[1])))
    best_score, best_path, best_arr = candidates[0]
    if best_score <= 0:
        raise KeyError(f"Found numeric arrays, but none matched the requested hints {list(key_hints)}")
    return best_arr, "/".join(best_path)


# ---------------------------- ERI symmetry helpers ---------------------------

def eri_symmetry_orbit(p: int, q: int, r: int, s: int) -> Set[Tuple[int, int, int, int]]:
    orbit: Set[Tuple[int, int, int, int]] = set()
    for a, b in ((p, q), (q, p)):
        for c, d in ((r, s), (s, r)):
            orbit.add((a, b, c, d))
            orbit.add((c, d, a, b))
    return orbit


def assign_eri_by_symmetry(eri: np.ndarray, p: int, q: int, r: int, s: int, value: float) -> None:
    for a, b, c, d in eri_symmetry_orbit(p, q, r, s):
        eri[a, b, c, d] = value


def symmetrize_dense_eri_fill_zeros(eri: np.ndarray, zero_tol: float = 1e-14) -> np.ndarray:
    if eri.ndim != 4 or not (eri.shape[0] == eri.shape[1] == eri.shape[2] == eri.shape[3]):
        raise ValueError("ERI tensor must be rank-4 with equal dimensions.")

    n = eri.shape[0]
    out = np.array(eri, dtype=float, copy=True)
    visited: Set[Tuple[int, int, int, int]] = set()

    for p in range(n):
        for q in range(n):
            for r in range(n):
                for s in range(n):
                    key = (p, q, r, s)
                    if key in visited:
                        continue
                    orbit = eri_symmetry_orbit(p, q, r, s)
                    vals = [out[a, b, c, d] for a, b, c, d in orbit]
                    nonzero = [v for v in vals if abs(v) > zero_tol]
                    if nonzero:
                        value = float(sum(nonzero) / len(nonzero))
                    else:
                        value = 0.0
                    for idx in orbit:
                        visited.add(idx)
                        out[idx] = value
    return out


def pair_list_symmetric(n_orb: int) -> List[Tuple[int, int]]:
    return [(p, q) for p in range(n_orb) for q in range(p, n_orb)]


def reconstruct_eri_from_pair_matrix(pair_mat: np.ndarray, n_mo: int) -> np.ndarray:
    pairs = pair_list_symmetric(n_mo)
    n_pair = len(pairs)
    if pair_mat.shape != (n_pair, n_pair):
        raise ValueError(f"Expected pair matrix shape {(n_pair, n_pair)}, got {pair_mat.shape}")

    eri = np.zeros((n_mo, n_mo, n_mo, n_mo), dtype=float)
    for I, (p, q) in enumerate(pairs):
        for J, (r, s) in enumerate(pairs):
            val = float(pair_mat[I, J])
            assign_eri_by_symmetry(eri, p, q, r, s, val)
    return eri


def unpack_symmetric_pair_matrix(tri_vec: np.ndarray, n_pair: int) -> np.ndarray:
    mat = np.zeros((n_pair, n_pair), dtype=float)
    idx = 0
    for i in range(n_pair):
        for j in range(i + 1):
            val = float(tri_vec[idx])
            mat[i, j] = val
            mat[j, i] = val
            idx += 1
    return mat


def _detect_index_base(entries: Sequence[Tuple[int, int, int, int, float]], n_mo: int) -> int:
    if not entries:
        return 0
    mins = min(min(p, q, r, s) for p, q, r, s, _ in entries)
    maxs = max(max(p, q, r, s) for p, q, r, s, _ in entries)
    if mins >= 1 and maxs <= n_mo:
        return 1
    if mins >= 0 and maxs < n_mo:
        return 0
    raise ValueError(
        f"Could not determine whether sparse ERI indices are 0-based or 1-based: min={mins}, max={maxs}, n_mo={n_mo}"
    )


def reconstruct_eri_from_sparse_entries(entries: Sequence[Tuple[int, int, int, int, float]], n_mo: int) -> np.ndarray:
    base = _detect_index_base(entries, n_mo)
    eri = np.zeros((n_mo, n_mo, n_mo, n_mo), dtype=float)
    for p, q, r, s, value in entries:
        p -= base
        q -= base
        r -= base
        s -= base
        assign_eri_by_symmetry(eri, p, q, r, s, float(value))
    return eri


def _parse_quadruple_key(key: str) -> Optional[Tuple[int, int, int, int]]:
    nums = re.findall(r"[+-]?\d+", key)
    if len(nums) != 4:
        return None
    return tuple(int(x) for x in nums)  # type: ignore[return-value]


def _extract_sparse_entries_from_list(val: Any) -> Optional[List[Tuple[int, int, int, int, float]]]:
    if not isinstance(val, list) or not val:
        return None

    # Case 1: list of 5-tuples/lists [p, q, r, s, value]
    if all(isinstance(x, (list, tuple)) for x in val):
        entries: List[Tuple[int, int, int, int, float]] = []
        for row in val:
            if len(row) < 5:
                return None
            try:
                p, q, r, s = (int(row[0]), int(row[1]), int(row[2]), int(row[3]))
                v = float(row[4])
            except Exception:
                return None
            entries.append((p, q, r, s, v))
        return entries

    # Case 2: list of dicts with keys like p,q,r,s,value
    if all(isinstance(x, dict) for x in val):
        entries = []
        for row in val:
            norm = {_normalize_key(k): v for k, v in row.items()}
            value_key = None
            for cand in ("value", "val", "integral", "eri"):
                if cand in norm:
                    value_key = cand
                    break
            if value_key is None:
                return None
            needed = []
            for cand in ("p", "q", "r", "s"):
                if cand not in norm:
                    return None
                needed.append(int(norm[cand]))
            entries.append((needed[0], needed[1], needed[2], needed[3], float(norm[value_key])))
        return entries

    return None


def _extract_sparse_entries_from_dict(val: Any) -> Optional[List[Tuple[int, int, int, int, float]]]:
    if not isinstance(val, dict) or not val:
        return None
    entries: List[Tuple[int, int, int, int, float]] = []
    for k, v in val.items():
        quad = _parse_quadruple_key(str(k))
        if quad is None or not _is_scalar_number(v):
            return None
        entries.append((quad[0], quad[1], quad[2], quad[3], float(v)))
    return entries


def find_eri_sparse_entries_in_json(data: Any, key_hints: Sequence[str]) -> Tuple[List[Tuple[int, int, int, int, float]], str]:
    candidates: List[Tuple[int, Tuple[str, ...], List[Tuple[int, int, int, int, float]]]] = []
    for path, val in walk_json_nodes(data):
        entries = _extract_sparse_entries_from_list(val)
        if entries is None:
            entries = _extract_sparse_entries_from_dict(val)
        if entries is None:
            continue
        score = _score_path(path, key_hints)
        if score > 0:
            candidates.append((score, path, entries))

    if not candidates:
        raise KeyError("Could not auto-detect sparse ERI entries in JSON.")
    candidates.sort(key=lambda x: (-x[0], len(x[1])))
    _, path, entries = candidates[0]
    return entries, "/".join(path)


def find_eri_pair_matrix_in_json(data: Any, key_hints: Sequence[str], n_mo: int) -> Tuple[np.ndarray, str, str]:
    n_pair = n_mo * (n_mo + 1) // 2
    tri_size = n_pair * (n_pair + 1) // 2
    candidates: List[Tuple[int, Tuple[str, ...], np.ndarray, str]] = []

    for path, val in walk_json_nodes(data):
        arr = _to_ndarray(val)
        if arr is None:
            continue

        form = None
        mat = None
        if arr.ndim == 2 and arr.shape == (n_pair, n_pair):
            form = "pair_matrix_symmetric_pairs"
            mat = arr
        elif arr.ndim == 1 and arr.size == n_pair * n_pair:
            form = "flattened_pair_matrix_symmetric_pairs"
            mat = arr.reshape(n_pair, n_pair)
        elif arr.ndim == 1 and arr.size == tri_size:
            form = "packed_lower_triangle_of_pair_matrix_symmetric_pairs"
            mat = unpack_symmetric_pair_matrix(arr, n_pair)

        if mat is None or form is None:
            continue

        score = _score_path(path, key_hints)
        if score > 0:
            candidates.append((score, path, mat, form))

    if not candidates:
        raise KeyError("Could not auto-detect pair-compressed ERI data in JSON.")
    candidates.sort(key=lambda x: (-x[0], len(x[1])))
    _, path, mat, form = candidates[0]
    return mat, "/".join(path), form


def extract_eri_tensor(data: Any, n_mo: int) -> Tuple[np.ndarray, str, str]:
    hints = ["MO_PQRS", "PQRS", "2elIntegrals", "ERI"]

    try:
        eri, path = find_tensor_in_json(data, key_hints=hints, rank=4, dims_to_try=[n_mo])
        eri = symmetrize_dense_eri_fill_zeros(eri)
        return eri, path, "dense_rank4_completed_by_8fold_symmetry"
    except KeyError:
        pass

    try:
        pair_mat, path, form = find_eri_pair_matrix_in_json(data, key_hints=hints, n_mo=n_mo)
        eri = reconstruct_eri_from_pair_matrix(pair_mat, n_mo=n_mo)
        return eri, path, f"reconstructed_from_{form}_using_8fold_symmetry"
    except KeyError:
        pass

    entries, path = find_eri_sparse_entries_in_json(data, key_hints=hints)
    eri = reconstruct_eri_from_sparse_entries(entries, n_mo=n_mo)
    return eri, path, "reconstructed_from_sparse_entries_using_8fold_symmetry"


# --------------------------- linear algebra helpers --------------------------

def canonical_to_projected(C_can: np.ndarray, C_proj: np.ndarray, S_ao: np.ndarray) -> np.ndarray:
    return C_can.T @ S_ao @ C_proj


def transform_1e(h: np.ndarray, U: np.ndarray) -> np.ndarray:
    return U.T @ h @ U


def transform_2e(eri: np.ndarray, U: np.ndarray) -> np.ndarray:
    return np.einsum("pi,qj,rk,sl,pqrs->ijkl", U, U, U, U, eri, optimize=True)


# --------------------------------- main pack --------------------------------

def build_bundle(
    molden_path: Path,
    out_path: Path,
    json_path: Path,
    projected_eri_max_norb: int = 24,
) -> Dict[str, Any]:
    molden = parse_molden_mos(molden_path)
    out = parse_orca_output_mos(out_path)

    C_proj_molden = molden["coefficients_ao"]
    C_proj, molden_permutation, inverse_molden_permutation = reorder_projected_molden_to_orca_ao_order(C_proj_molden, out_path)
    C_can = out["coefficients_ao"]

    if C_proj.shape[0] != C_can.shape[0]:
        raise ValueError(
            f"AO dimension mismatch between Molden and ORCA output: "
            f"{C_proj.shape[0]} vs {C_can.shape[0]}."
        )

    with json_path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)

    n_ao = C_can.shape[0]
    n_mo = C_can.shape[1]
    n_proj = C_proj.shape[1]

    S_ao, S_path = find_tensor_in_json(
        data,
        key_hints=["S", "S-Matrix", "Overlap", "OverlapMatrix"],
        rank=2,
        dims_to_try=[n_ao],
    )

    try:
        h_candidate, h_path = find_tensor_in_json(
            data,
            key_hints=["HMO", "H-Matrix", "H", "OneElectron", "1elIntegrals"],
            rank=2,
            dims_to_try=[n_mo, n_ao],
        )
    except KeyError as exc:
        raise KeyError(
            "Could not auto-detect the one-electron matrix. If your JSON contains both AO and MO one-electron matrices, "
            "please ensure the MO-basis one (typically HMO) is present."
        ) from exc

    eri_can, eri_path, eri_source = extract_eri_tensor(data, n_mo=n_mo)

    h1_ao = None
    if h_candidate.shape == (n_mo, n_mo):
        h1_can = h_candidate
        h1_basis = "canonical_mo"
    elif h_candidate.shape == (n_ao, n_ao):
        h1_ao = h_candidate
        h1_can = C_can.T @ h1_ao @ C_can
        h1_basis = "ao_transformed_to_canonical_mo"
    else:
        raise ValueError(f"Detected one-electron matrix has unsupported shape {h_candidate.shape}")

    S_can = C_can.T @ S_ao @ C_can
    S_proj = C_proj.T @ S_ao @ C_proj

    U_can_to_proj = canonical_to_projected(C_can, C_proj, S_ao)
    C_proj_reconstructed = C_can @ U_can_to_proj

    can_orth_dev = float(np.max(np.abs(S_can - np.eye(S_can.shape[0]))))
    proj_orth_dev = float(np.max(np.abs(S_proj - np.eye(S_proj.shape[0]))))
    recon_dev = float(np.max(np.abs(C_proj_reconstructed - C_proj)))

    h1_proj = transform_1e(h1_can, U_can_to_proj)

    eri_proj = None
    eri_proj_status = "skipped"
    if n_proj <= projected_eri_max_norb:
        eri_proj = transform_2e(eri_can, U_can_to_proj)
        eri_proj_status = "computed"
    else:
        eri_proj_status = f"skipped (n_proj={n_proj} > projected_eri_max_norb={projected_eri_max_norb})"

    bundle: Dict[str, Any] = {
        "metadata": {
            "files": {
                "molden": str(molden_path),
                "orca_output": str(out_path),
                "orca_json": str(json_path),
            },
            "orca_version_from_output": out.get("orca_version"),
            "json_detected_paths": {
                "S_ao": S_path,
                "h1": h_path,
                "eri_mo_pqrs": eri_path,
            },
            "conventions": {
                "array_indexing": "All NumPy arrays use 0-based Python indexing.",
                "orbital_coefficients": "C_ao[mu, p] is the coefficient of AO mu in spatial orbital p.",
                "eri": "eri[p, q, r, s] is the chemists' notation tensor (pq|rs). Missing symmetry-related entries, if present in the JSON representation, are completed using 8-fold ERI symmetry.",
                "spin": "All stored orbitals and integrals are spatial-orbital quantities. Spin-orbital expansion is left to downstream code.",
                "projected_ao_order": "Projected orbitals are reordered from Molden AO ordering back into ORCA AO ordering before S/h/ERI transformations.",
            },
            "checks": {
                "canonical_orthonormality_max_abs_dev": can_orth_dev,
                "projected_orthonormality_max_abs_dev": proj_orth_dev,
                "projected_reconstruction_max_abs_dev": recon_dev,
            },
            "projected_ordering": {
                "source": "molden",
                "stored_C_ao_order": "orca_native",
                "molden_permutation": molden_permutation,
                "inverse_molden_permutation": inverse_molden_permutation,
            },
            "eri_source": eri_source,
        },
        "ao": {
            "n_ao": int(n_ao),
            "ao_labels_from_orca_output": out["ao_labels"],
            "S": S_ao,
            "h1": h1_ao,
        },
        "canonical_mo": {
            "n_orb": int(n_mo),
            "C_ao": C_can,
            "orbital_energies": out["orbital_energies"],
            "occupancies": out["occupancies"],
            "S": S_can,
            "h1": h1_can,
            "h1_source": h1_basis,
            "eri": eri_can,
        },
        "projected_orbitals": {
            "n_orb": int(n_proj),
            "C_ao": C_proj,
            "C_ao_molden_order": C_proj_molden,
            "sym_labels": molden["sym_labels"],
            "energies": molden["energies"],
            "spins": molden["spins"],
            "occupancies": molden["occupancies"],
            "S": S_proj,
        },
        "basis_transforms": {
            "U_can_to_proj": U_can_to_proj,
            "C_proj_reconstructed_from_canonical": C_proj_reconstructed,
        },
        "derived_integrals": {
            "projected_h1_from_canonical": h1_proj,
            "projected_eri_from_canonical": eri_proj,
            "projected_eri_status": eri_proj_status,
        },
    }
    return bundle


def main() -> None:
    parser = argparse.ArgumentParser(description="Pack ORCA/Molden tensors and basis maps into a pickle file.")
    parser.add_argument("--molden", default="projected_orbitals.molden", type=Path, help="Molden file with localized/projected orbitals")
    parser.add_argument("--out", dest="out_path", default="test.out", type=Path, help="ORCA output file with canonical MOs printed")
    parser.add_argument("--json", dest="json_path", default="test.json", type=Path, help="ORCA JSON file from orca_2json")
    parser.add_argument("--output", default="packed_tensors.pkl", type=Path, help="Output pickle filename")
    parser.add_argument(
        "--projected-eri-max-norb",
        default=24,
        type=int,
        help="Only transform ERIs into the projected basis when n_proj <= this threshold",
    )
    args = parser.parse_args()

    bundle = build_bundle(
        molden_path=args.molden,
        out_path=args.out_path,
        json_path=args.json_path,
        projected_eri_max_norb=args.projected_eri_max_norb,
    )

    with args.output.open("wb") as fh:
        pickle.dump(bundle, fh, protocol=pickle.HIGHEST_PROTOCOL)

    print(f"Wrote bundle to {args.output}")
    print(f"  n_ao   = {bundle['ao']['n_ao']}")
    print(f"  n_mo   = {bundle['canonical_mo']['n_orb']}")
    print(f"  n_proj = {bundle['projected_orbitals']['n_orb']}")
    print(f"  ERI source/status: {bundle['metadata']['eri_source']}")
    print(f"  projected ERI status: {bundle['derived_integrals']['projected_eri_status']}")
    print("  projected AO ordering: ORCA-native (reordered from Molden export order)")


if __name__ == "__main__":
    main()
