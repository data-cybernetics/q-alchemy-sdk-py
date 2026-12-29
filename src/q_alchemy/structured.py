"""Portable targets for initialization, Quantum I/O and Feasibility.

Construction snapshots numeric input. Basis generation, operator actions and
projected solves run on the worker. No optional framework is imported here.
"""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
import json
from math import comb, isfinite
import re

import numpy as np
from scipy import sparse


def _int(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _real(value, name):
    if (isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating))
            or not isfinite(float(value))):
        raise ValueError(f"{name} must be a finite real number")
    return float(value)


def _pair(value):
    if isinstance(value, (tuple, list)) and len(value) == 2:
        return [_real(x, "coefficient") for x in value]
    if isinstance(value, (bool, np.bool_, str, tuple, list)) or not np.isscalar(value):
        raise ValueError("Expected a numeric coefficient")
    c = complex(value)
    return [_real(c.real, "coefficient"), _real(c.imag, "coefficient")]


def _width(value):
    n = _int(value, "num_qubits", 1)
    if n > 4096:
        raise ValueError("Structured register width exceeds 4096")
    return n


def _mask(value, width):
    if isinstance(value, str):
        if len(value) != width or set(value) - {"0", "1"}:
            raise ValueError("Expected a binary label matching the register width")
        value = int(value or "0", 2)
    value = _int(value, "basis index")
    if value.bit_length() > width:
        raise ValueError("Basis index outside register")
    return str(value)  # Keep all bits across JSON clients.


def _sites(values, n):
    sites = [_int(q, "site") for q in values]
    if len(set(sites)) != len(sites) or any(q >= n for q in sites):
        raise ValueError("Sites must be distinct and in range")
    return sites


@dataclass(frozen=True)
class _Space:
    num_qubits: int
    dimension: int
    spec: dict


class ExplicitSubspace(_Space):
    """One computational label per coefficient in the order supplied."""

    def __init__(self, num_qubits, indices):
        n = _width(num_qubits)
        labels = [_mask(i, n) for i in indices]
        if not labels or len(set(labels)) != len(labels):
            raise ValueError("Expected nonempty, unique basis indices")
        super().__init__(n, len(labels), dict(kind="explicit", indices=labels))


class ParticleNumberSubspace(_Space):
    """Fixed Hamming weight in ascending computational order."""

    def __init__(self, num_qubits, num_particles):
        n = _width(num_qubits)
        k = _int(num_particles, "num_particles")
        if k > n:
            raise ValueError("Particle count exceeds width")
        super().__init__(n, comb(n, k), dict(kind="particles", count=k))


class ExcitationSubspace(_Space):
    """Free active sites and a Hamming radius around the bath reference."""

    def __init__(self, num_qubits, max_excitations, reference, *, active_qubits=(), bath_qubits=None):
        n = _width(num_qubits)
        active = _sites(active_qubits, n)
        bath = (sorted(set(range(n)) - set(active)) if bath_qubits is None
                else _sites(bath_qubits, n))
        if set(active) & set(bath) or len(active) + len(bath) != n:
            raise ValueError("Active and bath sites must partition the register")
        r = min(len(bath), _int(max_excitations, "max_excitations"))
        dim = (1 << len(active)) * sum(comb(len(bath), i) for i in range(r + 1))
        super().__init__(n, dim, dict(kind="excitations", radius=r, active=active, bath=bath,
                                      reference=_mask(reference, len(bath))))


@dataclass(frozen=True)
class StructuredState:
    """A versioned recipe for initialization and experiment targets."""

    num_qubits: int
    _recipe: dict

    def __post_init__(self):
        _width(self.num_qubits)
        node = self._recipe
        for depth in range(8):
            if not isinstance(node, dict):
                raise ValueError("Invalid structured recipe")
            kind = node.get("kind")
            if kind not in ("basis", "subspace", "determinants", "spins", "pauli",
                            "fermionic", "ground", "evolved", "convert"):
                raise ValueError("Unknown structured state kind")
            if ("reference" in node) != (kind in ("pauli", "fermionic", "evolved", "convert")):
                raise ValueError("Invalid structured state reference")
            if depth and kind == "convert":
                raise ValueError("Apply with_conversion once to the final state")
            if "reference" not in node:
                return
            node = node["reference"]
        raise ValueError("Structured state recipes support up to eight levels")

    @property
    def representation(self):
        return "structured"

    @staticmethod
    def from_dict(data):
        """Restore a v1 recipe without evaluating it or expanding its basis."""
        if (set(data) != {"representation", "version", "recipe", "num_qubits"}
                or data["representation"] != "structured"
                or type(data["version"]) is not int or data["version"] != 1):
            raise ValueError("Expected a version 1 structured state")
        n = _width(data["num_qubits"])
        recipe = data["recipe"]
        # Check nesting before descending, then use the public constructors
        # to enforce the same checks as a new experiment, without a solve.
        StructuredState(n, recipe)
        try:
            target = _restore(n, recipe)
        except (KeyError, TypeError, IndexError, AttributeError, OverflowError) as exc:
            raise ValueError("Malformed structured target") from exc
        if target._recipe != recipe:
            raise ValueError("Unexpected fields or noncanonical structured target")
        return target

    def to_dict(self):
        return dict(representation=self.representation, version=1, num_qubits=self.num_qubits,
                    recipe=deepcopy(self._recipe))

    def with_conversion(self, *, normalize=False, amplitude_tolerance=0.0, max_nnz=None):
        """Apply a final cutoff and optional normalization after accumulation."""
        tol = _real(amplitude_tolerance, "amplitude_tolerance")
        if tol < 0 or not isinstance(normalize, bool):
            raise ValueError("Expected a nonnegative cutoff and boolean normalize")
        limit = None if max_nnz is None else _int(max_nnz, "max_nnz", 1)
        return StructuredState(self.num_qubits, dict(kind="convert", reference=self._recipe,
                                                     normalize=normalize, tolerance=tol, max_nnz=limit))


class SubspaceState(StructuredState):
    """Coefficients paired with explicit or generated basis labels."""

    def __init__(self, amplitudes, subspace):
        values = [_pair(c) for c in amplitudes]
        if len(values) != subspace.dimension:
            raise ValueError("Coefficient count must match subspace dimension")
        super().__init__(subspace.num_qubits, dict(kind="subspace", amplitudes=values,
                                                   space=subspace.spec))

    @classmethod
    def from_sparse(cls, source):
        """Accept a sparse triplet or an adapter exposing a local to_sparse() method."""
        triplet = source.to_sparse() if hasattr(source, "to_sparse") else source
        if isinstance(triplet, tuple) and len(triplet) == 3:
            indices, values, width = triplet
        else:
            indices, values, width = triplet.indices, triplet.values, triplet.n_qubits
        n = _int(width, "num_qubits", 1)
        if isinstance(indices, np.ndarray) and indices.ndim == 2:
            if indices.shape[1] != (n + 63) // 64 or indices.dtype != np.uint64:
                raise ValueError("Expected most-significant-first uint64 words")
            indices = (int.from_bytes(row.astype(">u8").tobytes(), "big") for row in indices)
        return cls(values, ExplicitSubspace(n, indices))

    @classmethod
    def from_occupations(cls, amplitudes, occupations, *, num_qubits, invert=False):
        """Map site-first binary occupations, optionally mapping zero to |1>."""
        n = _width(num_qubits)
        if not isinstance(invert, bool):
            raise ValueError("invert must be boolean")

        def labels():
            for occupation in occupations:
                bits = tuple(occupation)
                if len(bits) != n or any(bit not in (0, 1) for bit in bits):
                    raise ValueError("Expected one binary occupation per site")
                yield sum((int(bit) ^ invert) << q for q, bit in enumerate(bits))

        return cls(amplitudes, ExplicitSubspace(n, labels()))

    @classmethod
    def from_domain(cls, amplitudes, domain, *, invert=False):
        """Use a solver domain with sites, dim and all_occupations()."""
        state = cls.from_occupations(amplitudes, domain.all_occupations(),
                                     num_qubits=domain.sites, invert=invert)
        if len(state._recipe["amplitudes"]) != domain.dim:
            raise ValueError("Domain dimension mismatch")
        return state


def _items(terms):
    return terms.items() if isinstance(terms, Mapping) else terms


def _terms(operator, n, *, fermionic=False):
    from .quantum_io_contract import PauliObservable

    width = getattr(operator, "register_length" if fermionic else "num_qubits", n)
    if width != n:
        raise ValueError("Operator and state widths disagree")
    if not fermionic:
        if hasattr(operator, "label_iter"):
            operator = operator.label_iter()
        elif isinstance(operator, PauliObservable):
            operator = operator.terms
        elif hasattr(operator, "to_list"):
            operator = operator.to_list()
        elif hasattr(operator, "to_label"):
            operator = operator.to_label()
        elif type(operator).__name__ == "PauliProduct":
            operator = str(operator)
        elif hasattr(operator, "to_json") and not isinstance(operator, Mapping):
            operator = json.loads(operator.to_json())
        if isinstance(operator, Mapping) and "items" in operator:
            operator = operator["items"]
    if isinstance(operator, str):
        operator = [(operator, 1)]
    result = []
    for label, c in _items(operator):
        if not isinstance(label, str):
            raise ValueError("Operator labels must be strings")
        if fermionic:
            for token in label.split():
                if not re.fullmatch(r"[+-]_[0-9]+", token) or int(token[2:]) >= n:
                    raise ValueError("Invalid fermionic token or site")
        else:
            word = re.sub(r"^(-i|i|-|\+)", "", label)
            if word != "I" and not (len(word) == n and re.fullmatch("[IXYZ]+", word)):
                sites = re.findall(r"([0-9]+)[XYZ]", word)
                if not re.fullmatch(r"(?:[0-9]+[XYZ])+", word):
                    raise ValueError("Invalid Pauli label or width")
                _sites(map(int, sites), n)
        result.append([label, _pair(c)])
    if not result:
        raise ValueError("Expected operator terms")
    return result


def _reference(value):
    from .quantum_io_contract import State

    if isinstance(value, StructuredState):
        return value.num_qubits, value._recipe
    if isinstance(value, str):
        return len(value), dict(kind="basis", index=_mask(value, _int(len(value), "width", 1)))
    if isinstance(value, State):
        n = value.num_qubits
        indices = range(len(value.amplitudes)) if value.indices is None else value.indices
        value = SubspaceState(value.amplitudes, ExplicitSubspace(n, indices))
    elif sparse.issparse(value):
        if value.ndim == 2 and 1 not in value.shape:
            raise ValueError("Expected a sparse vector")
        row = value.reshape((1, -1)).tocoo(copy=True)
        row.sum_duplicates()
        n = int(row.shape[1]).bit_length() - 1
        if n < 1 or 1 << n != row.shape[1]:
            raise ValueError("Sparse reference length must be a power of two")
        value = SubspaceState(row.data, ExplicitSubspace(n, row.col))
    elif isinstance(value, (list, tuple, np.ndarray)):
        return _reference(State.dense(value))
    else:
        raise TypeError("Expected a basis string, vector, State or structured reference")
    return value.num_qubits, value._recipe


def _options(normalize, max_nnz):
    if not isinstance(normalize, bool):
        raise ValueError("normalize must be boolean")
    return dict(normalize=normalize, max_nnz=None if max_nnz is None else _int(max_nnz, "max_nnz", 1))


class OperatorState(StructuredState):
    """Apply a numeric Pauli sum once to an explicit reference."""

    def __init__(self, operator, reference, *, normalize=False, max_nnz=None):
        n, ref = _reference(reference)
        super().__init__(n, dict(kind="pauli", terms=_terms(operator, n),
                                 reference=ref, **_options(normalize, max_nnz)))


class FermionicState(StructuredState):
    """Apply Jordan-Wigner ladder products, rightmost factor first."""

    def __init__(self, terms, reference, *, normalize=False, max_nnz=None):
        n, ref = _reference(reference)
        super().__init__(n, dict(kind="fermionic", terms=_terms(terms, n, fermionic=True),
                                 reference=ref, **_options(normalize, max_nnz)))


class DeterminantState(StructuredState):
    """Weighted occupation masks or ascending occupied spin-orbital lists."""

    def __init__(self, num_spin_orbitals, determinants, *, normalize=False, max_nnz=None):
        n = _width(num_spin_orbitals)
        data = []
        for mask, c in _items(determinants):
            if isinstance(mask, (list, tuple, np.ndarray)):
                sites = _sites(mask, n)
                if sorted(sites) != sites:
                    raise ValueError("Occupied sites must be ascending")
                mask = sum(1 << i for i in sites)
            data.append([_mask(mask, n), _pair(c)])
        if not data:
            raise ValueError("Expected determinants")
        super().__init__(n, dict(kind="determinants", terms=data, **_options(normalize, max_nnz)))

    @classmethod
    def from_spin_masks(cls, num_spatial_orbitals, determinants, *, ordering="blocked",
                        normalize=False, max_nnz=None):
        n = _int(num_spatial_orbitals, "num_spatial_orbitals", 1)
        _width(2 * n)
        if ordering not in ("blocked", "interleaved"):
            raise ValueError("Invalid spin ordering")
        terms = [[[_mask(a, n), _mask(b, n)], _pair(c)] for (a, b), c in _items(determinants)]
        if not terms:
            raise ValueError("Expected spin masks")
        result = cls.__new__(cls)
        StructuredState.__init__(result, 2 * n, dict(kind="spins", terms=terms, ordering=ordering,
                                                   **_options(normalize, max_nnz)))
        return result

    @classmethod
    def from_ci(cls, num_spatial_orbitals, coefficients, alpha_masks, beta_masks, **kwargs):
        """Supply explicit row and column masks in solver order."""
        if np.shape(coefficients) != (len(alpha_masks), len(beta_masks)):
            raise ValueError("CI shape must match orbital masks")
        if sparse.issparse(coefficients):
            coo = coefficients.tocoo()
            entries = zip(coo.row, coo.col, coo.data)
        else:
            matrix = np.asarray(coefficients)
            entries = ((i, j, matrix[i, j]) for i, j in zip(*matrix.nonzero()))
        terms = (((alpha_masks[i], beta_masks[j]), c) for i, j, c in entries)
        return cls.from_spin_masks(num_spatial_orbitals, terms, **kwargs)


def _projection(operator, space, mode):
    if mode not in ("csr", "matrix_free", "native") or (mode == "native" and space.num_qubits > 64):
        raise ValueError("Invalid projection mode or unsupported native width")
    return dict(terms=_terms(operator, space.num_qubits), space=space.spec, mode=mode)


class GroundState(StructuredState):
    """Lowest eigenstate within the given computational subspace."""

    def __init__(self, hamiltonian, subspace, *, mode="csr", tolerance=1e-11, maxiter=None, seed=124):
        tol = _real(tolerance, "tolerance")
        if tol <= 0:
            raise ValueError("tolerance must be positive")
        if maxiter is not None and _int(maxiter, "maxiter", 1) > 10_000:
            raise ValueError("maxiter exceeds service limit")
        super().__init__(subspace.num_qubits, dict(
            kind="ground", **_projection(hamiltonian, subspace, mode), tolerance=tol,
            maxiter=None if maxiter is None else int(maxiter), seed=_int(seed, "seed")))


class EvolvedState(StructuredState):
    """Prepare the projected exponential action on one normalized reference."""

    def __init__(self, operator, reference, time, subspace, *, mode="csr"):
        n, ref = _reference(reference)
        if n != subspace.num_qubits:
            raise ValueError("Reference and subspace widths disagree")
        super().__init__(n, dict(kind="evolved", **_projection(operator, subspace, mode),
                                 reference=ref, time=_real(time, "time")))


def _restore_space(n, spec):
    kind = spec["kind"]
    if kind == "explicit":
        return ExplicitSubspace(n, (int(label) for label in spec["indices"]))
    if kind == "particles":
        return ParticleNumberSubspace(n, spec["count"])
    if kind == "excitations":
        return ExcitationSubspace(n, spec["radius"], int(spec["reference"]),
                                  active_qubits=spec["active"], bath_qubits=spec["bath"])
    raise ValueError("Unknown subspace kind")


def _restore(n, node):
    kind = node["kind"]
    if kind == "basis":
        return StructuredState(n, dict(kind="basis", index=_mask(int(node["index"]), n)))
    if kind == "subspace":
        return SubspaceState(node["amplitudes"], _restore_space(n, node["space"]))
    if kind in ("ground", "evolved"):
        space = _restore_space(n, node["space"])
        if kind == "ground":
            return GroundState(node["terms"], space, mode=node["mode"], seed=node["seed"],
                               tolerance=node["tolerance"], maxiter=node["maxiter"])
        return EvolvedState(node["terms"], _restore(n, node["reference"]),
                            node["time"], space, mode=node["mode"])

    options = _options(node["normalize"], node["max_nnz"])
    if kind == "determinants":
        return DeterminantState(n, ((int(i), c) for i, c in node["terms"]), **options)
    if kind == "spins":
        if n % 2:
            raise ValueError("Spin masks require an even number of qubits")
        terms = (((int(a), int(b)), c) for (a, b), c in node["terms"])
        return DeterminantState.from_spin_masks(
            n // 2, terms, ordering=node["ordering"], **options)
    reference = _restore(n, node["reference"])
    if kind == "convert":
        return reference.with_conversion(amplitude_tolerance=node["tolerance"], **options)
    action = {"pauli": OperatorState, "fermionic": FermionicState}[kind]
    return action(node["terms"], reference, **options)
