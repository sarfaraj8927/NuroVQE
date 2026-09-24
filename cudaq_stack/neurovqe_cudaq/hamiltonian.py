"""Electronic-structure input for the CUDA-Q framework.

Two routes produce exactly the same object, a :class:`cudaq.SpinOperator`:

1. :func:`molecular_hamiltonian` -- CUDA-Q's own chemistry interface
   (``cudaq_solvers.create_molecule``, which drives PySCF and performs the
   Jordan-Wigner transformation).  This is the route to use for a new molecule.
2. :func:`load_qubit_hamiltonians` -- the stored Jordan-Wigner terms of
   H2/STO-3G at 27 bond lengths that the project already carries, so that the
   CUDA-Q results are directly comparable with the earlier measurements and the
   pipeline runs without a PySCF installation.

Qubit ``i`` of the stored terms is qubit ``i`` of the CUDA-Q register, so the
Hartree-Fock state of ``n_electrons`` electrons is prepared by an X on qubits
``0 .. n_electrons-1`` (:func:`hf_occupation`).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass

import numpy as np

from .backend import cudaq

_HERE = os.path.dirname(os.path.abspath(__file__))
#: the Hamiltonians already generated for this project
DEFAULT_DATA = os.path.normpath(
    os.path.join(_HERE, "..", "..", "experiments", "data", "h2_hamiltonians.json"))

_SPIN = {"X": cudaq.spin.x, "Y": cudaq.spin.y, "Z": cudaq.spin.z}


@dataclass
class QubitHamiltonian:
    """A Jordan-Wigner Hamiltonian together with its reference energies."""

    bond_length: float
    n_qubits: int
    n_electrons: int
    terms: list                     # [[[qubit, 'X'], ...], coefficient]
    hf_energy: float
    fci_energy: float

    @property
    def spin_op(self):
        """The ``cudaq.SpinOperator`` handed to :func:`cudaq.observe`."""
        if getattr(self, "_op", None) is None:
            self._op = spin_operator(self.terms, self.n_qubits)
        return self._op

    def matrix(self) -> np.ndarray:
        """Dense matrix, for the exact diagonalisation used as a reference."""
        return dense_matrix(self.terms, self.n_qubits)

    @property
    def n_terms(self) -> int:
        return len(self.terms)


def spin_operator(terms, n_qubits: int):
    """Build ``sum_k c_k P_k`` as a CUDA-Q spin operator."""
    op = 0.0 * cudaq.spin.i(0)
    for factors, coeff in terms:
        word = cudaq.spin.i(0)
        for q, p in factors:
            word *= _SPIN[p](int(q))
        op += float(coeff) * word
    # keep the operator acting on the full register even if a qubit is idle
    op += 0.0 * cudaq.spin.i(n_qubits - 1)
    return op


_PAULI_MAT = {
    "I": np.eye(2, dtype=complex),
    "X": np.array([[0, 1], [1, 0]], dtype=complex),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
    "Z": np.array([[1, 0], [0, -1]], dtype=complex),
}


def dense_matrix(terms, n_qubits: int) -> np.ndarray:
    """Dense matrix with qubit 0 as the *most* significant tensor factor."""
    dim = 2 ** n_qubits
    out = np.zeros((dim, dim), dtype=complex)
    for factors, coeff in terms:
        ops = [_PAULI_MAT["I"]] * n_qubits
        for q, p in factors:
            ops[int(q)] = _PAULI_MAT[p]
        mat = ops[0]
        for o in ops[1:]:
            mat = np.kron(mat, o)
        out += float(coeff) * mat
    return out


def dense_matrix_register_order(terms, n_qubits: int) -> np.ndarray:
    """Dense matrix in CUDA-Q's register ordering (qubit 0 least significant).

    ``cudaq.get_state`` indexes the register with qubit 0 as the *least*
    significant bit, so the matrix used against a state or density matrix
    returned by CUDA-Q has the qubit indices reversed with respect to
    :func:`dense_matrix`.
    """
    flipped = [[[[n_qubits - 1 - int(q), p] for q, p in factors], c]
               for factors, c in terms]
    return dense_matrix(flipped, n_qubits)


def exact_ground_energy(terms, n_qubits: int) -> float:
    return float(np.linalg.eigvalsh(dense_matrix(terms, n_qubits))[0])


def hf_occupation(n_electrons: int) -> list[int]:
    """Qubits to flip for the Jordan-Wigner Hartree-Fock reference state."""
    return list(range(n_electrons))


def load_qubit_hamiltonians(path: str | None = None,
                            n_electrons: int = 2) -> list[QubitHamiltonian]:
    with open(path or DEFAULT_DATA) as f:
        data = json.load(f)
    out = []
    for g in data["geometries"]:
        out.append(QubitHamiltonian(bond_length=g["bond_length"],
                                    n_qubits=g["n_qubits"],
                                    n_electrons=n_electrons,
                                    terms=g["terms"],
                                    hf_energy=g["hf_energy"],
                                    fci_energy=g["fci_energy"]))
    return out


def molecular_hamiltonian(geometry, basis: str = "sto-3g", multiplicity: int = 1,
                          charge: int = 0, **kwargs):
    """Hamiltonian straight from CUDA-Q's chemistry interface.

    ``geometry`` is ``[('H', (0., 0., 0.)), ('H', (0., 0., d))]``.  Requires
    ``cudaq-solvers`` (``pip install cudaq-solvers``) and PySCF; the stored
    Hamiltonians are used everywhere else so that the pipeline does not depend
    on them.  Returns ``(spin_operator, data)``.
    """
    import cudaq_solvers as solvers                      # noqa: WPS433

    molecule = solvers.create_molecule(geometry, basis, charge, multiplicity,
                                       **kwargs)
    return molecule.hamiltonian, molecule
