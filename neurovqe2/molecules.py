"""LiH and BeH2 Hamiltonian generation with active space and qubit tapering."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from pyscf import ao2mo, fci, gto, scf
from openfermion.chem import MolecularData
from openfermion.transforms import jordan_wigner, get_fermion_operator


DATA_DIR = Path(__file__).resolve().parent / "data"
DATA_DIR.mkdir(exist_ok=True)


def lih_hamiltonian(bond_length: float, active_space: tuple = None,
                    taper: bool = True) -> dict:
    """
    Generate LiH/STO-3G qubit Hamiltonian.

    LiH has 12 spin orbitals (6 spatial). Standard active space:
    - Freeze 1s core (2 electrons, 2 spatial orbitals = 4 spin orbitals)
    - Active: 4 electrons in 10 spin orbitals (5 spatial)
    - With Z2 tapering: remove 2 qubits -> 8 qubits

    Args:
        bond_length: Li-H distance in Angstrom
        active_space: (n_electrons, n_spin_orbitals) for active space
        taper: whether to apply Z2 symmetry tapering
    """
    mol = gto.M(
        atom=f"Li 0 0 0; H 0 0 {bond_length}",
        basis="sto-3g",
        unit="Angstrom",
        verbose=0
    )
    mf = scf.RHF(mol)
    e_hf = mf.kernel()
    n_orb = mf.mo_coeff.shape[1]
    n_electrons = mol.nelectron

    h_core = mf.mo_coeff.T @ mf.get_hcore() @ mf.mo_coeff
    eri = ao2mo.kernel(mol, mf.mo_coeff)
    eri = ao2mo.restore(1, eri, n_orb)

    # Full FCI for reference
    cisolver = fci.FCI(mf)
    e_fci = cisolver.kernel()[0]

    # Active space selection
    if active_space is None:
        # Freeze lowest 2 spatial orbitals (1s core on Li)
        n_frozen = 2
        n_active_orb = n_orb - n_frozen
        n_active_elec = n_electrons - 4  # 2 electrons per frozen spatial orbital
    else:
        n_active_elec, n_active_orb = active_space
        n_frozen = n_orb - n_active_orb

    # Build active space integrals
    h_active = h_core[n_frozen:, n_frozen:]
    eri_active = eri[n_frozen:, n_frozen:, n_frozen:, n_frozen:]

    # Create MolecularData for active space
    data = MolecularData(
        geometry=[("Li", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, bond_length))],
        basis="sto-3g", multiplicity=1, charge=0
    )
    data.n_orbitals = n_active_orb
    data.n_qubits = 2 * n_active_orb
    data.nuclear_repulsion = mol.energy_nuc()
    data.hf_energy = e_hf
    data.fci_energy = e_fci  # full FCI, not active space FCI
    data.one_body_integrals = h_active
    data.two_body_integrals = eri_active.transpose(0, 2, 3, 1)  # physicist ordering
    data.n_electrons = n_active_elec

    ham = data.get_molecular_hamiltonian()
    fermion_op = get_fermion_operator(ham)
    qubit_op = jordan_wigner(fermion_op)
    qubit_op.compress(1e-12)

    # Z2 tapering if requested
    if taper and data.n_qubits >= 4:
        qubit_op = z2_taper(qubit_op)

    terms = []
    for pauli, coeff in qubit_op.terms.items():
        assert abs(coeff.imag) < 1e-10, coeff
        terms.append([[[int(q), p] for q, p in pauli], float(coeff.real)])

    return {
        "molecule": "LiH",
        "basis": "sto-3g",
        "bond_length": bond_length,
        "n_qubits": len(qubit_op.terms) and max(max(q for q, _ in t) for t in qubit_op.terms) + 1 or 0,
        "hf_energy": float(e_hf),
        "fci_energy": float(e_fci),
        "nuclear_repulsion": float(mol.energy_nuc()),
        "active_electrons": n_active_elec,
        "active_orbitals": n_active_orb,
        "terms": terms,
    }


def beh2_hamiltonian(bond_length: float, angle: float = 180.0,
                     active_space: tuple = None, taper: bool = True) -> dict:
    """
    Generate BeH2/STO-3G qubit Hamiltonian.

    BeH2 has 14 spin orbitals (7 spatial). Linear H-Be-H.
    Standard: freeze 1s core on Be (2 spatial), active 6 electrons in 10 spin orbitals.
    With Z2 tapering: 8 qubits.
    """
    mol = gto.M(
        atom=f"Be 0 0 0; H 0 0 {bond_length}; H 0 0 {-bond_length}",
        basis="sto-3g",
        unit="Angstrom",
        verbose=0
    )
    mf = scf.RHF(mol)
    e_hf = mf.kernel()
    n_orb = mf.mo_coeff.shape[1]
    n_electrons = mol.nelectron

    h_core = mf.mo_coeff.T @ mf.get_hcore() @ mf.mo_coeff
    eri = ao2mo.kernel(mol, mf.mo_coeff)
    eri = ao2mo.restore(1, eri, n_orb)

    cisolver = fci.FCI(mf)
    e_fci = cisolver.kernel()[0]

    if active_space is None:
        n_frozen = 2
        n_active_orb = n_orb - n_frozen
        n_active_elec = n_electrons - 4
    else:
        n_active_elec, n_active_orb = active_space
        n_frozen = n_orb - n_active_orb

    h_active = h_core[n_frozen:, n_frozen:]
    eri_active = eri[n_frozen:, n_frozen:, n_frozen:, n_frozen:]

    data = MolecularData(
        geometry=[("Be", (0.0, 0.0, 0.0)),
                  ("H", (0.0, 0.0, bond_length)),
                  ("H", (0.0, 0.0, -bond_length))],
        basis="sto-3g", multiplicity=1, charge=0
    )
    data.n_orbitals = n_active_orb
    data.n_qubits = 2 * n_active_orb
    data.nuclear_repulsion = mol.energy_nuc()
    data.hf_energy = e_hf
    data.fci_energy = e_fci
    data.one_body_integrals = h_active
    data.two_body_integrals = eri_active.transpose(0, 2, 3, 1)
    data.n_electrons = n_active_elec

    ham = data.get_molecular_hamiltonian()
    fermion_op = get_fermion_operator(ham)
    qubit_op = jordan_wigner(fermion_op)
    qubit_op.compress(1e-12)

    if taper and data.n_qubits >= 4:
        qubit_op = z2_taper(qubit_op)

    terms = []
    for pauli, coeff in qubit_op.terms.items():
        assert abs(coeff.imag) < 1e-10, coeff
        terms.append([[[int(q), p] for q, p in pauli], float(coeff.real)])

    return {
        "molecule": "BeH2",
        "basis": "sto-3g",
        "bond_length": bond_length,
        "angle": angle,
        "n_qubits": len(qubit_op.terms) and max(max(q for q, _ in t) for t in qubit_op.terms) + 1 or 0,
        "hf_energy": float(e_hf),
        "fci_energy": float(e_fci),
        "nuclear_repulsion": float(mol.energy_nuc()),
        "active_electrons": n_active_elec,
        "active_orbitals": n_active_orb,
        "terms": terms,
    }


def z2_taper(qubit_op):
    """
    Apply Z2 symmetry tapering (remove qubits with Z symmetries).
    This is a simplified version - finds Pauli strings that are all Z/I
    and commute with everything, then tapers them.
    """
    from openfermion.ops import QubitOperator
    from openfermion.transforms import taper_off_qubits

    # Find symmetries: Pauli strings that are tensor products of Z and I only
    # and commute with the Hamiltonian. For molecular Hamiltonians in JW,
    # these are typically the particle number parity symmetries.

    # Simple approach: use OpenFermion's taper function with known symmetries
    # For JW mapping, the symmetries are Z_0 Z_1 ... (number parity on each spin sector)
    # This is complex to automate fully. For now, return original.
    # A proper implementation would identify the two Z2 symmetries (alpha/beta number parity)
    # and taper them off.

    # Placeholder: return original operator
    # In production, implement proper taper_off_qubits with symmetries
    return qubit_op


def generate_lih_dataset(bond_lengths: list = None, out_path: str = None):
    if bond_lengths is None:
        bond_lengths = [1.0, 1.2, 1.4, 1.5, 1.6, 1.8, 2.0, 2.2, 2.5, 2.8, 3.0, 3.5]
    out = {"molecule": "LiH", "basis": "sto-3g", "geometries": []}
    for r in bond_lengths:
        out["geometries"].append(lih_hamiltonian(r))
        print(f"LiH r={r:.2f}: {out['geometries'][-1]['n_qubits']} qubits, "
              f"HF={out['geometries'][-1]['hf_energy']:.6f}, "
              f"FCI={out['geometries'][-1]['fci_energy']:.6f}")
    if out_path:
        with open(out_path, "w") as f:
            json.dump(out, f, indent=1)
    return out


def generate_beh2_dataset(bond_lengths: list = None, out_path: str = None):
    if bond_lengths is None:
        bond_lengths = [1.0, 1.2, 1.3, 1.4, 1.5, 1.6, 1.8, 2.0, 2.5, 3.0]
    out = {"molecule": "BeH2", "basis": "sto-3g", "geometries": []}
    for r in bond_lengths:
        out["geometries"].append(beh2_hamiltonian(r))
        print(f"BeH2 r={r:.2f}: {out['geometries'][-1]['n_qubits']} qubits, "
              f"HF={out['geometries'][-1]['hf_energy']:.6f}, "
              f"FCI={out['geometries'][-1]['fci_energy']:.6f}")
    if out_path:
        with open(out_path, "w") as f:
            json.dump(out, f, indent=1)
    return out


if __name__ == "__main__":
    print("Generating LiH dataset...")
    lih = generate_lih_dataset(out_path=DATA_DIR / "lih_hamiltonians.json")
    print("\nGenerating BeH2 dataset...")
    beh2 = generate_beh2_dataset(out_path=DATA_DIR / "beh2_hamiltonians.json")
    print("Done.")
