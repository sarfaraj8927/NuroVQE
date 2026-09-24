"""Generate qubit Hamiltonians for H2/STO-3G over a bond-length sweep.

Uses PySCF (integrals, RHF, FCI) and OpenFermion (fermion -> qubit mapping).
Output: data/h2_hamiltonians.json, a self-contained file of Pauli-string
coefficients plus HF and FCI reference energies, so that every downstream
experiment can be re-run without PySCF/OpenFermion installed.

Run:  python3 experiments/gen_hamiltonians.py
"""

import json
import os

import numpy as np
from pyscf import ao2mo, fci, gto, scf

from openfermion.chem import MolecularData
from openfermion.transforms import jordan_wigner, get_fermion_operator

OUT = os.path.join(os.path.dirname(__file__), "data", "h2_hamiltonians.json")

BOND_LENGTHS = [round(0.4 + 0.1 * i, 2) for i in range(27)]  # 0.40 .. 3.00 A


def molecular_hamiltonian(r):
    mol = gto.M(atom=f"H 0 0 0; H 0 0 {r}", basis="sto-3g", unit="Angstrom",
                verbose=0)
    mf = scf.RHF(mol)
    e_hf = mf.kernel()
    n_orb = mf.mo_coeff.shape[1]

    h_core = mf.mo_coeff.T @ mf.get_hcore() @ mf.mo_coeff
    eri = ao2mo.kernel(mol, mf.mo_coeff)
    eri = ao2mo.restore(1, eri, n_orb)  # chemist notation (pq|rs)

    cisolver = fci.FCI(mf)
    e_fci = cisolver.kernel()[0]

    data = MolecularData(
        geometry=[("H", (0.0, 0.0, 0.0)), ("H", (0.0, 0.0, r))],
        basis="sto-3g", multiplicity=1, charge=0)
    data.n_orbitals = n_orb
    data.n_qubits = 2 * n_orb
    data.nuclear_repulsion = mol.energy_nuc()
    data.hf_energy = e_hf
    data.fci_energy = e_fci
    data.one_body_integrals = h_core
    # OpenFermion wants physicist ordering <pq|rs> = (pr|qs)
    data.two_body_integrals = np.asarray(eri.transpose(0, 2, 3, 1))
    data.overlap_integrals = mol.intor("int1e_ovlp")
    data.orbital_energies = mf.mo_energy
    data.canonical_orbitals = mf.mo_coeff

    ham = data.get_molecular_hamiltonian()
    qubit_op = jordan_wigner(get_fermion_operator(ham))
    qubit_op.compress(1e-12)

    terms = []
    for pauli, coeff in qubit_op.terms.items():
        assert abs(coeff.imag) < 1e-10, coeff
        terms.append([[[int(q), p] for q, p in pauli], float(coeff.real)])
    return {
        "bond_length": r,
        "n_qubits": 2 * n_orb,
        "hf_energy": float(e_hf),
        "fci_energy": float(e_fci),
        "nuclear_repulsion": float(mol.energy_nuc()),
        "terms": terms,
    }


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    out = {"molecule": "H2", "basis": "sto-3g", "mapping": "jordan-wigner",
           "geometries": [molecular_hamiltonian(r) for r in BOND_LENGTHS]}
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1)
    for g in out["geometries"]:
        print(f"r = {g['bond_length']:.2f} A  n_qubits = {g['n_qubits']}  "
              f"HF = {g['hf_energy']:.8f}  FCI = {g['fci_energy']:.8f}  "
              f"terms = {len(g['terms'])}")


if __name__ == "__main__":
    main()
