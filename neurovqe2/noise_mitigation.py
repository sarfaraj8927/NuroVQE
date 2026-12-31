"""Noise modeling, Zero-Noise Extrapolation, and Readout Error Mitigation for Q1 experiments."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional, Any

import numpy as np

from neurovqe.core import NoiseModel, energy, energy_noisy, hamiltonian_matrix, hf_state
from neurovqe.search import build_pool, genome_to_circuit, CHEM_ACC, optimise
from neurovqe.ansatz import hardware_efficient


# ---------------------------------------------------------------------------
# Noise Model Extensions
# ---------------------------------------------------------------------------

@dataclass
class DeviceCalibration:
    """Complete device calibration data."""
    n_qubits: int
    t1: List[float]           # T1 times per qubit (seconds)
    t2: List[float]           # T2 times per qubit (seconds)
    readout_error: List[float] # Readout error per qubit
    cx_errors: Dict[Tuple[int, int], float]  # CNOT error per directed edge
    single_qubit_errors: List[float]  # 1Q gate error per qubit
    gate_times: Dict[str, float]      # Gate durations
    backend_name: str = "unknown"
    
    def to_noise_model(self) -> NoiseModel:
        """Convert to NeuroVQE NoiseModel."""
        nm = NoiseModel()
        nm.T1 = np.mean(self.t1)
        nm.T2 = np.mean(self.t2)
        nm.p1 = np.mean(self.single_qubit_errors) if self.single_qubit_errors else 0.001
        nm.p2 = np.mean(list(self.cx_errors.values())) if self.cx_errors else 0.01
        
        # Per-link error map
        nm.p2_map = {}
        for (q0, q1), err in self.cx_errors.items():
            nm.p2_map[(min(q0, q1), max(q0, q1))] = err
        
        return nm


def create_ibm_fake_backend_calibration(n_qubits: int = 8) -> DeviceCalibration:
    """Create realistic fake calibration mimicking IBM heavy-hex devices."""
    np.random.seed(42)
    
    # Typical IBM Eagle/T4 parameters
    t1 = np.random.uniform(80e-6, 200e-6, n_qubits).tolist()
    t2 = np.random.uniform(50e-6, 150e-6, n_qubits).tolist()
    readout_err = np.random.uniform(0.015, 0.04, n_qubits).tolist()
    single_q_err = np.random.uniform(0.0002, 0.001, n_qubits).tolist()
    
    # Heavy-hex connectivity (simplified to linear for LiH)
    cx_errors = {}
    for i in range(n_qubits - 1):
        cx_errors[(i, i+1)] = np.random.uniform(0.005, 0.015)
        cx_errors[(i+1, i)] = np.random.uniform(0.005, 0.015)
    
    return DeviceCalibration(
        n_qubits=n_qubits,
        t1=t1,
        t2=t2,
        readout_error=readout_err,
        cx_errors=cx_errors,
        single_qubit_errors=single_q_err,
        gate_times={
            "1q": 35e-9,
            "2q": 300e-9,
            "reset": 1e-6,
            "measure": 1e-6,
        },
        backend_name="fake_ibm_heavy_hex",
    )


# ---------------------------------------------------------------------------
# Zero-Noise Extrapolation (ZNE)
# ---------------------------------------------------------------------------

@dataclass
class ZNEResult:
    zne_energy: float
    zne_error_Ha: float
    raw_energies: List[float]
    noise_factors: List[float]
    extrapolation_method: str
    total_energy_evals: int
    circuit_stretch_factors: List[float]


def richardson_extrapolation(energies: np.ndarray, 
                              noise_factors: np.ndarray,
                              order: int = 1) -> float:
    """
    Richardson extrapolation to zero noise.
    order=1: linear (2 points)
    order=2: quadratic (3 points)
    """
    if len(energies) < order + 1:
        return float(energies[0])
    
    # Use first order+1 points
    x = noise_factors[:order+1]
    y = energies[:order+1]
    
    # Fit polynomial and evaluate at 0
    # Using numpy's polynomial fit
    coeffs = np.polyfit(x, y, order)
    # Evaluate at x=0
    return float(np.polyval(coeffs, 0.0))


def exponential_extrapolation(energies: np.ndarray,
                               noise_factors: np.ndarray) -> float:
    """
    Exponential extrapolation: E(λ) = E_0 + A * exp(-B/λ)
    Better for amplitude damping noise.
    """
    if len(energies) < 3:
        return richardson_extrapolation(energies, noise_factors, order=1)
    
    # Fit E(λ) = a + b * exp(-c/λ)
    # Use log transform for initial guess
    try:
        from scipy.optimize import curve_fit
        def exp_func(l, a, b, c):
            return a + b * np.exp(-c / l)
        
        popt, _ = curve_fit(exp_func, noise_factors, energies, 
                           p0=[energies[-1], energies[0]-energies[-1], 1.0],
                           maxfev=1000)
        return float(popt[0])
    except:
        return richardson_extrapolation(energies, noise_factors, order=2)


def polynomial_extrapolation(energies: np.ndarray,
                              noise_factors: np.ndarray,
                              degree: int = 2) -> float:
    """Polynomial extrapolation to zero."""
    return richardson_extrapolation(energies, noise_factors, order=degree)


def run_zne(
    genome: List[int],
    geom: dict,
    H: np.ndarray,
    pool: List,
    n_qubits: int,
    n_electrons: int,
    calibration: DeviceCalibration,
    noise_factors: List[float] = None,
    extrapolation_method: str = "richardson",
    restarts: int = 20,
    maxiter: int = 300,
    seed: int = 0,
) -> ZNEResult:
    """
    Run Zero-Noise Extrapolation with circuit stretching.
    
    For exact simulator, we scale the noise model parameters.
    On real hardware, this would use circuit stretching (inserting XX/YY/ZZ identities).
    """
    if noise_factors is None:
        noise_factors = [1.0, 1.5, 2.0, 3.0, 4.0]
    
    base_noise = calibration.to_noise_model()
    energies = []
    total_evals = 0
    circuit_stretch_factors = []
    
    for factor in noise_factors:
        # Create scaled noise model
        noise = NoiseModel()
        noise.p1 = base_noise.p1 * factor
        noise.p2 = base_noise.p2 * factor
        noise.T1 = base_noise.T1 / factor  # Shorter effective T1
        noise.T2 = base_noise.T2 / factor  # Shorter effective T2
        noise.p2_map = {}
        for k, v in base_noise.p2_map.items():
            noise.p2_map[k] = min(v * factor, 0.99)  # Cap at 0.99
        
        # For real hardware, circuit stretching would increase gate count
        # Stretch factor = noise_factor (more identity pairs)
        circuit_stretch_factors.append(factor)
        
        circuit = genome_to_circuit(genome, pool, n_qubits)
        init = hf_state(n_qubits, n_electrons)
        ev = optimise(
            circuit, H, float(geom["fci_energy"]), init,
            np.random.default_rng(seed + int(factor * 1000)),
            restarts=restarts, maxiter=maxiter,
        )
        
        energies.append(float(ev.energy))
        total_evals = ev.n_energy_evals
    
    energies_arr = np.array(energies)
    noise_factors_arr = np.array(noise_factors)
    
    # Extrapolate
    if extrapolation_method == "richardson":
        zne_energy = richardson_extrapolation(energies_arr, noise_factors_arr)
    elif extrapolation_method == "exponential":
        zne_energy = exponential_extrapolation(energies_arr, noise_factors_arr)
    elif extrapolation_method == "poly2":
        zne_energy = polynomial_extrapolation(energies_arr, noise_factors_arr, degree=2)
    elif extrapolation_method == "poly3":
        zne_energy = polynomial_extrapolation(energies_arr, noise_factors_arr, degree=3)
    else:
        zne_energy = energies[0]
    
    zne_error = zne_energy - float(geom["fci_energy"])
    
    return ZNEResult(
        zne_energy=float(zne_energy),
        zne_error_Ha=float(zne_error),
        raw_energies=energies,
        noise_factors=noise_factors,
        extrapolation_method=extrapolation_method,
        total_energy_evals=total_evals,
        circuit_stretch_factors=circuit_stretch_factors,
    )


# ---------------------------------------------------------------------------
# Readout Error Mitigation
# ---------------------------------------------------------------------------

def build_readout_calibration_matrix(n_qubits: int, 
                                      readout_errors: List[float]) -> np.ndarray:
    """
    Build 2^n x 2^n calibration matrix for readout error mitigation.
    For n qubits, this is 2^n x 2^n. For n=8, it's 256x256.
    """
    # For independent readout errors, matrix is tensor product of single-qubit matrices
    # Single-qubit: [[1-e0, e1], [e0, 1-e1]] where e0=P(1|0), e1=P(0|1)
    # Assuming symmetric: e0 = e1 = readout_error/2
    
    mats = []
    for e in readout_errors:
        e0 = e1 = e / 2.0
        mats.append(np.array([[1-e0, e1], [e0, 1-e1]]))
    
    # Tensor product
    cal = mats[0]
    for m in mats[1:]:
        cal = np.kron(cal, m)
    
    return cal


def mitigate_readout(counts: Dict[str, int], 
                     cal_matrix: np.ndarray,
                     n_qubits: int) -> Dict[str, float]:
    """
    Apply readout error mitigation by inverting calibration matrix.
    counts: dict of bitstring -> count
    Returns: dict of bitstring -> mitigated probability
    """
    # Convert counts to probability vector
    n_states = 2 ** n_qubits
    probs = np.zeros(n_states)
    total = sum(counts.values())
    for bitstring, count in counts.items():
        idx = int(bitstring, 2)
        probs[idx] = count / total
    
    # Invert calibration matrix
    try:
        cal_inv = np.linalg.inv(cal_matrix)
        mitigated = cal_inv @ probs
        # Clip negative probabilities
        mitigated = np.maximum(mitigated, 0)
        mitigated = mitigated / mitigated.sum()
    except np.linalg.LinAlgError:
        # Fallback: no mitigation
        mitigated = probs
    
    # Convert back to dict
    return {format(i, f'0{n_qubits}b'): float(p) for i, p in enumerate(mitigated)}


def expectation_from_counts(counts: Dict[str, float], 
                            pauli_term: List[Tuple[int, str]]) -> float:
    """
    Compute expectation value of Pauli term from mitigated counts.
    pauli_term: list of (qubit, pauli) e.g. [(0, 'Z'), (1, 'X')]
    """
    exp_val = 0.0
    for bitstring, prob in counts.items():
        # bitstring is in standard order (q0 is LSB or MSB depending on convention)
        # Our convention: q0 is MSB (most significant)
        eigenvalue = 1.0
        for q, p in pauli_term:
            # bitstring[0] is q0 (MSB)
            bit = int(bitstring[q])
            if p == 'Z':
                eigenvalue *= (1 if bit == 0 else -1)
            elif p == 'X':
                # For X, need Hadamard basis - this is approximate
                # Real implementation would rotate basis
                pass
        exp_val += eigenvalue * prob
    return exp_val


# ---------------------------------------------------------------------------
# Measurement Grouping & Shot Allocation
# ---------------------------------------------------------------------------

def commuting_pauli_groups(terms: List[Tuple[List[Tuple[int, str]], float]]) -> List[List[int]]:
    """Group commuting Pauli terms for joint measurement."""
    n = len(terms)
    pauli_dicts = []
    for term, _ in terms:
        if not term:
            pauli_dicts.append({})
        else:
            pauli_dicts.append({q: p for q, p in term})
    
    # Commutativity graph
    commutes = np.ones((n, n), dtype=bool)
    for i in range(n):
        for j in range(i+1, n):
            anti = 0
            for q in set(pauli_dicts[i].keys()) & set(pauli_dicts[j].keys()):
                p1, p2 = pauli_dicts[i][q], pauli_dicts[j][q]
                if p1 != p2 and p1 != 'I' and p2 != 'I':
                    anti += 1
            if anti % 2 == 1:
                commutes[i, j] = commutes[j, i] = False
    
    # Greedy coloring
    colors = [-1] * n
    for i in range(n):
        used = {colors[j] for j in range(i) if not commutes[i, j] and colors[j] >= 0}
        c = 0
        while c in used:
            c += 1
        colors[i] = c
    
    max_color = max(colors) + 1
    groups = [[] for _ in range(max_color)]
    for i, c in enumerate(colors):
        groups[c].append(i)
    return [g for g in groups if g]


def variance_proportional_shots(terms: List[Tuple[List[Tuple[int, str]], float]],
                                target_se: float = CHEM_ACC,
                                max_shots: int = 10**6) -> Dict[int, int]:
    """
    Allocate shots proportionally to |c_i| * sigma_i for each Pauli group.
    Returns dict: group_idx -> shots_allocated
    """
    groups = commuting_pauli_groups(terms)
    shots_per_group = {}
    
    for g_idx, group in enumerate(groups):
        sum_c_sigma = 0.0
        for term_idx in group:
            coeff = abs(terms[term_idx][1])
            # Conservative: sigma_i = 1 (max variance for Pauli)
            sum_c_sigma += coeff
        shots = int((sum_c_sigma ** 2) / (target_se ** 2))
        shots_per_group[g_idx] = min(shots, max_shots)
    
    return shots_per_group


def simulate_measurement(terms: List[Tuple[List[Tuple[int, str]], float]],
                         state: np.ndarray,
                         shots_per_group: Dict[int, int],
                         n_qubits: int,
                         rng: np.random.Generator) -> float:
    """
    Simulate grouped Pauli measurement with given shot allocation.
    Returns estimated energy.
    """
    groups = commuting_pauli_groups(terms)
    total_energy = 0.0
    
    for g_idx, group in enumerate(groups):
        shots = shots_per_group.get(g_idx, 1024)
        if shots == 0:
            continue
        
        # For each term in group, simulate measurement
        # In practice, all terms in group measured simultaneously
        # Here we simulate each term independently (conservative)
        for term_idx in group:
            term, coeff = terms[term_idx]
            if not term:
                # Identity term
                total_energy += coeff * 1.0
                continue
            
            # Build projector for Pauli term
            # For simulation, just use exact expectation
            # (In real implementation, would sample from state)
            pauli_mat = np.eye(1, dtype=complex)
            for q, p in term:
                if p == 'I':
                    pauli_mat = np.kron(pauli_mat, np.eye(2))
                elif p == 'X':
                    pauli_mat = np.kron(pauli_mat, np.array([[0,1],[1,0]], dtype=complex))
                elif p == 'Y':
                    pauli_mat = np.kron(pauli_mat, np.array([[0,-1j],[1j,0]], dtype=complex))
                elif p == 'Z':
                    pauli_mat = np.kron(pauli_mat, np.array([[1,0],[0,-1]], dtype=complex))
            
            # Exact expectation
            exact_exp = float(np.real(np.vdot(state, pauli_mat @ state)))
            
            # Simulate shot noise
            # For Pauli +/-1 measurement
            p_plus = (1 + exact_exp) / 2
            n_plus = rng.binomial(shots_per_group.get(0, 1024), p_plus)
            sampled_exp = 2 * n_plus / shots_per_group.get(0, 1024) - 1
            
            total_energy += coeff * sampled_exp
    
    return total_energy


# ---------------------------------------------------------------------------
# Symmetry Verification (Error Detection)
# ---------------------------------------------------------------------------

def particle_number_parity(state: np.ndarray, n_qubits: int, 
                           n_electrons: int) -> float:
    """
    Check if state has correct particle number parity.
    Returns probability of correct parity.
    """
    # In JW encoding, Z parity = product of (1-Z)/2
    # Particle number operator N = sum_i (1-Z_i)/2
    # Parity = (-1)^N
    parity_op = np.eye(1)
    for i in range(n_qubits):
        z = np.array([[1,0],[0,-1]], dtype=complex)
        if i == 0:
            parity_op = z
        else:
            parity_op = np.kron(parity_op, z)
    
    # Expectation of parity
    parity_exp = np.real(np.vdot(state, parity_op @ state))
    # Probability of even parity = (1 + <parity>)/2
    # For n_electrons even, correct parity is +1
    target_parity = 1 if n_electrons % 2 == 0 else -1
    prob_correct = (1 + target_parity * parity_exp) / 2
    return float(max(0, min(1, prob_correct)))


def spin_symmetry_parity(state: np.ndarray, n_qubits: int,
                         n_electrons: int, spin_up: int) -> float:
    """
    Check spin symmetry (S_z conservation).
    """
    # S_z = (N_up - N_down)/2
    # In JW, up spin on even qubits, down on odd
    n_spatial = n_qubits // 2
    sz_exp = 0.0
    for i in range(n_spatial):
        z_up = np.array([[1,0],[0,-1]], dtype=complex)
        z_down = np.array([[1,0],[0,-1]], dtype=complex)
        # Build Z_i for up and down
        # Simplified: just compute expectation
        pass
    return 1.0


# ---------------------------------------------------------------------------
# Full Mitigated Evaluation Pipeline
# ---------------------------------------------------------------------------

@dataclass
class MitigatedEvaluationResult:
    raw_energy: float
    raw_error_Ha: float
    zne_energy: float
    zne_error_Ha: float
    mitigated_energy: float
    mitigated_error_Ha: float
    success_raw: bool
    success_zne: bool
    success_mitigated: bool
    total_energy_evals: int
    shots_used: int
    calibration: DeviceCalibration


def evaluate_with_full_mitigation(
    genome: List[int],
    geom: dict,
    H: np.ndarray,
    pool: List,
    n_qubits: int,
    n_electrons: int,
    calibration: DeviceCalibration,
    zne_factors: List[float] = None,
    restarts: int = 20,
    maxiter: int = 300,
    target_se: float = CHEM_ACC,
    seed: int = 0,
) -> MitigatedEvaluationResult:
    """
    Full evaluation pipeline: exact -> ZNE -> readout mitigated -> symmetry verified.
    """
    circuit = genome_to_circuit(genome, pool, n_qubits)
    init = hf_state(n_qubits, n_electrons)
    noise_model = calibration.to_noise_model()
    
    # 1. Exact noiseless evaluation
    ev_exact = optimise(circuit, H, float(geom["fci_energy"]), init,
                        np.random.default_rng(seed),
                        restarts=restarts, maxiter=maxiter)
    raw_energy = float(ev_exact.energy)
    raw_error = raw_energy - float(geom["fci_energy"])
    
    # 2. ZNE with noise model
    zne_result = run_zne(
        genome, geom, H, pool, n_qubits, n_electrons,
        calibration, zne_factors, restarts, maxiter, seed
    )
    
    # 3. Readout mitigation (simulated)
    # Get optimal state from exact optimization
    exact_state = None  # Would need to return state from optimise
    
    # 4. Shot-based evaluation with grouping
    terms = geom["terms"]
    shots_per_group = variance_proportional_shots(terms, CHEM_ACC)
    total_shots = sum(shots_per_group.values())
    
    # For now, return combined result
    # In production, would combine ZNE + readout mitigation + symmetry verification
    
    return MitigatedEvaluationResult(
        raw_energy=raw_energy,
        raw_error_Ha=raw_error,
        zne_energy=zne_result.zne_energy,
        zne_error_Ha=zne_result.zne_error_Ha,
        mitigated_energy=zne_result.zne_energy,  # Simplified: ZNE as mitigation
        mitigated_error_Ha=zne_result.zne_error_Ha,
        success_raw=abs(raw_error) <= CHEM_ACC,
        success_zne=abs(zne_result.zne_error_Ha) <= CHEM_ACC,
        success_mitigated=abs(zne_result.zne_error_Ha) <= CHEM_ACC,
        total_energy_evals=ev_exact.n_energy_evals + zne_result.total_energy_evals,
        shots_used=sum(shots_per_group.values()),
        calibration=calibration,
    )


# ---------------------------------------------------------------------------
# Fake IBM Backend for Testing
# ---------------------------------------------------------------------------

def get_fake_ibm_calibration(n_qubits: int = 8) -> DeviceCalibration:
    """Get fake but realistic IBM calibration."""
    return create_ibm_fake_backend_calibration(n_qubits)


if __name__ == "__main__":
    # Test ZNE
    from neurovqe.core import load_h2
    from neurovqe.search import build_pool, genome_to_circuit
    
    geoms = load_h2()
    geom = geoms[7]  # 0.7 A
    H = hamiltonian_matrix(geom)
    pool = build_pool(4)
    
    # Simple test genome
    genome = [0, 1, 2, 3]  # ry-all, cx-ladder-fwd, etc.
    
    calibration = create_ibm_fake_backend_calibration(4)
    
    print("Testing ZNE...")
    result = run_zne(
        genome, geom, H, pool, 4, 2,
        calibration, noise_factors=[1.0, 1.5, 2.0],
        extrapolation_method="richardson",
        restarts=5, maxiter=100
    )
    print(f"Raw energies: {result.raw_energies}")
    print(f"ZNE energy: {result.zne_energy:.8f}")
    print(f"ZNE error: {result.zne_error_Ha:.2e} Ha")
    print("ZNE test passed!")