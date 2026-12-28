"""Inspect portable initialization requests offline. Pass --submit to run jobs."""
import argparse
import json

from scipy.sparse import csr_matrix

from q_alchemy.initialize import (
    DeterminantState, EvolvedState, ExcitationSubspace, ExplicitSubspace, FermionicState,
    GroundState, OperatorState, ParticleNumberSubspace, SubspaceState,
    q_alchemy_as_qasm, q_alchemy_as_qasm_parallel_states,
)


def examples():
    # The three coefficients correspond to labels 6, 3 and 5 in that order.
    ordered = SubspaceState([.6, .8j, 0], ExplicitSubspace(3, [6, 3, 5]))
    # Three orbitals with one particle. Increasing labels are 1, 2, 4.
    fixed = SubspaceState([.6, 0, .8], ParticleNumberSubspace(3, 1))
    # Each CI row labels an alpha mask and each column labels a beta mask.
    ci = DeterminantState.from_ci(
        2, csr_matrix([[.6, 0], [0, .8]]), alpha_masks=[1, 2], beta_masks=[2, 1],
        ordering="interleaved",
    )
    # Generate a normalized superposition of two configurations.
    action = OperatorState({"I": 1, "0X1X": 1j}, "000", normalize=True)
    hopping = FermionicState({"+_2 -_0": 1}, "011")

    # Project a Hamiltonian and apply a small kick to its ground state.
    space = ExcitationSubspace(4, 1, "00", active_qubits=[0, 1])
    h = {"0Z": -1., "1Z": -.8, "2Z": -.5, "3Z": -.3, "0X2X": .1}
    ground = GroundState(h, space, mode="csr")
    kicked = EvolvedState({"0Y": .5, "1X": .25}, ground, .05, space, mode="matrix_free")
    target = kicked.with_conversion(amplitude_tolerance=1e-14, normalize=True)
    return dict(ordered=ordered, fixed=fixed, ci=ci, action=action, hopping=hopping, target=target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submit", action="store_true", help="Submit one state and one batch")
    args = parser.parse_args()
    states = examples()
    for name, state in states.items():
        payload = json.dumps(state.to_dict(), separators=(",", ":"), allow_nan=False)
        print(name, state.num_qubits, "qubits,", len(payload.encode()), "bytes")
    if not args.submit:
        return
    qasm, summary = q_alchemy_as_qasm(states["target"], return_summary=True, max_fidelity_loss=1e-3)
    print(qasm)
    print(summary["conversion"])
    batch = [states["ordered"], states["action"], states["hopping"]]
    circuits, summaries = q_alchemy_as_qasm_parallel_states(batch, {}, return_summary=True)
    for circuit, summary in zip(circuits, summaries):
        print(summary["conversion"], len(circuit), "QASM characters")


if __name__ == "__main__":
    main()
