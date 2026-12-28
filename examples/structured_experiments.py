"""Preview a structured request offline. Pass --submit to run two hosted jobs."""
import argparse

from q_alchemy import (
    DeterminantState, FeasibilityRequest, FeasibilityService, QuantumExperiment,
    QuantumIOService, SolutionCriteria,
)

target = DeterminantState(4, [((0, 1), 0.6), ((2, 3), 0.8j)])
experiment = QuantumExperiment(target=target)
request = FeasibilityRequest(
    criteria=SolutionCriteria.common(min_final_state_fidelity=0.999),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--submit", action="store_true", help="submit both service jobs")
    args = parser.parse_args()
    print(experiment.to_json(indent=2))
    if not args.submit:
        return

    with QuantumIOService() as service:
        report = service.preflight(experiment).result()
        print(report.preparation.metadata["conversion"])

    with FeasibilityService() as service:
        assessment = service.analyze(experiment, request).result()
        print(assessment.recommendation.compute.value)


if __name__ == "__main__":
    main()
