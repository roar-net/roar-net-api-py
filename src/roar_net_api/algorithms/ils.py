# SPDX-FileCopyrightText: © 2026 David Sedlák, Radim Pokorný
#
# SPDX-License-Identifier: Apache-2.0
from collections.abc import Callable
from logging import getLogger
from time import perf_counter
from typing import Any, Protocol, TypeVar

from ..operations import (
    SupportsApplyMove,
    SupportsCopySolution,
    SupportsLocalNeighbourhood,
    SupportsObjectiveValue,
    SupportsObjectiveValueIncrement,
    SupportsRandomMove,
    SupportsRandomMovesWithoutReplacement,
)
from .first_improvement import first_improvement

log = getLogger(__name__)


class _Solution(SupportsCopySolution, SupportsObjectiveValue, Protocol): ...


_TSolution = TypeVar("_TSolution", bound=_Solution)


class _Move(SupportsApplyMove[_TSolution], SupportsObjectiveValueIncrement[_TSolution], Protocol): ...


class _Neighbourhood(
    SupportsRandomMove[_TSolution, _Move[_TSolution]],
    SupportsRandomMovesWithoutReplacement[_TSolution, _Move[_TSolution]],
    Protocol,
): ...


class _Problem(SupportsLocalNeighbourhood[_Neighbourhood[_TSolution]], Protocol): ...


_TProblem = TypeVar("_TProblem", bound=_Problem[Any])


class RandomWalkPerturbation:
    def __init__(self, steps: int) -> None:
        self.steps = steps

    def __call__(self, problem: _Problem[_TSolution], solution: _TSolution) -> _TSolution:
        neighborhood = problem.local_neighbourhood()
        for _ in range(self.steps):
            move = neighborhood.random_move(solution)
            if move is None:
                break
            solution = move.apply_move(solution)

        return solution


class GreedyAcceptance:
    def __init__(self) -> None: ...

    def __call__(self, current_objective_value: float, new_objective_value: float) -> bool:
        return new_objective_value <= current_objective_value


def ils(
    problem: _TProblem,
    solution: _TSolution,
    budget: float,
    local_search: Callable[[_TProblem, _TSolution], _TSolution] = first_improvement,
    perturbation: Callable[[_TProblem, _TSolution], _TSolution] | None = None,
    acceptance: Callable[[float, float], bool] | None = None,
) -> _TSolution:
    """
    Iterated Local Search (ILS) algorithm following the framework as described by [1].
    [1] Lourenço, H.R., Martin, O.C., Stützle, T. (2019). Iterated Local Search: Framework and
        Applications. In: Gendreau, M., Potvin, JY. (eds) Handbook of Metaheuristics.
        International Series in Operations Research & Management Science, vol 272. Springer,
        Cham. https://doi.org/10.1007/978-3-319-91086-4_5

    :param problem: The problem instance.
    :param solution: The initial solution.
    :param budget: The time limit in seconds. Initial local_search and each ILS iteration starts only
           while time budget remains, but an iteration already in progress is allowed to finish and
           is not forcefully interrupted, so total runtime may exceed the budget in some cases especially
           for time intensive local search procedures.
    :param local_search: The local search algorithm to use, defaults to first_improvement.
    :param perturbation: The perturbation function to use, defaults to a random walk of 10 steps.
    :param acceptance: The acceptance criterion to use, defaults to greedy non-worsening acceptance.
    :return: The best solution found.
    """
    perturbation = perturbation or RandomWalkPerturbation(steps=10)
    acceptance = acceptance or GreedyAcceptance()

    deadline = perf_counter() + budget
    if not perf_counter() < deadline:
        return solution

    solution = local_search(problem, solution)
    current = best = solution
    current_obj = best_obj = current.objective_value()
    assert current_obj is not None and best_obj is not None

    while perf_counter() < deadline:
        candidate = local_search(problem, perturbation(problem, current.copy_solution()))
        candidate_obj = candidate.objective_value()
        assert candidate_obj is not None

        if candidate_obj < best_obj:
            best = candidate
            best_obj = candidate_obj
            log.info(f"Best solution: {best_obj}")

        if acceptance(current_obj, candidate_obj):
            current = candidate
            current_obj = candidate_obj

    return best
