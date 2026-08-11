"""Strategy plugins.

Importing this package registers the built-ins. Third-party strategies register
themselves the same way — decorate with :func:`register` and import the module.
"""

from csl.strategies.base import (
    RuleStrategy,
    Strategy,
    available_strategies,
    get_strategy,
    register,
)
from csl.strategies.crossover import SmaCrossover
from csl.strategies.forest import LeakyForestDemo, RandomForestDirection

__all__ = [
    "LeakyForestDemo",
    "RandomForestDirection",
    "RuleStrategy",
    "SmaCrossover",
    "Strategy",
    "available_strategies",
    "get_strategy",
    "register",
]
