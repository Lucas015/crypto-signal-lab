"""Strategy plugins.

Importing this package registers the built-ins. Third-party strategies register the same
way: decorate with :func:`register` and import the module.

The roster covers the model families a spot-check survey should include, so that
`compare_strategies` produces a real comparison rather than one model reported next to a
dummy classifier.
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
from csl.strategies.sklearn_models import (
    AdaBoostDirection,
    DecisionTreeDirection,
    GradientBoostingDirection,
    KNeighboursDirection,
    LinearDiscriminantDirection,
    LogisticDirection,
    NaiveBayesDirection,
    NeuralNetDirection,
    SklearnDirection,
)

#: The families to compare when surveying rather than testing one idea. Excludes the
#: deliberately leaky demonstration, which belongs beside them only when the point being
#: made is about leakage.
SURVEY = (
    "logistic",
    "lda",
    "knn",
    "cart",
    "naive_bayes",
    "mlp",
    "adaboost",
    "gbm",
    "rf_direction",
    "sma_crossover",
)

__all__ = [
    "SURVEY",
    "AdaBoostDirection",
    "DecisionTreeDirection",
    "GradientBoostingDirection",
    "KNeighboursDirection",
    "LeakyForestDemo",
    "LinearDiscriminantDirection",
    "LogisticDirection",
    "NaiveBayesDirection",
    "NeuralNetDirection",
    "RandomForestDirection",
    "RuleStrategy",
    "SklearnDirection",
    "SmaCrossover",
    "Strategy",
    "available_strategies",
    "get_strategy",
    "register",
]
