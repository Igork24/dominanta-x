"""
Dominanta X — аналитический модуль прогнозирования.

Любой вопрос с проверяемым исходом проходит цикл Dominanta X:

    GENERATE   независимые прогнозы агентов (Claude, ChatGPT, Gemini, …)
    DISCUSS    «задержка Каминского»: агенты видят доводы друг друга
               (анонимно) и могут пересмотреть оценку
    SCORE      веса агентов по их прошлой точности (оценка Брайера)
    ARBITRATE  арбитр выбирает доминантную интерпретацию D_x(t)
               (HOLD / SWITCH / FREEZE)
    AGGREGATE  сводная вероятность ансамбля
    LEARN      после исхода — пересчёт точности и весов

Все прогнозы и исходы хранятся в журнале (SQLite), поэтому модуль
учится на собственной истории.
"""

__version__ = "0.1.0"

from .question import Question, AgentForecast, RunResult  # noqa: F401
from .engine import Engine  # noqa: F401
from .ledger import Ledger  # noqa: F401
