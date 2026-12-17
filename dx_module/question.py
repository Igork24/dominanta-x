"""Структуры данных модуля: вопрос, прогноз агента, итог прогона."""

from dataclasses import dataclass, field, asdict
from datetime import date
from typing import Optional, List, Dict


@dataclass
class Question:
    """Вопрос с проверяемым исходом «да/нет».

    text      — что прогнозируем («Будет ли …»)
    criteria  — как именно проверяется исход: кто и где его зафиксирует
    deadline  — дата, до которой событие должно произойти (ГГГГ-ММ-ДД)
    topic     — тема (для точности агентов по темам)
    base_rate — базовая частота, если известна (доля 0–1)
    """
    text: str
    criteria: str
    deadline: str
    topic: str = "общая"
    base_rate: Optional[float] = None
    id: Optional[str] = None
    created: str = field(default_factory=lambda: date.today().isoformat())

    def validate(self):
        if not self.text.strip():
            raise ValueError("пустой текст вопроса")
        if not self.criteria.strip():
            raise ValueError("нужен критерий проверки: кто и где зафиксирует исход")
        date.fromisoformat(self.deadline)
        if self.base_rate is not None and not 0 <= self.base_rate <= 1:
            raise ValueError("базовая частота — доля от 0 до 1")

    def to_dict(self):
        return asdict(self)


@dataclass
class AgentForecast:
    """Ответ одного агента в одной фазе."""
    agent: str
    phase: str                 # "generate" или "discuss"
    probability: Optional[float]
    confidence: float = 0.5
    argument: str = ""
    key_points: List[str] = field(default_factory=list)
    error: Optional[str] = None  # если агент не ответил или ответ не разобран

    @property
    def ok(self):
        return self.error is None and self.probability is not None


@dataclass
class RunResult:
    """Итог прогона вопроса через Dominanta X."""
    question: Question
    run_id: str
    first: Dict[str, AgentForecast]
    final: Dict[str, AgentForecast]
    weights: Dict[str, float]
    p_ensemble: Optional[float]
    dominant: Optional[str]
    p_dominant: Optional[float]
    decision: str
    arbiter: Dict
    spread: Optional[float]
    notes: List[str] = field(default_factory=list)
