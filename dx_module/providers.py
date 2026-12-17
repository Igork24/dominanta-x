"""
Поставщики моделей: Claude, ChatGPT, Gemini, локальная заглушка и «файл».

Каждый поставщик умеет одно: complete(system, user) -> str.
Ключи API берутся из переменных окружения, в коде их нет.
Используется только стандартная библиотека (urllib), без SDK.
"""

import json
import os
import urllib.request
import urllib.error


class ProviderError(RuntimeError):
    pass


def _post_json(url, headers, body, timeout=120):
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="POST",
                                 headers={"Content-Type": "application/json", **headers})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:300]
        raise ProviderError(f"HTTP {e.code}: {detail}") from e
    except urllib.error.URLError as e:
        raise ProviderError(f"нет соединения: {e.reason}") from e


def _key(env_name):
    k = os.environ.get(env_name)
    if not k:
        raise ProviderError(f"не задан ключ API в переменной окружения {env_name}")
    return k


class Provider:
    name = "base"

    def __init__(self, model=None, api_key_env=None, max_tokens=1500, temperature=None):
        self.model = model
        self.api_key_env = api_key_env
        self.max_tokens = max_tokens
        self.temperature = temperature

    def complete(self, system: str, user: str) -> str:
        raise NotImplementedError


class AnthropicProvider(Provider):
    """Claude через Messages API."""
    name = "anthropic"
    URL = "https://api.anthropic.com/v1/messages"

    def complete(self, system, user):
        body = {"model": self.model, "max_tokens": self.max_tokens, "system": system,
                "messages": [{"role": "user", "content": user}]}
        if self.temperature is not None:
            body["temperature"] = self.temperature
        r = _post_json(self.URL, {"x-api-key": _key(self.api_key_env or "ANTHROPIC_API_KEY"),
                                  "anthropic-version": "2023-06-01"}, body)
        try:
            return "".join(b.get("text", "") for b in r["content"] if b.get("type") == "text")
        except (KeyError, TypeError) as e:
            raise ProviderError(f"неожиданный ответ Anthropic: {str(r)[:200]}") from e


class OpenAIProvider(Provider):
    """ChatGPT (модели OpenAI) через Chat Completions API."""
    name = "openai"
    URL = "https://api.openai.com/v1/chat/completions"

    def complete(self, system, user):
        body = {"model": self.model,
                "messages": [{"role": "system", "content": system},
                             {"role": "user", "content": user}]}
        if self.temperature is not None:
            body["temperature"] = self.temperature
        r = _post_json(self.URL, {"Authorization": "Bearer " + _key(self.api_key_env or "OPENAI_API_KEY")}, body)
        try:
            return r["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as e:
            raise ProviderError(f"неожиданный ответ OpenAI: {str(r)[:200]}") from e


class GeminiProvider(Provider):
    """Gemini через Generative Language API."""
    name = "gemini"
    URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

    def complete(self, system, user):
        body = {"systemInstruction": {"parts": [{"text": system}]},
                "contents": [{"role": "user", "parts": [{"text": user}]}],
                "generationConfig": {"maxOutputTokens": self.max_tokens}}
        if self.temperature is not None:
            body["generationConfig"]["temperature"] = self.temperature
        url = self.URL.format(model=self.model)
        r = _post_json(url, {"x-goog-api-key": _key(self.api_key_env or "GEMINI_API_KEY")}, body)
        try:
            return "".join(p.get("text", "") for p in r["candidates"][0]["content"]["parts"])
        except (KeyError, IndexError, TypeError) as e:
            raise ProviderError(f"неожиданный ответ Gemini: {str(r)[:200]}") from e


class FileProvider(Provider):
    """Ответы, подготовленные заранее (например, агентами Claude в ежедневной
    сводке): читает JSON-файл {"<агент>|<фаза>": "<текст ответа>"}.
    Позволяет запускать модуль без ключей API."""
    name = "file"

    def __init__(self, path, agent_name, **kw):
        super().__init__(**kw)
        self.path, self.agent_name = path, agent_name
        self.phase = "generate"
        self.qid = None

    def complete(self, system, user):
        with open(self.path, encoding="utf-8") as f:
            answers = json.load(f)
        # сначала ответ на конкретный вопрос «<ID>|<агент>|<фаза>», затем общий «<агент>|<фаза>»
        keys = ([f"{self.qid}|{self.agent_name}|{self.phase}"] if self.qid else []) + \
               [f"{self.agent_name}|{self.phase}"]
        key = next((k for k in keys if k in answers), None)
        if key is None:
            raise ProviderError(f"в {self.path} нет ответа для {keys[0]}")
        a = answers[key]
        return a if isinstance(a, str) else json.dumps(a, ensure_ascii=False)


class MockProvider(Provider):
    """Детерминированная заглушка для тестов и демонстрации без сети."""
    name = "mock"

    def __init__(self, probability=0.5, shift_on_discuss=0.0, argument="", **kw):
        super().__init__(**kw)
        self.p, self.shift, self.argument = probability, shift_on_discuss, argument
        self.phase = "generate"

    def complete(self, system, user):
        p = self.p + (self.shift if self.phase == "discuss" else 0.0)
        p = min(0.99, max(0.01, p))
        if "Арбитр" in system:
            return json.dumps({"decision": "SWITCH", "dominant": None, "confidence": 0.5,
                               "flags": [], "reasoning": "заглушка арбитра"}, ensure_ascii=False)
        return json.dumps({"probability": round(p, 3), "confidence": 0.6,
                           "argument": self.argument or f"заглушка: оценка {p:.2f}",
                           "key_points": ["тест"]}, ensure_ascii=False)


PROVIDERS = {"anthropic": AnthropicProvider, "openai": OpenAIProvider,
             "gemini": GeminiProvider, "file": FileProvider, "mock": MockProvider}


def make_provider(cfg: dict, agent_name: str):
    kind = cfg.get("provider", "mock")
    if kind not in PROVIDERS:
        raise ValueError(f"неизвестный поставщик {kind}; доступны: {', '.join(PROVIDERS)}")
    kw = {k: v for k, v in cfg.items() if k not in ("provider", "name", "role")}
    if kind == "file":
        return FileProvider(kw.pop("path"), agent_name, **kw)
    return PROVIDERS[kind](**kw)
