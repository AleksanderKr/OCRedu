"""Correction with a local model served by Ollama."""

from __future__ import annotations

from dataclasses import dataclass

from ocredu.llm.base import CORRECTORS, Corrector


@CORRECTORS.add
@dataclass
class OllamaCorrector(Corrector):
    """Use any model installed in Ollama."""

    name = "ollama"
    model: str = "llama3.1:8b"
    host: str | None = None
    num_ctx: int = 4096
    timeout: float = 300
    keep_alive: str = "10m"

    @classmethod
    def available(cls) -> bool:
        """Tell whether the ollama library is installed."""
        try:
            import ollama
        except ImportError:
            return False
        return True

    def complete(self, system: str, user: str) -> str:
        """Ask the model and explain the most common errors."""
        import ollama

        try:
            response = ollama.Client(host=self.host, timeout=self.timeout).chat(
                model=self.model,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                options={"temperature": self.temperature, "seed": self.seed, "num_ctx": self.num_ctx},
                keep_alive=self.keep_alive,
            )
        except ollama.ResponseError as error:
            if error.status_code == 404:
                raise RuntimeError(f"Model {self.model!r} not found. Run: ollama pull {self.model}") from error
            raise RuntimeError(f"Ollama error: {error}") from error
        except ConnectionError as error:
            raise RuntimeError("Cannot connect to Ollama. Start it with: ollama serve") from error
        return response["message"]["content"]
