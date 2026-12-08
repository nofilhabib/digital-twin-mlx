"""Hardware-accelerated Apple MLX inference adapter and dual-mode autonomous agent."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from typing import Any, Protocol

from .filtering import PersonaPolicy, StyleEnforcer
from .wal_poller import PolledMessage, WALMessagePoller


class InferenceBackend(Protocol):
    """Protocol implemented by local MLX or deterministic test inference engines."""

    def generate_reply(self, messages: list[dict[str, str]], *, max_tokens: int = 200) -> str:
        ...


class MessageDispatcher(Protocol):
    """Outbound delivery adapter separating inference logic from OS automation."""

    def send(self, text: str, recipient: str) -> None:
        ...


class MLXInferenceEngine:
    """Lazy-loading Apple MLX (`mlx_lm`) inference wrapper for local Apple Silicon execution."""

    def __init__(self, model_path: str) -> None:
        self.model_path = model_path
        self._model: Any = None
        self._tokenizer: Any = None

    def load(self) -> None:
        from mlx_lm import load

        loaded = load(self.model_path)
        self._model = loaded[0]
        self._tokenizer = loaded[1]

    def generate_reply(self, messages: list[dict[str, str]], *, max_tokens: int = 200) -> str:
        if self._model is None or self._tokenizer is None:
            self.load()
        from mlx_lm import generate

        tokenizer = self._tokenizer
        assert tokenizer is not None
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        reply = str(
            generate(
                self._model,
                tokenizer,
                prompt=prompt,
                max_tokens=max_tokens,
                verbose=False,
            )
        )
        return reply


@dataclass
class DeterministicMockBackend:
    """In-memory deterministic inference backend for CI and integration tests."""

    canned_reply: str = "On it, running the check now."
    recorded_prompts: list[list[dict[str, str]]] = field(default_factory=list)

    def generate_reply(self, messages: list[dict[str, str]], *, max_tokens: int = 200) -> str:
        self.recorded_prompts.append(messages)
        return self.canned_reply


@dataclass
class DryRunDispatcher:
    """Safe default dispatcher recording outbound responses without touching system apps."""

    sent_messages: list[tuple[str, str]] = field(default_factory=list)

    def send(self, text: str, recipient: str) -> None:
        self.sent_messages.append((recipient, text))


class AppleScriptDispatcher:
    """Opt-in macOS Messages automation passing payloads via argv (zero script injection)."""

    _APPLESCRIPT = (
        "on run argv\n"
        "    set msgText to item 1 of argv\n"
        "    set targetBuddy to item 2 of argv\n"
        '    tell application "Messages" to send msgText to participant targetBuddy of account 1\n'
        "end run"
    )

    def send(self, text: str, recipient: str) -> None:
        subprocess.run(
            ["osascript", "-e", self._APPLESCRIPT, "--", text, recipient],
            check=True,
            capture_output=True,
            text=True,
        )


@dataclass(frozen=True)
class AgentDispatchRecord:
    """Structured record of one agent decision and generated response."""

    trigger_mode: str
    input_text: str
    output_text: str
    guid: str


class DigitalTwinAgent:
    """Dual-mode autonomous agent polling SQLite WAL and enforcing persona style rules."""

    def __init__(
        self,
        poller: WALMessagePoller,
        backend: InferenceBackend,
        dispatcher: MessageDispatcher | None = None,
        *,
        policy: PersonaPolicy | None = None,
        twin_trigger: str = "@twin",
        assistant_trigger: str = "@assistant",
    ) -> None:
        self.poller = poller
        self.backend = backend
        self.dispatcher: MessageDispatcher = dispatcher or DryRunDispatcher()
        self.policy = policy or PersonaPolicy()
        self.style = StyleEnforcer(self.policy)
        self.twin_trigger = twin_trigger.lower()
        self.assistant_trigger = assistant_trigger.lower()

    def build_prompt_messages(
        self, message: PolledMessage
    ) -> tuple[str | None, list[dict[str, str]]]:
        lowered = message.content.strip().lower()
        mode: str | None = None
        if lowered.startswith(self.twin_trigger):
            mode = "TWIN_MODE"
            system_prompt = (
                f"You are {self.policy.persona_name}. Reply concisely, directly, and in lowercase."
            )
        elif lowered.startswith(self.assistant_trigger):
            mode = "ASSISTANT_MODE"
            system_prompt = (
                "You are a concise technical assistant. Use prior thread context accurately."
            )
        else:
            return None, []

        clean_input = self.style.strip_trigger_prefix(message.content)
        context = self.poller.context_window(exclude_guid=message.guid)
        prompt = [{"role": "system", "content": system_prompt}, *context]
        if clean_input:
            prompt.append({"role": "user", "content": clean_input})
        return mode, prompt

    def process_tick(self, *, max_tokens: int = 200) -> list[AgentDispatchRecord]:
        """Executes a single non-blocking WAL poll, inference, and dispatch pass."""
        new_messages = self.poller.poll_once()
        records: list[AgentDispatchRecord] = []

        for msg in new_messages:
            mode, prompt_messages = self.build_prompt_messages(msg)
            if mode is None:
                continue

            raw_reply = self.backend.generate_reply(prompt_messages, max_tokens=max_tokens)
            first_line = raw_reply.strip().splitlines()[0] if raw_reply.strip() else ""
            if mode == "TWIN_MODE":
                output = self.style.normalize_output(first_line)
            else:
                output = first_line.strip().strip('"').strip()

            if not output:
                continue

            self.dispatcher.send(output, self.poller.target_handle)
            records.append(
                AgentDispatchRecord(
                    trigger_mode=mode,
                    input_text=self.style.strip_trigger_prefix(msg.content),
                    output_text=output,
                    guid=msg.guid,
                )
            )
        return records
