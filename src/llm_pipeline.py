"""LLM prompt formatting, response cleaning, model routing, and sentence streaming."""
from __future__ import annotations

import asyncio
import logging
import re
import threading
from typing import Any, Awaitable, Callable, Dict, List, Optional, Sequence, Tuple

TEMPLATE_ARTIFACTS: Tuple[str, ...] = (
    "<|start_header_id|>assistant<|end_header_id|>",
    "<|start_header_id|>system<|end_header_id|>",
    "<|start_header_id|>user<|end_header_id|>",
    "<|eot_id|>",
    "<|begin_of_text|>",
    "<|end_of_text|>",
    "<|im_start|>assistant",
    "<|im_start|>system",
    "<|im_start|>user",
    "<|im_start|>",
    "<|im_end|>",
    "<start_of_turn>model",
    "<start_of_turn>assistant",
    "<start_of_turn>system",
    "<start_of_turn>user",
    "<start_of_turn>",
    "<end_of_turn>",
    "<bos>",
    "<eos>",
)

SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+|\n+")
FALLBACK_ERROR_RESPONSE = "I'm sorry, I couldn't process that request."
_TIMEOUT_SENTINEL = object()


def _consume_task_exception(task: asyncio.Task[Any]) -> None:
    """Consume exceptions on abandoned background tasks to avoid asyncio warnings."""
    if not task.cancelled():
        try:
            task.exception()
        except BaseException:
            pass


def clean_llm_response(response_text: str) -> str:
    """Clean LLM response by removing template tags, Q&A prefixes, and follow-ups."""
    response_text = response_text.strip()

    # For Q&A format, extract only the first answer
    if response_text.startswith("A: "):
        response_text = response_text[3:]

    # Stop at the first occurrence of a new question or hallucinated user turn
    if "\nQ:" in response_text:
        response_text = response_text.split("\nQ:")[0]
    if "\n\nQ:" in response_text:
        response_text = response_text.split("\n\nQ:")[0]
    if "\n<start_of_turn>user" in response_text:
        response_text = response_text.split("\n<start_of_turn>user")[0]

    for artifact in TEMPLATE_ARTIFACTS:
        response_text = response_text.replace(artifact, "")

    response_text = response_text.strip()
    while "\n\n" in response_text:
        response_text = response_text.replace("\n\n", "\n")

    return response_text


def build_llm_options(config: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    """Build system prompt and Ollama generation options from configuration."""
    llm_config = config.get("llm", {})
    system_prompt = llm_config.get("system_prompt", "You are a helpful voice assistant.")
    options: Dict[str, Any] = {
        "num_predict": llm_config.get("max_tokens", 500),
        "temperature": llm_config.get("temperature", 0.7),
        "top_p": llm_config.get("top_p", 0.9),
        "repeat_penalty": 1.1,
        "top_k": llm_config.get("top_k", 20),
    }
    if "min_p" in llm_config:
        options["min_p"] = llm_config["min_p"]

    context_settings = llm_config.get("context_settings", {})
    if "num_ctx" in context_settings:
        options["num_ctx"] = context_settings["num_ctx"]
    if "num_batch" in context_settings:
        options["num_batch"] = context_settings["num_batch"]

    return system_prompt, options


def build_chat_messages(system_prompt: str, user_text: str) -> List[Dict[str, str]]:
    """Build Ollama chat messages list from system prompt and user query."""
    messages: List[Dict[str, str]] = []
    if system_prompt and system_prompt.strip():
        messages.append({"role": "system", "content": system_prompt.strip()})
    messages.append({"role": "user", "content": user_text})
    return messages


def format_gemma_prompt(system_prompt: str, user_text: str) -> str:
    """Wrap system prompt and user query in Gemma chat turn delimiters."""
    return (
        f"<bos><start_of_turn>system\n{system_prompt}<end_of_turn>\n"
        f"<start_of_turn>user\n{user_text}<end_of_turn>\n"
        f"<start_of_turn>model\n"
    )


def extract_chunk_text(chunk: Any) -> str:
    """Extract token text from an Ollama chat or generate chunk/response (dict or object)."""
    if isinstance(chunk, dict):
        message = chunk.get("message")
        if isinstance(message, dict):
            return message.get("content", "") or ""
        if message is not None:
            return getattr(message, "content", "") or ""
        return chunk.get("response", "") or ""

    message = getattr(chunk, "message", None)
    if message is not None:
        if isinstance(message, dict):
            return message.get("content", "") or ""
        return getattr(message, "content", "") or ""
    return getattr(chunk, "response", "") or ""


def split_buffered_sentences(
    buf: str,
    cleaner: Callable[[str], str] = clean_llm_response,
) -> Tuple[List[str], str, bool]:
    """Split accumulated streaming text on sentence boundaries.

    Returns ``(completed_sentences, remainder, stopped_at_question)``.
    When ``stopped_at_question`` is True, the buffer has been truncated before
    ``\\nQ:`` and the caller should stop consuming the stream and flush ``remainder``.
    """
    if "\nQ:" in buf:
        return [], buf.split("\nQ:", 1)[0], True

    parts = SENTENCE_BOUNDARY_RE.split(buf)
    if len(parts) <= 1:
        return [], buf, False

    emitted: List[str] = []
    for seg in parts[:-1]:
        cleaned = cleaner(seg)
        if cleaned:
            emitted.append(cleaned)
    return emitted, parts[-1], False


def select_available_model(
    current_model: str,
    available_models: Sequence[str],
) -> Tuple[str, bool]:
    """Select the configured model if present, else fall back to the first available.

    Returns ``(selected_model, fell_back)``. Raises RuntimeError if no models exist.
    """
    if current_model in available_models:
        return current_model, False
    if available_models:
        return available_models[0], True
    raise RuntimeError("No Ollama models available")


def next_model_in_cycle(
    current_model: str,
    available_models: Sequence[str],
) -> Optional[Tuple[str, str]]:
    """Return ``(next_model, spoken_base_name)`` or None when fewer than 2 models exist."""
    if len(available_models) < 2:
        return None
    if current_model in available_models:
        current_idx = available_models.index(current_model)
        next_idx = (current_idx + 1) % len(available_models)
    else:
        next_idx = 0
    next_model = available_models[next_idx]
    spoken_name = next_model.split(":")[0]
    return next_model, spoken_name


async def stream_llm_sentences(
    ollama_client: Any,
    model: str,
    prompt: str,
    options: Dict[str, Any],
    on_sentence: Callable[[str], Awaitable[Any]],
    clean_fn: Callable[[str], str] = clean_llm_response,
    logger: Optional[logging.Logger] = None,
    messages: Optional[Sequence[Dict[str, str]]] = None,
    llm_timeout: Optional[float] = None,
) -> str:
    """Stream tokens from Ollama chat API and dispatch cleaned sentences to ``on_sentence``."""
    loop = asyncio.get_running_loop()
    sentence_queue: asyncio.Queue[Any] = asyncio.Queue()
    collected: List[str] = []
    stop_event = threading.Event()
    effective_messages = (
        list(messages)
        if messages is not None
        else [{"role": "user", "content": prompt}]
    )

    def producer() -> None:
        buf = ""
        try:
            stream = ollama_client.chat(
                model=model,
                messages=effective_messages,
                options=options,
                stream=True,
            )
            for chunk in stream:
                if stop_event.is_set():
                    break
                token = extract_chunk_text(chunk)
                if not token:
                    continue
                buf += token
                emitted, buf, stopped = split_buffered_sentences(buf, cleaner=clean_fn)
                for sentence in emitted:
                    collected.append(sentence)
                    loop.call_soon_threadsafe(sentence_queue.put_nowait, sentence)
                if stopped:
                    break
            if not stop_event.is_set():
                tail = clean_fn(buf)
                if tail:
                    collected.append(tail)
                    loop.call_soon_threadsafe(sentence_queue.put_nowait, tail)
        except Exception as exc:
            if logger:
                logger.error(f"❌ Streaming LLM failed: {exc}")
            if not collected and not stop_event.is_set():
                loop.call_soon_threadsafe(sentence_queue.put_nowait, FALLBACK_ERROR_RESPONSE)
        finally:
            loop.call_soon_threadsafe(sentence_queue.put_nowait, None)

    prod_task = asyncio.create_task(asyncio.to_thread(producer))
    prod_task.add_done_callback(_consume_task_exception)

    async def watch_producer() -> None:
        if llm_timeout is not None:
            try:
                await asyncio.wait_for(asyncio.shield(prod_task), timeout=llm_timeout)
            except asyncio.TimeoutError:
                stop_event.set()
                await sentence_queue.put(_TIMEOUT_SENTINEL)
                raise
        else:
            await prod_task

    watcher_task = asyncio.create_task(watch_producer())
    watcher_task.add_done_callback(_consume_task_exception)

    finished_cleanly = False
    try:
        while True:
            sentence = await sentence_queue.get()
            if sentence is _TIMEOUT_SENTINEL:
                await watcher_task
            if sentence is None:
                finished_cleanly = True
                break
            await on_sentence(sentence)
        await watcher_task
    finally:
        stop_event.set()
        if not watcher_task.done():
            watcher_task.cancel()
        if finished_cleanly and prod_task.done():
            await prod_task

    return " ".join(collected)
