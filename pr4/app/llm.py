import os
import time
import json
from pathlib import Path
from typing import Dict, Any, List, Optional

import tiktoken
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import ValidationError

from .schema import SupportAssistantResponse, TicketTopic, TelemetryData, ChatResponsePayload

load_dotenv()

MODEL_NAME = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
MAX_HISTORY_TOKENS = int(os.getenv("MAX_HISTORY_TOKENS", "1200"))

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Сховище діалогів у пам'яті: session_id -> {"messages": [...], "ticket_state": {...}}
SESSIONS: Dict[str, Dict[str, Any]] = {}


def load_knowledge_base() -> str:
    # Шукаємо context.md у корені pr4/
    context_path = Path(__file__).resolve().parent.parent / "context.md"
    if context_path.exists():
        return context_path.read_text(encoding="utf-8")
    return "Правила підтримки відсутні. Переводь усі запити на оператора."


KNOWLEDGE_BASE = load_knowledge_base()


def count_tokens(text: str, model: str = MODEL_NAME) -> int:
    try:
        encoding = tiktoken.encoding_for_model(model)
    except KeyError:
        encoding = tiktoken.get_encoding("cl100k_base")
    return len(encoding.encode(text))


def trim_history_to_budget(messages: List[Dict[str, str]], max_tokens: int) -> List[Dict[str, str]]:
    """Обрізає старі повідомлення, щоб історія вміщувалась у бюджет токенів."""
    trimmed = []
    current_tokens = 0
    for msg in reversed(messages):
        msg_tokens = count_tokens(msg["content"]) + 4
        if current_tokens + msg_tokens > max_tokens:
            break
        trimmed.append(msg)
        current_tokens += msg_tokens
    return list(reversed(trimmed))


def build_system_prompt(ticket_state: Dict[str, Any]) -> str:
    state_json = json.dumps(ticket_state, ensure_ascii=False)
    return f"""Ти — ввічливий AI-помічник служби підтримки.
Твоє завдання — вести діалог з клієнтом, відповідати за БАЗОЮ ЗНАНЬ та заповнювати структуровану картку звернення.

БАЗА ЗНАНЬ (context.md):
{KNOWLEDGE_BASE}

ПОТОЧНИЙ СТАН КАРТКИ ЗВЕРНЕННЯ (накопичений з попередніх реплік):
{state_json}

ОБОВ'ЯЗКОВІ ПРАВИЛА:
1. Пам'ять розмови: Якщо номер замовлення (`order_id`) вже був названий раніше (є в історії або в ПОТОЧНОМУ СТАНІ КАРТКИ), НЕ перепитуй його повторно. Обов'язково передавай цей `order_id` у кожній наступній відповіді.
2. Робота за правилами: Відповідай виключно на основі БАЗИ ЗНАНЬ. Якщо правила про це мовчать — не вигадуй відповідь! Встанови `is_grounded_in_rules = false` та `escalate_to_human = true`.
3. Уточнення: Якщо для вирішення питання за правилами не вистачає номера замовлення або деталей — встанови `needs_clarification = true` і ввічливо запитай.
"""


def process_chat_turn(session_id: str, user_message: str) -> ChatResponsePayload:
    if session_id not in SESSIONS:
        SESSIONS[session_id] = {
            "messages": [],
            "ticket_state": {
                "topic": TicketTopic.OTHER.value,
                "order_id": None,
                "is_grounded_in_rules": True,
                "needs_clarification": False,
                "escalate_to_human": False,
            },
        }

    session = SESSIONS[session_id]
    session["messages"].append({"role": "user", "content": user_message})

    bounded_history = trim_history_to_budget(session["messages"], MAX_HISTORY_TOKENS)
    system_prompt = build_system_prompt(session["ticket_state"])
    api_messages = [{"role": "system", "content": system_prompt}] + bounded_history

    start_time = time.perf_counter()
    validation_passed = False
    parsed_result: Optional[SupportAssistantResponse] = None
    usage = {"prompt": 0, "completion": 0, "total": 0}

    # До 2 спроб отримати валідну структуру перед відправкою на веб-рівень
    for attempt in range(2):
        try:
            completion = client.beta.chat.completions.parse(
                model=MODEL_NAME,
                messages=api_messages,
                response_format=SupportAssistantResponse,
                temperature=0.2,
            )
            if completion.usage:
                usage["prompt"] += completion.usage.prompt_tokens
                usage["completion"] += completion.usage.completion_tokens
                usage["total"] += completion.usage.total_tokens

            candidate = completion.choices[0].message.parsed
            if candidate is None or not candidate.reply_text.strip():
                raise ValueError("Модель повернула порожній об'єкт або порожній reply_text.")

            # Додаткова перевірка через Pydantic model_validate
            parsed_result = SupportAssistantResponse.model_validate(candidate.model_dump())
            validation_passed = True
            break

        except (ValidationError, ValueError, Exception) as err:
            if attempt == 0:
                api_messages.append({
                    "role": "system",
                    "content": f"Помилка валідації схеми: {err}. Поверни коректний JSON за схемою."
                })
            else:
                # Безпечний fallback: невалідний результат ніколи не дійде до фронтенду як є
                parsed_result = SupportAssistantResponse(
                    reply_text="Вибачте, виникла технічна помилка обробки. Я вже передаю звернення оператору.",
                    topic=TicketTopic(session["ticket_state"].get("topic", "other")),
                    is_grounded_in_rules=False,
                    needs_clarification=False,
                    escalate_to_human=True,
                    order_id=session["ticket_state"].get("order_id"),
                )
                validation_passed = False

    latency_ms = int((time.perf_counter() - start_time) * 1000)

    # Зберігаємо знайдений номер замовлення, щоб він не затерся у наступних репліках
    if parsed_result.order_id:
        session["ticket_state"]["order_id"] = parsed_result.order_id
    elif session["ticket_state"]["order_id"]:
        parsed_result.order_id = session["ticket_state"]["order_id"]

    session["ticket_state"].update({
        "topic": parsed_result.topic.value,
        "is_grounded_in_rules": parsed_result.is_grounded_in_rules,
        "needs_clarification": parsed_result.needs_clarification,
        "escalate_to_human": parsed_result.escalate_to_human,
    })

    # В історію зберігаємо лише текст відповіді асистента
    session["messages"].append({"role": "assistant", "content": parsed_result.reply_text})

    return ChatResponsePayload(
        assistant_data=parsed_result,
        telemetry=TelemetryData(
            model=MODEL_NAME,
            latency_ms=latency_ms,
            prompt_tokens=usage["prompt"],
            completion_tokens=usage["completion"],
            total_tokens=usage["total"],
            history_messages_kept=len(bounded_history),
            validation_passed=validation_passed,
        ),
    )


def reset_session_data(session_id: str) -> None:
    SESSIONS.pop(session_id, None)