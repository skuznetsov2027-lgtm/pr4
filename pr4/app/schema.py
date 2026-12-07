from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field


class TicketTopic(str, Enum):
    DELIVERY = "delivery"
    REFUND_RETURN = "refund_return"
    PAYMENT = "payment"
    PRODUCT_ISSUE = "product_issue"
    ACCOUNT = "account"
    OTHER = "other"


class SupportAssistantResponse(BaseModel):
    reply_text: str = Field(
        ...,
        description="Ввічлива та зрозуміла відповідь клієнту українською мовою."
    )
    topic: TicketTopic = Field(
        ...,
        description="Тема звернення з фіксованого переліку для маршрутизації."
    )
    is_grounded_in_rules: bool = Field(
        ...,
        description="True, якщо відповідь спирається на context.md; False, якщо правила про це мовчать."
    )
    needs_clarification: bool = Field(
        ...,
        description="True, якщо бракує даних від клієнта (наприклад, номера замовлення або суті проблеми)."
    )
    escalate_to_human: bool = Field(
        ...,
        description="True, якщо питання поза межами правил або клієнт вимагає оператора."
    )
    order_id: Optional[str] = Field(
        default=None,
        description="Номер замовлення, якщо клієнт називав його в поточному або попередніх повідомленнях. Інакше null."
    )


class ChatRequest(BaseModel):
    session_id: str = Field(..., min_length=1)
    message: str = Field(..., min_length=1)


class TelemetryData(BaseModel):
    model: str
    latency_ms: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    history_messages_kept: int
    validation_passed: bool


class ChatResponsePayload(BaseModel):
    assistant_data: SupportAssistantResponse
    telemetry: TelemetryData