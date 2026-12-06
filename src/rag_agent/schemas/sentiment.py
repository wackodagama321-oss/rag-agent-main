from typing import Literal

from pydantic import BaseModel


class Sentiment(BaseModel):
    reason: str
    sentiment: Literal["positive", "neutral", "negative"]
