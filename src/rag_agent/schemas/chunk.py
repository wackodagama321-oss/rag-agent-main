from pydantic import BaseModel


class Chunk(BaseModel):
    row_number: int
    text: str
