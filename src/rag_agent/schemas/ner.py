from pydantic import BaseModel, Field


class Entities(BaseModel):
    PER: list[str] = Field(default_factory=list, description="People mentioned in the text")
    ORG: list[str] = Field(default_factory=list, description="Organizations mentioned in the text")
    LOC: list[str] = Field(default_factory=list, description="Locations mentioned in the text")
