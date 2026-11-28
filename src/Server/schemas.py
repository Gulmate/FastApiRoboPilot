from pydantic import BaseModel
from sqlmodel import JSON, SQLModel, Field
import datetime

class Frame(BaseModel):
    time: float
    joint_names: list[str]
    joint_values: list[float]

class Sequence(BaseModel):
    jointnames: list[str]
    frames: list[Frame]

class SQLFrameResponse(BaseModel):
    id: int | None
    time: int | None
    joint_names: list[str]
    joint_values: list[float]

class FrameSQL(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    time: int | None = Field(default=None, index=True)
    joint_names: list[str] = Field(sa_type=JSON, default_factory=list)
    joint_values: list[float] = Field(sa_type=JSON, default_factory=list)

class LogRequest(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    time: datetime.datetime
    request_method: str
