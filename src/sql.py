from typing import Annotated

from fastapi import Depends, Query
from sqlmodel import Field, Session, SQLModel, create_engine, select
import datetime

class Frame(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    time: int | None = Field(default=None, index=True)
    joint1: float
    joint2: float
    joint3: float
    joint4: float
    joint5: float
    joint6: float
    joint7: float
    joint8: float
    joint9: float
    joint10: float
    joint11: float
    joint12: float
    joint13: float
    joint14: float

class LogRequest(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    time: datetime.datetime
    request_method: str

sqlite_file_name = "database.db"
sqlite_url = f"sqlite:///{sqlite_file_name}"

connect_args = {"check_same_thread": False}
engine = create_engine(sqlite_url, connect_args=connect_args)

logging_file_name = "logs.db"
logging_url = f"sqlite:///{logging_file_name}"
logging_engine = create_engine(logging_url, connect_args=connect_args)


def create_db_and_tables():
    SQLModel.metadata.create_all(engine)
    SQLModel.metadata.create_all(logging_engine)


def get_session():
    with Session(engine) as session:
        yield session

def get_logging_session():
    with Session(logging_engine) as session:
        yield session


SessionDep = Annotated[Session, Depends(get_session)]

def read_positions(
    session: SessionDep,
    offset: int = 0,
    limit: Annotated[int, Query(le=100)] = 100,
) -> list[Frame]:
    positions = session.exec(
        select(Frame).order_by(Frame.id).offset(offset).limit(limit)
    ).all()
    return positions

def create_position(session: SessionDep, position: Frame) -> Frame:
    session.add(position)
    session.commit()
    session.refresh(position)

def log_server_request(session: SessionDep, requestType: str) -> LogRequest:
    request = LogRequest(request_method=requestType)
    request.time = datetime.datetime.now(datetime.timezone.utc)
    session.add(request)
    session.commit()
    session.refresh(request)
    print(session.exec(select(LogRequest).order_by(LogRequest.id.desc())).all())