from typing import Annotated

from fastapi import Depends, Query
from sqlmodel import Field, Session, SQLModel, create_engine, select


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

sqlite_file_name = "database.db"
sqlite_url = f"sqlite:///{sqlite_file_name}"

connect_args = {"check_same_thread": False}
engine = create_engine(sqlite_url, connect_args=connect_args)


def create_db_and_tables():
    SQLModel.metadata.create_all(engine)


def get_session():
    with Session(engine) as session:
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