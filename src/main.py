from fastapi import Depends, FastAPI, HTTPException, WebSocket
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from WriteFile import write_into_file, read_all_from_file
from csvhandler import recordreader, recordwriter
from sql import log_server_request, read_positions, create_position, create_db_and_tables, get_session, get_logging_session, Frame as SQLFrame


class Frame(BaseModel):
    time: float
    joints: list[float]

class Sequence(BaseModel):
    jointnames: list[str]
    frames: list[Frame]


class SQLFrameResponse(BaseModel):
    id: int | None
    time: int | None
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


app = FastAPI()

@app.on_event("startup")
def on_startup():
    create_db_and_tables()
    log_server_request(session=next(get_logging_session()), requestType="on_startup")

@app.get("/sql/", response_model=list[SQLFrameResponse])
def read_positions_endpoint(session=Depends(get_session), offset: int = 0, limit: int = 100):
    log_server_request(session=next(get_logging_session()), requestType="read_positions_endpoint")
    positions = read_positions(session=session, offset=offset, limit=limit)
    response = [
        SQLFrameResponse(
            id=position.id,
            time=position.time,
            joint1=position.joint1,
            joint2=position.joint2,
            joint3=position.joint3,
            joint4=position.joint4,
            joint5=position.joint5,
            joint6=position.joint6,
            joint7=position.joint7,
            joint8=position.joint8,
            joint9=position.joint9,
            joint10=position.joint10,
            joint11=position.joint11,
            joint12=position.joint12,
            joint13=position.joint13,
            joint14=position.joint14,
        )
        for position in positions
    ]
    return response

@app.post("/sql/create/")
def create_position_endpoint(position: Frame, session=Depends(get_session)):
    log_server_request(session=next(get_logging_session()), requestType="create_position_endpoint")
    sql_frame = SQLFrame(
        time=position.time,
        joint1=position.joints[0],
        joint2=position.joints[1],
        joint3=position.joints[2],
        joint4=position.joints[3],
        joint5=position.joints[4],
        joint6=position.joints[5],
        joint7=position.joints[6],
        joint8=position.joints[7],
        joint9=position.joints[8],
        joint10=position.joints[9],
        joint11=position.joints[10],
        joint12=position.joints[11],
        joint13=position.joints[12],
        joint14=position.joints[13],
    )
    create_position(session=session, position=sql_frame)
    return {"message": "Position created successfully"}


@app.get("/")
def read_root():
    log_server_request(session=next(get_logging_session()), requestType="read_root")
    return read_all_from_file("./saves")

@app.get("/csv/joints/")
def read_joint_values():
    log_server_request(session=next(get_logging_session()), requestType="read_joint_values")
    jointrow = recordreader('csv/recording.csv')[0]
    names=jointrow.split(",")
    names.pop(0)
    return names
    

@app.get("/csv/values/")
def read_csv():
    log_server_request(session=next(get_logging_session()), requestType="read_csv")
    records = recordreader('./csv/recording.csv')
    records.pop(0)

    frames = [
        Frame(
            time=float(values[0]),
            joints=[float(value) for value in values[1:]],
        )
        for row in records
        for values in [row.split(",")]
    ]
    return frames

@app.get("/csv/{id}/")
def get_csv(id: int):
    log_server_request(session=next(get_logging_session()), requestType="get_csv")
    names=read_joint_values()
    frames=read_csv()
    return Sequence(
        jointnames=names,
        frames=frames
    )


@app.get("/save/values/")
def get_save():
    log_server_request(session=next(get_logging_session()), requestType="get_save")
    records = recordreader('./saves/recording.csv')
    records.pop(0)
    
    frames = [
        Frame(
            time=float(values[0]),
            joints=[float(value) for value in values[1:]],
        )
        for row in records
        for values in [row.split(",")]
    ]
    return frames

@app.post("/save/")
def save_frame(time: float, positions: list[float]):
    log_server_request(session=next(get_logging_session()), requestType="save_frame")
    header = recordreader('./csv/recording.csv')[0].split(',')
    joint_count = len(header) - 1
    if len(positions) != joint_count:
        raise HTTPException(
            status_code=422,
            detail=f"Expected {joint_count} positions, got {len(positions)}",
        )
    recordwriter(time, positions)

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    log_server_request(session=next(get_logging_session()), requestType="websocket_endpoint")
    await websocket.accept()
    while True:
        data = await websocket.receive_text()
        await websocket.send_text(f"Message text was: {data}")