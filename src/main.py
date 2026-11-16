from fastapi import Depends, FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from contextlib import asynccontextmanager
from fastapi.responses import HTMLResponse
from schemas import Frame, Sequence, SQLFrameResponse, FrameSQL
from WriteFile import write_into_file, read_all_from_file
from csvhandler import recordreader, recordwriter
from sql import engine, log_server_request, read_positions, create_position, create_db_and_tables, get_session, get_logging_session
from inverz import initialize_arm_controller

@asynccontextmanager
async def lifespan(app: FastAPI):

    # Startup
    create_db_and_tables()

    app.state.arm_controller = initialize_arm_controller()

    yield

    # Shutdown
    app.state.arm_controller.ctrl_dual_arm_go_home()
    engine.dispose()


app = FastAPI(lifespan=lifespan)

@app.get("/sql/", response_model=list[SQLFrameResponse])
def read_positions_endpoint(session=Depends(get_session), offset: int = 0, limit: int = 100):
    log_server_request(session=next(get_logging_session()), requestType="read_positions_endpoint")
    positions = read_positions(session=session, offset=offset, limit=limit)
    response = [
        SQLFrameResponse(
            id=position.id,
            time=position.time,
            joint_names=position.joint_names,
            joint_values=position.joint_values,
        )
        for position in positions
    ]
    return response

@app.post("/sql/create/")
def create_position_endpoint(position: FrameSQL, session=Depends(get_session)):
    log_server_request(session=next(get_logging_session()), requestType="create_position_endpoint")
    sql_frame = FrameSQL(
        time=position.time,
        joint_names=position.joint_names,
        joint_values=position.joint_values,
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
    joint_names = records.pop(0).split(",")[1:]

    frames = [
        Frame(
            time=float(values[0]),
            joint_names=joint_names,
            joint_values=[float(value) for value in values[1:]],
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
    joint_names = records.pop(0).split(",")[1:]
    
    frames = [
        Frame(
            time=float(values[0]),
            joint_names=joint_names,
            joint_values=[float(value) for value in values[1:]],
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
    try:
        while True:
            data = await websocket.receive_json()
            if isinstance(data, dict):
                positions = data.get("joint_values", data.get("positions"))
            else:
                positions = data

            if not isinstance(positions, list):
                raise ValueError("Websocket payload must contain a list of positions")

            app.state.arm_controller.ctrl_dual_arm(positions, [0.0] * 14)
            await websocket.send_json({"status": "ok"})
    except WebSocketDisconnect:
        return
    except (TypeError, ValueError) as error:
        await websocket.send_json({"status": "error", "detail": str(error)})