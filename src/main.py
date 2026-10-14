from fastapi import FastAPI, HTTPException, WebSocket
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
from WriteFile import write_into_file, read_all_from_file
from csvhandler import recordreader, recordwriter

class Frame(BaseModel):
    time: float
    joints: list[float]

class Sequence(BaseModel):
    jointnames: list[str]
    frames: list[Frame]

app = FastAPI()


@app.get("/")
def read_root():
    return read_all_from_file("./saves")

@app.get("/csv/joints/")
def read_joint_values():
    jointrow = recordreader('csv/recording.csv')[0]
    names=jointrow.split(",")
    names.pop(0)
    return names
    

@app.get("/csv/values/")
def read_csv():
    records = recordreader('./csv/recording.csv')
    records.pop(0)

    return [
        Frame(
            time=float(values[0]),
            joints=[float(value) for value in values[1:]],
        )
        for row in records
        for values in [row.split(",")]
    ]

@app.get("/csv/{id}/")
def get_csv(id: int):
    names=read_joint_values()
    frames=read_csv()
    return Sequence(
        jointnames=names,
        frames=frames
    )


@app.get("/save/values/")
def get_save():
    records = recordreader('./saves/recording.csv')
    records.pop(0)
    
    return [
        Frame(
            time=float(values[0]),
            joints=[float(value) for value in values[1:]],
        )
        for row in records
        for values in [row.split(",")]
    ]

@app.post("/save/")
def save_frame(time: float, positions: list[float]):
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
    await websocket.accept()
    while True:
        data = await websocket.receive_text()
        await websocket.send_text(f"Message text was: {data}")