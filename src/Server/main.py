from fastapi import Depends, FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from contextlib import asynccontextmanager
from starlette.concurrency import run_in_threadpool
from threading import Lock
import time
from Server.schemas import Frame, Sequence, SQLFrameResponse, FrameSQL
from Server.WriteFile import read_all_from_file
from Server.csvhandler import recordreader, recordwriter
from Server.sql import engine, log_server_request, read_positions, create_position, create_db_and_tables, get_session, get_logging_session
from RobotControl.inverz import (
    start_teleoperation,
    ControlThread
)
import numpy as np

SIMULATION_MODE = True  # Set to False to use the physical robot controller.
_teleoperation_resources = None
_active_websocket_lock = Lock()
_ik_lock = Lock()


def _solve_and_apply_pose_targets(
    ik_solver,
    mujoco_viewer,
    robot_controller,
    ik_lock,
    left_wrist_pose,
    right_wrist_pose,
    duration,
):
    with ik_lock:

        left_solution=ik_solver.iksolver(left_wrist_pose["position"], left_wrist_pose["quaternion"], True)
        right_solution=ik_solver.iksolver(right_wrist_pose["position"], right_wrist_pose["quaternion"], False)
        if not left_solution.success:
            return {
                "status": "error",
                "detail": "IK did not converge for the requested left wrist poses",
            }
        if not right_solution.success:
            return {
                "status": "error",
                "detail": "IK did not converge for the requested right wrist poses",
            }
        left_angles=left_solution.q
        right_angles=right_solution.q

        solution = {
                    "new_positions": np.concatenate((left_angles, right_angles)),
                    "joint_velocities": [0.0] * ik_solver.JOINT_COUNT,
                }
        
        print(f"Applying new joint positions: {solution['new_positions']} with velocities: {solution['joint_velocities']} over duration: {duration}")

        if mujoco_viewer is not None:
            mujoco_viewer.set_arm_joint_positions(
                solution["new_positions"],
                solution["joint_velocities"],
                duration=duration,
            )
        elif robot_controller is not None:
            robot_controller.move_arms(
                solution["new_positions"],
                np.zeros(ik_solver.JOINT_COUNT),
            )
        else:
            raise ValueError("Both mujoco_viewer and robot_controller are None")
        
        return {
            "status": "ok"
        }

@asynccontextmanager
async def lifespan(app: FastAPI):

    # Startup
    create_db_and_tables()

    yield

    # Shutdown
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
    if not _active_websocket_lock.acquire(blocking=False):
        await websocket.close(
            code=1013,
            reason="Another teleoperation WebSocket is already active.",
        )
        return

    global _teleoperation_resources
    last_frame_received_at = None
    try:
        if _teleoperation_resources is None:
            _teleoperation_resources = await run_in_threadpool(
                start_teleoperation,
                SIMULATION_MODE,
            )

        ik_solver, teleoperation_device = _teleoperation_resources
        if SIMULATION_MODE:
            mujoco_viewer = teleoperation_device
            robot_controller = None
        else:
            mujoco_viewer = None
            robot_controller = teleoperation_device

        while True:
            data = await websocket.receive_json()
            try:
                if not isinstance(data, dict):
                    raise ValueError("Websocket payload must be a JSON object")

                left_wrist_pose = data.get("left_wrist_pose")
                right_wrist_pose = data.get("right_wrist_pose")
                if left_wrist_pose is None or right_wrist_pose is None:
                    raise ValueError(
                        "Payload must contain left_wrist_pose and right_wrist_pose"
                    )
                print(f"Received left_wrist_pose: {left_wrist_pose}, right_wrist_pose: {right_wrist_pose}")

                frame_received_at = time.perf_counter()
                if last_frame_received_at is None:
                    duration = 0.05
                else:
                    duration = min(
                        max(frame_received_at - last_frame_received_at, 1e-3),
                        0.1,
                    )
                last_frame_received_at = frame_received_at
                response= await run_in_threadpool(
                    _solve_and_apply_pose_targets,
                    ik_solver,
                    mujoco_viewer,
                    robot_controller,
                    _ik_lock,
                    left_wrist_pose,
                    right_wrist_pose,
                    duration,
                )
            except (TypeError, ValueError) as error:
                response = {"status": "error", "detail": str(error)}

            await websocket.send_json(response)
    except WebSocketDisconnect:
        return
    finally:
        _active_websocket_lock.release()