# FastApiRoboPilot

FastApiRoboPilot exposes a FastAPI server for G1 arm inverse kinematics and MuJoCo
visualization. It uses the Unitree G1 29-DOF model and SQLite for persisted frames
and request logs.

## Features

- FastAPI REST endpoints and WebSocket control
- G1 29-DOF inverse kinematics
- MuJoCo arm simulation in a passive viewer window
- CSV recording and replay data
- SQLite storage in `database.db`
- Request logging in `logs.db`

## Requirements

- Windows 10 or 11
- Python 3.12 (recommended)
- [uv](https://docs.astral.sh/uv/getting-started/installation/) package manager
- A working GPU/OpenGL environment for the MuJoCo viewer
- Internet access while dependencies are downloaded for the first time

## Install

Open PowerShell in the repository directory.

### 1. Install uv

If uv is not already installed:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Close and reopen PowerShell if the `uv` command is not found, then verify it:

```powershell
uv --version
```

### 2. Clone the repository

```powershell
git clone https://github.com/Gulmate/FastApiRoboPilot.git
cd FastApiRoboPilot
```

Skip this step if the repository is already available locally.

### 3. Create the environment and install dependencies

```powershell
uv python install 3.12
uv sync
```

`uv sync` creates a `.venv` directory and installs the packages in `pyproject.toml`,
including the local `unitree_sdk2py` package from `unitreesdk/unitree_sdk2_python`.

To verify that the environment is ready:

```powershell
uv run python --version
uv run python -c "import fastapi, mujoco, sqlmodel, roboticstoolbox; print('Environment OK')"
```

## Run the server

The application starts both the FastAPI server and the MuJoCo G1 simulation by
default.

```powershell
uv run uvicorn Server.main:app --app-dir src --host 127.0.0.1 --port 8000
```

Open:

- API root: http://127.0.0.1:8000/
- Interactive API documentation: http://127.0.0.1:8000/docs
- Alternative OpenAPI documentation: http://127.0.0.1:8000/redoc

For development with automatic reload:

```powershell
uv run uvicorn Server.main:app --app-dir src --reload --host 127.0.0.1 --port 8000
```

Stop the server and viewer with `Ctrl+C`.

## Verify the installation

With the server running, open `http://127.0.0.1:8000/docs` and try `GET /csv/joints/`.
The MuJoCo viewer should also open after application startup.

## API overview

| Endpoint | Method | Purpose |
| --- | --- | --- |
| `/` | GET | List saved `.txt` files |
| `/csv/joints/` | GET | Read joint names from the CSV header |
| `/csv/values/` | GET | Read the recording CSV |
| `/csv/{id}/` | GET | Read a joint sequence |
| `/save/values/` | GET | Read saved recording frames |
| `/save/` | POST | Save a frame |
| `/sql/create/` | POST | Create a frame in SQLite |
| `/sql/` | GET | Read persisted SQL frames |
| `/ws` | WebSocket | Send wrist poses and receive IK results |

The WebSocket endpoint expects JSON shaped like:

```json
{
  "left_wrist_pose": {
    "position": [0.0, 0.0, 0.0],
    "quaternion": [0.0, 0.0, 0.0, 1.0]
  },
  "right_wrist_pose": {
    "position": [0.0, 0.0, 0.0],
    "quaternion": [0.0, 0.0, 0.0, 1.0]
  }
}
```

The server applies the solved arm joint positions to the MuJoCo model and replies
with `{"status":"ok","joint_positions":[...]}` on success.

## Data files

The application uses paths relative to the repository root:

- `csv/recording.csv` - source recording and joint-name header
- `saves/recording_0.csv` - generated saved recording
- `database.db` - persisted SQL frames
- `logs.db` - persisted request logs
- `models/unitree_robots/g1/g1_29dof.xml` - G1 MuJoCo model

The required directories and model files must remain in place.

## Running without uv

An existing Python 3.12 environment can also be used:

```powershell
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e unitreesdk/unitree_sdk2_python
python -m pip install "fastapi[standard]>=0.128.8" "logging-mp>=0.2.5" mujoco "roboticstoolbox-python>=1.1.1" "sqlmodel>=0.0.34" "uvicorn[standard]>=0.39.0"
uvicorn Server.main:app --app-dir src --host 127.0.0.1 --port 8000
```

If PowerShell blocks virtual-environment activation:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

## Troubleshooting

### `uv` is not recognized

Reopen PowerShell after installing uv, or add its install directory to `PATH`.
The default uv executable directory is `%USERPROFILE%\.local\bin`.

### The MuJoCo window does not open

- Confirm that OpenGL/GPU drivers are available.
- Run the server from a normal desktop PowerShell session, not a headless terminal.
- Confirm the model file exists at
  `models\unitree_robots\g1\g1_29dof.xml`.
- Try launching once without `--reload`, as reload processes can add startup
  complications.

### Model or module import errors

Run the server from the repository root and keep the `--app-dir src` argument:

```powershell
uv run uvicorn Server.main:app --app-dir src --host 127.0.0.1 --port 8000
```

### Unitree SDK build or installation errors

The project uses `unitreesdk/unitree_sdk2_python` as a local package through
`pyproject.toml`. Reinstall the environment with:

```powershell
uv sync --reinstall
```