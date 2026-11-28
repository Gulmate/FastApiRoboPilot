from pathlib import Path

def write_into_file(file_path, content):
    with open(file_path, 'x') as file:
        file.write(content)

def read_all_from_file(file_path):
    files = []

    saves_dir = Path(file_path)
    for path in saves_dir.glob("*.txt"):
        text = path.read_text(encoding="utf-8")
        files.append({
            "name": text.splitlines()[0].replace("Name: ", ""),
            "description": text.splitlines()[1].replace("Description: ", ""),
            "sequence": text.splitlines()[2].replace("Sequence: ", ""),
        })

    return files