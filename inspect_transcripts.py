import json
from pathlib import Path

def inspect(obj, path="root"):
    if isinstance(obj, dict):
        if "Transcript" in obj:
            print("Record ID:", path.split(".")[-1])
            print("Record fields:", list(obj.keys()))
            print("Transcript:", obj["Transcript"])
            return True

        for key, value in obj.items():
            if inspect(value, path + "." + str(key)):
                return True

    elif isinstance(obj, list):
        for i, value in enumerate(obj):
            if inspect(value, path + "." + str(i)):
                return True

    return False

for file in sorted(Path("transcripts").glob("*.json")):
    print("\n" + "=" * 65)
    print("FILE:", file.name)

    with open(file, "r", encoding="utf-8") as f:
        data = json.load(f)

    print("Top-level type:", type(data).__name__)

    if isinstance(data, dict):
        print("Top-level keys:", list(data.keys())[:20])

    print("\nFirst transcript structure:")
    inspect(data)
