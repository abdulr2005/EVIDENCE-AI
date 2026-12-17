import json
from pathlib import Path

corpus_path = Path("data/raw/data/corpus.jsonl")

with corpus_path.open("r", encoding="utf-8") as file:
    first_record = json.loads(next(file))

print("Available fields:")
print(first_record.keys())

print("\nFirst record:")
print(json.dumps(first_record, indent=4, ensure_ascii=False))