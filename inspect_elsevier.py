import json
from zipfile import ZipFile

ARCHIVE_PATH = "data/raw/articles_json.zip"

ARTICLE_PATH = "json/S0197018615000054.json"


with ZipFile(ARCHIVE_PATH, "r") as archive:

    with archive.open(ARTICLE_PATH) as file:
        paper = json.load(file)


metadata = paper["metadata"]

print("DOCUMENT ID:", paper["docId"])

print("\nTITLE:")
print(metadata.get("title"))

print("\nPUBLICATION YEAR:")
print(metadata.get("pub_year"))

print("\nSUBJECT AREAS:")
print(metadata.get("subjareas"))

print("\nASJC CODES:")
print(metadata.get("asjc"))

print("\nKEYWORDS:")
print(metadata.get("keywords"))

print("\nABSTRACT SENTENCES:")
print(len(paper.get("abstract", [])))

print("\nBODY TEXT SENTENCES:")
print(len(paper.get("body_text", [])))

print("\nBIBLIOGRAPHY ENTRIES:")
print(len(paper.get("bib_entries", {})))

print("\nBODY TEXT EXAMPLE:")
print(json.dumps(
    paper["body_text"][0],
    indent=4,
    ensure_ascii=False
))

print("\nABSTRACT TYPE:")
print(type(paper["abstract"]))

print("\nFIRST 3 ABSTRACT ITEMS:")
for item in paper["abstract"][:3]:
    print(json.dumps(item, indent=2, ensure_ascii=False))

print("\nLAST ABSTRACT ITEM:")
print(json.dumps(
    paper["abstract"][-1],
    indent=2,
    ensure_ascii=False
))

print("\nTOTAL ABSTRACT CHARACTERS:")
print(sum(
    len(item.get("sentence", ""))
    for item in paper["abstract"]
    if isinstance(item, dict)
))


from collections import Counter

print("\nABSTRACT:")
print("Characters:", len(paper["abstract"]))
print("Preview:", paper["abstract"][:500])


section_counts = Counter()

for item in paper.get("body_text", []):

    parents = item.get("parents", [])

    if parents:
        section = parents[0].get("title", "Unknown")
    else:
        section = "Uncategorized"

    section_counts[section] += 1


print("\nSECTION DISTRIBUTION:")

for section, count in section_counts.most_common():
    print(f"{section}: {count}")