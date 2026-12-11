from transformers import AutoTokenizer



def group_by_section(article):

    sections = {}

    # Add abstract as a separate section
    abstract = article.get("abstract", "")

    if abstract:
        sections["Abstract"] = [{
            "text": abstract,
            "source_type": "abstract",
            "section": "Abstract",
            "start_offset": None,
            "end_offset": None
        }]

    # Group body text by section
    for item in article.get("body_text", []):

        section_name = item.get("section", "Uncategorized")

        unit = {
            "text": item["sentence"],
            "source_type": "body_text",
            "section": section_name,
            "start_offset": item.get("start_offset"),
            "end_offset": item.get("end_offset")
        }

        sections.setdefault(section_name, []).append(unit)

    return sections


def load_tokenizer() :
    
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    
    
    tokenizer = AutoTokenizer.from_pretrained (
        model_name ,
        use_fast=True
    ) 
    tokenizer.backend_tokenizer.no_truncation()
    
    
    return tokenizer

def count_tokens(text, tokenizer):

    encoding = tokenizer.backend_tokenizer.encode(
        text,
        add_special_tokens=False
    )

    return len(encoding.ids)

def build_section_text(units) :
    
    valid_texts = []
    
    for unit in units :
        
        text = unit.get("text" , "")
        
        if text :
            
            valid_texts.append(text)
            
    
    return "\n".join(valid_texts)


def create_chunks(
    article,
    sections,
    tokenizer,
    chunk_size=200,
    overlap=40
):

    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Invalid chunk size or overlap.")

    if not tokenizer.is_fast:
        raise ValueError("A fast tokenizer is required.")

    chunks = []

    for section_name, units in sections.items():

        section_text = build_section_text(units)

        if not section_text:
            continue

        encoding = tokenizer.backend_tokenizer.encode(
            section_text,
            add_special_tokens=False
        )

        offsets = encoding.offsets

        # Sentence boundaries come from the original archive units. Prefer the
        # last complete sentence before the token limit when it is reasonably
        # close; fall back to the exact token limit for unusually long sentences.
        sentence_ends = set()
        cursor = 0
        for unit in [item for item in units if item.get("text", "")]:
            unit_text = unit.get("text", "")
            cursor += len(unit_text)
            sentence_ends.add(cursor)
            cursor += 1  # separator inserted by build_section_text
        sentence_starts = {boundary + 1 for boundary in sentence_ends}

        if not offsets:
            continue

        start = 0
        chunk_number = 1

        while start < len(offsets):

            target_end = min(start + chunk_size, len(offsets))
            end = target_end
            if target_end < len(offsets):
                minimum_char_end = offsets[min(start + max(1, chunk_size // 2), target_end) - 1][1]
                viable = [
                    i + 1 for i, (_, char_end) in enumerate(offsets[:target_end])
                    if char_end in sentence_ends and char_end >= minimum_char_end
                ]
                if viable:
                    end = viable[-1]

            char_start = offsets[start][0]
            char_end = offsets[end - 1][1]

            # Extract original text without decoding tokens
            chunk_text = section_text[char_start:char_end].strip()

            if chunk_text:

                chunk = {
                    "chunk_id": (
                        f"{article['doc_id']}_"
                        f"{section_name.lower().replace(' ', '_')}_"
                        f"{chunk_number:03d}"
                    ),
                    "doc_id": article["doc_id"],
                    "title": article["title"],
                    "doi": article.get("doi"),
                    "publication_year": article.get("publication_year"),
                    "subject_areas": article.get("subject_areas", []),
                    "section": section_name,
                    "text": chunk_text,
                    "source_type": units[0].get("source_type") if units else None,
                    "chunk_index": chunk_number,
                    "token_count": end - start,
                    "source": article.get("source", {})
                }

                overlapping_units = []
                unit_cursor = 0
                for unit in [item for item in units if item.get("text", "")]:
                    unit_start = unit_cursor
                    unit_end = unit_start + len(unit["text"])
                    unit_cursor = unit_end + 1
                    if unit_end > char_start and unit_start < char_end:
                        overlapping_units.append(unit)
                source_units = [
                    unit for unit in overlapping_units
                    if unit.get("start_offset") is not None
                    and unit.get("end_offset") is not None
                ]
                if source_units:
                    chunk["source_offsets"] = {
                        "start": min(unit["start_offset"] for unit in source_units),
                        "end": max(unit["end_offset"] for unit in source_units),
                    }

                chunks.append(chunk)

            if end == len(offsets):
                break

            desired_start = max(0, end - overlap)
            if desired_start > 0:
                aligned_starts = [
                    i for i in range(desired_start, len(offsets))
                    if offsets[i][0] in sentence_starts
                ]
                start = aligned_starts[0] if aligned_starts else desired_start
            else:
                start = desired_start
            chunk_number += 1

    return chunks
