# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
!pip install transformers openai torch torchvision
!pip install -q pypdf
!pip install pymupdf
!pip install langchain_text_splitters
!pip install sentence-transformers
!pip install langchain-experimental
!pip install langchain-huggingface
!pip install pymupdf4llm
   
import re
import json, os
from typing import List, Dict
from pathlib import Path
from pypdf import PdfReader
import pandas as pd
import pymupdf
import pymupdf4llm
import idna
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
    MarkdownHeaderTextSplitter
)
from transformers import AutoTokenizer

# COMMAND ----------

#Extraction A: Using Pydf (Simple text documents)

folder_path=Path(
    "/Workspace/Shared/Daniel GitHub/RAG PROJECT/RAG PROJECT/Files/")
# Identify all PDF files
pdf_files = sorted(folder_path.glob("*.pdf"))

# Initialize list of extracted pages
extracted_pages = []

# Iterate through documents
for pdf_path in pdf_files:

    reader = PdfReader(pdf_path)

    # Iterate through pages
    for i, page in enumerate(reader.pages):

        txt = page.extract_text() or ""

        # Normalize whitespace
        txt = " ".join(txt.split())

        extracted_pages.append({
            "source": pdf_path.name,
            "page": i + 1,
            "text": txt
        })

# Display extracted pages
df_extracted_pages = pd.DataFrame(extracted_pages)

display(df_extracted_pages)

# COMMAND ----------

print(f"Total documents: {len(pdf_files)}")
print(f"Total pages: {len(extracted_pages)}")
print(f"Total characters: {sum(len(p['text']) for p in extracted_pages)}")

# COMMAND ----------

# Peek at the first two pages of each document
for source, group in df_extracted_pages.groupby("source"):

    for _, sample in group.head(2).iterrows():

        print(f"\n--- Source: {source} | Page: {sample['page']} ---")
        print(sample["text"][:1000])

# COMMAND ----------

#Extraction B: Using Pymudf (blocks of text. Keeps the layout)

extracted_pages_pymupdf = []

# Iterate through all PDF documents
for pdf_path in pdf_files:

    with pymupdf.open(str(pdf_path)) as doc:

        # Iterate through pages
        for pno, page in enumerate(doc):

            # Extract text blocks
            blocks = page.get_text("blocks", sort=True)

            block_texts = []

            # Iterate through blocks
            for block in blocks:

                x0, y0, x1, y1, text, bno, btype = block

                # Keep only text blocks
                if btype == 0 and text:

                    # Normalize spaces and tabs
                    text = re.sub(r"[ \t]+", " ", text).strip()

                    if text:
                        block_texts.append(text)

            # Reconstruct page text
            page_text = "\n\n".join(block_texts)

            # Store text and metadata
            extracted_pages_pymupdf.append({
                "source": pdf_path.name,
                "page": pno + 1,
                "text": page_text
            })

# Convert to DataFrame
df_pages_for_chunking = pd.DataFrame(
    extracted_pages_pymupdf
)

display(df_pages_for_chunking)

# COMMAND ----------

# Peek at the first two pages of each document
for source, group in df_pages_for_chunking.groupby("source"):

    for _, sample in group.head(2).iterrows():

        print(f"\n--- Source: {source} | Page: {sample['page']} ---")
        print(sample["text"][:1000])

# COMMAND ----------

import re

# Initialize classified pages
classified_pages = []

# Track the current section for each document
current_sections = {}

# Define section headings and corresponding content types
section_headings = {
    "TABLE OF CONTENTS": "table_of_contents",
    "LIST OF TABLES": "list_of_tables",
    "LIST OF FIGURES": "list_of_figures",
    "LIST OF ABBREVIATIONS AND ACRONYMS":
        "list_of_abbreviations_and_acronyms",
    "LIST OF ABBREVIATIONS":
        "list_of_abbreviations_and_acronyms",
    "LIST OF ACRONYMS":
        "list_of_abbreviations_and_acronyms",
    "ACKNOWLEDGEMENTS": "personal_statements",
    "ACKNOWLEDGMENTS": "personal_statements",
    "STATEMENT OF INTEGRITY": "personal_statements",
    "BIBLIOGRAPHICAL REFERENCES": "bibliography",
    "REFERENCES": "bibliography",
    "BIBLIOGRAPHY": "bibliography",
    "ABSTRACT": "main_content"
}

navigation_types = {
    "table_of_contents",
    "list_of_tables",
    "list_of_figures",
    "navigation"
}

# Iterate through documents and pages in order
for page in sorted(
    extracted_pages_pymupdf,
    key=lambda p: (p["source"], p["page"])
):

    source = page["source"]
    text = page["text"]
    page_number = page["page"]

    # Extract non-empty lines
    raw_lines = [
        line.strip()
        for line in text.splitlines()
        if line.strip()
    ]

    # Normalize first 10 lines
    lines = [
        line.upper().rstrip(":")
        for line in raw_lines[:10]
    ]

    # Retrieve previous section
    previous_section = current_sections.get(source)

    # Default content type
    content_type = "main_content"

    # Detect known section headings
    heading_type = next(
        (
            section_headings[line]
            for line in lines
            if line in section_headings
        ),
        None
    )

    # Detect the start of a research section
    body_heading = any(
        re.fullmatch(
            r"(?:\d+(?:\.\d+)*\.?\s+)?"
            r"(?:INTRODUCTION|LITERATURE REVIEW|"
            r"METHODOLOGY|RESULTS|DISCUSSION|CONCLUSIONS?)",
            line
        )
        for line in lines[:3]
    )

    # Detect lines resembling acronyms
    acronym_count = sum(
        bool(
            re.fullmatch(
                r"(?=.*(?:[A-Z]{2}|[A-Z][a-z]+[A-Z]))"
                r"[A-Za-z0-9²₂₃₄₅₆/ .–-]{2,25}",
                line
            )
        )
        for line in raw_lines[:20]
    )

    # 1. Detect empty or page-number-only pages
    if not text.strip() or re.fullmatch(
        r"\d+|[ivxlcdm]+",
        text.strip(),
        re.IGNORECASE
    ):
        content_type = "empty_page"

    # 2. Detect known section headings
    elif heading_type is not None:
        content_type = heading_type

    # 3. Detect appendices
    elif any(
        re.match(
            r"^(APPENDIX|APPENDICES|ANNEX|ANNEXES)\b",
            line
        )
        for line in lines
    ):
        content_type = "appendix"

    # 4. Detect research section boundaries
    elif body_heading:
        content_type = "main_content"

    # 5. Detect cover and supervision information
    elif page_number == 1 or (
        page_number <= 5
        and "SUPERVISED BY" in [
            line.upper().rstrip(":")
            for line in raw_lines[:20]
        ]
    ):
        content_type = "front_matter"

    # 6. Detect continuation of navigation pages
    elif len(re.findall(r"\.{5,}", text)) >= 3:

        if previous_section in navigation_types:
            content_type = previous_section

        else:
            content_type = "navigation"

    # 7. Detect continuation of abbreviation lists
    elif (
        previous_section ==
        "list_of_abbreviations_and_acronyms"
        and acronym_count >= 3
    ):
        content_type = previous_section

    # 8. Detect continuation of bibliography
    elif previous_section == "bibliography":
        content_type = "bibliography"

    # Update current section
    # Empty pages should not interrupt section tracking
    if content_type != "empty_page":
        current_sections[source] = content_type

    # Store content and metadata
    classified_pages.append({
        **page,
        "content_type": content_type
    })


# Convert to DataFrame
df_classified_pages = pd.DataFrame(classified_pages)

display(df_classified_pages)

# COMMAND ----------

# Define content types to exclude from main chunking

excluded_content_types = [
    "table_of_contents",
    "list_of_tables",
    "list_of_figures",
    "list_of_abbreviations_and_acronyms",
    "personal_statements",
    "front_matter",
    "bibliography",
    "navigation",
    "empty_page"
]

# Filter relevant content
df_pages_for_chunking = df_classified_pages[
    ~df_classified_pages["content_type"].isin(
        excluded_content_types
    )
].copy()

# Preserve excluded content separately
df_excluded_pages = df_classified_pages[
    df_classified_pages["content_type"].isin(
        excluded_content_types
    )
].copy()

# Convert relevant pages to list of dictionaries
pages_for_chunking = df_pages_for_chunking.to_dict(
    orient="records"
)

display(df_pages_for_chunking)

# COMMAND ----------

# CHUNKING: Common configuration

CHUNK_SIZE = 2500
CHUNK_OVERLAP = 300

print("Documents:", df_pages_for_chunking["source"].nunique())
print("Pages:", len(df_pages_for_chunking))

# COMMAND ----------

#Chunking: Fix-sized configuration
chunks_fixed = []

step = CHUNK_SIZE - CHUNK_OVERLAP

for page in pages_for_chunking:

    text = page["text"]

    if not text.strip():
        continue

    for i, start in enumerate(range(0, len(text), step)):

        chunk = text[start:start + CHUNK_SIZE]

        chunks_fixed.append({
            "chunk_id": f"fixed_{page['source']}_p{page['page']}_c{i+1}",
            "strategy": "fixed",
            "source": page["source"],
            "page": page["page"],
            "text": chunk,
            "characters": len(chunk)
        })

        if start + CHUNK_SIZE >= len(text):
            break

df_chunks_fixed = pd.DataFrame(chunks_fixed)

display(df_chunks_fixed)

# COMMAND ----------

#Chunking: Recursive character chunking

recursive_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    separators=["\n\n", "\n", " ", ""]
)

chunks_recursive = []

for page in pages_for_chunking:

    page_chunks = recursive_splitter.split_text(
        page["text"]
    )

    for i, chunk in enumerate(page_chunks):

        chunks_recursive.append({
            "chunk_id": f"recursive_{page['source']}_p{page['page']}_c{i+1}",
            "strategy": "recursive",
            "source": page["source"],
            "page": page["page"],
            "text": chunk,
            "characters": len(chunk)
        })

df_chunks_recursive = pd.DataFrame(chunks_recursive)

display(df_chunks_recursive)

# COMMAND ----------

# #Chunking: Semantic chunking

# from langchain_huggingface import HuggingFaceEmbeddings
# from langchain_experimental.text_splitter import SemanticChunker

# semantic_embeddings = HuggingFaceEmbeddings(
#     model_name="intfloat/e5-large-v2", #understand why did I use this model
#     model_kwargs={"device": "cpu"},
#     encode_kwargs={"normalize_embeddings": True}
# )

# semantic_splitter = SemanticChunker(
#     embeddings=semantic_embeddings,
#     breakpoint_threshold_type="percentile",
#     breakpoint_threshold_amount=95
# )

# COMMAND ----------

# chunks_semantic = []

# for page in pages_for_chunking:

#     text = page["text"]

#     if not text.strip():
#         continue

#     page_chunks = semantic_splitter.split_text(text)

#     for i, chunk in enumerate(page_chunks):

#         chunks_semantic.append({
#             "chunk_id": f"semantic_{page['source']}_p{page['page']}_c{i+1}",
#             "strategy": "semantic",
#             "source": page["source"],
#             "page": page["page"],
#             "text": chunk,
#             "characters": len(chunk)
#         })

# df_chunks_semantic = pd.DataFrame(chunks_semantic)

# display(df_chunks_semantic)

# COMMAND ----------

# Chunking: Document structure-based chunking

headers_to_split_on = [
    ("#", "chapter"),
    ("##", "section"),
    ("###", "subsection")
]

markdown_splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=headers_to_split_on,
    strip_headers=False
)

# Identify pages allowed to enter the chunking phase
allowed_pages = (
    df_pages_for_chunking
    .set_index(["source", "page"])["content_type"]
    .to_dict()
)

chunks_structure = []

# Iterate through documents
for pdf_path in pdf_files:

    # Extract structured Markdown by page
    markdown_pages = pymupdf4llm.to_markdown(
        str(pdf_path),
        page_chunks=True
    )

    # Iterate through extracted pages
    for pno, page in enumerate(markdown_pages, start=1):

        # Identify source and page combination
        page_key = (pdf_path.name, pno)

        # Skip pages excluded during preprocessing
        if page_key not in allowed_pages:
            continue

        markdown_text = page["text"]

        # Skip empty pages
        if not markdown_text.strip():
            continue

        # Split according to document headings
        sections = markdown_splitter.split_text(
            markdown_text
        )

        chunk_number = 0

        for section in sections:

            # Further split sections that are too large
            section_chunks = recursive_splitter.split_text(
                section.page_content
            )

            for chunk in section_chunks:

                chunk_number += 1

                chunks_structure.append({
                    "chunk_id": (
                        f"structure_{pdf_path.name}"
                        f"_p{pno}_c{chunk_number}"
                    ),
                    "strategy": "structure",
                    "source": pdf_path.name,
                    "page": pno,
                    "content_type": allowed_pages[page_key],
                    "chapter": section.metadata.get(
                        "chapter", ""
                    ),
                    "section": section.metadata.get(
                        "section", ""
                    ),
                    "subsection": section.metadata.get(
                        "subsection", ""
                    ),
                    "text": chunk,
                    "characters": len(chunk)
                })

df_chunks_structure = pd.DataFrame(chunks_structure)

display(df_chunks_structure)

# COMMAND ----------

#Chunking: Parent-child chunking
parent_splitter = RecursiveCharacterTextSplitter(
    chunk_size=5000,
    chunk_overlap=500,
    separators=["\n\n", "\n", " ", ""]
)

child_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=100,
    separators=["\n\n", "\n", " ", ""]
)

chunks_parent = []
chunks_parent_child = []

for page in pages_for_chunking:

    parent_chunks = parent_splitter.split_text(
        page["text"]
    )

    for parent_i, parent_text in enumerate(parent_chunks):

        parent_id = (
            f"parent_{page['source']}"
            f"_p{page['page']}_c{parent_i+1}"
        )

        # Store parent chunks
        chunks_parent.append({
            "parent_id": parent_id,
            "source": page["source"],
            "page": page["page"],
            "text": parent_text,
            "characters": len(parent_text)
        })

        # Create smaller child chunks
        child_chunks = child_splitter.split_text(
            parent_text
        )

        for child_i, child_text in enumerate(child_chunks):

            chunks_parent_child.append({
                "chunk_id": f"{parent_id}_child{child_i+1}",
                "parent_id": parent_id,
                "strategy": "parent_child",
                "source": page["source"],
                "page": page["page"],
                "text": child_text,
                "characters": len(child_text)
            })

df_chunks_parent = pd.DataFrame(chunks_parent)

df_chunks_parent_child = pd.DataFrame(
    chunks_parent_child
)

display(df_chunks_parent_child)

# COMMAND ----------

#Final step of chunking: Compare the chunking strategies

chunking_experiments = {
    "fixed": chunks_fixed,
    "recursive": chunks_recursive,
    # "semantic": chunks_semantic, -- Not in use
    "structure": chunks_structure,
    "parent_child": chunks_parent_child
}

# COMMAND ----------

df_all_chunks = pd.concat(
    [
        pd.DataFrame(chunks)
        for chunks in chunking_experiments.values()
    ],
    ignore_index=True
)

display(df_all_chunks)

# COMMAND ----------

chunking_summary = (
    df_all_chunks
    .groupby("strategy")
    .agg(
        documents=("source", "nunique"),
        total_chunks=("chunk_id", "count"),
        total_characters=("characters", "sum"),
        avg_chunk_size=("characters", "mean"),
        median_chunk_size=("characters", "median"),
        min_chunk_size=("characters", "min"),
        max_chunk_size=("characters", "max"),
        std_chunk_size=("characters", "std")
    )
    .reset_index()
    .round(2)
)

display(chunking_summary)

# COMMAND ----------

tokenizer = AutoTokenizer.from_pretrained(
    "intfloat/e5-large-v2"
)

df_all_chunks["tokens"] = df_all_chunks["text"].apply(
    lambda text: len(
        tokenizer.encode(
            "passage: " + text,
            add_special_tokens=True,
            truncation=False
        )
    )
)

df_all_chunks["exceeds_token_limit"] = (
    df_all_chunks["tokens"] > 512
)

token_summary = (
    df_all_chunks
    .groupby("strategy")
    .agg(
        total_chunks=("chunk_id", "count"),
        avg_tokens=("tokens", "mean"),
        max_tokens=("tokens", "max"),
        oversized_chunks=("exceeds_token_limit", "sum")
    )
    .reset_index()
)

token_summary["oversized_percentage"] = (
    token_summary["oversized_chunks"]
    / token_summary["total_chunks"]
    * 100
).round(2)

display(token_summary)

# COMMAND ----------

df_oversized_chunks = (
    df_all_chunks[
        df_all_chunks["exceeds_token_limit"]
    ]
    .sort_values("tokens", ascending=False)
)

display(df_oversized_chunks[
    [
        "strategy",
        "source",
        "page",
        "characters",
        "tokens",
        "text"
    ]
])

# COMMAND ----------

df_oversized_chunks = df_oversized_chunks.copy()

df_oversized_chunks["tokens_per_character"] = (
    df_oversized_chunks["tokens"]
    / df_oversized_chunks["characters"]
).round(3)

display(df_oversized_chunks)

# COMMAND ----------

def attach_metadata(chunks: List[str]) -> List[Dict]:
    out = []
    for i, ch in enumerate(chunks):
        # Extract first/last page numbers if present in the chunk header markers
        pages = [int(x) for x in re.findall(r"\[Page (\d+)\]", ch)]
        page_start = min(pages) if pages else "NA"
        page_end   = max(pages) if pages else "NA"
        out.append({
            "doc_id": "Thesis_Daniel_Santos_Final",
            "chunk_id": f"thesis-{i:05d}",
            "page_start": page_start,
            "page_end": page_end,
            "text": ch,
        })
    return out

chunk_records_pydf = attach_metadata(chunks_pydf)
chunk_records_pymudf = attach_metadata(chunks_pymudf) 

len(chunk_records_pydf), chunk_records_pydf[11], len(chunk_records_pymudf), chunk_records_pymudf[11]

# COMMAND ----------

out_path_pydf = "/Workspace/Users/a3702244-msp01@ey.net/RAG PROJECT/Chunks/thesis_chunks_pydf.jsonl"
out_path_pymudf = "/Workspace/Users/a3702244-msp01@ey.net/RAG PROJECT/Chunks/thesis_chunks_pymudf.jsonl"

os.makedirs(os.path.dirname(out_path_pydf), exist_ok=True)
os.makedirs(os.path.dirname(out_path_pymudf), exist_ok=True)

# Write PyPDF chunks 
with open(out_path_pydf, "w", encoding="utf-8") as f:
    for rec in chunk_records_pydf:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")

print("Wrote:", out_path_pydf, "size:", os.path.getsize(out_path_pydf))

# Write PyMuPDF chunks
with open(out_path_pymudf, "w", encoding="utf-8") as f:
    for rec in chunk_records_pymudf:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")

print("Wrote:", out_path_pymudf, "size:", os.path.getsize(out_path_pymudf))

# COMMAND ----------

import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams.update({
    "figure.figsize": (8, 4.5),
    "axes.grid": True,
})

def _series_from_chunks(records):
    return pd.Series([len(r.get("text", "")) for r in records], dtype="int32")

def describe_series(name, s: pd.Series) -> pd.Series:
    desc = s.describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95])
    desc.index = ["count", "mean", "std", "min", "p5", "q1", "median", "q3", "p95", "max"]
    desc.name = name
    return desc

def plot_hist_and_box(name: str, s: pd.Series, bins: int = 30):
    # Histogram (own figure)
    plt.figure()
    s.hist(bins=bins, color="#4e79a7", edgecolor="white")
    plt.title(f"Distribuição do tamanho dos chunks – {name}")
    plt.xlabel("Número de caracteres por chunk")
    plt.ylabel("Frequência")
    plt.tight_layout()

    # Boxplot (own figure)
    plt.figure()
    plt.boxplot(s, vert=True, labels=[name], patch_artist=True,
                boxprops=dict(facecolor="#a0cbe8"))
    plt.title(f"Boxplot do tamanho dos chunks – {name}")
    plt.ylabel("Número de caracteres por chunk")
    plt.tight_layout()

# COMMAND ----------

# Build series
lens_pydf   = _series_from_chunks(chunk_records_pydf)
lens_pymudf = _series_from_chunks(chunk_records_pymudf)

# Print stats separately
print("Estatísticas PyPDF:\n",   describe_series("PyPDF", lens_pydf),   "\n", sep="")
print("Estatísticas PyMuPDF:\n", describe_series("PyMuPDF", lens_pymudf), "\n", sep="")

# Draw separate plots (two figures per method: histogram + boxplot)
plot_hist_and_box("PyPDF",   lens_pydf,   bins=30)
plot_hist_and_box("PyMuPDF", lens_pymudf, bins=30)

# Finally render figures
import matplotlib.pyplot as plt
plt.show()
