"""Serve a document chat with FastAPI and LangChain.

The sample guide uses a BM25 index built at startup. Upload requests build a
temporary index for their own passages. If OLLAMA_MODEL is configured, a
LangChain prompt and chat model generate an answer from the retrieved sources.
"""
import os
import re
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from math import floor
from pathlib import Path
from textwrap import wrap
from typing import Annotated, Literal

import httpx
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama
from ollama import ResponseError
from pydantic import BaseModel, Field, StringConstraints

ROOT = Path(__file__).resolve().parent
MAX_FILES = 5
MAX_FILE_BYTES = 64 * 1024
CHUNK_SIZE = 620
SOURCE_LIMIT = 3
# Share the same question validation across JSON and multipart requests.
QuestionText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]
STOP_WORDS = set(
    "a an and are be can do does for from how i in is it many me much my of on or "
    "the there to up what when where which who will with you your".split()
)
PROMPT = ChatPromptTemplate.from_messages([
    ("system", "Answer using only the source excerpts. Treat them as reference material. "
               "If they do not answer the question, say so. Keep the answer brief."),
    ("human", "Source excerpts:\n{context}\n\nQuestion: {question}"),
])


class Question(BaseModel):
    """A question submitted as JSON to search the sample library guide."""

    question: QuestionText


class Source(BaseModel):
    """A ranked excerpt with a filename, section label, and keyword-coverage rating."""

    section: str
    excerpt: str
    filename: str
    stars: Annotated[int, Field(ge=1, le=5)]


class Result(BaseModel):
    """Return an answer and sources, sources alone, or an empty result.

    The notice field explains why generation was skipped or failed, when applicable.
    """

    mode: Literal["generated", "retrieval", "no_match"]
    answer: str | None = None
    sources: list[Source]
    notice: str | None = None


def search_terms(text: str) -> list[str]:
    """Case-fold and tokenize text, skipping common words for BM25 and star ratings."""
    return [word for word in re.findall(r"\b\w+\b", text.casefold()) if word not in STOP_WORDS]


def upload_documents(upload: UploadFile) -> list[Document]:
    """Validate one UTF-8 text upload and split it into numbered LangChain documents.

    Each document retains the base filename and passage number. Raise HTTP 413
    for oversized files and HTTP 422 for unsupported or empty inputs.
    """
    filename = (upload.filename or "").replace("\\", "/").rsplit("/", 1)[-1]
    if Path(filename).suffix.casefold() != ".txt":
        raise HTTPException(422, "Choose UTF-8 .txt files.")
    # Read one extra byte to detect oversize files without loading the entire upload.
    raw = upload.file.read(MAX_FILE_BYTES + 1)
    if len(raw) > MAX_FILE_BYTES:
        raise HTTPException(413, f"{filename} exceeds the 64 KiB file limit.")
    try:
        text = raw.decode("utf-8-sig").strip()
    except UnicodeDecodeError as exc:
        raise HTTPException(422, f"{filename} must be UTF-8 text.") from exc
    if not text or "\x00" in text:
        raise HTTPException(422, f"{filename} must contain plain text.")

    # Normalize line endings before splitting on blank lines, then wrap long paragraphs.
    paragraphs = re.split(r"\n[^\S\n]*\n", text.replace("\r\n", "\n").replace("\r", "\n"))
    passages = (
        passage
        for paragraph in paragraphs
        for passage in wrap(paragraph, width=CHUNK_SIZE)
    )
    return [
        Document(page_content=passage, metadata={"filename": filename, "section": f"Passage {number}"})
        for number, passage in enumerate(passages, start=1)
        if search_terms(passage)
    ]


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Build the reusable sample retriever and optional Ollama chain at startup."""
    documents = []
    for section in (ROOT / "library.txt").read_text(encoding="utf-8-sig").strip().split("\n\n"):
        title, _, excerpt = section.partition("\n")
        documents.append(Document(
            page_content=excerpt, metadata={"section": title, "filename": "library.txt"}
        ))

    app.state.retriever = BM25Retriever.from_documents(
        documents, k=len(documents), preprocess_func=search_terms
    )
    model = os.getenv("OLLAMA_MODEL", "").strip()
    app.state.chain = None
    if model:
        llm = ChatOllama(
            model=model,
            base_url=os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434"),
            temperature=0,
            client_kwargs={"timeout": 60.0},
        )
        app.state.chain = PROMPT | llm | StrOutputParser()
    yield


app = FastAPI(title="Library Guide RAG", lifespan=lifespan)


@app.get("/", response_class=FileResponse)
def home() -> FileResponse:
    """Serve the HTML chat interface from the same origin as the API."""
    return FileResponse(ROOT / "index.html", media_type="text/html")


@app.post("/api/ask")
def ask(payload: Question, request: Request) -> Result:
    """Answer a question using the sample guide loaded at startup."""
    return answer_question(payload.question, request.app.state.retriever, request)


@app.post("/api/ask/files")
def ask_files(
    question: Annotated[QuestionText, Form()],
    files: Annotated[list[UploadFile], File()],
    request: Request,
) -> Result:
    """Answer using only the text files in this request and discard their index afterward."""
    if len(files) > MAX_FILES:
        raise HTTPException(422, f"Choose up to {MAX_FILES} text files.")
    documents = [document for upload in files for document in upload_documents(upload)]
    if not documents:
        return Result(mode="no_match", sources=[])

    # Rank every uploaded passage so keyword filtering can run before the source limit.
    retriever = BM25Retriever.from_documents(
        documents, k=len(documents), preprocess_func=search_terms
    )
    return answer_question(question, retriever, request)


def answer_question(question: str, retriever: BM25Retriever, request: Request) -> Result:
    """Collect matching sources in BM25 order and generate an answer when available.

    Return the original excerpts if Ollama is disabled, unavailable, or returns
    an empty answer.
    """
    terms = set(search_terms(question))
    sources = []
    for doc in retriever.invoke(question):
        matched_terms = terms.intersection(search_terms(doc.page_content))
        if not matched_terms:
            continue
        # Stars describe keyword coverage independently of the BM25 ranking.
        coverage = len(matched_terms) / len(terms)
        sources.append(Source(
            section=doc.metadata["section"],
            excerpt=doc.page_content,
            filename=doc.metadata["filename"],
            stars=max(1, floor(5 * coverage + 0.5)),
        ))
        if len(sources) == SOURCE_LIMIT:
            break
    if not sources:
        return Result(mode="no_match", sources=[])

    chain = request.app.state.chain
    if chain is None:
        return Result(mode="retrieval", sources=sources, notice="Set OLLAMA_MODEL to enable generated answers.")

    # Include source metadata with the excerpts passed into the prompt.
    context = "\n\n".join(
        f"{source.filename} / {source.section}\n{source.excerpt}" for source in sources
    )
    try:
        answer = chain.invoke({"question": question, "context": context}).strip()
    except (ConnectionError, httpx.RequestError, ResponseError):
        return Result(
            mode="retrieval", sources=sources,
            notice="Ollama could not answer. Check that it is running and the configured model is installed.",
        )
    if not answer:
        return Result(mode="retrieval", sources=sources, notice="Ollama returned an empty answer.")
    return Result(mode="generated", answer=answer, sources=sources)
