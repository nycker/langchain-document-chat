# Library Guide RAG

FastAPI serves a plain HTML page styled with Tailwind Play CDN. LangChain's BM25 retriever ranks passages from the sample `library.txt` or your uploaded text files by keyword relevance. With Ollama enabled, a LangChain chat template sends the best matching excerpts and the question to the model. The page shows the answer alongside the retrieved passages.

![Library Guide chat showing a book-renewal question, the matching excerpt, and a source rated five stars](document-chat.jpg)

## Run locally

### Run with Docker

From this directory:

```powershell
docker build -t langchain-document-chat .
docker run --rm -p 127.0.0.1:8002:8000 langchain-document-chat
```

Open [the Docker demo](http://127.0.0.1:8002/). The first build downloads the Python base image and dependencies. The container runs BM25 keyword retrieval without Ollama or model downloads. The browser loads Tailwind styles from the CDN.

### Run with Python

From this directory in PowerShell with Python 3.10 or newer:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn app:app --port 8000
```

Once Uvicorn is running, open [the demo](http://127.0.0.1:8000/) in your browser. Use this address to load the page and its API from FastAPI. Try **Book renewals** to see the excerpt about renewing a book up to two times. Tailwind styles load from the CDN.

## Ask about your files

Choose **Attach files** to select up to five UTF-8 `.txt` files (64 KiB each), then enter a question and choose **Send message**. With files selected, the app searches those files and includes the filename with each passage. Files are sent with each question. Clear the selection or reload the page to search the sample guide again.

## Enable generated answers

With [Ollama](https://ollama.com/) installed and running, stop the FastAPI server and run:

```powershell
ollama pull qwen2.5:1.5b
$env:OLLAMA_MODEL = "qwen2.5:1.5b"
.\.venv\Scripts\python.exe -m uvicorn app:app --port 8000
```

Use any locally available chat model tag for `OLLAMA_MODEL`. Set `OLLAMA_BASE_URL` if your Ollama server uses a different address. With no model configured, the app returns the passages directly.

### Use host Ollama from Docker Desktop

With Ollama running on the host and a model already downloaded, pass its model tag and host address to the container:

```powershell
docker run --rm -p 127.0.0.1:8002:8000 -e OLLAMA_MODEL=qwen2.5:1.5b -e OLLAMA_BASE_URL=http://host.docker.internal:11434 langchain-document-chat
```

Docker Desktop uses `host.docker.internal` to reach services on the host. Set `OLLAMA_BASE_URL` to the reachable Ollama URL if you use a different setup. [Docker Desktop networking](https://docs.docker.com/desktop/features/networking/)

## Request flow

`POST /api/ask` takes JSON with a `question` field for the sample guide. `POST /api/ask/files` takes a multipart `question` field and one or more `files` fields. The response includes the retrieved `sources` and a `mode` of `generated`, `retrieval`, or `no_match`. When generation is enabled and sources match, `ChatPromptTemplate | ChatOllama | StrOutputParser` produces the answer. BM25 uses shared words, so queries phrased with synonyms alone may miss the relevant passage.

### How retrieval and generation work

```mermaid
flowchart TD
    Question["Chat sends a question and any selected files"] --> Files{"Files attached?"}
    Files -->|No| Sample["Use the sample guide index built at startup"]
    Files -->|Yes| Validate["Validate the uploaded UTF-8 text files"]
    Validate -->|Invalid| Rejected["Return an upload error"]
    Validate -->|Valid| Split["Split into numbered passages of up to 620 characters"]
    Split --> Ready{"Any passages with search terms?"}
    Ready -->|No| NoMatch["Return no matching sources"]
    Ready -->|Yes| Build["Build a BM25 index for this request"]
    Sample --> Rank["Rank passages with LangChain BM25Retriever"]
    Build --> Rank
    Rank --> Matches{"Any shared search terms?"}
    Matches -->|No| NoMatch
    Matches -->|Yes| Sources["Keep up to three matches and calculate keyword stars"]
    Sources --> Ollama{"Ollama configured?"}
    Ollama -->|No| Excerpts["Return source excerpts"]
    Ollama -->|Yes| Prompt["Combine the question and excerpts with ChatPromptTemplate"]
    Prompt --> Generate["Generate with ChatOllama and extract text with StrOutputParser"]
    Generate -->|Answer| Answer["Return the generated answer and its sources"]
    Generate -->|Unavailable or empty| Excerpts
```

### Passage ratings

Each source includes a `stars` value from 1 to 5. The app multiplies the fraction of distinct search terms found in the passage by five and rounds to the nearest whole star, with a minimum of one for a match. Common words are skipped. BM25 determines the result order.

## Comparing the two retrieval demos

Both demos accept UTF-8 `.txt` uploads and show matching passages with their filenames.

| | Sentence Transformers demo | LangChain demo |
| --- | --- | --- |
| Passage ranking | Ranks passages by cosine similarity between word-count vectors for the question and each passage. | Uses BM25, which weighs matching words by how common they are across passages and accounts for passage length. |
| Star rating | Rounds the cosine similarity to a five-star scale. | Converts the fraction of distinct search terms found in a passage to a 1–5 star rating. BM25 determines the order of the results. |
| Output | Shows an original excerpt and ranked source passages. | Shows ranked source passages and, when Ollama is enabled, generates an answer using those passages. |

For example, both demos can find the passage that says you can renew a book twice. In the LangChain demo, the passage gets five stars if it contains every search term after common words are removed. In the Sentence Transformers demo, extra words in the passage can lower the cosine similarity. The stars measure relevance. To measure retrieval accuracy, test whether known relevant passages appear in the results.

Both demos currently rely on shared words. A pretrained Sentence Transformers model could match related phrasing such as “extend my loan” and “renew a book” even when the wording differs.

## Practical applications

### Sentence Transformers for embeddings and similarity

Use Sentence Transformers when you need to compare text quickly and consistently. These examples use pretrained embeddings and numerical similarity, so they can run without a generative language model.

- **Search stores and knowledge bases.** A search for “running shoes for rainy weather” can find a product titled “waterproof running footwear.”
- **Recommend related content.** Display related articles or similar job openings by comparing the embedding of the current item with embeddings in your database.
- **Find duplicates and group related content.** Flag repeated support tickets or potential plagiarism for review, or cluster thousands of customer reviews by topic.
- **Classify text without an LLM.** Label emails as “Billing,” “Technical Support,” or “Sales” by comparing each email with representative examples from those categories.

### LangChain for orchestration, documents, and agents

Use LangChain to connect steps such as loading documents, retrieving passages, calling a language model, and passing the result to another system.

- **Chat with your own files (RAG).** Load hundreds of PDFs, contracts, and Word manuals. Split them into passages at paragraph boundaries where possible, retrieve relevant text with embeddings from Sentence Transformers, and use Ollama or GPT to write an answer. Preserve page numbers during ingestion so answers can cite the source page when that metadata is available.
- **Extract structured data.** Pull dates, amounts, and names from invoices or unstructured emails, validate the fields against a schema, and return a JSON object or write the validated record to a database.
- **Build assistants that take action.** A customer support assistant can query a SQL database for order status, look up the return policy in a document, and draft a reply.
- **Automate document workflows.** Fetch a video transcript, summarize it in five key points, translate the summary, and save it to Notion or post it to Slack.

## Run the tests

```powershell
.\.venv\Scripts\python.exe -m unittest -v
```

The generation test checks the request sent to Ollama with a simulated response.
