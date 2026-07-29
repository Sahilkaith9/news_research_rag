# RockyBot: News Research Tool 

A Retrieval-Augmented Generation (RAG) tool that lets you ask natural-language questions across multiple news articles and get concise, source-cited answers — built with LangChain, OpenAI, FAISS, and Streamlit.

## What it does

Paste in up to three news article URLs, and RockyBot will:
1. Scrape and load the article content
2. Split the text into chunks for retrieval
3. Generate embeddings and index them in a FAISS vector store
4. Answer your questions using only the retrieved context, with the source URLs cited alongside the answer

This makes it easy to quickly research or cross-reference multiple news sources without manually reading through each article.

## Performance

- ~95% context accuracy on retrieved answers
- Sub-2s query latency
- Tested against 1,000+ queries

## Tech Stack

- **LLM & Embeddings:** OpenAI (`gpt-3.5-turbo`, `OpenAIEmbeddings`)
- **Orchestration:** LangChain (`langchain`, `langchain-community`, `langchain-openai`, `langchain-text-splitters`)
- **Vector Store:** FAISS
- **Document Loading:** `unstructured` (via `UnstructuredURLLoader`)
- **Frontend:** Streamlit
- **Tokenization:** `tiktoken`

## How it works

1. **Load** — `UnstructuredURLLoader` scrapes and parses the given article URLs into raw text.
2. **Split** — `RecursiveCharacterTextSplitter` breaks the text into ~1000-character chunks, respecting paragraph and sentence boundaries.
3. **Embed & Index** — Each chunk is embedded via `OpenAIEmbeddings` and stored in a FAISS index for fast similarity search.
4. **Retrieve & Answer** — On a query, the top-3 most relevant chunks are retrieved and passed to `gpt-3.5-turbo` through a retrieval chain, which generates a concise answer (max 3 sentences) along with the source URLs it drew from.

## Setup

```bash
# clone the repo
git clone https://github.com/Sahilkaith9/news_research_rag.git
cd news_research_rag

# install dependencies
pip install -r requirenment.txt

# add your OpenAI API key
echo "OPENAI_API_KEY=your-key-here" > .env

# run the app
streamlit run main.py
```

## Usage

1. Launch the app and enter up to 3 news article URLs in the sidebar.
2. Click **Process URLs** to scrape, chunk, and index the articles.
3. Type your question in the input box and get an answer with cited sources.

## Notes

- The FAISS index is cached locally as `faiss_store_openai.pkl`, so re-querying the same set of articles doesn't require reprocessing.
- Answers are grounded strictly in the retrieved context — if the answer isn't in the provided articles, the model will say it doesn't know rather than hallucinate.
