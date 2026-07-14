import logging

import bleach
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate

import config

logging.basicConfig(level=logging.INFO)

ALLOWED_TABLE_TAGS = ["table", "thead", "tbody", "tr", "th", "td"]
ALLOWED_TABLE_ATTRS = {}


def sanitize_table_html(html: str) -> str:
    """Strip anything that isn't a plain table tag. Defends against a
    malicious/crafted PDF trying to inject script or markup via a
    'table' that unstructured mis-parses."""
    if not html:
        return html
    return bleach.clean(
        html,
        tags=ALLOWED_TABLE_TAGS,
        attributes=ALLOWED_TABLE_ATTRS,
        strip=True,
    )


prompt = ChatPromptTemplate.from_template(
    """
You are a helpful research assistant.

Use ONLY the information provided in the context below.

If the answer cannot be found in the document, reply:
"I could not find the answer in the uploaded document."

-------------------------
CONTEXT
-------------------------
{context}

-------------------------
QUESTION
-------------------------
{question}

Instructions:
- Answer in detail.
- If information comes from a table, mention it. Tables are given as raw HTML -- read the <tr>/<td> structure to correctly match each value to its row and column, but never reproduce the raw HTML tags in your answer, only the meaning.
- Include important numbers.
- Do not make up information.
"""
)


def get_llm():
    """Creates the Ollama chat client. Call this once and reuse it
    (app.py wraps this in @st.cache_resource)."""
    return ChatOllama(model=config.OLLAMA_MODEL, temperature=0)


def build_context(results):
    context = ""

    if results["text"]:
        context += "\n========== TEXT ==========\n\n"
        for doc in results["text"]:
            context += f"\nPage: {doc.metadata.get('page')}\n\n{doc.page_content}\n\n"

    if results["tables"]:
        context += "\n========== TABLES ==========\n\n"
        for table in results["tables"]:
            table_html = sanitize_table_html(table.metadata.get("html"))
            table_repr = table_html if table_html else table.page_content
            context += f"\nPage: {table.metadata.get('page')}\n\n{table_repr}\n\n"

    return context


class OllamaUnavailableError(Exception):
    """Raised when Ollama can't be reached — caught by the UI to show
    a friendly message instead of a stack trace."""


def ask_llm(question, retrieval_results, llm=None):
    """
    Generates an answer. Raises OllamaUnavailableError with a friendly
    message if the local Ollama server can't be reached, instead of
    letting the raw connection error crash the caller.
    """
    context = build_context(retrieval_results)
    chain = prompt | (llm or get_llm())

    try:
        response = chain.invoke({"context": context, "question": question})
        return response.content
    except Exception as e:
        logging.error(f"Ollama call failed: {e}")
        raise OllamaUnavailableError(
            "The AI model is not available right now. "
            "Make sure Ollama is running locally (`ollama serve`) "
            f"and that the '{config.OLLAMA_MODEL}' model is pulled "
            f"(`ollama pull {config.OLLAMA_MODEL}`)."
        ) from e


if __name__ == "__main__":
    from retrieval import Retriever

    retriever = Retriever.load()
    while True:
        question = input("\nQuestion (exit to quit): ")
        if question.lower() == "exit":
            break
        retrieved = retriever.retrieve(question)
        try:
            answer = ask_llm(question, retrieved)
            print("\nAnswer:\n")
            print(answer)
        except OllamaUnavailableError as e:
            print(f"\n⚠️  {e}")
