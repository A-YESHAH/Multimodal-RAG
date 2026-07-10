from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate

from config import *


llm = ChatOllama(
    model=OLLAMA_MODEL,
    temperature=0,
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


def build_context(results):

    context = ""

    if results["text"]:

        context += "\n========== TEXT ==========\n\n"

        for doc in results["text"]:

            context += f"""
Page: {doc.metadata.get("page")}

{doc.page_content}

"""

    if results["tables"]:

        context += "\n========== TABLES ==========\n\n"

        for table in results["tables"]:

            table_html = table.metadata.get("html")

            table_repr = table_html if table_html else table.page_content

            context += f"""
Page: {table.metadata.get("page")}

{table_repr}

"""

    return context

def ask_llm(question, retrieval_results):

    context = build_context(retrieval_results)

    chain = prompt | llm

    response = chain.invoke({

        "context": context,

        "question": question

    })

    return response.content


if __name__ == "__main__":

    from retrieval import retrieve

    while True:

        question = input("\nQuestion (exit to quit): ")

        if question.lower() == "exit":
            break

        retrieved = retrieve(question)

        answer = ask_llm(
            question,
            retrieved
        )

        print("\nAnswer:\n")

        print(answer)