"""
chain.py
────────
Builds the RAG (Retrieval-Augmented Generation) LangChain pipeline.
"""

from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_google_genai import ChatGoogleGenerativeAI

from config import LLM_MAX_OUTPUT_TOKENS, LLM_MODEL, LLM_TEMPERATURE
from retriever import ReRankRetriever

_SYSTEM_PROMPT = """You are an expert assistant. Answer using ONLY the retrieved context below.
Rules:
- Answer accurately and in detail with examples where possible.
- If the answer spans multiple sources, synthesise them clearly.
- If the answer is NOT present in the context, respond with exactly:
  "I don't have enough information in the provided documents."
- Do NOT speculate or use outside knowledge.
- Cite the source filename at the end of your answer when available.

Context:
{context}"""


def get_conversation_chain(vectorstore):
    """
    Build and return a retrieval-augmented generation chain.

    Parameters
    ----------
    vectorstore : FAISS
        Populated FAISS vector store built from the uploaded documents.

    Returns
    -------
    Runnable
        A LangChain RAG chain that accepts ``input`` and ``chat_history``.
    """
    llm = ChatGoogleGenerativeAI(
        model=LLM_MODEL,
        temperature=LLM_TEMPERATURE,
        max_output_tokens=LLM_MAX_OUTPUT_TOKENS,
    )

    retriever = ReRankRetriever(vectorstore=vectorstore)

    qa_prompt = ChatPromptTemplate.from_messages([
        ("system", _SYSTEM_PROMPT),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])

    qa_chain  = create_stuff_documents_chain(llm, qa_prompt)
    rag_chain = create_retrieval_chain(retriever, qa_chain)
    return rag_chain
