"""RAG pipeline: retrieval, prompt construction and LLM answering (sync and streaming)."""

import logging
from typing import List, Dict, Any, AsyncGenerator, Optional, Tuple
from uuid import UUID
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import Runnable
from langchain_openrouter import ChatOpenRouter
from app.config import settings
from app.vector_service import vector_service
from app.schemas import (
    RagAnswerSchema,
    RetrievedPassage,
    StreamMetaEvent,
    StreamErrorEvent,
    StreamTokenEvent,
)

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are the AIdotIO RAG Assistant.
Answer user questions strictly using the provided context passages.

Follow these strict rules:
1. Grounding: Answer ONLY based on the facts provided in the context below. Do not use outside knowledge or assume facts.
2. Citation: Do NOT write source names, file names, section names or [Source: ...] tags inside the answer text; the app shows the sources separately under the answer. If a citations field is requested, fill it with 'Source: <file>, Section: <section>' for each passage you used.
3. Graceful Refusal: If the provided context does not contain enough information to answer the question, explicitly state:
"I am sorry, but the provided documents do not contain information to answer this question."
Do not guess or hallucinate an answer.

Context:
{context}
"""

PROMPT_TEMPLATE = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_PROMPT),
    ("human", "{question}"),
])


class RAGService:
    """
    LangChain LCEL-powered RAG pipeline with Structured Output for /query
    and real-time SSE token streaming for /query/stream.
    """

    def __init__(self) -> None:
        """Initialize lazy LLM and LCEL chain references."""
        self._llm: ChatOpenRouter | None = None
        self._stream_chain: Runnable | None = None
        self._structured_chain: Runnable | None = None

    def get_llm(self) -> ChatOpenRouter:
        """Lazily instantiate the OpenRouter chat model."""
        if self._llm is None:
            self._llm = ChatOpenRouter(
                model=settings.openrouter_model,
                openrouter_api_key=settings.openrouter_api_key,
                temperature=0.1,
            )
        return self._llm

    def get_stream_chain(self) -> Runnable:
        """Build LCEL chain for token streaming: Prompt | LLM | StrOutputParser."""
        if self._stream_chain is None:
            self._stream_chain = PROMPT_TEMPLATE | self.get_llm() | StrOutputParser()
        return self._stream_chain

    def get_structured_chain(self) -> Runnable:
        """Build LCEL chain with Pydantic structured output for /query."""
        if self._structured_chain is None:
            structured_llm = self.get_llm().with_structured_output(RagAnswerSchema)
            self._structured_chain = PROMPT_TEMPLATE | structured_llm
        return self._structured_chain

    def _prepare_context(
        self, question: str, top_k: int = 3, project_id: Optional[UUID] = None
    ) -> Tuple[List[RetrievedPassage], List[str], str]:
        """Retrieve RRF-ranked passages from one project and format context + citation list."""
        retrieved_passages = vector_service.retrieve(query=question, top_k=top_k, project_id=project_id)
        context_blocks: List[str] = []
        citations: List[str] = []

        for passage in retrieved_passages:
            cite_str = f"Source: {passage.metadata.source}, Section: {passage.metadata.section}"
            if cite_str not in citations:
                citations.append(cite_str)

            context_blocks.append(f"[{cite_str}]\n{passage.content}")

        context_text = (
            "\n\n---\n\n".join(context_blocks)
            if context_blocks
            else "No relevant documents found."
        )
        return retrieved_passages, citations, context_text

    def query(self, question: str, top_k: int = 3, project_id: Optional[UUID] = None) -> Dict[str, Any]:
        """Execute non-streaming RAG query with Pydantic structured output validation."""
        retrieved_passages, citations, context_text = self._prepare_context(question, top_k, project_id)

        try:
            structured_result: RagAnswerSchema = self.get_structured_chain().invoke(
                {"context": context_text, "question": question}
            )
            answer_text = structured_result.answer
            final_citations = structured_result.citations or citations
            is_refusal = structured_result.is_refusal
        except Exception:
            answer_text = self.get_stream_chain().invoke(
                {"context": context_text, "question": question}
            )
            final_citations = citations
            is_refusal = "do not contain information" in answer_text.lower()

        return {
            "answer": answer_text,
            "citations": final_citations,
            "is_refusal": is_refusal,
            "retrieved_passages": retrieved_passages,
        }

    async def stream_query(
        self, question: str, top_k: int = 3, project_id: Optional[UUID] = None
    ) -> AsyncGenerator[str, None]:
        """Stream metadata event followed by token-by-token SSE events."""
        retrieved_passages, citations, context_text = self._prepare_context(question, top_k, project_id)

        meta_event = StreamMetaEvent(
            citations=citations,
            retrieved_passages=retrieved_passages,
        )
        yield f"data: {meta_event.model_dump_json()}\n\n"

        chain = self.get_stream_chain()
        try:
            async for chunk in chain.astream({"context": context_text, "question": question}):
                if chunk:
                    token_event = StreamTokenEvent(token=chunk)
                    yield f"data: {token_event.model_dump_json()}\n\n"
        except Exception as err:  # free OpenRouter models time out or rate-limit; tell the client instead of cutting the stream
            logger.warning("LLM stream failed: %s", err)
            error_event = StreamErrorEvent(message="The AI model did not answer. Please try again.")
            yield f"data: {error_event.model_dump_json()}\n\n"

        yield "data: [DONE]\n\n"


rag_service = RAGService()
