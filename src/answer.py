from typing import Dict, List

from anthropic import Anthropic

from src.config import settings


class AnswerGenerator:
    def __init__(self) -> None:
        self.client = Anthropic(
            api_key=settings.anthropic_api_key or "not-needed",
            base_url=settings.anthropic_base_url
        )

    def generate_answer(self, query: str, chunks: List[Dict]) -> Dict:
        """Generate an answer using retrieved chunks with citations.

        Args:
            query: The user's question.
            chunks: List of retrieved chunks with 'id' and 'content'.

        Returns:
            Dict with 'answer' and 'sources' (chunk IDs).
        """
        context = "\n\n".join([f"Chunk {i+1}: {chunk['content']}" for i, chunk in enumerate(chunks)])
        prompt = (
            f"You are an expert assistant. Answer the question based on the provided context.\n"
            f"If the answer cannot be found in the context, say you don't know.\n"
            f"Include citations in the format [Chunk X] where X is the chunk number.\n\n"
            f"Question: {query}\n\n"
            f"Context:\n{context}\n"
            f"Answer:"
        )

        response = self.client.messages.create(
            model=settings.llm_model,
            max_tokens=500,
            messages=[{"role": "user", "content": prompt}],
        )

        answer = response.content[0].text
        sources = list(set([int(cit[1:-1].split()[1]) for cit in answer.split() if cit.startswith("[Chunk")]))

        return {
            "answer": answer,
            "sources": [chunks[i-1]['id'] for i in sources if i <= len(chunks)]
        }


# Singleton instance
answer_generator = AnswerGenerator()

def generate_answer(query: str, chunks: List[Dict]) -> Dict:
    """Generate an answer using retrieved chunks with citations.

    Args:
        query: The user's question.
        chunks: List of retrieved chunks with 'id' and 'content'.

    Returns:
        Dict with 'answer' and 'sources' (chunk IDs).
    """
    return answer_generator.generate_answer(query, chunks)