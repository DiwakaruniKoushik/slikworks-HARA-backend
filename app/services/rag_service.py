# app/services/rag_service.py

import logging
import httpx
from app.config import settings

logger = logging.getLogger(__name__)


# =============================================================================
# RAG CONTEXT FETCHER
# Supports both iso26262 (Parts 1+3) and iso21448 (SOTIF).
# Never raises — all failures degrade gracefully to zero-shot generation.
# =============================================================================

async def _fetch_rag_context(
    hazard_name:          str,
    hazard_description:   str,
    scenario_description: str,
    standard:             str = "iso26262",
) -> tuple[str, list]:
    """
    Call the SLIKWORKS RAG service to retrieve ISO standard context.

    Args:
        standard: "iso26262" (default) or "iso21448".
                  Controls the query template and the Pinecone metadata filter
                  used by the RAG service.

    Returns:
        (context_block, raw_chunks)
        Both are empty on any failure — caller proceeds zero-shot.
    """
    if not settings.RAG_ENABLED:
        logger.info("[RAG] RAG_ENABLED=false — skipping retrieval")
        return "", []

    if not settings.RAG_SERVICE_URL:
        logger.warning("[RAG] RAG_SERVICE_URL not set — skipping retrieval")
        return "", []

    if standard == "iso21448":
        query = (
            f"ISO 21448 SOTIF guidance for: "
            f"Hazard: {hazard_name}. "
            f"{hazard_description or ''}. "
            f"Operating scenario: {scenario_description}"
        ).strip()
        payload = {
            "query":    query,
            "standard": "iso21448",
            "caller":   "hara",
        }
    else:
        query = (
            f"ISO 26262 Part 3 guidance for: "
            f"Hazard: {hazard_name}. "
            f"{hazard_description or ''}. "
            f"Operating scenario: {scenario_description}"
        ).strip()
        payload = {
            "query":  query,
            "parts":  [1, 3],
            "caller": "hara",
        }

    headers = {}
    if settings.INTERNAL_SECRET:
        headers["X-Internal-Secret"] = settings.INTERNAL_SECRET

    try:
        async with httpx.AsyncClient(timeout=4.0) as client:
            response = await client.post(
                f"{settings.RAG_SERVICE_URL}/api/v1/retrieve",
                json=payload,
                headers=headers,
            )
            response.raise_for_status()
            data = response.json()

            context_block   = data.get("context_block", "")
            raw_chunks      = data.get("chunks", [])
            chunks_returned = data.get("chunks_returned", 0)
            timed_out       = data.get("timed_out", False)

            if timed_out:
                logger.warning(f"[RAG:{standard}] RAG service timed out — falling back to zero-shot")
                return "", []

            if context_block:
                logger.info(f"[RAG:{standard}] Retrieved {chunks_returned} chunks for prompt injection")
                preview = context_block[:800] + ("..." if len(context_block) > 800 else "")
                logger.info(f"[RAG:{standard}] Context block preview:\n{preview}")
            else:
                logger.info(f"[RAG:{standard}] No chunks above threshold — proceeding zero-shot")

            return context_block, raw_chunks

    except httpx.TimeoutException:
        logger.warning(f"[RAG:{standard}] Request timed out — falling back to zero-shot")
        return "", []
    except Exception as exc:
        logger.error(f"[RAG:{standard}] RAG service call failed (non-fatal): {exc}")
        return "", []
