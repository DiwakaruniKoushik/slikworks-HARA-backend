"""
Webhook Helper for Real-time Collaboration
Triggers WebSocket broadcasts via collaboration backend
"""

import logging
import httpx
from typing import Literal, Optional, Dict, Any
from app.config import settings

logger = logging.getLogger(__name__)

async def trigger_hara_update_webhook(
    project_id: str,
    user_email: str,
    update_type: Literal[
        "vehicle_information",
        "machine_information",
        "machine_limits",
        "data_setup",
        "mapping",
        "risk_assessment",
        "hazard_locked",
        "hazard_unlocked",
        "banner_dismissed",
        "acceptance_criteria",
        "general",
    ],
    hara_id: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None
):
    """Trigger webhook to broadcast HARA update"""

    logger.debug("Trigger HARA update webhook: project=%s hara=%s type=%s user=%s",
                 project_id, hara_id, update_type, user_email)

    if not settings.COLLABORATION_BACKEND_URL:
        logger.warning("COLLABORATION_BACKEND_URL not configured, skipping webhook")
        return

    webhook_url = f"{settings.COLLABORATION_BACKEND_URL}/api/v1/webhooks/hara-updated"
    payload = {
        "projectId": project_id,
        "updatedBy": user_email,
        "updateType": update_type,
        "haraId": hara_id,
        **(metadata or {})
    }

    try:
        async with httpx.AsyncClient(timeout=5.0) as client:
            response = await client.post(webhook_url, json=payload)

        if response.status_code == 200:
            logger.info("Webhook OK: project=%s hara=%s type=%s user=%s",
                        project_id, hara_id, update_type, user_email)
        else:
            logger.warning("Webhook returned %s: %s", response.status_code, response.text)

    except httpx.ConnectError as e:
        logger.error("Cannot connect to collaboration backend: %s", e)
    except httpx.TimeoutException:
        logger.error("Webhook timeout for project %s", project_id)
    except Exception as e:
        logger.error("Failed to trigger HARA webhook: %s", e)
