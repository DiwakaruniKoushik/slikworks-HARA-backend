# app/services/hara_image_processor.py

import json
import re
from typing import List

from fastapi import HTTPException, status

from app.models.hara_data import OperatingScenarioCreate

_VALID_EXPOSURE = {"E0", "E1", "E2", "E3", "E4"}

_IMAGE_PROMPT = (
    "You are a data extraction assistant for a functional safety (ISO 26262 HARA) tool. "
    "The image contains a table of operating scenarios. "
    "Extract every data row and return a JSON array. Each object must have:\n"
    "  - \"operating_scenario_id\": the ID string (e.g. OS001, OS002)\n"
    "  - \"type\": the scenario type (e.g. Highway, Urban, Parking)\n"
    "  - \"scenario\": the full scenario description text\n"
    "  - \"exposure\": must be exactly one of E0, E1, E2, E3, E4\n"
    "  - \"exposure_rationale\": the rationale text, or null if absent\n\n"
    "  - \"image\": a URL string if the cell contains one, or null if blank/absent\n"
    "Rules:\n"
    "- Skip header rows entirely.\n"
    "- Preserve the exact IDs as shown (do not renumber).\n"
    "- If exposure_rationale is blank or missing, set it to null.\n"
    "- exposure must be one of E0, E1, E2, E3, E4 — if unclear, make your best guess.\n"
    "- Return ONLY valid JSON — no markdown, no commentary, no code fences.\n"
    "Example output: [{\"operating_scenario_id\": \"OS001\", \"type\": \"Highway\", "
    "\"scenario\": \"Vehicle travelling at high speed on motorway\", "
    "\"exposure\": \"E4\", \"exposure_rationale\": \"Occurs daily\"}]"
)


class HaraImageProcessor:
    """
    Extracts Operating Scenarios from an image using Claude Vision.
    Mirrors the HAZOP ImageProcessor pattern exactly.
    """

    def __init__(self):
        import anthropic
        from app.config import settings
        self._client = anthropic.Anthropic(api_key=settings.ANTHROPIC_API_KEY)

    async def process_image(
        self,
        image_base64: str,
        media_type: str,
        hara_study_id: str,
    ) -> List[OperatingScenarioCreate]:
        try:
            response = self._client.messages.create(
                model="claude-opus-4-5",
                max_tokens=2048,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image",
                                "source": {
                                    "type":       "base64",
                                    "media_type": media_type,
                                    "data":       image_base64,
                                },
                            },
                            {
                                "type": "text",
                                "text": _IMAGE_PROMPT,
                            },
                        ],
                    }
                ],
            )

            raw_text = response.content[0].text.strip()

            # Strip accidental markdown fences (mirrors HAZOP processor)
            raw_text = re.sub(r"^```(?:json)?\s*", "", raw_text)
            raw_text = re.sub(r"\s*```$", "", raw_text)

            try:
                rows = json.loads(raw_text)
            except json.JSONDecodeError as e:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail=f"Claude returned invalid JSON: {e}. Raw response: {raw_text[:300]}",
                )

            if not isinstance(rows, list):
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail="Claude response was not a JSON array.",
                )

            items: List[OperatingScenarioCreate] = []
            skipped: List[str] = []

            for idx, row in enumerate(rows):
                if not isinstance(row, dict):
                    continue

                os_id     = str(row.get("operating_scenario_id", "")).strip().upper()
                os_type   = str(row.get("type", "")).strip()
                scenario  = str(row.get("scenario", "")).strip()
                exposure  = str(row.get("exposure", "")).strip().upper()
                rationale = row.get("exposure_rationale")
                rationale = str(rationale).strip() if rationale else "Extracted from image"

                if not os_id or not os_type or not scenario:
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail=f"Row {idx + 1} is missing required fields (id, type, or scenario).",
                    )

                if exposure not in _VALID_EXPOSURE:
                    skipped.append(f"{os_id} (invalid exposure: {exposure})")
                    continue
                
                image = row.get("image")
                image = str(image).strip() if image and str(image).strip() not in ("", "None", "null") else None

                items.append(
                    OperatingScenarioCreate(
                        operatingScenarioId=os_id,
                        type=os_type,
                        scenario=scenario,
                        exposure=exposure,  # type: ignore[arg-type]
                        exposureRationale=rationale,
                        image=image,
                    )
                )

            if not items:
                detail = "Claude could not find any valid operating scenario rows in the image."
                if skipped:
                    detail += f" Skipped: {', '.join(skipped)}"
                raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=detail)

            # Duplicate ID check (mirrors HAZOP ExcelProcessor._check_duplicate_ids)
            ids = [item.operating_scenario_id for item in items]
            duplicates = {v for v in ids if ids.count(v) > 1}
            if duplicates:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Duplicate operating scenario IDs found: {', '.join(duplicates)}",
                )

            return items

        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Error processing image with Claude Vision: {e}",
            )