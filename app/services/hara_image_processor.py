# app/services/hara_image_processor.py

import json
import re
from typing import List

from fastapi import HTTPException, status

from app.config import settings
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

_LIFECYCLE_PROMPT = (
    "You are a data extraction assistant for a machinery-safety (ISO 12100) HARA tool. "
    "The document contains a table of lifecycle tasks. Extract every data row and return a "
    "JSON array. Each object must have:\n"
    "  - \"operating_scenario_id\": the task ID string (e.g. L001, T01)\n"
    "  - \"type\": the task type (e.g. operation, maintenance, cleaning, transport)\n"
    "  - \"scenario\": the full task description text\n"
    "  - \"frequency\": must be exactly one of F1, F2\n"
    "  - \"frequency_rationale\": the rationale text, or null if absent\n"
    "Rules:\n"
    "- Skip header rows entirely.\n"
    "- Preserve the exact IDs as shown (do not renumber).\n"
    "- frequency must be one of F1, F2 — if unclear, make your best guess.\n"
    "- Return ONLY valid JSON — no markdown, no commentary, no code fences."
)


def _media_block(file_base64: str, media_type: str) -> dict:
    """Anthropic content block for an image OR a PDF document."""
    if media_type == "application/pdf":
        return {
            "type": "document",
            "source": {"type": "base64", "media_type": "application/pdf", "data": file_base64},
        }
    return {
        "type": "image",
        "source": {"type": "base64", "media_type": media_type, "data": file_base64},
    }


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
                model=settings.LLM_MODEL,
                max_tokens=8192,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            _media_block(image_base64, media_type),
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

    async def extract_descriptions(
        self,
        file_base64: str,
        media_type: str,
        item_label: str,
    ) -> List[str]:
        """
        Extract a flat list of short text items (e.g. machine-information
        assumptions or machine limits) from an image OR a PDF. Returns a list of
        non-empty description strings.
        """
        prompt = (
            f"You are a data extraction assistant for a machinery-safety (ISO 12100) HARA tool. "
            f"The document lists {item_label}. Extract each distinct item and return ONLY a JSON "
            f"array of strings (one per item) — no markdown, no commentary, no code fences. "
            f"Skip headings and empty rows. Example: [\"Item one\", \"Item two\"]."
        )
        try:
            response = self._client.messages.create(
                model=settings.LLM_MODEL,
                max_tokens=8192,
                messages=[{
                    "role": "user",
                    "content": [
                        _media_block(file_base64, media_type),
                        {"type": "text", "text": prompt},
                    ],
                }],
            )
            raw_text = response.content[0].text.strip()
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
            items = [str(r).strip() for r in rows if str(r).strip()]
            if not items:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Claude could not find any {item_label} in the file.",
                )
            return items
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Error processing file with Claude Vision: {e}",
            )

    async def process_lifecycle_image(
        self,
        file_base64: str,
        media_type: str,
        hara_study_id: str,
    ) -> List[OperatingScenarioCreate]:
        """Extract ISO 12100 lifecycle/task rows from an image OR PDF."""
        try:
            response = self._client.messages.create(
                model=settings.LLM_MODEL,
                max_tokens=8192,
                messages=[{
                    "role": "user",
                    "content": [
                        _media_block(file_base64, media_type),
                        {"type": "text", "text": _LIFECYCLE_PROMPT},
                    ],
                }],
            )
            raw_text = response.content[0].text.strip()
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
            for idx, row in enumerate(rows):
                if not isinstance(row, dict):
                    continue
                task_id   = str(row.get("operating_scenario_id", "")).strip()
                t_type    = str(row.get("type", "")).strip()
                task      = str(row.get("scenario", "")).strip()
                freq      = str(row.get("frequency", "")).strip().upper()
                rationale = row.get("frequency_rationale")
                rationale = str(rationale).strip() if rationale else "Extracted from file"
                if not task_id or not t_type or not task:
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail=f"Row {idx + 1} is missing required fields (id, type, or task).",
                    )
                if freq not in ("F1", "F2"):
                    freq = "F2"
                items.append(
                    OperatingScenarioCreate(
                        operatingScenarioId=task_id,
                        type=t_type,
                        scenario=task,
                        frequency=freq,  # type: ignore[arg-type]
                        frequencyRationale=rationale,
                    )
                )
            if not items:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail="Claude could not find any lifecycle task rows in the file.",
                )
            return items
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"Error processing file with Claude Vision: {e}",
            )