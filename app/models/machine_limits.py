# app/models/machine_limits.py
#
# ISO 12100 "Machine Limits" — four categorized limit tables (use / space / time
# / other), per ISO 12100:2010 §5.3 "determination of the limits of the machinery".
# One document per HARA study in the `hara_machine_limits` collection. Mirrors the
# machine_info model shape (a flat categorized list filtered by the UI).

from pydantic import BaseModel, Field, ConfigDict
from typing import Optional, List, Literal
from datetime import datetime
from bson import ObjectId

from app.models.hara_data import PyObjectId


# The four ISO 12100 limit categories.
MachineLimitCategory = Literal["use", "space", "time", "other"]


class MachineLimitCreate(BaseModel):
    description: str = Field(..., min_length=1)
    category:    MachineLimitCategory
    model_config = ConfigDict(populate_by_name=True)


class MachineLimitUpdate(BaseModel):
    description: Optional[str]                  = None
    category:    Optional[MachineLimitCategory] = None
    model_config = ConfigDict(populate_by_name=True)


class MachineLimit(BaseModel):
    limit_id:    str                 = Field(default_factory=lambda: str(ObjectId()), alias="limitId")
    description: str
    category:    MachineLimitCategory
    created_at:  datetime            = Field(default_factory=datetime.utcnow, alias="createdAt")
    model_config = ConfigDict(populate_by_name=True)


class MachineLimitsInDB(BaseModel):
    id:            Optional[PyObjectId] = Field(default=None, alias="_id")
    hara_study_id: str
    limits:        List[MachineLimit]   = Field(default_factory=list)
    updated_by:    Optional[str]        = None
    created_at:    datetime             = Field(default_factory=datetime.utcnow)
    updated_at:    datetime             = Field(default_factory=datetime.utcnow)
    model_config = ConfigDict(
        populate_by_name=True,
        arbitrary_types_allowed=True,
        json_encoders={ObjectId: str, PyObjectId: str},
    )
