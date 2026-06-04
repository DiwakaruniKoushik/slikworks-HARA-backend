# app/models/machine_info.py
#
# ISO 12100 "Machine Information" — four categorized assumption tables, modeled
# on the ISO 26262 vehicle-info assumptions pattern (app/models/vehicle_info.py).
# One document per HARA study in the `hara_machine_info` collection, holding a
# flat list of categorized assumptions. The UI filters by category to render the
# four clean tables (machinery description / regulations / experience / ergonomics).

from pydantic import BaseModel, Field, ConfigDict
from typing import Optional, List, Literal
from datetime import datetime
from bson import ObjectId

from app.models.hara_data import PyObjectId


# The four ISO 12100:2010 §5.3 information-gathering categories.
MachineInfoCategory = Literal[
    "machinery_description",   # user/anticipated specs, lifecycle phases, drawings, energy, info for use
    "regulations_standards",   # applicable regulations, standards, technical specs, safety data sheets
    "experience_of_use",       # accident/incident/malfunction & health-damage history, user experience
    "ergonomic_principles",    # relevant ergonomic principles
]


class MachineAssumptionCreate(BaseModel):
    description: str = Field(..., min_length=1)
    category:    MachineInfoCategory
    model_config = ConfigDict(populate_by_name=True)


class MachineAssumptionUpdate(BaseModel):
    description: Optional[str]                 = None
    category:    Optional[MachineInfoCategory] = None
    model_config = ConfigDict(populate_by_name=True)


class MachineAssumption(BaseModel):
    assumption_id: str                = Field(default_factory=lambda: str(ObjectId()), alias="assumptionId")
    description:   str
    category:      MachineInfoCategory
    created_at:    datetime           = Field(default_factory=datetime.utcnow, alias="createdAt")
    model_config = ConfigDict(populate_by_name=True)


class MachineInfoInDB(BaseModel):
    id:            Optional[PyObjectId]    = Field(default=None, alias="_id")
    hara_study_id: str
    assumptions:   List[MachineAssumption] = Field(default_factory=list)
    updated_by:    Optional[str]           = None
    created_at:    datetime                = Field(default_factory=datetime.utcnow)
    updated_at:    datetime                = Field(default_factory=datetime.utcnow)
    model_config = ConfigDict(
        populate_by_name=True,
        arbitrary_types_allowed=True,
        json_encoders={ObjectId: str, PyObjectId: str},
    )
