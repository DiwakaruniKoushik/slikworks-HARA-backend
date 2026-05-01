# app/repos/statistics_repo.py
 
"""
Repository for vmt_statistics and crash_statistics collections.
These are static reference datasets ingested from FHWA 2024 + NHTSA CRSS 2023.
"""

from motor.motor_asyncio import AsyncIOMotorDatabase
from typing import Optional

# ---------------------------------------------------------------------------
# Vehicle type mapping
# hara_vehicle_info uses SLIKWORKS types → statistics DB uses different labels
# ---------------------------------------------------------------------------

_VEHICLE_TYPE_MAP: dict[str, str] = {
    "passenger_car"        : "passenger_car",
    "motorcycle"           : "motorcycle",
    "mid_size_truck"       : "medium_truck",
    "heavy_duty_truck_bus" : "heavy_truck",
}

SUPPORTED_HAZARD_CATEGORIES: set[str] = {
    "rear_end",
    "head_on",
    "angle_intersection",
    "sideswipe_same",
    "sideswipe_opposite",
    "rear_to_rear",
    "pedestrian",
    "cyclist",
    "rollover",
}


class StatisticsRepository:
    def __init__(self, db: AsyncIOMotorDatabase):
        self.vmt_col = db["vmt_statistics"]
        self.crash_col = db["crash_statistics"]
        
    def map_vehicle_type(self, vehicle_type: str) -> Optional[str]:
        """Translate SLIKWORKS vehicle type to statistics DB vehicle type."""
        return _VEHICLE_TYPE_MAP.get(vehicle_type)
    
    async def get_baseline(
        self, 
        vehicle_type: str,
        hazard_category: str,
        region: str = "USA",
    ) -> Optional[dict]:
        """
        Return the full crash_statistics document for a given
        vehicle_type + hazard_category + region.
        Returns None if the combination is not found.
        Handles vehicle type remapping automatically.
        """    
        mapped_vt = self.map_vehicle_type(vehicle_type)
        if not mapped_vt:
            return None
        
        return await self.crash_col.find_one({
            "region": region,
            "vehicle_type": mapped_vt,
            "hazard_category": hazard_category,
        })
        
        
    async def get_vmt(
        self,
        vehicle_type: str,
        region: str = "USA",
    ) -> Optional[dict]:
        """Return the vmt_statistics document for a given vehicle type."""
        mapped_vt = self.map_vehicle_type(vehicle_type)
        if not mapped_vt:
            return None
        
        return await self.vmt_col.find_one({
            "region": region,
            "vehicle_type": mapped_vt,
        })
        
    
    async def get_all_crash_stats_for_vehicle(
        self,
        vehicle_type: str,
        region: str = "USA",
    ) -> list[dict]:
        """Return all 9 crash_statistics documents for a vehicle type."""
        mapped_vt = self.map_vehicle_type(vehicle_type)
        if not mapped_vt:
            return []
        
        cursor = self.crash_col.find({
            "region": region,
            "vehicle_type": mapped_vt,
        })
        
        return await cursor.to_list(length=None)