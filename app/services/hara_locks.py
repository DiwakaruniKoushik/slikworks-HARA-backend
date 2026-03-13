"""
Hazard Lock Manager
In-memory per-hazard locking for collaborative mapping in HARA Tab 3.
A lock is scoped to: hara_id + hazard_id.
Only one user can hold the lock at a time. Locks expire after TTL seconds
if the client fails to send a heartbeat.
"""

import time
from typing import Dict, Optional

class HazardLockManager:
    def __init__(self, ttl_seconds: float = 30.0):
        self._ttl = ttl_seconds
        # key: "{hara_id}:{hazard_id}" → { userId, sessionId, acquiredAt }
        self._locks: Dict[str, Dict] = {}
        
    def _key(self, hara_id: str, hazard_id: str) -> str:
        return f"{hara_id}: {hazard_id}"
    
    def _is_expired(self, lock: dict) -> bool:
        return time.time() - lock["acquiredAt"] > self._ttl
    
    def acquire(
        self,
        hara_id: str,
        hazard_id: str,
        user_id: str,
        session_id: str,
    ) -> bool:
        """
        Try to acquire (or refresh) a lock.
        Returns True if lock was granted, False if blocked by another user.
        """
        key = self._key(hara_id, hazard_id)
        existing = self._locks.get(key)
        
        if existing:
            if self._is_expired(existing):
                # Stale lock - evict and allow acquisition
                del self._locks[key]
            elif existing["userId"] != user_id:
                # Its held by someone else and stil lfresh
                return False
            
            # else: same user refreshing - fall through to upsert
        self._locks[key] = {
            "userId": user_id,
            "sessionId": session_id,
            "acquiredAt": time.time()
        }
        return True
    
    def release(self, hara_id: str, hazard_id: str, user_id: str) -> bool:
        """
        Release a lock. Only the lock owner can release it.
        Returns True if released, False if not owner or not found.
        """
        key = self._key(hara_id, hazard_id)
        lock = self._locks.get(key)
        if lock and lock["userId"] == user_id:
            del self._locks[key]
            return True
        return False
    
    def get_lock(self, hara_id: str, hazard_id: str) -> Optional[dict]:
        """Return active lock info or None if unlocked / expired."""
        key = self._key(hara_id, hazard_id)
        lock = self._locks.get(key)
        if not lock:
            return None
        if self._is_expired(lock):
            del self._locks[key]
            return None
        return lock
    
    def get_all_locks_for_study(self, hara_id: str) -> Dict[str, str]:
        """
        Returns { hazardId: userId } for all active (non-expired) locks
        in a given HARA study. Useful for initial page load sync.
        """
        prefix = f"{hara_id}:"
        result = {}
        expired_keys = []
        
        for key, lock in self._locks.items():
            if not key.startswith(prefix):
                continue
            if self._is_expired(lock):
                expired_keys.append(key)
            else:
                hazard_id = key[len(prefix):]
                result[hazard_id]=lock["userId"]
            
        for k in expired_keys:
            del self._locks[k]
            
        return result
    
    def release_all_for_session(self, session_id: str) -> list[str]:
        """
        Release every lock held by a specific session (e.g. on WS disconnect).
        Returns list of hazard_ids that were released.
        """
        to_delete = [
            key for key, lock in self._locks.items()
            if lock["sessionId"] == session_id
        ]
        released_hazard_ids = [key.split(":", 1)[1] for key in to_delete]
        for key in to_delete:
            del self._locks[key]
            
        return released_hazard_ids
    
    
# Singleton - import this wherever you need
hazard_lock_manager = HazardLockManager(ttl_seconds=30.0)
                