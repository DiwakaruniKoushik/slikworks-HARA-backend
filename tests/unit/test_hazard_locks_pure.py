# tests/unit/test_hazard_locks_pure.py
"""
Pure tests for app/services/hara_locks.py — the in-memory per-hazard lock
manager for collaborative HARA mapping. No DB, no async.

Covered:
    acquire / release / heartbeat and mutual exclusion
    get_lock freshness
    TTL expiry (time monkeypatched at the module's `time` import)
    study-prefix filtering in get_all_locks_for_study
    session-scoped release_all_for_session

BUG #3 (confirmed in source, deferred): _key builds "{hara}: {hazard}" with a
colon-SPACE, but get_all_locks_for_study strips the prefix "{hara}:" (colon, no
space) and release_all_for_session does split(":", 1)[1]. Both therefore return
hazard ids with a spurious LEADING SPACE. Locking itself is unaffected (all
mutation paths go through _key consistently), so this is a display / sync-payload
defect. Pinned as xfail(strict=True) for the intended contract + a companion
characterization test asserting the current (buggy) output.
"""

import pytest

import app.services.hara_locks as locks_mod
from app.services.hara_locks import HazardLockManager


@pytest.fixture
def mgr() -> HazardLockManager:
    return HazardLockManager(ttl_seconds=30.0)


@pytest.fixture
def frozen_clock(monkeypatch):
    """Freeze hara_locks.time.time at a mutable value the test can advance."""
    now = {"t": 1000.0}
    monkeypatch.setattr(locks_mod.time, "time", lambda: now["t"])
    return now


# =============================================================================
# acquire / release / mutual exclusion
# =============================================================================

def test_acquire_grants_lock(mgr):
    assert mgr.acquire("H1", "hz1", "userA", "sessA") is True


def test_same_user_reacquire_is_heartbeat(mgr):
    assert mgr.acquire("H1", "hz1", "userA", "sessA") is True
    assert mgr.acquire("H1", "hz1", "userA", "sessA") is True   # refresh, still granted


def test_different_user_blocked(mgr):
    mgr.acquire("H1", "hz1", "userA", "sessA")
    assert mgr.acquire("H1", "hz1", "userB", "sessB") is False


def test_get_lock_reflects_owner(mgr):
    mgr.acquire("H1", "hz1", "userA", "sessA")
    lock = mgr.get_lock("H1", "hz1")
    assert lock["userId"] == "userA"
    assert lock["sessionId"] == "sessA"


def test_get_lock_none_when_absent(mgr):
    assert mgr.get_lock("H1", "hz1") is None


def test_non_owner_cannot_release(mgr):
    mgr.acquire("H1", "hz1", "userA", "sessA")
    assert mgr.release("H1", "hz1", "userB") is False
    assert mgr.get_lock("H1", "hz1") is not None   # still held


def test_owner_releases(mgr):
    mgr.acquire("H1", "hz1", "userA", "sessA")
    assert mgr.release("H1", "hz1", "userA") is True
    assert mgr.get_lock("H1", "hz1") is None


def test_release_missing_returns_false(mgr):
    assert mgr.release("H1", "hz1", "userA") is False


# =============================================================================
# TTL expiry
# =============================================================================

def test_get_lock_evicts_expired(mgr, frozen_clock):
    mgr.acquire("H1", "hz1", "userA", "sessA")
    frozen_clock["t"] = 1031.0   # +31s > 30s ttl
    assert mgr.get_lock("H1", "hz1") is None


def test_fresh_lock_within_ttl_survives(mgr, frozen_clock):
    mgr.acquire("H1", "hz1", "userA", "sessA")
    frozen_clock["t"] = 1029.0   # +29s < 30s ttl
    assert mgr.get_lock("H1", "hz1") is not None


def test_acquire_over_expired_lock_grants_to_new_user(mgr, frozen_clock):
    mgr.acquire("H1", "hz1", "userA", "sessA")
    frozen_clock["t"] = 1031.0
    # userA's lock is stale → acquire evicts it and grants to userB
    assert mgr.acquire("H1", "hz1", "userB", "sessB") is True
    assert mgr.get_lock("H1", "hz1")["userId"] == "userB"


# =============================================================================
# get_all_locks_for_study — study-prefix filtering (+ bug #3)
# =============================================================================

def test_get_all_locks_filters_by_study(mgr):
    mgr.acquire("HARA1", "hz1", "u1", "s1")
    mgr.acquire("HARA2", "hz2", "u2", "s2")
    result = mgr.get_all_locks_for_study("HARA1")
    assert len(result) == 1
    assert list(result.values()) == ["u1"]   # only HARA1's lock present


def test_get_all_locks_drops_expired(mgr, frozen_clock):
    mgr.acquire("HARA1", "hz1", "u1", "s1")
    frozen_clock["t"] = 1031.0
    assert mgr.get_all_locks_for_study("HARA1") == {}


def test_get_all_locks_leading_space_bug_current_behavior(mgr):
    """Companion characterization for bug #3: the returned hazard id currently
    carries a spurious leading space because of the key-format mismatch."""
    mgr.acquire("HARA1", "hazA", "userX", "sessX")
    result = mgr.get_all_locks_for_study("HARA1")
    assert result == {" hazA": "userX"}   # leading space — the bug
    assert "hazA" not in result           # the clean id is NOT returned


@pytest.mark.xfail(strict=True, reason="Bug #3: _key uses colon-space but readback strips colon only, leaking a leading space")
def test_get_all_locks_returns_clean_hazard_id(mgr):
    """Intended contract: hazard ids come back exactly as passed to acquire."""
    mgr.acquire("HARA1", "hazA", "userX", "sessX")
    assert mgr.get_all_locks_for_study("HARA1") == {"hazA": "userX"}


# =============================================================================
# release_all_for_session — session scope (+ bug #3)
# =============================================================================

def test_release_all_for_session_is_session_scoped(mgr):
    mgr.acquire("HARA1", "hzA", "u1", "sess1")
    mgr.acquire("HARA1", "hzB", "u2", "sess2")
    released = mgr.release_all_for_session("sess1")
    assert len(released) == 1
    assert mgr.get_lock("HARA1", "hzB") is not None   # sess2 untouched


def test_release_all_actually_removes_locks(mgr):
    """Regardless of the id-formatting bug, the locks themselves are removed."""
    mgr.acquire("HARA1", "hazA", "userX", "sessX")
    mgr.acquire("HARA1", "hazB", "userX", "sessX")
    mgr.release_all_for_session("sessX")
    assert mgr.get_lock("HARA1", "hazA") is None
    assert mgr.get_lock("HARA1", "hazB") is None


def test_release_all_leading_space_bug_current_behavior(mgr):
    """Companion characterization for bug #3 in the session path."""
    mgr.acquire("HARA1", "hazA", "userX", "sessX")
    mgr.acquire("HARA1", "hazB", "userX", "sessX")
    released = mgr.release_all_for_session("sessX")
    assert set(released) == {" hazA", " hazB"}   # leading spaces — the bug


@pytest.mark.xfail(strict=True, reason="Bug #3: split(':',1)[1] on a colon-space key leaks a leading space")
def test_release_all_returns_clean_hazard_ids(mgr):
    """Intended contract: released hazard ids match what was passed to acquire."""
    mgr.acquire("HARA1", "hazA", "userX", "sessX")
    mgr.acquire("HARA1", "hazB", "userX", "sessX")
    released = mgr.release_all_for_session("sessX")
    assert set(released) == {"hazA", "hazB"}