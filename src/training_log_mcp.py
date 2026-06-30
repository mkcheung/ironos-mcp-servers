"""
FastMCP 3.x Training Log MCP Server
Wraps IronOS backend internal endpoints to expose user training data as AI-callable tools.
Serves via Streamable HTTP transport on port 8002.
"""

import os
from typing import Optional, Any

import httpx
from fastmcp import FastMCP
from pydantic import BaseModel

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

BACKEND_URL = os.environ.get("IRONOS_BACKEND_URL", "http://backend:8000").rstrip("/")
INTERNAL_TOKEN = os.environ.get("INTERNAL_SERVICE_TOKEN", "change-me-in-production")

# ---------------------------------------------------------------------------
# Pydantic return models
# ---------------------------------------------------------------------------


class ExerciseRef(BaseModel):
    id: int
    name: str


class SessionSetInfo(BaseModel):
    exercise: ExerciseRef
    set_index: int
    weight: float
    reps: int
    rpe: Optional[float]
    set_type: str


class SessionInfo(BaseModel):
    id: int
    date: str
    duration_minutes: Optional[int]
    notes: str
    source: str = ""
    sets: list[SessionSetInfo]


class ProgramExerciseInfo(BaseModel):
    exercise: ExerciseRef
    order: int
    target_sets: int
    target_reps_low: int
    target_reps_high: int
    target_rpe: Optional[float]
    target_weight: Optional[float]


class ProgramDayInfo(BaseModel):
    week_number: int
    day_number: int
    name: str
    is_rest: bool
    focus: str
    exercises: list[ProgramExerciseInfo]


class ProgramInfo(BaseModel):
    id: int
    name: str
    goal: str
    start_date: Optional[str]
    length_weeks: int
    status: str
    days: list[ProgramDayInfo]


class LiftEntry(BaseModel):
    date: str
    weight: float
    reps: int
    estimated_1rm: float
    set_type: str


class BodyweightEntry(BaseModel):
    date: str
    weight: float
    rolling_avg: Optional[float]


class BodyCompositionEntry(BaseModel):
    date: str
    weight_kg: Optional[float]
    body_fat_pct: Optional[float]
    lean_mass: Optional[float]
    measurements: dict


class CardioZoneWeek(BaseModel):
    week_start: str
    z2_minutes: float
    total_zone_minutes: float


class GoalProgress(BaseModel):
    baseline: float
    current: float
    target: float
    percent_to_target: float
    on_pace: bool
    projected_completion_date: Optional[str]


class GoalInfo(BaseModel):
    id: int
    goal_type: str
    title: str
    status: str
    target_date: Optional[str]
    target_value: Optional[float]
    baseline_value: float
    exercise_id: Optional[int]
    created_at: str
    progress: Optional[GoalProgress]


class AdherenceStats(BaseModel):
    scheduled_days: int
    completed_days: int
    rate: float


class LogResult(BaseModel):
    id: int
    date: str


class GoalUpdateResult(BaseModel):
    id: int
    title: str
    status: str


class GoalTransitionResult(BaseModel):
    id: int
    status: str


class ProfileUpdateResult(BaseModel):
    user_id: int
    activity_level: str
    height_cm: Optional[float]
    sex: Optional[str]
    experience_level: str
    primary_goal: str


# ---------------------------------------------------------------------------
# Internal HTTP helpers
# ---------------------------------------------------------------------------


async def _get(user_id: int, path: str, params: dict | None = None) -> Any:
    url = f"{BACKEND_URL}/api/internal/users/{user_id}/{path}"
    async with httpx.AsyncClient(timeout=15.0) as client:
        resp = await client.get(url, params=params, headers={"X-Internal-Token": INTERNAL_TOKEN})
        resp.raise_for_status()
        return resp.json()


async def _post(user_id: int, path: str, body: dict) -> Any:
    url = f"{BACKEND_URL}/api/internal/users/{user_id}/{path}"
    async with httpx.AsyncClient(timeout=15.0) as client:
        resp = await client.post(url, json=body, headers={"X-Internal-Token": INTERNAL_TOKEN})
        resp.raise_for_status()
        return resp.json()


async def _patch(user_id: int, path: str, body: dict) -> Any:
    url = f"{BACKEND_URL}/api/internal/users/{user_id}/{path}"
    async with httpx.AsyncClient(timeout=15.0) as client:
        resp = await client.patch(url, json=body, headers={"X-Internal-Token": INTERNAL_TOKEN})
        resp.raise_for_status()
        return resp.json()


# ---------------------------------------------------------------------------
# FastMCP server
# ---------------------------------------------------------------------------

mcp = FastMCP(name="training-log-mcp", version="1.0.0")


# ---------------------------------------------------------------------------
# Read tools
# ---------------------------------------------------------------------------


@mcp.tool()
async def get_current_program(user_id: int) -> Optional[ProgramInfo]:
    """Get the user's current active training program with all days and exercises."""
    data = await _get(user_id, "program/current/")
    if not data:
        return None
    return ProgramInfo(**data)


@mcp.tool()
async def get_recent_sessions(user_id: int, limit: int = 10) -> list[SessionInfo]:
    """Get the user's most recent training sessions with all logged sets."""
    data = await _get(user_id, "sessions/recent/", params={"limit": limit})
    return [SessionInfo(**s) for s in data]


@mcp.tool()
async def lift_history(user_id: int, exercise_id: int, limit: int = 20) -> list[LiftEntry]:
    """Get lift history for a specific exercise, including estimated 1RM per set."""
    data = await _get(user_id, "lift-history/", params={"exercise_id": exercise_id, "limit": limit})
    return [LiftEntry(**e) for e in data]


@mcp.tool()
async def get_weekly_volume(user_id: int, start_date: str, end_date: str) -> dict[str, float]:
    """Get weekly training volume by muscle group (kg * reps) for the given date range."""
    return await _get(user_id, "weekly-volume/", params={"start_date": start_date, "end_date": end_date})


@mcp.tool()
async def get_bodyweight_trend(user_id: int, days: int = 30) -> list[BodyweightEntry]:
    """Get bodyweight trend with 7-day rolling average for the last N days."""
    data = await _get(user_id, "bodyweight/trend/", params={"days": days})
    return [BodyweightEntry(**e) for e in data]


@mcp.tool()
async def get_body_composition(user_id: int) -> Optional[BodyCompositionEntry]:
    """Get the user's latest body composition entry (weight, body fat %, lean mass)."""
    data = await _get(user_id, "body-composition/latest/")
    if not data:
        return None
    return BodyCompositionEntry(**data)


@mcp.tool()
async def get_cardio_zone_summary(user_id: int, weeks: int = 8) -> list[CardioZoneWeek]:
    """Get weekly cardio zone breakdown over the last N weeks."""
    data = await _get(user_id, "cardio/zone-summary/", params={"weeks": weeks})
    return [CardioZoneWeek(**w) for w in data]


@mcp.tool()
async def get_goals(user_id: int, status: str = "active") -> list[GoalInfo]:
    """Get user goals with progress tracking. Status: active, achieved, or abandoned."""
    data = await _get(user_id, "goals/", params={"status": status})
    goals = []
    for g in data:
        progress_data = g.get("progress")
        if progress_data:
            g["progress"] = GoalProgress(**progress_data)
        goals.append(GoalInfo(**g))
    return goals


@mcp.tool()
async def get_adherence(user_id: int, start_date: str, end_date: str) -> AdherenceStats:
    """Get training adherence stats (completed vs scheduled days) for the given date range."""
    data = await _get(user_id, "adherence/", params={"start_date": start_date, "end_date": end_date})
    return AdherenceStats(**data)


# ---------------------------------------------------------------------------
# Write tools
# ---------------------------------------------------------------------------


@mcp.tool()
async def log_session(
    user_id: int,
    date: str,
    sets: list[dict],
    duration_minutes: Optional[int] = None,
    notes: str = "",
    source: str = "chat",
) -> LogResult:
    """
    Log a training session with sets. Each set dict: {exercise_id, set_index, weight, reps, rpe?, set_type?}.
    Rejects implausible weights (>1500kg), reps (>100), or RPE (outside 1-10).
    """
    body: dict = {"date": date, "sets": sets, "notes": notes, "source": source}
    if duration_minutes is not None:
        body["duration_minutes"] = duration_minutes
    data = await _post(user_id, "sessions/log/", body)
    return LogResult(**data)


@mcp.tool()
async def log_bodyweight(user_id: int, date: str, weight: float) -> dict:
    """
    Log a bodyweight entry. Weight in kg. Rejects implausible values (>500kg or <=0).
    Updates existing entry for the same date if one exists.
    """
    data = await _post(user_id, "bodyweight/log/", {"date": date, "weight": weight})
    return data


@mcp.tool()
async def log_body_composition(
    user_id: int,
    date: str,
    weight_kg: Optional[float] = None,
    body_fat_pct: Optional[float] = None,
    lean_mass: Optional[float] = None,
    measurements: Optional[dict] = None,
) -> LogResult:
    """
    Log body composition data. body_fat_pct must be in [1, 70]. Updates existing entry for same date.
    """
    body: dict = {"date": date}
    if weight_kg is not None:
        body["weight_kg"] = weight_kg
    if body_fat_pct is not None:
        body["body_fat_pct"] = body_fat_pct
    if lean_mass is not None:
        body["lean_mass"] = lean_mass
    if measurements is not None:
        body["measurements"] = measurements
    data = await _post(user_id, "body-composition/log/", body)
    return LogResult(**data)


@mcp.tool()
async def log_cardio(
    user_id: int,
    date: str,
    modality: str,
    activity: str,
    duration_minutes: int,
    distance_km: Optional[float] = None,
    avg_heart_rate: Optional[int] = None,
    max_heart_rate: Optional[int] = None,
    avg_pace: Optional[float] = None,
    pace_unit: Optional[str] = None,
    zone_minutes: Optional[dict] = None,
    notes: str = "",
) -> LogResult:
    """
    Log a cardio session with optional heart rate zones. modality: steady, hiit, or sport.
    Rejects implausible duration (>600min) or heart rates (outside 30-250).
    """
    body: dict = {
        "date": date,
        "modality": modality,
        "activity": activity,
        "duration_minutes": duration_minutes,
        "notes": notes,
    }
    if distance_km is not None:
        body["distance_km"] = distance_km
    if avg_heart_rate is not None:
        body["avg_heart_rate"] = avg_heart_rate
    if max_heart_rate is not None:
        body["max_heart_rate"] = max_heart_rate
    if avg_pace is not None:
        body["avg_pace"] = avg_pace
    if pace_unit is not None:
        body["pace_unit"] = pace_unit
    if zone_minutes is not None:
        body["zone_minutes"] = zone_minutes
    data = await _post(user_id, "cardio/log/", body)
    return LogResult(**data)


@mcp.tool()
async def update_goal(
    user_id: int,
    goal_id: int,
    title: Optional[str] = None,
    target_value: Optional[float] = None,
    target_date: Optional[str] = None,
    target_reps: Optional[int] = None,
    target_weight: Optional[float] = None,
) -> GoalUpdateResult:
    """Update a goal's title, target value, or target date. target_value must be > 0."""
    body: dict = {}
    if title is not None:
        body["title"] = title
    if target_value is not None:
        body["target_value"] = target_value
    if target_date is not None:
        body["target_date"] = target_date
    if target_reps is not None:
        body["target_reps"] = target_reps
    if target_weight is not None:
        body["target_weight"] = target_weight
    data = await _patch(user_id, f"goals/{goal_id}/", body)
    return GoalUpdateResult(**data)


@mcp.tool()
async def transition_goal(user_id: int, goal_id: int, new_status: str) -> GoalTransitionResult:
    """
    Transition a goal's status. new_status must be one of: active, achieved, abandoned.
    """
    data = await _post(user_id, f"goals/{goal_id}/transition/", {"new_status": new_status})
    return GoalTransitionResult(**data)


@mcp.tool()
async def update_profile(
    user_id: int,
    activity_level: Optional[str] = None,
    height_cm: Optional[float] = None,
    sex: Optional[str] = None,
    experience_level: Optional[str] = None,
    primary_goal: Optional[str] = None,
    resting_heart_rate: Optional[int] = None,
    max_heart_rate: Optional[int] = None,
    weekly_training_days: Optional[int] = None,
) -> ProfileUpdateResult:
    """
    Update the user's profile. resting_heart_rate must be [30, 200], max_heart_rate [100, 250].
    """
    body: dict = {}
    for k, v in [
        ("activity_level", activity_level),
        ("height_cm", height_cm),
        ("sex", sex),
        ("experience_level", experience_level),
        ("primary_goal", primary_goal),
        ("resting_heart_rate", resting_heart_rate),
        ("max_heart_rate", max_heart_rate),
        ("weekly_training_days", weekly_training_days),
    ]:
        if v is not None:
            body[k] = v
    data = await _patch(user_id, "profile/", body)
    return ProfileUpdateResult(**data)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    mcp.run(transport="streamable-http", host="0.0.0.0", port=8002)
