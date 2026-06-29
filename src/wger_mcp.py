"""
FastMCP 3.x Wger MCP Server
Wraps the public Wger REST API (https://wger.de/api/v2) with 6 typed tools.
Serves via Streamable HTTP transport on port 8001.
"""

import os
import re
from typing import Optional

import httpx
from fastmcp import FastMCP
from pydantic import BaseModel

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

WGER_API_BASE = os.environ.get("WGER_API_BASE", "https://wger.de/api/v2").rstrip("/")

# ---------------------------------------------------------------------------
# Pydantic return models
# ---------------------------------------------------------------------------


class ExerciseSearchResult(BaseModel):
    id: int
    name: str
    category: str


class ExerciseDetail(BaseModel):
    id: int
    name: str
    description: str
    category: str
    muscles: list[str]
    muscles_secondary: list[str]
    equipment: list[str]


class MuscleInfo(BaseModel):
    id: int
    name: str
    is_front: bool


class EquipmentInfo(BaseModel):
    id: int
    name: str


class NutritionInfo(BaseModel):
    id: int
    name: str
    energy_kcal: float
    protein_g: float
    carbohydrates_g: float
    fat_g: float


class TDEEResult(BaseModel):
    bmr_kcal: float
    tdee_kcal: float
    activity_level: str
    goal_calories: dict[str, float]


# ---------------------------------------------------------------------------
# Module-level caches for reference data
# ---------------------------------------------------------------------------

_muscles_cache: Optional[list[MuscleInfo]] = None
_equipment_cache: Optional[list[EquipmentInfo]] = None

# ---------------------------------------------------------------------------
# FastMCP server
# ---------------------------------------------------------------------------

mcp = FastMCP(name="wger-mcp", version="1.0.0")


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


async def _get(path: str, params: dict | None = None) -> dict:
    """Perform a GET request against the Wger API and return parsed JSON."""
    url = f"{WGER_API_BASE}{path}"
    async with httpx.AsyncClient(timeout=15.0) as client:
        response = await client.get(url, params=params)
        response.raise_for_status()
        return response.json()


def _safe_float(value) -> float:
    """Cast a value (possibly None or string) to float, defaulting to 0.0."""
    if value is None:
        return 0.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _strip_html(text: str) -> str:
    """Strip HTML tags from Wger description text."""
    return re.sub(r"<[^>]+>", " ", text).strip()


async def _ensure_muscles_cached() -> list[MuscleInfo]:
    """Load muscles from Wger if not already cached."""
    global _muscles_cache
    if _muscles_cache is None:
        data = await _get("/muscle/", {"format": "json", "limit": 100})
        _muscles_cache = [
            MuscleInfo(
                id=item["id"],
                name=item.get("name_en") or item.get("name", ""),
                is_front=item.get("is_front", False),
            )
            for item in data.get("results", [])
        ]
    return _muscles_cache


async def _ensure_equipment_cached() -> list[EquipmentInfo]:
    """Load equipment from Wger if not already cached."""
    global _equipment_cache
    if _equipment_cache is None:
        data = await _get("/equipment/", {"format": "json", "limit": 100})
        _equipment_cache = [
            EquipmentInfo(id=item["id"], name=item.get("name", ""))
            for item in data.get("results", [])
        ]
    return _equipment_cache


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------


@mcp.tool()
async def search_exercises(
    query: str, language: str = "english"
) -> list[ExerciseSearchResult]:
    """
    Search for exercises in the Wger database by name.

    Args:
        query: The exercise name to search for (e.g. "bench press").
        language: Ignored — searches English translations. Use get_exercise()
                  for full detail including category.

    Returns:
        A list of matching exercises with id, name, and category.
        Call get_exercise(id) for full detail including muscles and equipment.
    """
    # The wger exercise-translation API uses case-sensitive exact `name` match.
    # Normalise to Title Case (how most exercises are stored) before querying.
    normalised = query.strip().title()
    data = await _get(
        "/exercise-translation/",
        {"format": "json", "language": 2, "name": normalised, "limit": 20},
    )
    seen: set[int] = set()
    results: list[ExerciseSearchResult] = []
    for item in data.get("results", []):
        exercise_id = item.get("exercise", 0)
        if not exercise_id or exercise_id in seen:
            continue
        seen.add(exercise_id)
        results.append(
            ExerciseSearchResult(
                id=exercise_id,
                name=item.get("name", ""),
                category="",
            )
        )
    return results


@mcp.tool()
async def get_exercise(exercise_id: int) -> ExerciseDetail:
    """
    Retrieve detailed information about a specific exercise.

    Args:
        exercise_id: The Wger base exercise ID.

    Returns:
        Full exercise detail including muscles worked and equipment needed.
    """
    # Ensure reference caches are warm before building detail
    await _ensure_muscles_cached()
    await _ensure_equipment_cached()

    data = await _get(f"/exerciseinfo/{exercise_id}/", {"format": "json"})

    # Category
    category_obj = data.get("category") or {}
    category_name = category_obj.get("name", "")

    # Muscles (primary)
    muscles: list[str] = [
        m.get("name_en") or m.get("name", "")
        for m in data.get("muscles", [])
        if m.get("name_en") or m.get("name")
    ]

    # Muscles (secondary)
    muscles_secondary: list[str] = [
        m.get("name_en") or m.get("name", "")
        for m in data.get("muscles_secondary", [])
        if m.get("name_en") or m.get("name")
    ]

    # Equipment
    equipment: list[str] = [
        e.get("name", "")
        for e in data.get("equipment", [])
        if e.get("name")
    ]

    # Name + description from English translation (language id 2)
    name = ""
    description = ""
    for translation in data.get("translations", []):
        if translation.get("language") == 2:
            name = translation.get("name", "")
            description = _strip_html(translation.get("description", ""))
            break
    # Fallback: first available translation
    if not name and data.get("translations"):
        first = data["translations"][0]
        name = first.get("name", "")
        description = _strip_html(first.get("description", ""))

    return ExerciseDetail(
        id=data.get("id", exercise_id),
        name=name,
        description=description,
        category=category_name,
        muscles=muscles,
        muscles_secondary=muscles_secondary,
        equipment=equipment,
    )


@mcp.tool()
async def list_muscles() -> list[MuscleInfo]:
    """
    List all muscles tracked by Wger.

    Returns:
        A list of muscles with id, English name, and whether they are on
        the front of the body.
    """
    return await _ensure_muscles_cached()


@mcp.tool()
async def list_equipment() -> list[EquipmentInfo]:
    """
    List all equipment types tracked by Wger.

    Returns:
        A list of equipment items with id and name.
    """
    return await _ensure_equipment_cached()


@mcp.tool()
async def get_nutrition_info(ingredient_name: str) -> list[NutritionInfo]:
    """
    Look up nutritional information for a food ingredient.

    Args:
        ingredient_name: The food to look up (e.g. "banana", "chicken breast").

    Returns:
        Up to 10 matching ingredients with macronutrient data per 100 g.
    """
    data = await _get(
        "/ingredient/",
        {
            "format": "json",
            "language": 2,
            "name": ingredient_name,
            "limit": 10,
        },
    )
    results: list[NutritionInfo] = []
    for item in data.get("results", []):
        results.append(
            NutritionInfo(
                id=item["id"],
                name=item.get("name", ""),
                energy_kcal=_safe_float(item.get("energy")),
                protein_g=_safe_float(item.get("protein")),
                carbohydrates_g=_safe_float(item.get("carbohydrates")),
                fat_g=_safe_float(item.get("fat")),
            )
        )
    return results


@mcp.tool()
def calculate_tdee(
    weight_kg: float,
    height_cm: float,
    age_years: int,
    sex: str,
    activity_level: str = "moderately_active",
) -> TDEEResult:
    """
    Calculate Basal Metabolic Rate (BMR) and Total Daily Energy Expenditure (TDEE)
    using the Mifflin-St Jeor formula.

    Args:
        weight_kg: Body weight in kilograms.
        height_cm: Height in centimetres.
        age_years: Age in whole years.
        sex: Biological sex — "male" or "female".
        activity_level: One of sedentary, lightly_active, moderately_active,
                        very_active, extra_active. Defaults to moderately_active.

    Returns:
        BMR, TDEE, and calorie targets for cutting (-500 kcal), maintaining,
        and bulking (+300 kcal).
    """
    activity_multipliers: dict[str, float] = {
        "sedentary": 1.2,
        "lightly_active": 1.375,
        "moderately_active": 1.55,
        "very_active": 1.725,
        "extra_active": 1.9,
    }

    multiplier = activity_multipliers.get(activity_level, 1.55)

    if sex.lower() == "female":
        bmr = 10 * weight_kg + 6.25 * height_cm - 5 * age_years - 161
    else:
        bmr = 10 * weight_kg + 6.25 * height_cm - 5 * age_years + 5

    tdee = bmr * multiplier

    return TDEEResult(
        bmr_kcal=round(bmr, 1),
        tdee_kcal=round(tdee, 1),
        activity_level=activity_level,
        goal_calories={
            "cut": round(tdee - 500, 1),
            "maintain": round(tdee, 1),
            "bulk": round(tdee + 300, 1),
        },
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    mcp.run(transport="streamable-http", host="0.0.0.0", port=8001)
