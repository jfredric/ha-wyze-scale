"""Run the Garmin blueprint against the real event shape."""

import shutil
from pathlib import Path

import pytest
from homeassistant.components.persistent_notification import (
    _async_get_or_create_notifications,
)
from homeassistant.exceptions import HomeAssistantError
from homeassistant.setup import async_setup_component

BLUEPRINT = (
    Path(__file__).parents[1]
    / "blueprints/automation/wyze_scale/weigh_in_to_garmin.yaml"
)
PERSON = "aa" * 16
EVENT = {
    "device_address": "AA:BB:CC:DD:EE:FF", "user_id": PERSON,
    "time": "2026-12-25T15:30:00+00:00", "source": "history",
    "weight_kg": 80.25, "bmi": 24.8, "body_fat_pct": 20.1, "muscle_mass_kg": 60.2,
    "bone_mass_kg": 3.1, "water_pct": 55.0, "protein_pct": 18.0,
    "lean_body_mass_kg": 64.1, "visceral_fat_level": 8, "bmr": 1700,
    "body_age": 40, "impedance": 500,
}


@pytest.fixture
async def calls(hass, tmp_path):
    hass.config.config_dir = str(tmp_path)
    dest = tmp_path / "blueprints/automation/wyze_scale"
    dest.mkdir(parents=True)
    shutil.copy(BLUEPRINT, dest)
    seen = []

    async def handler(call):
        seen.append(dict(call.data))
        if call.data["weight"] == 99:
            raise HomeAssistantError("garmin down")

    hass.services.async_register("garmin_connect", "add_body_composition", handler)
    hass.states.async_set("sensor.person_weight", "80", {"user_id": PERSON})
    assert await async_setup_component(hass, "persistent_notification", {})
    assert await async_setup_component(hass, "automation", {"automation": {
        "use_blueprint": {
            "path": "wyze_scale/weigh_in_to_garmin.yaml",
            "input": {"person_weight": "sensor.person_weight",
                      "garmin_weight": "sensor.garmin_weight"},
        }}})
    await hass.async_block_till_done()
    return seen


def notes(hass):
    return _async_get_or_create_notifications(hass)


async def test_sends_only_that_person(hass, calls):
    hass.bus.async_fire("wyze_scale_measurement", {**EVENT, "user_id": "bb" * 16})
    await hass.async_block_till_done()
    assert calls == []
    hass.bus.async_fire("wyze_scale_measurement", EVENT)
    await hass.async_block_till_done()
    assert calls == [{
        "entity_id": "sensor.garmin_weight", "weight": 80.25,
        "timestamp": "2026-12-25T15:30:00+00:00", "bmi": 24.8, "percent_fat": 20.1,
        "percent_hydration": 55.0, "bone_mass": 3.1, "muscle_mass": 60.2,
        "basal_met": 1700, "metabolic_age": 40, "visceral_fat_rating": 8,
    }]
    assert not notes(hass)


async def test_weight_only_and_failure(hass, calls):
    bare = {k: (v if k in ("user_id", "time", "source", "weight_kg") else None)
            for k, v in EVENT.items()}
    hass.bus.async_fire("wyze_scale_measurement", {
        **bare, "weight_kg": 99, "time": "2026-12-24T15:30:00+00:00"})
    hass.bus.async_fire("wyze_scale_measurement", bare)
    await hass.async_block_till_done()
    assert [set(c) for c in calls] == [{"entity_id", "weight", "timestamp"}] * 2
    assert len(notes(hass)) == 1
