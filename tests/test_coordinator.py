"""Tests for the sync coordinator, driving a fake BLE client."""

from __future__ import annotations

import asyncio
import time
from datetime import timedelta
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
from bleak.backends.device import BLEDevice
from homeassistant.core import HomeAssistant
from homeassistant.helpers.update_coordinator import UpdateFailed
from homeassistant.util import dt as dt_util
from pytest_homeassistant_custom_component.common import (
    MockConfigEntry,
    async_capture_events,
    async_fire_time_changed,
)

from custom_components.wyze_scale.const import (
    CONF_ADDRESS,
    CONF_DISPLAY_UNIT,
    DOMAIN,
    EVENT_MEASUREMENT,
    MAX_AWAKE_RESYNCS,
    SETTLE_DELAY,
    SUBENTRY_TYPE_USER,
    UNIT_OPTION_KG,
)
from custom_components.wyze_scale.wyze_ble import (
    Measurement,
    UserRecord,
    WyzeScaleError,
)
from custom_components.wyze_scale.wyze_ble.protocol import (
    MEASURE_STATE_FINAL,
    UNIT_KG,
)

from conftest import SCALE_ADDRESS, SCALE_UNIQUE_ID, make_service_info

USER_ID = "aa" * 16
OTHER_USER_ID = "bb" * 16
HISTORY_TIMESTAMP = 1_700_000_000


def make_measurement(
    user_id: str = USER_ID,
    weight_raw: int = 7000,
    timestamp: int | None = HISTORY_TIMESTAMP,
    measure_state: int | None = None,
    battery: int | None = None,
    unit: int | None = None,
) -> Measurement:
    return Measurement(
        user_id=bytes.fromhex(user_id),
        sex=1,
        age=40,
        height=180,
        athlete_mode=0,
        only_weight=0,
        weight_raw=weight_raw,
        impedance=500,
        bfp_raw=250,
        muscle_raw=300,
        bone_raw=30,
        water_raw=550,
        protein_raw=180,
        lbm_raw=525,
        vfal=8,
        bmr=1600,
        body_age=35,
        bmi_raw=216,
        timestamp=timestamp,
        measure_state=measure_state,
        battery=battery,
        unit=unit,
    )


def make_user_record(
    user_id: str = USER_ID,
    weight_raw: int = 7000,
    sex: int = 1,
    age: int = 40,
    height: int = 180,
) -> UserRecord:
    return UserRecord(
        user_id=bytes.fromhex(user_id),
        weight_raw=weight_raw,
        sex=sex,
        age=age,
        height=height,
    )


class FakeClient:
    """Stands in for WyzeScaleClient; configured via class attributes."""

    users: list[UserRecord] = []
    history: dict[str, list[Measurement]] = {}
    fail_drain_for: set[str] = set()
    fail_connect: bool = False
    fail_set_unit: bool = False
    instances: list["FakeClient"] = []

    def __init__(self, on_live_weight=None, **kwargs: Any) -> None:
        self.on_live_weight = on_live_weight
        self.is_connected = False  # skips the live-data linger loop
        self.calls: list[tuple] = []
        FakeClient.instances.append(self)

    @classmethod
    def reset(cls) -> None:
        cls.users = []
        cls.history = {}
        cls.fail_drain_for = set()
        cls.fail_connect = False
        cls.fail_set_unit = False
        cls.instances = []

    @classmethod
    def all_calls(cls) -> list[tuple]:
        return [call for client in cls.instances for call in client.calls]

    async def connect(self, device: BLEDevice) -> None:
        self.calls.append(("connect",))
        if FakeClient.fail_connect:
            raise WyzeScaleError("connection refused")

    async def sync_time(self, epoch: int) -> None:
        self.calls.append(("sync_time", epoch))

    async def set_unit(self, unit: int) -> None:
        self.calls.append(("set_unit", unit))
        if FakeClient.fail_set_unit:
            raise WyzeScaleError("set unit rejected")

    async def get_users(self) -> list[UserRecord]:
        return list(FakeClient.users)

    async def select_user(self, record: UserRecord) -> None:
        self.calls.append(("select_user", record.user_id.hex()))

    async def update_user(self, record: UserRecord) -> None:
        self.calls.append(("update_user", record.user_id.hex()))

    async def delete_user(self, user_id: bytes) -> None:
        self.calls.append(("delete_user", user_id.hex()))

    async def drain_history(self, record: UserRecord, on_record) -> list[Measurement]:
        uid = record.user_id_hex
        self.calls.append(("drain", uid))
        if uid in FakeClient.fail_drain_for:
            raise WyzeScaleError("drain failed")
        records = FakeClient.history.get(uid, [])
        for measurement in records:
            on_record(measurement)
        return records

    async def disconnect(self) -> None:
        self.calls.append(("disconnect",))


@pytest.fixture
def fake_client():
    """Patch the coordinator's BLE client and make the scale reachable."""
    FakeClient.reset()
    ble_device = BLEDevice(SCALE_ADDRESS, "WL_SC3", None)
    with (
        patch(
            "homeassistant.components.bluetooth.async_ble_device_from_address",
            return_value=ble_device,
        ),
        patch("custom_components.wyze_scale.coordinator.WyzeScaleClient", FakeClient),
    ):
        yield FakeClient


@pytest.fixture
async def loaded_entry(
    hass: HomeAssistant, enable_bluetooth: None, mock_entry: MockConfigEntry
) -> MockConfigEntry:
    mock_entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(mock_entry.entry_id)
    await hass.async_block_till_done()
    return mock_entry


USER_FORM_INPUT: dict[str, Any] = {
    "name": "Alice",
    "sex": "female",
    "age": 30,
    "height_cm": 170,
    "weight_kg": 70,
    "athlete_mode": False,
    "weight_only": False,
}


async def _add_user_via_flow(hass: HomeAssistant, entry: MockConfigEntry) -> str:
    """Add a scale user subentry through the UI flow; return its user_id."""
    result = await hass.config_entries.subentries.async_init(
        (entry.entry_id, SUBENTRY_TYPE_USER), context={"source": "user"}
    )
    await hass.config_entries.subentries.async_configure(
        result["flow_id"], USER_FORM_INPUT
    )
    await hass.async_block_till_done()
    return next(iter(entry.subentries.values())).data["user_id"]


async def test_sync_session_drains_history_and_imports_user(
    hass: HomeAssistant, fake_client, loaded_entry: MockConfigEntry
) -> None:
    """A sync stores the measurement, fires the event, and imports the user."""
    fake_client.users = [make_user_record()]
    fake_client.history = {USER_ID: [make_measurement()]}
    events = async_capture_events(hass, EVENT_MEASUREMENT)

    # The first sync imports; collecting starts once the person is opted in.
    await loaded_entry.runtime_data.async_poll_now()
    await hass.async_block_till_done()
    await _set_collect(hass, loaded_entry, USER_ID, True)
    await loaded_entry.runtime_data.async_poll_now()
    await hass.async_block_till_done()

    # The unknown scale-side user was imported as a config subentry.
    subentries = list(loaded_entry.subentries.values())
    assert len(subentries) == 1
    assert subentries[0].data["user_id"] == USER_ID
    assert subentries[0].title == f"Scale user {USER_ID[:6].upper()}"

    # The history record landed in coordinator data (the entry reloaded
    # after the import, so read the fresh coordinator).
    coordinator = loaded_entry.runtime_data
    user = coordinator.data.users[USER_ID]
    assert user.last is not None
    assert user.last.weight_kg == 70.0
    assert user.last.source == "history"
    assert user.last.body_fat_pct == 25.0
    assert user.last.time.timestamp() == HISTORY_TIMESTAMP
    assert coordinator.data.last_sync is not None

    # Every measurement fires the durable event.
    assert len(events) == 1
    assert events[0].data["user_id"] == USER_ID
    assert events[0].data["weight_kg"] == 70.0
    assert events[0].data["device_address"] == SCALE_ADDRESS


async def test_manual_poll_fails_when_scale_asleep(
    hass: HomeAssistant, loaded_entry: MockConfigEntry
) -> None:
    """Poll now raises a translated error; the fallback stays quiet."""
    with patch(
        "homeassistant.components.bluetooth.async_ble_device_from_address",
        return_value=None,
    ):
        with pytest.raises(UpdateFailed) as excinfo:
            await loaded_entry.runtime_data.async_poll_now()
        assert excinfo.value.translation_key == "scale_not_reachable"
        assert excinfo.value.translation_domain == DOMAIN

        # A scheduled (non-manual) refresh is a silent no-op.
        await loaded_entry.runtime_data.async_refresh()
        assert loaded_entry.runtime_data.last_update_success is True


async def test_sync_failure_raises_translated_error(
    hass: HomeAssistant, fake_client, loaded_entry: MockConfigEntry
) -> None:
    """A session failure surfaces as a translated UpdateFailed."""
    fake_client.fail_connect = True

    with pytest.raises(UpdateFailed) as excinfo:
        await loaded_entry.runtime_data.async_poll_now()

    assert excinfo.value.translation_key == "sync_failed"
    assert "connection refused" in excinfo.value.translation_placeholders["error"]
    assert loaded_entry.runtime_data.last_update_success is False
    # The session always disconnects, even on failure.
    assert ("disconnect",) in fake_client.all_calls()


async def test_display_unit_pushed_and_failure_tolerated(
    hass: HomeAssistant, enable_bluetooth: None, fake_client
) -> None:
    """The display unit option is pushed; a set_unit failure isn't fatal."""
    entry = MockConfigEntry(
        domain=DOMAIN,
        data={CONF_ADDRESS: SCALE_ADDRESS},
        unique_id=SCALE_UNIQUE_ID,
        options={CONF_DISPLAY_UNIT: UNIT_OPTION_KG},
    )
    entry.add_to_hass(hass)
    assert await hass.config_entries.async_setup(entry.entry_id)
    await hass.async_block_till_done()

    await entry.runtime_data.async_poll_now()
    assert ("set_unit", UNIT_KG) in fake_client.all_calls()

    fake_client.fail_set_unit = True
    await entry.runtime_data.async_poll_now()
    assert entry.runtime_data.last_update_success is True


async def test_user_created_and_updated_on_scale(
    hass: HomeAssistant, fake_client, loaded_entry: MockConfigEntry
) -> None:
    """Adding/editing a user in HA pushes a create/update to the scale."""
    # Adding a user reloads the entry; the fresh coordinator sees pending
    # work and syncs on its own.
    user_id = await _add_user_via_flow(hass, loaded_entry)
    calls = fake_client.all_calls()
    assert ("select_user", user_id) in calls  # create = select then store
    assert ("update_user", user_id) in calls
    assert user_id in loaded_entry.runtime_data.data.users

    # The scale now has the user; an edited profile is pushed as an
    # update (no select).
    fake_client.users = [
        make_user_record(user_id=user_id, weight_raw=7000, sex=0, age=30, height=170)
    ]
    fake_client.instances.clear()
    subentry = next(iter(loaded_entry.subentries.values()))
    result = await hass.config_entries.subentries.async_init(
        (loaded_entry.entry_id, SUBENTRY_TYPE_USER),
        context={"source": "reconfigure", "subentry_id": subentry.subentry_id},
    )
    await hass.config_entries.subentries.async_configure(
        result["flow_id"], {**USER_FORM_INPUT, "age": 31}
    )
    await hass.async_block_till_done()

    calls = fake_client.all_calls()
    assert ("update_user", user_id) in calls
    assert ("select_user", user_id) not in calls


async def test_user_deleted_from_scale_after_subentry_removed(
    hass: HomeAssistant, fake_client, loaded_entry: MockConfigEntry
) -> None:
    """Removing a user's subentry tombstones and deletes it from the scale."""
    fake_client.users = [make_user_record()]
    await loaded_entry.runtime_data.async_poll_now()
    await hass.async_block_till_done()

    await _set_collect(hass, loaded_entry, USER_ID, True)
    subentry = next(iter(loaded_entry.subentries.values()))
    assert subentry.data["user_id"] == USER_ID
    fake_client.instances.clear()

    # Removing the subentry reloads the entry; the fresh coordinator
    # detects the disappearance, tombstones the user, and syncs to
    # delete it from the scale.
    hass.config_entries.async_remove_subentry(loaded_entry, subentry.subentry_id)
    await hass.async_block_till_done()

    assert ("delete_user", USER_ID) in fake_client.all_calls()
    assert not loaded_entry.subentries
    assert USER_ID not in loaded_entry.runtime_data.data.users


async def test_drain_failure_for_one_user_does_not_strand_others(
    hass: HomeAssistant, fake_client, loaded_entry: MockConfigEntry
) -> None:
    """One user's failed history drain doesn't abort the session."""
    fake_client.users = [make_user_record(), make_user_record(user_id=OTHER_USER_ID)]
    fake_client.history = {
        USER_ID: [make_measurement()],
        OTHER_USER_ID: [make_measurement(user_id=OTHER_USER_ID, weight_raw=8000)],
    }
    await loaded_entry.runtime_data.async_poll_now()
    await hass.async_block_till_done()
    await _set_collect(hass, loaded_entry, USER_ID, True)
    await _set_collect(hass, loaded_entry, OTHER_USER_ID, True)
    fake_client.fail_drain_for = {USER_ID}
    events = async_capture_events(hass, EVENT_MEASUREMENT)

    await loaded_entry.runtime_data.async_poll_now()
    await hass.async_block_till_done()

    assert len(events) == 1
    assert events[0].data["user_id"] == OTHER_USER_ID
    assert loaded_entry.runtime_data.last_update_success is True
    # Both users were still imported.
    assert len(loaded_entry.subentries) == 2


async def test_live_weight_recording_and_dedup(
    hass: HomeAssistant, fake_client, loaded_entry: MockConfigEntry
) -> None:
    """Final live frames are recorded once; noise is ignored."""
    fake_client.users = [make_user_record()]
    await loaded_entry.runtime_data.async_poll_now()
    await hass.async_block_till_done()
    await _set_collect(hass, loaded_entry, USER_ID, True)
    coordinator = loaded_entry.runtime_data
    events = async_capture_events(hass, EVENT_MEASUREMENT)

    final = make_measurement(
        timestamp=None, measure_state=MEASURE_STATE_FINAL, battery=80, unit=UNIT_KG
    )
    coordinator._handle_live_weight(final)
    # The scale repeats the settled frame; only the first one counts.
    coordinator._handle_live_weight(final)
    # Non-final frames and empty user ids are never recorded.
    coordinator._handle_live_weight(make_measurement(timestamp=None, measure_state=0))
    coordinator._handle_live_weight(
        make_measurement(
            user_id="00" * 16, timestamp=None, measure_state=MEASURE_STATE_FINAL
        )
    )
    await hass.async_block_till_done()

    assert len(events) == 1
    assert coordinator.data.battery == 80
    assert coordinator.data.unit == UNIT_KG
    user = coordinator.data.users[USER_ID]
    assert user.last is not None
    assert user.last.source == "live"
    assert user.last.weight_kg == 70.0


async def _set_collect(hass, entry, user_id: str, collect: bool) -> None:
    """Flip a person's collect switch (reloads the entry)."""
    subentry = next(s for s in entry.subentries.values() if s.data["user_id"] == user_id)
    hass.config_entries.async_update_subentry(
        entry, subentry, data={**subentry.data, "collect": collect}
    )
    await hass.async_block_till_done()


async def _two_people(hass, fake_client, entry) -> None:
    """Import two people; HA collects only USER_ID."""
    fake_client.users = [make_user_record(), make_user_record(user_id=OTHER_USER_ID)]
    await entry.runtime_data.async_poll_now()
    await hass.async_block_till_done()
    await _set_collect(hass, entry, USER_ID, True)
    fake_client.instances.clear()


async def test_first_sync_collects_nobody(hass, fake_client, loaded_entry) -> None:
    fake_client.users = [make_user_record()]
    fake_client.history = {USER_ID: [make_measurement()]}
    events = async_capture_events(hass, EVENT_MEASUREMENT)
    await loaded_entry.runtime_data.async_poll_now()
    await hass.async_block_till_done()
    assert not events
    assert len(loaded_entry.subentries) == 1


async def test_only_collected_person_is_drained(hass, fake_client, loaded_entry) -> None:
    await _two_people(hass, fake_client, loaded_entry)
    fake_client.history = {
        USER_ID: [make_measurement()],
        OTHER_USER_ID: [make_measurement(user_id=OTHER_USER_ID)],
    }
    # The Wyze app changed the other person's profile; HA must not revert it.
    fake_client.users = [
        make_user_record(), make_user_record(user_id=OTHER_USER_ID, weight_raw=9000)
    ]
    events = async_capture_events(hass, EVENT_MEASUREMENT)
    await loaded_entry.runtime_data.async_poll_now()
    await hass.async_block_till_done()
    assert [e.data["user_id"] for e in events] == [USER_ID]
    calls = fake_client.all_calls()
    assert ("drain", OTHER_USER_ID) not in calls
    assert not [c for c in calls if c[0] in ("select_user", "update_user", "delete_user")]


async def test_forgetting_uncollected_person_keeps_them_on_scale(
    hass, fake_client, loaded_entry
) -> None:
    await _two_people(hass, fake_client, loaded_entry)
    other = next(
        s for s in loaded_entry.subentries.values() if s.data["user_id"] == OTHER_USER_ID
    )
    hass.config_entries.async_remove_subentry(loaded_entry, other.subentry_id)
    await hass.async_block_till_done()
    await loaded_entry.runtime_data.async_poll_now()
    await hass.async_block_till_done()
    assert not [c for c in fake_client.all_calls() if c[0] == "delete_user"]


async def test_wake_waits_before_connecting_when_sharing(
    hass, fake_client, loaded_entry
) -> None:
    await _two_people(hass, fake_client, loaded_entry)
    coordinator = loaded_entry.runtime_data
    coordinator._last_sync_attempt = 0.0
    coordinator._async_handle_advertisement(make_service_info(), None)
    async_fire_time_changed(hass, dt_util.utcnow() + timedelta(seconds=SETTLE_DELAY - 5))
    await hass.async_block_till_done()
    assert not fake_client.instances
    async_fire_time_changed(hass, dt_util.utcnow() + timedelta(seconds=SETTLE_DELAY + 5))
    await hass.async_block_till_done()
    assert fake_client.instances


async def test_stepping_on_mid_session_disconnects_and_retries(
    hass, fake_client, loaded_entry
) -> None:
    await _two_people(hass, fake_client, loaded_entry)
    coordinator = loaded_entry.runtime_data
    events = async_capture_events(hass, EVENT_MEASUREMENT)

    async def interrupted(self, record, on_record):
        self.on_live_weight(
            make_measurement(OTHER_USER_ID, timestamp=None, measure_state=MEASURE_STATE_FINAL)
        )
        await asyncio.sleep(0)
        assert ("disconnect",) in self.calls
        raise WyzeScaleError("disconnected while draining history")

    with patch.object(FakeClient, "drain_history", interrupted):
        await coordinator.async_poll_now()
    assert not events
    assert coordinator.last_update_success is True

    fake_client.history = {USER_ID: [make_measurement()]}
    async_fire_time_changed(hass, dt_util.utcnow() + timedelta(seconds=SETTLE_DELAY + 5))
    await hass.async_block_till_done()
    assert [e.data["user_id"] for e in events] == [USER_ID]


async def test_awake_check_catches_repeat_weigh_ins(
    hass, fake_client, loaded_entry
) -> None:
    """Weigh-ins minutes apart sync even without an advertisement event."""
    await _two_people(hass, fake_client, loaded_entry)
    coordinator = loaded_entry.runtime_data
    coordinator._cancel_delayed_sync()
    coordinator._last_session_end = coordinator._last_sync_attempt = 0.0
    scheduled = []
    seen = 0.0

    def check(now: float) -> int:
        with patch(
            "homeassistant.components.bluetooth.async_last_service_info",
            return_value=SimpleNamespace(time=seen),
        ):
            coordinator._check_awake(now)
        return len(scheduled)

    with patch.object(
        coordinator, "_schedule_delayed_sync", lambda: scheduled.append(1)
    ):
        seen = 1000.0
        assert check(1001.0) == 1  # woke up
        coordinator._last_sync_attempt = coordinator._last_session_end = 1050.0
        seen = 1060.0
        assert check(1061.0) == 1  # still awake, but inside the cooldown
        seen = 1200.0
        assert check(1201.0) == 2  # still awake: may hold another weigh-in
        assert check(1300.0) == 2  # gone quiet
        seen = 1310.0
        assert check(1311.0) == 3  # used again

        # Never quiet: repeat syncs are capped.
        for step in range(1, 20):
            seen = 1311.0 + step * 50
            check(seen + 1)
        assert len(scheduled) == 3 + MAX_AWAKE_RESYNCS


async def test_awake_check_ignored_when_not_sharing(
    hass, fake_client, loaded_entry
) -> None:
    fake_client.users = [make_user_record()]
    await loaded_entry.runtime_data.async_poll_now()
    await hass.async_block_till_done()
    await _set_collect(hass, loaded_entry, USER_ID, True)
    coordinator = loaded_entry.runtime_data
    coordinator._check_awake(10.0)
    assert coordinator._cancel_delayed is None


async def test_awake_timer_leads_to_a_sync(hass, fake_client, loaded_entry) -> None:
    """End to end: the periodic check notices the scale and a sync follows."""
    await _two_people(hass, fake_client, loaded_entry)
    fake_client.history = {USER_ID: [make_measurement()]}
    events = async_capture_events(hass, EVENT_MEASUREMENT)
    with patch(
        "homeassistant.components.bluetooth.async_last_service_info",
        return_value=SimpleNamespace(time=time.monotonic()),
    ):
        async_fire_time_changed(hass, dt_util.utcnow() + timedelta(seconds=16))
        await hass.async_block_till_done()
    assert loaded_entry.runtime_data._cancel_delayed is not None
    async_fire_time_changed(
        hass, dt_util.utcnow() + timedelta(seconds=16 + SETTLE_DELAY + 5)
    )
    await hass.async_block_till_done()
    assert [e.data["user_id"] for e in events] == [USER_ID]
