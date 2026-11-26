"""Checks against the live NESO carbon intensity and Octopus Agile APIs.

These call external services, so they only run with RUN_LIVE_TESTS=1 set in the environment.
"""
import os
import unittest
from datetime import datetime, timedelta, timezone

from cpsat_scheduler.data.carbon_intensity import get_intensity_data
from cpsat_scheduler.data.energy_prices import get_tariff_rates


def _now_rounded_utc():
    return datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)


@unittest.skipUnless(os.getenv("RUN_LIVE_TESTS") == "1", "set RUN_LIVE_TESTS=1 to call the live APIs")
class TestLiveDataFeeds(unittest.TestCase):
    def test_live_carbon_intensity_shape(self):
        start = _now_rounded_utc().strftime("%Y-%m-%dT%H:%MZ")
        data = get_intensity_data(_from=start, postcode="RG4", period=24)

        self.assertIn("data", data)
        slots = data["data"]["data"]
        self.assertGreater(len(slots), 0, "No time slots returned for region")
        first = slots[0]
        for key in ("from", "to", "intensity"):
            self.assertIn(key, first)
        self.assertIn("forecast", first["intensity"])

    def test_live_octopus_tariff_shape(self):
        start = _now_rounded_utc()
        df = get_tariff_rates("H", start - timedelta(days=1), start + timedelta(days=1))

        self.assertGreater(len(df), 0)
        self.assertListEqual(sorted(df.columns.tolist()), ["from", "price_p_per_kwh", "to"])
        self.assertTrue(df["from"].is_monotonic_increasing)


if __name__ == "__main__":
    unittest.main()
