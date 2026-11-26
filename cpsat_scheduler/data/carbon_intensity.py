"""Regional carbon intensity forecasts for Great Britain from NESO's Carbon Intensity API.

The API (https://carbonintensity.org.uk/) is public and needs no key. It forecasts the carbon intensity
of electricity (g CO2/kWh) per half-hour for each of 14 GB regions; a postcode selects the region.
"""
import requests


def get_intensity_data(_from, postcode, period=24):
    """Half-hourly carbon intensity forecasts for the region of `postcode`, for `period` hours.

    `_from` is an ISO 8601 UTC time such as "2026-11-26T15:30Z"; `postcode` is the outward part of a
    UK postcode, e.g. "RG4". Returns the API's JSON response; the forecasts are in
    `response["data"]["data"]`, one entry per half-hour with `from` and `to` times and the forecast in
    `["intensity"]["forecast"]`. The window starts at the half-hour *ending* at `_from` (ask for 13:00
    and the first entry is 12:30-13:00), so match entries to slots by their `from` time rather than by
    position.
    """
    headers = {'Accept': 'application/json'}
    r = requests.get(f'https://api.carbonintensity.org.uk/regional/intensity/{_from}/fw{period}h/postcode/{postcode}', params={}, headers=headers)
    return r.json()
