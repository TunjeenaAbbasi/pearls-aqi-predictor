# Data Dictionary

## Day 2 raw ingestion contract

This document describes only the OpenWeather ingestion and local raw-storage
contract completed in Day 2. Cleaning rules, features, targets, and model fields
are intentionally not defined here yet.

### Storage format and location

Successful provider responses are appended as JSON Lines records under:

```text
data/raw/openweather/<location_id>/YYYY/MM/DD/YYYY-MM-DD.jsonl
```

Each line is an auditable record. Provider credentials, request URLs containing
credentials, and authorization headers are never stored. The directory is
ignored by Git.

### Common raw-record fields

| Field | Type | Description |
| --- | --- | --- |
| `provider` | string | Always `openweather` for Day 2. |
| `endpoint_type` | string | `air_pollution` or `current_weather`. |
| `location_id` | string | Deterministic application identifier: `lat_<latitude>_lon_<longitude>` with six decimal places. |
| `latitude` | number | Provider-returned latitude, validated within -90 to 90. |
| `longitude` | number | Provider-returned longitude, validated within -180 to 180. |
| `source_timestamp_utc` | ISO-8601 datetime | OpenWeather `dt`, interpreted as Unix UTC and stored timezone-aware. |
| `request_timestamp_utc` | ISO-8601 datetime | Time the successful HTTP request was made, from a timezone-aware UTC clock. |
| `observation_identity` | string | `provider|endpoint_type|location_id|source_timestamp_utc`; excludes request time. |
| `normalized_record` | object | Validated Day 2 observation fields listed below. |
| `raw_payload` | object | Original decoded provider JSON, preserved without cleaning or transformation. |
| `raw_payload_sha256` | string | SHA-256 of canonical JSON serialization of `raw_payload`. |

Canonical timestamps are always UTC and never converted to Pakistan/local time.
The optional OpenWeather weather timezone offset is retained only as provider
metadata (`timezone_offset_seconds`). Missing or invalid source timestamps are
rejected; request time is never substituted.

### Air-pollution normalized fields

| Field | Type / unit | Description |
| --- | --- | --- |
| `aqi` | integer | OpenWeather provider value, validated as one of 1, 2, 3, 4, 5. |
| `aqi_scale` | string | Always `openweather_1_5`; it is not a 0–500 AQI conversion. |
| `co`, `no`, `no2`, `o3`, `so2`, `pm2_5`, `pm10`, `nh3` | number, µg/m³ | OpenWeather pollutant concentrations, preserved in provider units. |
| `pollutant_unit` | string | `ug/m3`, the ASCII representation used in normalized JSON. |

The air-pollution response requires coordinates as documented array `[lon, lat]`
or provider-returned object `{lon, lat}`, a non-empty `list`, `list[0].dt`,
`list[0].main.aqi`, and all listed component values.
Missing, non-numeric, or out-of-range AQI and required component values reject
the observation.

### Current-weather normalized fields

Required fields are `coord.lat`, `coord.lon`, `dt`, `main.temp`,
`main.pressure`, and `main.humidity`. Temperature values are Celsius because the
request uses `units=metric`; pressure is hPa, humidity/cloud values are percent,
visibility is metres, wind speed is m/s, wind direction is degrees, and rain is
millimetres for the reported one-hour period.

| Field | Optional | Description |
| --- | --- | --- |
| `temperature_c`, `pressure_hpa`, `humidity_percent` | no | Validated weather measurements; humidity must be 0–100. |
| `provider_location_name`, `country_code`, `timezone_offset_seconds` | yes | Provider metadata when supplied. |
| `feels_like_c`, `temp_min_c`, `temp_max_c` | yes | Metric temperature measurements when supplied. |
| `visibility_m`, `wind_speed_mps`, `wind_direction_deg`, `cloud_percent`, `rain_1h_mm` | yes | Provider fields when supplied. |

Optional fields remain `null` when absent; they are never replaced with zero.
Present optional numeric values must be numeric.

### Duplicate and revision behaviour

If a record with the same observation identity and the same payload hash already
exists in its partition file, it is treated as an exact duplicate and is not
appended. A later request time alone does not create a duplicate normalized
observation. A changed payload for the same identity is appended with its new
hash, preserving both provider responses for auditability. Historical records
are never overwritten or deleted by Day 2 storage.

### Operational failure behaviour

- Missing `OPENWEATHER_API_KEY` fails before an HTTP request and never logs the
  credential.
- Requests use a finite 10-second timeout and at most two retries.
- Connection failures, timeouts, HTTP 429, and HTTP 500/502/503/504 are
  retryable. HTTP 429 honours numeric `Retry-After` when supplied.
- HTTP 400/401/403/404 are non-retryable; malformed JSON, missing required
  fields, invalid coordinates, invalid timestamps, invalid AQI, and invalid
  required numeric values reject the response.
- Storage read/write failures raise a typed storage error rather than silently
  losing a provider response.
- Logs contain provider, endpoint, location, and safe correlation context only;
  credentials and credential-bearing URLs are excluded.
