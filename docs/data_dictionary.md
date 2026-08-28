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

## Day 2 historical source-acquisition contract

Historical acquisition persists provider responses and a source-aligned dataset
for later EDA. It does **not** clean values, impute gaps, construct lags or
targets, create features, or select model inputs.

### Sources, ranges, and UTC policy

| Source | Endpoint | Historical fields and units | Provenance notes |
| --- | --- | --- | --- |
| OpenWeather | `/data/2.5/air_pollution/history` | `aqi` (provider scale `openweather_1_5`), `co`, `no`, `no2`, `o3`, `so2`, `pm2_5`, `pm10`, `nh3` (all `ug/m3`) | `dt` Unix timestamps become timezone-aware UTC timestamps. The AQI is preserved as 1â€“5 and is never converted to 0â€“500. |
| Open-Meteo | `https://archive-api.open-meteo.com/v1/archive` | `temperature_2m` (Â°C), `relative_humidity_2m` (%), `surface_pressure` (hPa), `cloud_cover` (%), `wind_speed_10m` (m/s), `wind_direction_10m` (degrees), `precipitation` (mm) | Requested with `timezone=GMT`, Celsius, m/s, and mm. It is historical/reanalysis data, not an OpenWeather current-weather response. Precipitation is the provider's preceding-hour total. |

Both sources are requested in non-overlapping inclusive UTC date chunks of at
most 31 days. Every source timestamp must be an exact timezone-aware UTC hour
inside its requested range. Invalid timestamps, invalid schema/units, or a
conflicting duplicate timestamp reject the acquisition rather than fabricating
a value. Exact duplicate observations are suppressed for the merged output.

### Historical raw storage

Whole provider responses are preserved once per request range as append-only
JSONL batches:

```text
data/raw/openweather/<location_id>/historical/air_pollution_history/YYYY/MM/YYYY-MM.jsonl
data/raw/open_meteo/<location_id>/historical/historical_weather/YYYY/MM/YYYY-MM.jsonl
```

Each batch contains `provider`, `endpoint_type`, `location_id`, latitude,
longitude, `request_timestamp_utc`, `range_start_utc`, `range_end_utc`, a
deterministic range-only `batch_identity`, unmodified `raw_payload`, and its
canonical `raw_payload_sha256`. Re-running the same range with the same hash
does not append it; a changed provider payload is appended for audit history.
No credentials, credential-bearing URL, or authorization header is stored.

### Deterministic source-aligned dataset

The historical output is an outer exact-UTC-hour alignment at:

```text
data/historical/<location_id>/<start-date>_to_<end-date>_utc.csv
```

Its columns are `location_id`, `latitude`, `longitude`, `timestamp_utc`, the
prefixed OpenWeather AQI/pollutant fields and `openweather_raw_payload_sha256`,
then the prefixed Open-Meteo fields and `open_meteo_raw_payload_sha256`.
The hash columns trace every populated provider side to its archived raw batch.
An hour present in only one source remains in the outer alignment with blank
fields for the absent source; this records a gap and is not imputation.

`open_meteo_surface_pressure_hpa` must never be relabelled as OpenWeather
`pressure_hpa`: the providers and measurement semantics are distinct. Optional
Open-Meteo hourly values may be null only when the provider returned null;
missing required hourly arrays or unexpected units reject the response.

Historical requests use the existing 10-second timeout, at most two retries,
bounded exponential backoff, and numeric `Retry-After` for HTTP 429. Timeout,
connection, 429, and 5xx failures are retryable; 400/401/403/404 are not.
Malformed JSON, invalid response structures, timestamp failures, and storage
failures raise typed errors and do not create normalized output.

### Historical validation and quality artifacts

Each successful historical HTTP response is archived before semantic parsing.
If parsing rejects a provider row, the raw batch remains immutable and a linked
append-only validation record stores its payload hash, source timestamp where
available, and safe rejection reason. OpenWeather AQI normalized rows remain
strictly limited to integer values 1â€“5; fractional, null, missing, or otherwise
invalid provider AQI values are not rounded, clamped, or normalized and are
excluded as whole rows.

Missing provider hours are recorded exactly as returned (or absent) and are
never interpolated. The deterministic outer-aligned CSV retains weather-only
hours with null AQI and AQI-only hours with null weather. Its adjacent
`*_quality_report.json` records requested/actual coverage, rejected rows,
missing-hour gap groups, duplicates, outer-join counts, shape, and null counts.

## Processed hourly feature and target contract

The processed dataset remains hourly. Negative pollutant cells are converted to
null individually; AQI is never interpolated, forward-filled, or back-filled.
The approved model schema has exactly 56 current-or-past-looking AQI/pollutant,
lag, complete trailing-window, and calendar features. Historical Open-Meteo
weather is retained for audit but excluded because an equivalent inference-time
weather contract is not yet established. Raw hashes, location metadata, scale,
and provider metadata are also excluded from model inputs.

Targets are exact UTC key lookups: `target_1d`, `target_2d`, and `target_3d`
refer to AQI at T+24, T+48, and T+72 hours, respectively. Chronological splits
use the documented train/validation/test ranges and three-day purges. No learned
imputation, scaling, selection, or transformation is fitted at this stage.
