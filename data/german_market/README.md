# German Market Data

Price data from SMARD.de (Bundesnetzagentur).

## Fetching Data

```bash
python -m watt_worth.data.fetch_smard
```

This will download hourly day-ahead prices for the configured date range
and store them as parquet files in this directory.

## Data Source

- URL: https://www.smard.de/
- API: Free, no authentication required
- Resolution: Hourly
- Market: EPEX Spot DE day-ahead auction
- Unit: EUR/MWh
