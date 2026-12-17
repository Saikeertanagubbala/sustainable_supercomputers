# Green500 merge log

Files merged: green500_top_202106.xlsx, green500_top_202206.xlsx, green500_top_202306.xlsx, green500_top_202406.xlsx, green500_top_202506.xlsx, green500_top_202606.xlsx
Output: `green500_merged_2021_2026.csv`, 3,000 rows x 36 columns, 976 unique systems.

## Schema fixes
- **Renamed** `Power Efficiency [GFlops/Watts]` -> `Energy Efficiency [GFlops/Watts]` (same quantity, header changed after 2021).
- **Dropped** `Power Source.1`: Duplicate header, only in 2021-2024. Non-null exactly when 'Power Source' == 'Optimized' (verified 100% every year) -> no extra info.
- **Dropped** `Memory`: Only 1 non-null value per file (system 'Emmy+', always 513792). Not usable.
- **Relabelled** `Interconnect Family` values {'Ethernet': 'Gigabit Ethernet'} (7 rows).
- Stripped leading/trailing whitespace from every text cell.
- Added `List Year` (the only new column). NOTE: `Year` is the system's *installation* year, `List Year` is the Green500 list it came from.

## Columns not present in every year
- None. After the fixes above, all kept columns exist in all 6 files.

## Data notes (not columns, just things to know before modeling)
- 1178 of 3000 rows (39%) have an energy-efficiency value; the rest never reported power.
- 252 rows have `Power Source` = Optimized: their efficiency is `Optimized Run (HPL) / Optimized Run (Peak Power)`, not `Rmax / Power (kW)`.
- 11 rows (2025-2026 only) have efficiency but a blank `Power (kW)`.
- Systems appear in 1-6 lists, so the same machine can be several rows (group by `System ID` when splitting train/test to avoid leakage).

Efficiency formula check: Submitted rows 100.0% match Rmax/Power; Optimized rows 100.0% match OptHPL/OptPeakPower.

## Cross-year value drift (same System ID, after whitespace cleanup)
Descriptive drift usually means TOP500 re-labelled its taxonomy (e.g. 'Cray/HPE' -> 'HPE', 'Xeon Gold' -> 'Xeon Gold (Skylake)'). Measured drift usually means a real upgrade or re-benchmark. Values were NOT overwritten; each row keeps what its list said.

| column | kind | systems |
|---|---|---|
| Processor Generation | descriptive | 233 |
| Manufacturer | descriptive | 120 |
| System Model | descriptive | 54 |
| Rmax [TFlop/s] | measured | 53 |
| Rpeak [TFlop/s] | measured | 48 |
| Computer | descriptive | 41 |
| Energy Efficiency [GFlops/Watts] | measured | 36 |
| Total Cores | measured | 35 |
| Interconnect | descriptive | 35 |
| Operating System | descriptive | 30 |
| Power (kW) | measured | 29 |
| Accelerator/Co-Processor | descriptive | 27 |
| Accelerator/Co-Processor Cores | measured | 25 |
| System Family | descriptive | 16 |
| Processor | descriptive | 14 |
| Site | descriptive | 10 |
| Year | descriptive | 9 |
| Processor Technology | descriptive | 5 |
| Site ID | descriptive | 3 |
| Name | descriptive | 2 |
| Architecture | descriptive | 1 |
| Segment | descriptive | 1 |