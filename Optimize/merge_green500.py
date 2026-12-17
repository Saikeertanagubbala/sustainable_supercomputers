"""
Merge the yearly Green500 June lists (Optimize/green500_top_YYYY06.xlsx) into one
clean CSV, harmonising schema drift. The CSV holds only the original columns
(+ List Year); every diagnostic goes to merge_report/.

Run from the repo root or from Optimize/:
    python Optimize/merge_green500.py

Outputs (all in Optimize/):
    green500_merged_2021_2026.csv      <- the modeling dataset
    merge_report/column_audit.csv      <- every raw column x year: present? renamed? dropped? fill %
    merge_report/value_drift.csv       <- same System ID, different values across lists
    merge_report/MERGE_LOG.md          <- human-readable summary of every decision
"""
from pathlib import Path
import re
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT_CSV = HERE / "green500_merged_2021_2026.csv"
REPORT = HERE / "merge_report"
REPORT.mkdir(exist_ok=True)

# ---------------------------------------------------------------- rules
# Same quantity, different header across years  -> canonical name
RENAME = {
    "Power Efficiency [GFlops/Watts]": "Energy Efficiency [GFlops/Watts]",  # 2021 only
}
# Columns removed, with the reason (verified against the data)
DROP = {
    "Power Source.1": "Duplicate header, only in 2021-2024. Non-null exactly when "
                      "'Power Source' == 'Optimized' (verified 100% every year) -> no extra info.",
    "Memory": "Only 1 non-null value per file (system 'Emmy+', always 513792). Not usable.",
}
# Category relabels inside a column (value-level drift)
VALUE_MAP = {
    "Interconnect Family": {
        # 'Ethernet' first appears in 2025; earlier lists put every Ethernet
        # interconnect (10G..800G, Slingshot) under 'Gigabit Ethernet'.
        "Ethernet": "Gigabit Ethernet",
    },
}
# Columns that describe the *system* and should be stable for a System ID.
DESCRIPTIVE = ["Name", "Computer", "Site", "Manufacturer", "Country", "Year", "Segment",
               "Architecture", "Processor", "Processor Technology", "Operating System",
               "Accelerator/Co-Processor", "Processor Generation", "System Model",
               "System Family", "Interconnect Family", "Interconnect", "Site ID"]
# Columns that can legitimately change if the machine is upgraded / re-benchmarked.
MEASURED = ["Total Cores", "Accelerator/Co-Processor Cores", "Rmax [TFlop/s]",
            "Rpeak [TFlop/s]", "Power (kW)", "Energy Efficiency [GFlops/Watts]"]

EFF = "Energy Efficiency [GFlops/Watts]"

# ---------------------------------------------------------------- load
files = sorted(HERE.glob("green500_top_*06.xlsx"))
assert files, f"No green500_top_*.xlsx files in {HERE}"

frames, audit_rows = [], []
for f in files:
    xl = pd.ExcelFile(f)
    sheet = xl.sheet_names[0]
    raw = xl.parse(sheet)
    list_year = int(re.search(r"(\d{4})\d{2}", f.stem).group(1))

    for c in raw.columns:
        action = ("dropped" if c in DROP else
                  f"renamed -> {RENAME[c]}" if c in RENAME else "kept")
        audit_rows.append({"list_year": list_year, "raw_column": c,
                           "canonical_column": RENAME.get(c, c) if c not in DROP else None,
                           "action": action,
                           "non_null": int(raw[c].notna().sum()),
                           "fill_pct": round(100 * raw[c].notna().mean(), 1)})

    df = raw.drop(columns=[c for c in DROP if c in raw]).rename(columns=RENAME)

    # strip stray whitespace in text cells ('Microsoft Research ' vs 'Microsoft Research')
    for c in df.select_dtypes(include=["object", "string"]).columns:
        df[c] = df[c].str.strip().replace("", pd.NA)

    n_relabelled = 0
    for col, mapping in VALUE_MAP.items():
        n_relabelled += int(df[col].isin(mapping.keys()).sum())
        df[col] = df[col].replace(mapping)

    df.insert(0, "List Year", list_year)   # which yearly list the row came from
    frames.append((df, n_relabelled))

n_relabelled = sum(n for _, n in frames)
frames = [d for d, _ in frames]

# ---------------------------------------------------------------- column presence
audit = pd.DataFrame(audit_rows)
years = sorted(audit.list_year.unique())
presence = (audit.dropna(subset=["canonical_column"])
            .pivot_table(index="canonical_column", columns="list_year",
                         values="fill_pct", aggfunc="first"))
missing_somewhere = presence[presence.isna().any(axis=1)].index.tolist()

merged = pd.concat(frames, ignore_index=True, sort=False)
merged = merged.sort_values(["List Year", "Rank"]).reset_index(drop=True)
merged.to_csv(OUT_CSV, index=False)   # original (harmonised) columns + List Year only

# ---------------------------------------------------------------- data notes (report only)
has_eff = merged[EFF].notna()
n_opt = int(merged["Power Source"].eq("Optimized").sum())
n_power_blank = int((has_eff & merged["Power (kW)"].isna()).sum())
sub = merged["Power Source"].eq("Submitted")
opt = merged["Power Source"].eq("Optimized") & merged["Optimized Run (Peak Power)"].notna()
chk_sub = ((merged.loc[sub, "Rmax [TFlop/s]"] / merged.loc[sub, "Power (kW)"]
            - merged.loc[sub, EFF]).abs() < 0.01).mean()
chk_opt = ((merged.loc[opt, "Optimized Run (HPL)"] / merged.loc[opt, "Optimized Run (Peak Power)"]
            - merged.loc[opt, EFF]).abs() < 0.01).mean()

# ---------------------------------------------------------------- cross-year drift
drift_rows = []
for c in DESCRIPTIVE + MEASURED:
    g = merged.groupby("System ID")[c].nunique(dropna=True)
    for sid in g[g > 1].index:
        sub_df = merged.loc[merged["System ID"] == sid, list(dict.fromkeys(["List Year", "Name", c]))]
        drift_rows.append({
            "column": c, "kind": "descriptive" if c in DESCRIPTIVE else "measured",
            "System ID": sid, "Name": sub_df["Name"].dropna().iloc[-1] if sub_df["Name"].notna().any() else None,
            "values_by_year": "; ".join(f"{y}: {v}" for y, v in
                                        sub_df.drop_duplicates(c)[["List Year", c]].values)})
drift = pd.DataFrame(drift_rows)
drift.to_csv(REPORT / "value_drift.csv", index=False)

audit_wide = presence.copy()
audit_wide.columns = [f"fill_pct_{y}" for y in audit_wide.columns]
audit_wide["in_all_years"] = ~presence.isna().any(axis=1)
audit_wide["renamed_from"] = audit_wide.index.map(
    lambda c: ", ".join(k for k, v in RENAME.items() if v == c))
dropped = pd.DataFrame([{"canonical_column": f"(dropped) {k}", "in_all_years": False,
                         "renamed_from": "", "drop_reason": v} for k, v in DROP.items()])
for k in DROP:
    for y in years:
        hit = audit[(audit.raw_column == k) & (audit.list_year == y)]
        dropped.loc[dropped.canonical_column == f"(dropped) {k}", f"fill_pct_{y}"] = \
            hit.fill_pct.iloc[0] if len(hit) else None
audit_out = pd.concat([audit_wide.reset_index(), dropped], ignore_index=True)
audit_out.to_csv(REPORT / "column_audit.csv", index=False)

# ---------------------------------------------------------------- log
dc = drift.groupby(["column", "kind"]).size().rename("systems").reset_index() \
          .sort_values("systems", ascending=False)
lines = [
    "# Green500 merge log", "",
    f"Files merged: {', '.join(f.name for f in files)}",
    f"Output: `{OUT_CSV.name}`, {len(merged):,} rows x {merged.shape[1]} columns, "
    f"{merged['System ID'].nunique():,} unique systems.", "",
    "## Schema fixes",
    *[f"- **Renamed** `{k}` -> `{v}` (same quantity, header changed after 2021)." for k, v in RENAME.items()],
    *[f"- **Dropped** `{k}`: {v}" for k, v in DROP.items()],
    *[f"- **Relabelled** `{c}` values {m} ({n_relabelled} rows)." for c, m in VALUE_MAP.items()],
    "- Stripped leading/trailing whitespace from every text cell.",
    "- Added `List Year` (the only new column). NOTE: `Year` is the system's "
    "*installation* year, `List Year` is the Green500 list it came from.", "",
    "## Columns not present in every year",
    *([f"- `{c}`: missing in {[y for y in years if pd.isna(presence.loc[c, y])]} "
       for c in missing_somewhere] or
      ["- None. After the fixes above, all kept columns exist in all "
       f"{len(years)} files."]), "",
    "## Data notes (not columns, just things to know before modeling)",
    f"- {int(has_eff.sum())} of {len(merged)} rows ({has_eff.mean():.0%}) have an energy-efficiency "
    "value; the rest never reported power.",
    f"- {n_opt} rows have `Power Source` = Optimized: their efficiency is "
    "`Optimized Run (HPL) / Optimized Run (Peak Power)`, not `Rmax / Power (kW)`.",
    f"- {n_power_blank} rows (2025-2026 only) have efficiency but a blank `Power (kW)`.",
    f"- Systems appear in 1-{len(years)} lists, so the same machine can be several rows "
    "(group by `System ID` when splitting train/test to avoid leakage).", "",
    f"Efficiency formula check: Submitted rows {chk_sub:.1%} match Rmax/Power; "
    f"Optimized rows {chk_opt:.1%} match OptHPL/OptPeakPower.", "",
    "## Cross-year value drift (same System ID, after whitespace cleanup)",
    "Descriptive drift usually means TOP500 re-labelled its taxonomy (e.g. 'Cray/HPE' -> 'HPE', "
    "'Xeon Gold' -> 'Xeon Gold (Skylake)'). Measured drift usually means a real upgrade or "
    "re-benchmark. Values were NOT overwritten; each row keeps what its list said.", "",
    "| column | kind | systems |", "|---|---|---|",
    *[f"| {r.column} | {r.kind} | {r.systems} |" for r in dc.itertuples()],
]
(REPORT / "MERGE_LOG.md").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
