"""Match GEO cells by identifiers and audit counts and exclusions."""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook

from .geo import resolve_raw
from .io_utils import open_text, publish_directory, sha256, write_json
from .matrix_market import build_csr

MISSING = {"", "na", "nan", "none", "unknown", "null", "unassigned"}
VISITS = (0, 3, 7)


def identifiers(path, mode):
    with open_text(path) as handle:
        rows = [line.rstrip("\r\n").split("\t") for line in handle if line.strip()]
    ids = [row[0].strip() for row in rows]
    if not ids or any(not name for name in ids):
        raise ValueError(f"Missing {mode} identifier in {path}")
    if mode == "barcodes":
        return ids
    if len(set(ids)) != len(ids):
        raise ValueError(f"Duplicate stable feature IDs in {path}")
    return pd.DataFrame({"feature_id": ids, "feature_name": [
        row[1].strip() if len(row) > 1 and row[1].strip() else key for row, key in zip(rows, ids)
    ]})


def pick_column(frame, override, candidates, label, optional=False):
    if override:
        if override not in frame:
            raise ValueError(f"{label} column {override!r} missing; columns: {list(frame)}")
        return override
    lookup = {name.lower().strip(): name for name in frame}
    found = next((lookup[name] for name in candidates if name in lookup), None)
    if found is None and not optional:
        raise ValueError(f"Cannot identify {label} column; columns: {list(frame)}")
    return found


def clean(series):
    series = series.astype(str).str.strip()
    return series.mask(series.str.lower().isin(MISSING), "")


def visit_day(value):
    day = recorded_day(value)
    return day if day in VISITS else -1


def recorded_day(value):
    key = re.sub(r"^(?:day|d|visit)[ _-]*", "", value.lower())
    key = re.sub(r"\.0$", "", key)
    return int(key) if key.isascii() and key.isdecimal() else -1


def geo_hto_samples(panel, donors, batches, visit_labels):
    """Reconcile deposited visit codes against the official 3′ HTO sample table."""
    sheet_name = "3' 5' HTO information"
    with open(panel, "rb") as handle:
        workbook = load_workbook(handle, read_only=True, data_only=True)
        try:
            if sheet_name not in workbook.sheetnames:
                return None
            rows = workbook[sheet_name].values
            header = list(next(rows))
            columns = [header.index(name) for name in ("Donor", "Batch", "time", "3' HTO")]
            entries = [tuple(row[i] for i in columns) for row in rows if any(v is not None for v in row)]
        finally:
            workbook.close()
    samples = pd.DataFrame(entries, columns=["donor", "batch", "visit", "hto"]).fillna("").astype(str)
    samples["batch"] = samples.batch.str.strip().str.lower().str.replace(r"^batch", "b", regex=True)
    samples["visit"] = samples.visit.map(visit_day)
    keys = ["donor", "batch", "visit"]
    if (samples.empty or samples.duplicated(keys).any() or samples.hto.duplicated().any()
            or samples.hto.eq("").any() or samples.visit.lt(0).any()):
        raise ValueError("Invalid mapping of donor, batch and visit in the GEO 3′ HTO worksheet")
    labels = pd.DataFrame({"donor": donors, "batch": batches.str.lower().str.replace(r"^batch", "b", regex=True),
                           "recorded_day": visit_labels.map(recorded_day)})
    # The GEO metadata labels the middle visit 2. Match it only when the same
    # donor and batch have the two agreeing endpoints in both official files.
    geo_days = labels[labels.recorded_day.ge(0)].groupby(keys[:2]).recorded_day.agg(frozenset)
    hto_days = samples.groupby(keys[:2]).visit.agg(frozenset)
    supported = [key for key, days in geo_days.items()
                 if days == {0, 2, 7} and hto_days.get(key) == {0, 3, 7}]
    middle_visit = labels.recorded_day.eq(2) & pd.MultiIndex.from_frame(labels[keys[:2]]).isin(supported)
    labels["visit"] = labels.recorded_day.where(labels.recorded_day.isin(VISITS), -1)
    labels.loc[middle_visit, "visit"] = 3
    aligned = labels.merge(samples, on=keys, how="left", validate="many_to_one")
    # Keep verified donors in the pooled analysis when a visit cannot be mapped.
    aligned.loc[aligned.hto.isna(), "visit"] = -1
    aligned["hto"] = aligned.hto.fillna("")
    return aligned


def metadata(path, args, panel=None):
    frame = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    cell = pick_column(frame, args.cell_column, ("cell_id", "barcode", "cell", "cellid", "unnamed: 0"), "cell identifier")
    donor = pick_column(frame, args.donor_column, ("donor", "donor_id", "participant", "subject"), "donor")
    visit = pick_column(frame, args.visit_column, ("time", "visit", "day", "timepoint"), "visit")
    sample = pick_column(frame, args.sample_column, ("sample_id", "sample", "orig.ident"), "biological sample", True)
    capture = pick_column(frame, None, ("lane", "capture"), "capture", True)
    batch = pick_column(frame, None, ("batch",), "batch", True)
    source_sample = clean(frame[sample]) if sample else pd.Series("", index=frame.index)
    df = pd.DataFrame({
        "cell_id": clean(frame[cell]), "donor": clean(frame[donor]),
        "visit_label": clean(frame[visit]), "source_sample_label": source_sample,
        "bio_sample": source_sample.copy(), "source_batch": clean(frame[batch]) if batch else "",
        "capture": clean(frame[capture]) if capture else "",
    })
    df["visit"] = df.visit_label.map(visit_day)
    aligned = geo_hto_samples(panel, df.donor, df.source_batch, df.visit_label) if panel and batch else None
    if aligned is not None:
        df["visit"] = aligned.visit
    if not args.sample_column:
        if aligned is not None:
            df["bio_sample"] = aligned.hto
        else:
            df.loc[df.bio_sample.str.casefold().eq("seuratproject"), "bio_sample"] = ""
    assigned = df[df.bio_sample.ne("") & df.donor.ne("")]
    donors = assigned.groupby("bio_sample").donor.nunique()
    visits = assigned[assigned.visit.ge(0)].groupby("bio_sample").visit.nunique()
    conflicts = set(donors[donors > 1].index) | set(visits[visits > 1].index)
    df["sample_conflict"] = df.bio_sample.isin(conflicts)
    df["metadata_row"] = np.arange(len(df))
    return df


def cell_keys(rna, adt, meta, crosswalk):
    original = {"rna": rna, "adt": adt, "metadata": meta.cell_id.tolist()}
    keys = {source: ids.copy() for source, ids in original.items()}
    if crosswalk:
        mapping = pd.read_csv(crosswalk, dtype=str, keep_default_na=False)
        required = {"source", "index", "original_id", "resolved_id", "capture", "bio_sample", "source_evidence"}
        if required - set(mapping) or mapping.duplicated(["source", "index"]).any():
            raise ValueError(f"Crosswalk requires unique (source,index) with columns {sorted(required)}")
        evidence = {}
        for row in mapping.itertuples(index=False):
            idx = int(row.index)
            if (row.source not in keys or not 0 <= idx < len(keys[row.source])
                    or original[row.source][idx] != row.original_id or not row.resolved_id.strip()
                    or not row.capture.strip() or not row.bio_sample.strip() or not row.source_evidence.strip()):
                raise ValueError(f"Invalid cell crosswalk row: {row}")
            pair = (row.capture, row.bio_sample)
            if row.resolved_id in evidence and pair != evidence[row.resolved_id]:
                raise ValueError(f"Conflicting evidence in crosswalk for {row.resolved_id}")
            evidence[row.resolved_id] = pair
            if row.source == "metadata":
                original_capture, original_sample = meta.loc[idx, ["capture", "bio_sample"]]
                if (original_capture and original_capture != row.capture) or (
                    original_sample and original_sample != row.bio_sample
                ):
                    raise ValueError(f"Crosswalk conflicts with metadata for {row.resolved_id}")
            keys[row.source][idx] = row.resolved_id
    return original, keys


def pair_cells(rna, adt, meta, crosswalk):
    original, keys = cell_keys(rna, adt, meta, crosswalk)
    indices = {"rna": "rna_col", "adt": "adt_col", "metadata": "metadata_row"}
    frames = []
    ledger = []
    for source, ids in keys.items():
        df = pd.DataFrame({"key": ids, indices[source]: np.arange(len(ids))})
        duplicate = df.key.duplicated(keep=False)
        for i in np.flatnonzero(duplicate | df.key.eq("")):
            ledger.append((source, int(i), original[source][i], ids[i],
                           "duplicate_identifier" if duplicate[i] and ids[i] else "missing_identifier"))
        frames.append(df[~duplicate & df.key.ne("")])
    joined = frames[0].merge(frames[1], on="key", how="outer", validate="one_to_one").merge(
        frames[2], on="key", how="outer", validate="one_to_one")
    for row in joined[joined.isna().any(axis=1)].itertuples(index=False):
        missing = "+".join(source for source, col in indices.items() if pd.isna(getattr(row, col)))
        for source, col in indices.items():
            index = getattr(row, col)
            if pd.notna(index):
                i = int(index)
                ledger.append((source, i, original[source][i], row.key, f"unmatched_missing_{missing}"))
    paired = joined.dropna().astype(dict.fromkeys(indices.values(), int)).merge(
        meta, on="metadata_row", validate="one_to_one").sort_values("rna_col").reset_index(drop=True)
    paired["rna_barcode"] = np.asarray(rna)[paired.rna_col]
    paired["adt_barcode"] = np.asarray(adt)[paired.adt_col]
    paired["csr_row"] = np.arange(len(paired))
    return paired, ledger


def normalized_label(value):
    return re.sub(r"[^a-z0-9]+", "", str(value).lower())


CONTROL_WORDS = re.compile(
    r"\bisotype\s*(?:control|ctrl)\b|\bhashtag\b|\bhto[\d _-]*\d*\b|"
    r"\b(?:mouse|rat|hamster|rabbit)[\s._-]*igg(?:[\s._-]*\d[ab]?)?\b",
    re.I,
)
ANTIBODY_CLASS = re.compile(r"(mouse|rat|hamster|rabbit)[^a-z\d]*igg[^a-z\d]*(\d[ab]?)?", re.I)


def control_aliases(value):
    keys = {normalized_label(value)}
    antibody = ANTIBODY_CLASS.search(str(value))
    if antibody:
        keys.add(normalized_label(antibody[1] + "IgG" + (antibody[2] or "")))
    hashtag = re.search(r"(?:hashtag|hto)[\s._-]*(\d+)", str(value), re.I)
    if hashtag:
        keys.add(f"hto{int(hashtag[1])}")
    return keys - {""}


def panel_controls(path, features, explicit=None):
    selected = {}
    valid_ids = set(features.feature_id)
    if explicit:
        confirmed = pd.read_csv(explicit, dtype=str, keep_default_na=False)
        needed = {"feature_id", "reason", "workbook_reference"}
        if needed - set(confirmed) or confirmed.feature_id.duplicated().any():
            raise ValueError(f"Control CSV must have {sorted(needed)} and unique IDs")
        for row in confirmed.itertuples(index=False):
            if (row.feature_id not in valid_ids or row.reason not in {"isotype", "hashing"}
                    or not row.workbook_reference.strip()):
                raise ValueError(f"Invalid workbook-based control entry: {row}")
            selected[row.feature_id] = (row.reason, row.workbook_reference)
    else:
        workbook = load_workbook(path, read_only=True, data_only=True)
        aliases = {}
        for sheet in workbook:
            hashtag_sheet = bool(re.search(r"hash|\bhto\b", sheet.title, re.I)
                                 and not re.search(r"adt|antibod.*and|antibod.*[/+&]", sheet.title, re.I))
            for line, values in enumerate(sheet.values, 1):
                if any(isinstance(v, str) and re.search(r"anti.?human", v, re.I)
                       and not re.search(r"hashtag", v, re.I) for v in values):
                    continue
                control_cells = [str(v).strip() for v in values
                                 if v is not None and CONTROL_WORDS.search(str(v))]
                if not control_cells and not hashtag_sheet:
                    continue
                reason = "hashing" if hashtag_sheet or any(
                    re.search(r"hashtag|\bhto", v, re.I) for v in control_cells) else "isotype"
                for value in values:
                    if value is None:
                        continue
                    for alias in control_aliases(value):
                        if len(alias) >= 4:
                            aliases.setdefault(alias, set()).add((reason, f"{sheet.title}!{line}"))
        workbook.close()
        for row in features.itertuples(index=False):
            keys = control_aliases(row.feature_name) | control_aliases(row.feature_id)
            candidates = sorted({hit for key in keys for hit in aliases.get(key, ())})
            if candidates:
                reasons = {reason for reason, _ in candidates}
                if len(reasons) > 1:
                    raise ValueError(f"Ambiguous workbook matches for {row.feature_id}; use --controls")
                selected[row.feature_id] = (candidates[0][0], "|".join(ref for _, ref in candidates))
    suspect = [row.feature_id for row in features.itertuples(index=False)
               if (CONTROL_WORDS.search(row.feature_name) or CONTROL_WORDS.search(row.feature_id))
               and row.feature_id not in selected]
    if not selected or suspect:
        raise ValueError(
            f"Could not certify the ADT control mapping. Matched {len(selected)} controls; "
            f"unmatched control-like IDs: {suspect}. Review the official workbook and use --controls."
        )
    return pd.DataFrame(
        [(row.feature_id, row.feature_name, *selected.get(row.feature_id, ("retained", "")))
         for row in features.itertuples(index=False)],
        columns=["feature_id", "feature_name", "classification", "workbook_reference"],
    )


def prepare(args):
    raw = resolve_raw(args.raw)
    meta = metadata(raw["metadata"], args, raw["panel"])
    rna_features = identifiers(raw["rna_features"], "features")
    adt_features = identifiers(raw["adt_features"], "features")
    panel = panel_controls(raw["panel"], adt_features, args.controls)
    rna = identifiers(raw["rna_barcodes"], "barcodes")
    adt = identifiers(raw["adt_barcodes"], "barcodes")
    paired, ledger = pair_cells(rna, adt, meta, args.crosswalk)
    if paired.empty:
        raise ValueError("No unambiguous paired RNA, ADT and metadata IDs")
    n = len(paired)
    keep_adt = panel.classification.eq("retained")
    with publish_directory(args.cohort) as out:
        info = {"inputs": {}, "matrix_entries_per_block": args.entries}
        for name, path in {**raw, **{key: Path(value) for key, value in
                (("controls", args.controls), ("crosswalk", args.crosswalk)) if value}}.items():
            info["inputs"][name] = {"file": path.name, "sha256": sha256(path), "bytes": path.stat().st_size}
        conditions = {"unverified_donor": paired.donor.eq("").to_numpy(),
                      "conflicting_sample_assignment": paired.sample_conflict.to_numpy()}
        for view, barcodes, features, keep in (
            ("rna", rna, rna_features, np.ones(len(rna_features), dtype=bool)),
            ("adt", adt, adt_features, keep_adt.to_numpy()),
        ):
            cell_map = np.full(len(barcodes), -1, dtype=np.int64)
            cell_map[paired[f"{view}_col"]] = paired.csr_row
            feature_map = np.full(len(features), -1, dtype=np.int64)
            feature_map[keep] = np.arange(keep.sum())
            valid, total = build_csr(raw[f"{view}_matrix"], out / view, cell_map, feature_map, n, args.entries)
            features[keep].to_csv(out / f"{view}_features.csv", index=False)
            conditions[f"invalid_{view}_counts"] = ~valid
            conditions[f"nonpositive_or_nonfinite_{view}_total"] = ~np.isfinite(total) | (total <= 0)
        for reason, mask in conditions.items():
            for row in paired.loc[mask, ["metadata_row", "cell_id", "key"]].itertuples(index=False):
                ledger.append(("pair", row.metadata_row, row.cell_id, row.key, reason))
        eligible = paired.loc[~np.logical_or.reduce(list(conditions.values()))].copy()
        donors = sorted(eligible.donor.unique(), key=str.encode)
        eligible.to_csv(out / "cells.csv", index=False)
        panel.to_csv(out / "adt_panel_audit.csv", index=False)
        exclusions = pd.DataFrame(ledger, columns=["source", "index_zero_based", "original_id", "paired_id", "reason"])
        exclusions.to_csv(out / "exclusions.csv", index=False)
        info.update({
            "source_cohort_reported": 161764, "rna_columns": len(rna), "adt_columns": len(adt),
            "metadata_rows": len(meta), "unambiguous_pairs": n, "eligible_cells": len(eligible),
            "observed_donors": donors, "unknown_visits": int(eligible.visit.lt(0).sum()),
            "visit_mapping_counts": [
                {"source_visit": label, "analysis_day": int(day), "cells": int(count)}
                for (label, day), count in eligible.groupby(["visit_label", "visit"]).size().items()
            ],
            "biological_samples": int(eligible.loc[eligible.bio_sample.ne(""), "bio_sample"].nunique()),
            "exclusion_ledger_counts": exclusions.reason.value_counts().to_dict(),
        })
        write_json(out / "manifest.json", info)
    if len(donors) != 8:
        raise ValueError(f"Expected eight eligible donors, found {donors}. Audit outputs saved under {args.cohort}.")
