"""Prepare an independent 1–3 object paired snapshot for learning diagnostics."""
from __future__ import annotations

from contextlib import closing
from pathlib import Path
import shutil
import sqlite3
import uuid

import numpy as np

from .data import read_training_reference_thicknesses, read_xyz, valid_sample_id

# The DATA_SPEC schema 1, also used by examples/database/schema.sql.
_SCHEMA = """
CREATE TABLE metadata (
    schema_version INTEGER PRIMARY KEY CHECK (schema_version = 1),
    database_id TEXT NOT NULL CHECK (length(database_id) > 0),
    sample_count INTEGER NOT NULL CHECK (sample_count >= 1),
    thickness_median_normalized REAL NOT NULL
        CHECK (thickness_median_normalized > 0)
);
CREATE TABLE samples (
    sample_index INTEGER PRIMARY KEY CHECK (sample_index >= 0),
    sample_id TEXT NOT NULL UNIQUE CHECK (length(sample_id) > 0),
    scan TEXT NOT NULL CHECK (length(scan) > 0),
    model TEXT NOT NULL CHECK (length(model) > 0)
);
"""


def prepare_small_database(output: Path, pairs) -> dict:
    """Copy explicitly paired normalized files into a new, portable snapshot.

    Read the *copied* data with the production parsers; compute the global
    median from every reference plate in original normalized FP64 coordinates.
    A new UUID identifies each publication. No normalization, pair inference,
    data augmentation or training-time statistics are performed.
    """
    pairs = [(ident, Path(scan), Path(model)) for ident, scan, model in pairs]
    if not 1 <= len(pairs) <= 3:
        raise ValueError("provide 1–3 explicit --pair ID SCAN MODEL entries")
    ids = [ident for ident, _, _ in pairs]
    if any(not valid_sample_id(i) for i in ids):
        raise ValueError("sample_id must be nonempty text without NUL")
    if len(set(ids)) != len(ids):
        raise ValueError("sample_id must be unique within the new snapshot")

    output = Path(output).resolve()
    # Exclusively own a new directory. Never clean up or modify a pre-existing
    # directory, source snapshot, or another run's data.
    output.mkdir(parents=True, exist_ok=False)
    database_id = f"rgformer_small_{uuid.uuid4().hex}"
    rows, details, thicknesses = [], [], []
    try:
        (output / "scans").mkdir()
        (output / "references").mkdir()
        for i, (ident, source_scan, source_model) in enumerate(pairs):
            # IDs are data, not filenames; paths work for arbitrary sample IDs.
            scan = f"scans/{i:03d}.txt"
            model = f"references/{i:03d}.json"
            shutil.copyfile(source_scan, output / scan)
            shutil.copyfile(source_model, output / model)
            xyz = read_xyz(output / scan)
            point_count = int(xyz.shape[0])
            del xyz
            # One strict streaming read with the same FP32 conversion checks
            # as the training dataset; retain only the original FP64 h values.
            values = read_training_reference_thicknesses(output / model)
            thicknesses.append(values)
            details.append({"sample_index": i, "sample_id": ident,
                            "point_count": point_count, "reference_count": len(values),
                            "scan": scan, "model": model})
            rows.append((i, ident, scan, model))

        # Every reference plate has equal weight. The private FP64 thickness
        # vector can be partitioned in place; neither Python floats per plate
        # nor sorted full geometry banks are needed. FP32-trainable values
        # have ample FP64 range for the even-count arithmetic mean.
        del values
        all_thicknesses = (thicknesses[0] if len(thicknesses) == 1
                           else np.concatenate(thicknesses))
        thicknesses.clear()
        median = float(np.median(all_thicknesses, overwrite_input=True))
        del all_thicknesses

        # SQLite is written last; no index is published until all pairs exist.
        index = output / "index.sqlite3"
        with closing(sqlite3.connect(index)) as connection:
            with connection:
                connection.executescript(_SCHEMA)
                connection.execute("INSERT INTO metadata VALUES (1, ?, ?, ?)",
                                   (database_id, len(rows), median))
                connection.executemany("INSERT INTO samples VALUES (?, ?, ?, ?)", rows)
        return {"database": str(index), "database_id": database_id,
                "sample_count": len(rows), "thickness_median_normalized": median,
                "samples": details}
    except BaseException as exc:
        # The new directory is ours; remove an incomplete snapshot, never
        # remove any of the source files. Report cleanup problems if present.
        try:
            shutil.rmtree(output)
        except OSError as cleanup:
            exc.add_note(f"incomplete snapshot cleanup failed: {cleanup!r}")
        raise
