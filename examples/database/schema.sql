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
