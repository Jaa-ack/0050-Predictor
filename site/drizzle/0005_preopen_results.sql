CREATE TABLE preopen_results (
  date TEXT NOT NULL CHECK (date >= '2026-12-10'),
  target TEXT NOT NULL CHECK (target IN ('1', '5', '10', '30')),
  payload TEXT NOT NULL CHECK (json_valid(payload)),
  updated_at TEXT NOT NULL,
  PRIMARY KEY (date, target)
);
