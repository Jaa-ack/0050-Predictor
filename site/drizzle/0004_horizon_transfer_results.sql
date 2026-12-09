CREATE TABLE horizon_transfer_results (
  strategy TEXT NOT NULL CHECK (strategy IN ('v1', 'v2', 'v3')),
  date TEXT NOT NULL CHECK (date >= '2026-12-10'),
  target TEXT NOT NULL CHECK (target IN ('1', '5', '10', '30')),
  target_date TEXT NOT NULL CHECK (target_date > date),
  matured INTEGER NOT NULL CHECK (matured IN (0, 1)),
  state TEXT NOT NULL,
  expected INTEGER NOT NULL CHECK (expected = 5),
  correct INTEGER NOT NULL CHECK (correct BETWEEN 0 AND answered AND correct <= known),
  answered INTEGER NOT NULL CHECK (answered BETWEEN 0 AND expected),
  known INTEGER NOT NULL CHECK (known BETWEEN 0 AND expected),
  predicted_up INTEGER CHECK (predicted_up BETWEEN 0 AND answered),
  changed_calls INTEGER CHECK (changed_calls IS NULL),
  night_input TEXT CHECK (night_input IS NULL),
  updated_at TEXT NOT NULL,
  PRIMARY KEY (strategy, date, target)
);
