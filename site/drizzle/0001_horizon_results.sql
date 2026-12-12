CREATE TABLE horizon_results (
  date TEXT NOT NULL,
  target TEXT NOT NULL CHECK (target IN ('1', '5', '10', '30')),
  target_date TEXT NOT NULL CHECK (target_date > date),
  matured INTEGER NOT NULL CHECK (matured IN (0, 1)),
  state TEXT NOT NULL,
  expected INTEGER NOT NULL CHECK (expected = 50),
  correct INTEGER NOT NULL CHECK (correct BETWEEN 0 AND answered AND correct <= known),
  answered INTEGER NOT NULL CHECK (answered BETWEEN 0 AND expected),
  known INTEGER NOT NULL CHECK (known BETWEEN 0 AND expected),
  updated_at TEXT NOT NULL,
  PRIMARY KEY (date, target)
);
