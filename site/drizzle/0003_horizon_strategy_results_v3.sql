CREATE TABLE horizon_strategy_results_v3 (
  strategy TEXT NOT NULL CHECK (strategy IN ('v1', 'v2', 'v3')),
  date TEXT NOT NULL,
  target TEXT NOT NULL CHECK (target IN ('1', '5', '10', '30')),
  target_date TEXT NOT NULL CHECK (target_date > date),
  matured INTEGER NOT NULL CHECK (matured IN (0, 1)),
  state TEXT NOT NULL,
  expected INTEGER NOT NULL CHECK (expected = 50),
  correct INTEGER NOT NULL CHECK (correct BETWEEN 0 AND answered AND correct <= known),
  answered INTEGER NOT NULL CHECK (answered BETWEEN 0 AND expected),
  known INTEGER NOT NULL CHECK (known BETWEEN 0 AND expected),
  predicted_up INTEGER CHECK (predicted_up BETWEEN 0 AND answered),
  changed_calls INTEGER CHECK (changed_calls IS NULL OR (strategy IN ('v2', 'v3') AND changed_calls BETWEEN 0 AND answered)),
  night_input TEXT CHECK (night_input IS NULL OR (target = '1' AND (
    (strategy = 'v2' AND night_input IN ('beta', 'opening', 'price_only')) OR
    (strategy = 'v3' AND night_input IN ('taifex_mis', 'missing'))
  ))),
  updated_at TEXT NOT NULL,
  PRIMARY KEY (strategy, date, target)
);
INSERT INTO horizon_strategy_results_v3
  SELECT strategy, date, target, target_date, matured, state, expected, correct, answered, known, predicted_up, changed_calls, night_input, updated_at
  FROM horizon_strategy_results;
DROP TABLE horizon_strategy_results;
ALTER TABLE horizon_strategy_results_v3 RENAME TO horizon_strategy_results;
