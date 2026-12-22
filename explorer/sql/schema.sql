-- Star schema: one row per complaint and car model year.
CREATE TABLE dim_car (
  car_id INTEGER PRIMARY KEY, line TEXT NOT NULL, make TEXT NOT NULL,
  family TEXT NOT NULL,              -- Hyundai and Kia share engineering, so they count as one family
  model_year INTEGER NOT NULL, UNIQUE (line, model_year));
CREATE TABLE dim_defect (
  defect_id INTEGER PRIMARY KEY, name TEXT, vague INTEGER NOT NULL DEFAULT 0, words TEXT, main_part TEXT);
CREATE TABLE fact_complaint (
  complaint_id INTEGER PRIMARY KEY, odi INTEGER NOT NULL, car_id INTEGER NOT NULL REFERENCES dim_car,
  defect_id INTEGER NOT NULL REFERENCES dim_defect, filed TEXT NOT NULL,
  crash INTEGER NOT NULL, fire INTEGER NOT NULL, hurt INTEGER NOT NULL,
  closeness REAL NOT NULL,           -- similarity to the centre of its defect group
  text TEXT NOT NULL, UNIQUE (odi, car_id));
CREATE TABLE fact_recall (
  campaign TEXT NOT NULL, car_id INTEGER NOT NULL REFERENCES dim_car, received TEXT NOT NULL,
  part TEXT NOT NULL, summary TEXT NOT NULL, defect_id INTEGER REFERENCES dim_defect, similarity REAL,
  PRIMARY KEY (campaign, car_id));
CREATE INDEX ix_complaint_car ON fact_complaint (car_id, defect_id);
CREATE INDEX ix_complaint_defect ON fact_complaint (defect_id, filed);
