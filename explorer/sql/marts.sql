-- How often each car gets each defect, against what other makes would lead us to expect.
-- Expected counts are built one model year at a time, so an older car is compared with cars of the same age.
CREATE TABLE mart_unusual AS
WITH cell AS (
  SELECT c.line, c.family, c.model_year, f.defect_id, COUNT(*) AS n
  FROM fact_complaint f JOIN dim_car c USING (car_id) GROUP BY 1, 2, 3, 4),
car_year AS (SELECT line, family, model_year, SUM(n) AS n FROM cell GROUP BY 1, 2, 3),
year_defect AS (SELECT model_year, defect_id, SUM(n) AS n FROM cell GROUP BY 1, 2),
year_total AS (SELECT model_year, SUM(n) AS n FROM cell GROUP BY 1),
fam_defect AS (SELECT family, model_year, defect_id, SUM(n) AS n FROM cell GROUP BY 1, 2, 3),
fam_total AS (SELECT family, model_year, SUM(n) AS n FROM cell GROUP BY 1, 2),
expected AS (
  SELECT cy.line, yd.defect_id,
         SUM(cy.n * (yd.n - COALESCE(fd.n, 0)) * 1.0 / (yt.n - ft.n)) AS expected
  FROM car_year cy
  JOIN year_defect yd USING (model_year)
  JOIN year_total yt USING (model_year)
  JOIN fam_total ft USING (family, model_year)
  LEFT JOIN fam_defect fd USING (family, model_year, defect_id)
  GROUP BY 1, 2),
observed AS (
  SELECT c.line, f.defect_id, COUNT(*) AS observed, SUM(f.crash) AS crashes, SUM(f.fire) AS fires,
         SUM(f.hurt) AS injuries, MIN(f.filed) AS first_filed, MAX(f.filed) AS last_filed
  FROM fact_complaint f JOIN dim_car c USING (car_id) GROUP BY 1, 2)
SELECT o.*, e.expected,
       ROUND(100.0 * o.observed / SUM(o.observed) OVER (PARTITION BY o.line), 2) AS pct_of_car
FROM observed o JOIN expected e USING (line, defect_id);

-- Complaints per quarter, with the car's total so a share can be shown.
CREATE TABLE mart_quarter AS
WITH q AS (
  SELECT c.line, f.defect_id, SUBSTR(f.filed, 1, 4) || 'Q' || ((CAST(SUBSTR(f.filed, 6, 2) AS INTEGER) + 2) / 3) AS quarter
  FROM fact_complaint f JOIN dim_car c USING (car_id))
SELECT line, defect_id, quarter, COUNT(*) AS n,
       SUM(COUNT(*)) OVER (PARTITION BY line, quarter) AS car_total
FROM q GROUP BY 1, 2, 3;

CREATE TABLE mart_model_year AS
SELECT c.line, f.defect_id, c.model_year, COUNT(*) AS n
FROM fact_complaint f JOIN dim_car c USING (car_id) GROUP BY 1, 2, 3;
