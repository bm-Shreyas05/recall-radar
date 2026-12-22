# Pilot protocol (written before looking at any results)

**Question:** do complaint counts rise before recalls, more often than chance?

- **Vehicles:** 24 popular US model lines, model years 2012-2019. Chosen for
  popularity, not for having a famous recall, so the result is not cherry-picked.
- **Unit:** make + model + model year + component group, by calendar month.
- **Date used:** the date a complaint was *filed*. The incident date is never used
  for alerts, because nobody could have seen the complaint before it was filed.
- **Alert rule (baseline, fixed in advance):** at month end, let `x` be complaints in
  the last 3 months and `b` those in the 12 months before that. Expected
  `e = max(b/4, 0.5)`. Alert when `x >= 5` and Poisson P(X >= x | e) < 0.001.
  After an alert the unit is silent for 12 months.
- **Hit:** a recall for the same vehicle and component group is received 1-365 days
  after the alert. Alerts without a full 365 days of follow-up are excluded.
- **Recall caught:** at least one alert in the 365 days before it.
- **Chance comparison:** move each alert to a random eligible month of the same unit
  (keeps busy units busy), 1,000 times.
- **Second comparison:** same number of alerts, on units drawn in proportion to volume.

**Go:** alert precision is at least 1.5x chance with p < 0.05, and at least 15% of
eligible recalls are caught. **Otherwise:** rethink before building the app.

Sensitivity settings may be reported, but do not decide go / no-go.
