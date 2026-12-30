# Fit early franchise forecasts without runtime

Status: accepted for offline research

Early scenarios often lack a confirmed duration. Substituting a typical duration only at prediction time lets the model treat a guess as an observed film characteristic. The early forecast makes duration and its missingness indicator constant during both training and scoring. Keeping the two constant slots preserves feature sampling and kernel scaling in the tested recipe.

The model blends a robust kernel estimate around a franchise prior with XGBoost on log gross. It applies the historical pooled correction for commercial franchise films. Earlier releases with unknown finances still inform recency. Financial history uses explicitly scoped worldwide grosses for the scenario.

Use [the early command](../screened-forecast.md#before-runtime-is-known) when runtime is unknown. Keep the existing screened four-week estimate for its original horizon. The early fit has limited recent validation, especially for animated franchises. It has no production promotion or serving contract.
