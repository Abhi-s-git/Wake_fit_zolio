# AI Query Demand Estimation – Wakefit

## Project Overview

This project estimates the relative demand for mattress-related questions that consumers may ask AI-powered search engines and conversational assistants.

Since actual AI query volumes are not publicly available, the project uses alternative search-demand signals to estimate relative consumer interest.

## Objectives

- Estimate demand for mattress-related questions.
- Rank questions based on estimated demand.
- Identify consumer search intent.
- Quantify uncertainty in demand estimates.
- Support the evaluation of custom questions.

## Methodology

- Google Trends data collection.
- Search autocomplete analysis.
- Intent classification and keyword mapping.
- Duplicate intent consolidation.
- Off-topic and intent-drift filtering.
- Demand estimation and normalization.
- Uncertainty estimation using P10, P50 and P90.
- Sensitivity analysis and validation.

## Key Findings

- The best mattress category leads the estimated demand but depends heavily on the "best mattress" Google Trends term.
- Budget-related demand is imputed.
- Budget and Wakefit/Sleepwell demand estimates are too close to distinguish reliably.
- Testing with three new questions produced equal autocomplete-based shares, demonstrating limitations in ranking low-volume questions.

## Validation

The implementation includes validation checks for:

- Unmatched custom intents.
- Duplicate intent consolidation.
- Specific intent keyword assignment.
- Off-topic and intent-drift filtering.

## Limitations

- The estimates do not represent actual AI query counts.
- Google Trends provides relative search interest rather than absolute search volume.
- Autocomplete signals alone cannot reliably distinguish low-volume questions.
- Results depend on keyword selection and modelling assumptions.

## Future Improvements

- Integrate keyword search volume data.
- Improve low-volume question ranking.
- Expand demand signals.
- Improve estimation accuracy and uncertainty calibration.

## Results

Detailed numerical results, assumptions, uncertainty estimates and sensitivity analysis are available in `report.json`.

## AI Assistance

ChatGPT was used to assist with code development, debugging and documentation.

## Disclaimer

This project provides proxy-based demand estimates for analytical purposes. The results should not be interpreted as actual AI platform query volumes.