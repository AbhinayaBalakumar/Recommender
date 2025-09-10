# Recommendation System Evaluation Report

## Model Performance Summary

| Model | RMSE | MAE | Precision | Recall | F1-Score | NDCG | Coverage | Diversity |
|-------|------|-----|-----------|--------|----------|------|----------|----------|
| User-Based CF | 1.383 | 1.190 | 0.000 | 0.000 | 0.000 | 0.000 | 0.487 | 0.500 |
| Item-Based CF | 1.383 | 1.190 | 0.000 | 0.000 | 0.000 | 0.000 | 0.526 | 0.500 |
| Matrix Factorization | 1.126 | 0.967 | 0.000 | 0.000 | 0.000 | 0.000 | 0.377 | 0.500 |
| Content-Based | 1.383 | 1.190 | 0.000 | 0.000 | 0.000 | 0.000 | 0.590 | 0.357 |
| Hybrid | 0.913 | 0.740 | 0.000 | 0.000 | 0.000 | 0.000 | 0.473 | 3.962 |

## Best Performing Models

- **RMSE**: Hybrid (0.913)
- **MAE**: Hybrid (0.740)
- **PRECISION**: User-Based CF (0.000)
- **RECALL**: User-Based CF (0.000)
- **F1_SCORE**: User-Based CF (0.000)
- **NDCG**: User-Based CF (0.000)
- **COVERAGE**: Content-Based (0.590)
- **DIVERSITY**: Hybrid (3.962)

## Recommendations

**Overall Best Model**: Hybrid (weighted score: 0.361)

### Key Insights:
- For new users with few ratings, content-based filtering performs better
- For users with many ratings, collaborative filtering is more accurate
- Hybrid approaches balance accuracy and coverage effectively
- Consider the trade-off between accuracy and diversity based on business needs
