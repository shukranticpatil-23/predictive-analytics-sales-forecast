# Predictive Analytics Using Historical Data

Forecasting monthly retail sales from 5 years of historical store-item sales data.

## Dataset
Kaggle: **Store Item Demand Forecasting Challenge** (`train.csv`), with daily sales of 50 items across 10 stores, 2013-2017.
Columns: `date`, `store`, `item`, `sales`.

Download it from the competition's Data tab: https://www.kaggle.com/competitions/demand-forecasting-kernels-only/data

> `train.csv` is not included in this repository. Download it from Kaggle and upload it when the notebook asks for it.

## Approach
1. Cleaned the data (parsed dates, checked missing values and duplicates)
2. Combined all stores and items into one series and aggregated to monthly totals (60 months)
3. Explored trend and seasonality (decomposition, daily and weekly patterns)
4. Chronological train/test split (last 12 months held out as the test set)
5. Models: Seasonal Naive (baseline), Linear Regression (trend + month), SARIMA(0,1,1)(0,1,1,12) on log sales
6. Evaluated with MAE, RMSE and MAPE, then forecast the next 12 months with a 95% confidence interval

## Results (test set)
| Model | MAE | RMSE | MAPE |
|---|---|---|---|
| Seasonal Naive (baseline) | 31,382 | 33,094 | 3.44% |
| SARIMA(0,1,1)(0,1,1,12) | 48,577 | 49,841 | 5.44% |
| Linear Regression (trend + month) | 52,151 | 53,662 | 5.82% |

The seasonal-naive baseline performed best. Sales follow a strong, stable yearly pattern, so repeating last year's values is already a tough benchmark. With only 48 months of training data, the other models had limited data to estimate seasonal effects (the SARIMA moving-average coefficients were not statistically significant).

## Key Findings
- Sales show a clear upward trend, summer peaks and higher weekend sales
- A chronological split was used to avoid data leakage
- The 12-month SARIMA forecast should be treated with caution, as it did not beat the baseline on the test set

## How to Run
1. Open `Store_Sales_Forecasting.ipynb` in Google Colab
2. Upload `train.csv` (Files panel, or when prompted)
3. Click **Runtime → Run all**

## Tools
Python, pandas, NumPy, scikit-learn, statsmodels, matplotlib, Google Colab

## Future Improvements
- Try Holt-Winters or Prophet, and gradient boosting with lag features
- Forecast per store or item, or use daily data
- Add holidays and promotions, and use rolling-origin cross-validation
