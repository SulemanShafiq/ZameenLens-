 ZameenLens: A Comparative Analysis of Machine Learning Models for Location-Aware Property Price Prediction in Pakistan

Machine learning models that predict the **asking price** of houses and flats in five Pakistani cities (Islamabad, Lahore, Karachi, Rawalpindi, Faisalabad), and a test of whether five new location and agency features improve the predictions.

> Not affiliated with Zameen.com. The project uses a public dataset from Kaggle.

 1. Problem

Property prices in Pakistan vary widely between cities and neighbourhoods, and a buyer cannot easily judge whether an asking price is reasonable. We train regression models on listing details and check whether location and agency features make the estimate better. The target is the seller's asking price, not a confirmed sale price.

 2. Dataset

| Item | Details |
| --- | --- |
| Source | [Kaggle: Pakistan House Price dataset](https://www.kaggle.com/datasets/jillanisofttech/pakistan-house-price-dataset) (`zameen-updated.csv`) |
| Period | About 2018-2019 |
| Size | 168,446 rows, 20 columns (120,655 "For Sale") |
| After cleaning | 69,495 rows |
| Licence | Not specified on the Kaggle page |

The CSV is not stored in this repository; download it from the link above. See `Dataset/Dataset_Information.txt` for details.

3. Repository structure

```
Code/      ML_Project_documented.ipynb, requirements.txt
Dataset/   Dataset_Information.txt
Report/    Final report (PDF)
Links.txt  Dataset and presentation links
README.md
```

4. How to run

```bash
cd Code
pip install -r requirements.txt
jupyter notebook ML_Project_documented.ipynb
```

The notebook is written for Google Colab: choose **Runtime > Run all** and upload `zameen-updated.csv` when the first cell asks for it. To run it locally, replace the upload lines in the first cell with `df = pd.read_csv('zameen-updated.csv')`.

Tested with Python 3.13.18, numpy 2.4.6, pandas 2.2.3, scikit-learn 1.6.1, xgboost 3.4.1.

5. Method

- **Cleaning:** keep "For Sale", convert area to sq ft, drop zero price or area, remove duplicate listings.
- **Split:** 70% train, 30% test (`random_state=42`); outlier limits (1st and 99th percentile) come from the training set only.
- **Feature sets:** Set A (original features) and Set B (Set A plus `density_1km`, `micro_market`, `area_category`, `has_agency`, `agency_listings`), all learned from training data only.
- **Models:** baseline, Ridge, Decision Tree, Random Forest, Gradient Boosting, XGBoost, with `log1p(price)` as the target.
- **Evaluation:** R-squared, MAE, RMSE, MAPE, median percentage error; 3-fold cross-validation; feature-group ablation; XGBoost tuning.

6. Results

Trimmed test set, Set B:

| Model | R-squared | MAE (lakh PKR) |
| --- | --- | --- |
| Random Forest | 0.880 | 42.6 |
| XGBoost | 0.879 | 43.5 |
| Gradient Boosting | 0.855 | 48.9 |
| Decision Tree | 0.842 | 50.8 |
| Ridge | 0.810 | 55.1 |
| Baseline | -0.098 | 152.7 |

- The new features add a small gain in cross-validation (about +0.003 to +0.004 R-squared), mainly from the location features.
- Tuning XGBoost gave no clear improvement.
- On the full test set R-squared is 0.59 to 0.65; Random Forest has the lowest MAE (62.9 lakh) and median error (14.7%).
- Area is the most important feature (permutation importance 0.714).

7. Limitations

- Data is from about 2018-2019 and contains asking prices only.
- Some entries are wrong (for example 403 bathrooms), and the duplicate rule may remove genuinely different listings.
- The random split can make scores slightly optimistic.
- `micro_market` clusters are geographic groups, not real neighbourhoods.
