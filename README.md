# house-price

## HomeValue — House Price Prediction

A Streamlit web app for exploring housing data, training and evaluating a Linear Regression model, and predicting prices from property features.

## Run locally

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

The app opens with generated demo data so you can try the workflow immediately. Demo prices are synthetic and must not be used as real market estimates.

## Use your own data

Choose **Upload a CSV** in the sidebar. The CSV should have one numeric target column (for example `price`) and columns describing each property. The target column can be selected in the app. Rows with missing target values are excluded; numeric and categorical features are imputed before training.

The app reports holdout MAE and R², refits the final model on all valid rows, and lets you save or reload the model in `models/house_price_model.joblib`. Keep the model and scikit-learn versions consistent when loading saved models.

## Project workflow

1. Explore the dataset and inspect its feature summary.
2. Train a Linear Regression pipeline with numeric scaling and categorical one-hot encoding.
3. Review holdout metrics, then enter property features for an estimate.
4. Save the trained model locally for later use.

For deployment, install the packages in `requirements.txt` and publish `app.py` with your chosen Streamlit hosting service. Avoid sharing private or sensitive housing data.
