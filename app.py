from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


MODEL_PATH = Path("models/house_price_model.joblib")
TARGET_COLUMN = "price"

st.set_page_config(
    page_title="HomeValue | House Price Prediction",
    page_icon="🏡",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .stApp { background: #f7f8fc; }
    [data-testid="stSidebar"] { background: #101b35; }
    [data-testid="stSidebar"] * { color: #eef2ff; }
    .hero {
        background: linear-gradient(120deg, #142547 0%, #233d70 60%, #376c9c 100%);
        border-radius: 22px; padding: 38px 42px; color: white; margin-bottom: 22px;
    }
    .hero h1 { font-family: 'Manrope', sans-serif; font-size: 2.45rem; margin: 8px 0; color: white; }
    .hero p { color: #d7e3f6; font-size: 1.05rem; max-width: 700px; margin-bottom: 0; }
    .eyebrow { color: #92e3c2; font-weight: 700; letter-spacing: .12em; font-size: .75rem; }
    .section-title { font-family: 'Manrope', sans-serif; color: #172541; font-weight: 800; }
    .note { background: #fff8e8; border-left: 4px solid #e8ad41; padding: 12px 16px; border-radius: 8px; color: #634d23; }
    div[data-testid="stMetric"] {
        background: white; border: 1px solid #e8ebf2; padding: 16px 18px; border-radius: 14px;
    }
    .stButton > button[kind="primary"] { background: #176c58; border-color: #176c58; }
    </style>
    """,
    unsafe_allow_html=True,
)


def make_demo_data(rows: int = 900, seed: int = 17) -> pd.DataFrame:
    """Create illustrative data so the app is usable before a real CSV is supplied."""
    rng = np.random.default_rng(seed)
    area = rng.integers(550, 3600, rows)
    bedrooms = rng.integers(1, 7, rows)
    bathrooms = np.clip(np.round(bedrooms * 0.65 + rng.normal(0.5, 0.55, rows)), 1, 5)
    age = rng.integers(0, 65, rows)
    neighborhood = rng.choice(["North", "South", "East", "West"], rows, p=[0.28, 0.22, 0.25, 0.25])
    area_premium = pd.Series(neighborhood).map(
        {"North": 72000, "South": 18000, "East": 46000, "West": 95000}
    ).to_numpy()
    price = (
        68000
        + area * 185
        + bedrooms * 14500
        + bathrooms * 21000
        - age * 1250
        + area_premium
        + rng.normal(0, 42000, rows)
    )
    return pd.DataFrame(
        {
            "area_sqft": area,
            "bedrooms": bedrooms,
            "bathrooms": bathrooms,
            "age_years": age,
            "neighborhood": neighborhood,
            TARGET_COLUMN: np.maximum(price, 45000).round(0),
        }
    )


def build_pipeline(features: pd.DataFrame) -> Pipeline:
    numeric_features = features.select_dtypes(include=np.number).columns.tolist()
    categorical_features = [name for name in features.columns if name not in numeric_features]
    transformers = []

    if numeric_features:
        numeric_pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("numeric", numeric_pipeline, numeric_features))
    if categorical_features:
        categorical_pipeline = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore")),
            ]
        )
        transformers.append(("categorical", categorical_pipeline, categorical_features))

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    return Pipeline(
        [
            ("preprocessor", preprocessor),
            ("regressor", LinearRegression()),
        ]
    )


def prepare_data(data: pd.DataFrame, target: str) -> tuple[pd.DataFrame, pd.Series]:
    cleaned = data.copy()
    cleaned = cleaned.loc[:, ~cleaned.columns.astype(str).str.match(r"^Unnamed")]
    cleaned[target] = pd.to_numeric(cleaned[target], errors="coerce")
    cleaned = cleaned.dropna(subset=[target])
    features = cleaned.drop(columns=[target])
    features = features.dropna(axis=1, how="all")
    features = features.loc[
        :,
        [
            pd.api.types.is_numeric_dtype(features[name].dtype)
            or pd.api.types.is_string_dtype(features[name].dtype)
            or pd.api.types.is_bool_dtype(features[name].dtype)
            or isinstance(features[name].dtype, pd.CategoricalDtype)
            for name in features.columns
        ],
    ]
    if features.empty:
        raise ValueError("No usable feature columns were found. Include numeric or categorical property features.")
    if len(cleaned) < 5:
        raise ValueError("At least five rows with a valid numeric target are required.")
    return features, cleaned.loc[features.index, target]


def train_model(data: pd.DataFrame, target: str) -> tuple[Pipeline, dict, pd.DataFrame]:
    features, prices = prepare_data(data, target)
    test_rows = max(2, int(np.ceil(len(features) * 0.2)))
    x_train, x_test, y_train, y_test = train_test_split(
        features, prices, test_size=test_rows, random_state=42
    )
    evaluation_model = build_pipeline(x_train)
    evaluation_model.fit(x_train, y_train)
    predictions = evaluation_model.predict(x_test)
    metrics = {
        "mae": float(mean_absolute_error(y_test, predictions)),
        "r2": float(r2_score(y_test, predictions)),
        "rows": int(len(features)),
        "features": list(features.columns),
        "target": target,
    }

    final_model = build_pipeline(features)
    final_model.fit(features, prices)
    return final_model, metrics, features


def format_currency(value: float) -> str:
    return f"${value:,.0f}"


if "model" not in st.session_state:
    st.session_state.model = None
    st.session_state.metrics = None
    st.session_state.features = None

with st.sidebar:
    st.markdown("## 🏡 HomeValue")
    st.caption("A practical house price prediction studio")
    st.markdown("---")
    data_source = st.radio("Choose your data", ["Try demo data", "Upload a CSV"])
    uploaded_file = None
    if data_source == "Upload a CSV":
        uploaded_file = st.file_uploader("Housing dataset (.csv)", type=["csv"])
        st.caption("Your CSV needs a numeric price column and property feature columns.")
    st.markdown("---")
    st.caption("Model: Linear Regression")
    st.caption("Built with Python · Pandas · Scikit-learn")

if data_source == "Try demo data":
    data = make_demo_data()
    target_column = TARGET_COLUMN
    st.markdown(
        '<div class="note"><strong>Demo dataset:</strong> These generated values are for learning and testing only. '
        "They are not real listings or reliable market estimates.</div>",
        unsafe_allow_html=True,
    )
elif uploaded_file is not None:
    try:
        data = pd.read_csv(uploaded_file)
    except (UnicodeDecodeError, pd.errors.ParserError, OSError) as exc:
        st.error(f"Could not read the CSV: {exc}")
        st.stop()
    if data.empty:
        st.error("The uploaded CSV has no rows.")
        st.stop()
    possible_targets = data.select_dtypes(include=np.number).columns.tolist()
    if not possible_targets:
        st.error("No numeric columns were found. Include a numeric target price column.")
        st.stop()
    preferred = possible_targets.index(TARGET_COLUMN) if TARGET_COLUMN in possible_targets else 0
    target_column = st.sidebar.selectbox("Column to predict (price)", possible_targets, index=preferred)
else:
    st.info("Upload a housing CSV from the sidebar, or switch to demo data to explore the app.")
    st.stop()

st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">WEEK 4 · MACHINE LEARNING</div>
      <h1>Find the value in every home.</h1>
      <p>Explore property data, evaluate a Linear Regression model, and estimate a home's price from its features.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

try:
    features, target_values = prepare_data(data, target_column)
except ValueError as exc:
    st.error(str(exc))
    st.stop()

overview, train_tab, predict_tab = st.tabs(["📊 Explore data", "🧠 Train & evaluate", "✨ Make a prediction"])

with overview:
    st.markdown('<h2 class="section-title">Your dataset at a glance</h2>', unsafe_allow_html=True)
    m1, m2, m3 = st.columns(3)
    m1.metric("Properties", f"{len(features):,}")
    m2.metric("Features", f"{features.shape[1]}")
    m3.metric("Average listed price", format_currency(float(target_values.mean())))
    left, right = st.columns([1.3, 1])
    with left:
        st.markdown("#### Price distribution")
        counts, edges = np.histogram(target_values.to_numpy(), bins=20)
        bin_centers = (edges[:-1] + edges[1:]) / 2
        histogram = pd.DataFrame({"Properties": counts}, index=bin_centers)
        histogram.index.name = "Price ($)"
        st.bar_chart(histogram)
    with right:
        st.markdown("#### Feature summary")
        st.dataframe(features.describe(include="all").transpose(), width="stretch")
    st.markdown("#### Preview")
    st.dataframe(data.head(10), width="stretch", hide_index=True)

with train_tab:
    st.markdown('<h2 class="section-title">Train your model</h2>', unsafe_allow_html=True)
    st.write("The app holds out 20% of the data to measure performance, then retrains on all valid rows for predictions.")
    if st.button("Train Linear Regression", type="primary", width="stretch"):
        try:
            with st.spinner("Training and evaluating..."):
                model, metrics, model_features = train_model(data, target_column)
            st.session_state.model = model
            st.session_state.metrics = metrics
            st.session_state.features = model_features
            st.success("Model trained successfully.")
        except (ValueError, TypeError) as exc:
            st.error(f"Training failed: {exc}")
    if st.session_state.metrics:
        metrics = st.session_state.metrics
        a, b, c = st.columns(3)
        a.metric("Mean absolute error", format_currency(metrics["mae"]))
        b.metric("R² score", f'{metrics["r2"]:.3f}')
        c.metric("Training rows", f'{metrics["rows"]:,}')
        st.caption("MAE is the average absolute prediction error in the target's currency. R² closer to 1 indicates a better fit.")
        st.markdown("#### Save this model")
        if st.button("Save model to this project", width="stretch"):
            try:
                MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
                joblib.dump(
                    {
                        "model": st.session_state.model,
                        "features": st.session_state.features.columns.tolist(),
                        "target": metrics["target"],
                        "metrics": metrics,
                    },
                    MODEL_PATH,
                )
                st.success(f"Model saved to {MODEL_PATH.as_posix()}")
            except OSError as exc:
                st.error(f"Could not save the model: {exc}")
        if MODEL_PATH.exists():
            if st.button("Load saved model", width="stretch"):
                try:
                    saved = joblib.load(MODEL_PATH)
                    st.session_state.model = saved["model"]
                    st.session_state.features = features.reindex(columns=saved["features"])
                    st.session_state.metrics = saved["metrics"]
                    st.success("Saved model loaded.")
                except (OSError, KeyError, ValueError, TypeError) as exc:
                    st.error(f"Could not load the saved model: {exc}")

with predict_tab:
    st.markdown('<h2 class="section-title">Estimate a property price</h2>', unsafe_allow_html=True)
    st.write("Train a model first, then enter the property's details below.")
    model = st.session_state.model
    model_features = st.session_state.features
    if model is None or model_features is None:
        st.info("Open the Train & evaluate tab and train the model to enable predictions.")
    else:
        form_values = {}
        with st.form("prediction_form"):
            columns = st.columns(2)
            for index, name in enumerate(model_features.columns):
                column = columns[index % 2]
                series = model_features[name]
                with column:
                    if pd.api.types.is_numeric_dtype(series):
                        default = float(series.median())
                        form_values[name] = st.number_input(
                            name.replace("_", " ").title(),
                            value=default,
                            help=f"Typical value in dataset: {default:,.2f}",
                        )
                    else:
                        choices = sorted(series.dropna().astype(str).unique().tolist())
                        if choices:
                            form_values[name] = st.selectbox(name.replace("_", " ").title(), choices)
                        else:
                            form_values[name] = st.text_input(name.replace("_", " ").title())
            submitted = st.form_submit_button("Predict house price", type="primary", width="stretch")
        if submitted:
            try:
                input_frame = pd.DataFrame([form_values], columns=model_features.columns)
                estimate = float(model.predict(input_frame)[0])
                st.success(f"Estimated price: {format_currency(estimate)}")
                st.caption("This is a model estimate, not a formal appraisal or financial advice.")
            except (ValueError, TypeError) as exc:
                st.error(f"Prediction failed: {exc}")

st.markdown("---")
st.caption("Learning project · Estimates depend on the quality and coverage of the data you provide.")
