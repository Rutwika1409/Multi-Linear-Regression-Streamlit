import streamlit as st
import seaborn as sns
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

st.set_page_config("Multiple Linear Regression", layout="centered")

def load_css(file):
    with open(file) as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

load_css("style.css")

st.markdown("""
<div class="card">
    <h1> Multiple Linear Regression </h1>
    <p> Predict <b>Mileage (MPG)</b> using multiple vehicle features </p>
</div>
""", unsafe_allow_html=True)

@st.cache_data()
def load_data():
    df = sns.load_dataset("mpg")
    df = df.dropna()
    return df

df = load_data()

st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("Dataset Preview")
st.dataframe(df.head())
st.markdown('</div>', unsafe_allow_html=True)

features = ["horsepower", "weight", "displacement", "acceleration"]
target = "mpg"

X = df[features]
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_absolute_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)
adj_r2 = 1 - (1 - r2) * (len(y_test) - 1) / (len(y_test) - X_test.shape[1] - 1)


st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("Actual vs Predicted MPG")
fig, ax = plt.subplots()
ax.scatter(y_test, y_pred, alpha=0.6)
ax.plot([y_test.min(), y_test.max()],
        [y_test.min(), y_test.max()],
        linestyle="--")
ax.set_xlabel("Actual MPG")
ax.set_ylabel("Predicted MPG")
st.pyplot(fig)
st.markdown('</div>', unsafe_allow_html=True)

residuals = y_test - y_pred

st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("Residuals vs Predicted")
fig, ax = plt.subplots()
ax.scatter(y_pred, residuals, alpha=0.6)
ax.axhline(0, linestyle="--")
ax.set_xlabel("Predicted MPG")
ax.set_ylabel("Residuals")
st.pyplot(fig)
st.markdown('</div>', unsafe_allow_html=True)

st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("Feature vs MPG")
fig, axes = plt.subplots(2, 2, figsize=(8, 6))
axes = axes.ravel()
for i, col in enumerate(features):
    axes[i].scatter(df[col], df[target], alpha=0.5)
    axes[i].set_xlabel(col)
    axes[i].set_ylabel("MPG")
plt.tight_layout()
st.pyplot(fig)
st.markdown('</div>', unsafe_allow_html=True)

st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("Model Performance")
c1, c2 = st.columns(2)
c1.metric("MAE", f"{mae:.2f}")
c2.metric("RMSE", f"{rmse:.2f}")
c3, c4 = st.columns(2)
c3.metric("R2 Score", f"{r2:.3f}")
c4.metric("Adjusted R2 Score", f"{adj_r2:.3f}")
st.markdown('</div>', unsafe_allow_html=True)

st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("Model Coefficients")
for f, c in zip(features, model.coef_):
    st.write(f"{f} : {c:.3f}")
st.write(f"Intercept : {model.intercept_:.3f}")
st.markdown('</div>', unsafe_allow_html=True)


st.markdown('<div class="card">', unsafe_allow_html=True)
st.subheader("Predict MPG")

hp = st.slider("Horsepower", int(df.horsepower.min()), int(df.horsepower.max()), 100)
wt = st.slider("Weight", int(df.weight.min()), int(df.weight.max()), 3000)
disp = st.slider("Displacement", int(df.displacement.min()), int(df.displacement.max()), 200)
acc = st.slider("Acceleration", float(df.acceleration.min()), float(df.acceleration.max()), 15.0)

input_data = scaler.transform([[hp, wt, disp, acc]])
prediction = model.predict(input_data)[0]

st.markdown(
    f'<div class="prediction-box"> Predicted MPG: {prediction:.2f} </div>',
    unsafe_allow_html=True
)
st.markdown('</div>', unsafe_allow_html=True)
