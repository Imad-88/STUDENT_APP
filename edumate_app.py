import streamlit as st
import pandas as pd
import numpy as np
import joblib

st.set_page_config(page_title="EduMate AI", layout="centered")
st.title("🎓 EduMate — Smart Student Assistant (Robust)")

# -------------------------
# Helper: build DataFrame matching model feature names
# -------------------------
def build_input_df_for_model(model, values_dict):
    """
    model: trained sklearn model (may have .feature_names_in_)
    values_dict: dict mapping simple names -> numeric values (e.g. {"math":80, "reading":75})
    Returns DataFrame with columns matching model.feature_names_in_ (if available),
    or tries common name variants.
    """
    # If model exposes feature names used during fit, use them
    if hasattr(model, "feature_names_in_"):
        expected = list(model.feature_names_in_)
        row = []
        for col in expected:
            # try exact col in provided values
            if col in values_dict:
                row.append(values_dict[col])
                continue
            # try lower/strip versions
            low = col.strip().lower()
            if low in values_dict:
                row.append(values_dict[low])
                continue
            # try variants: replace spaces vs underscores
            if low.replace(" ", "_") in values_dict:
                row.append(values_dict[low.replace(" ", "_")])
                continue
            # try removing words like '(grade)'
            simple = low.replace("(grade)", "").replace(".", "").strip()
            if simple in values_dict:
                row.append(values_dict[simple])
                continue
            # try mapping common names
            if low in ["math score", "mathscore", "math"]:
                for k in ("math", "math_score", "math score"): 
                    if k in values_dict:
                        row.append(values_dict[k]); break
                else:
                    row.append(np.nan)
                continue
            # default: nan
            row.append(np.nan)
        df = pd.DataFrame([row], columns=expected)
        return df
    else:
        # No feature names available; try to construct from values_dict keys order
        df = pd.DataFrame([values_dict])
        return df

# -------------------------
# Load models & course data
# -------------------------
load_errors = []
perf_model = dropout_model = tfidf_course = courses = None

try:
    perf_model = joblib.load("performance_model.pkl")
except Exception as e:
    load_errors.append(f"performance_model.pkl: {e}")

try:
    dropout_model = joblib.load("dropout_model.pkl")
except Exception as e:
    load_errors.append(f"dropout_model.pkl: {e}")

try:
    tfidf_course = joblib.load("tfidf_course.pkl")
except Exception as e:
    load_errors.append(f"tfidf_course.pkl: {e}")

try:
    courses = joblib.load("course_dataset.pkl")
except Exception as e:
    load_errors.append(f"course_dataset.pkl: {e}")

# Show model load status in sidebar
if load_errors:
    st.sidebar.error("Model load issues (see details)")
    for err in load_errors:
        st.sidebar.write(f"- {err}")
else:
    st.sidebar.success("✅ All models loaded successfully")

# -------------------------
# Sidebar menu
# -------------------------
menu = st.sidebar.radio("Select a feature", [
    "🎯 Performance Prediction",
    "📚 Course Recommendation",
    "⚠️ Dropout Risk Analysis",
    "💬 Chatbot"
])

# -------------------------
# 1) Performance Prediction
# -------------------------
if menu == "🎯 Performance Prediction":
    st.header("📊 Performance Predictor")
    st.write("Enter subject scores (use 0–100 scale). The app will adapt column names to match the trained model.")

    # collect typical inputs
    math = st.number_input("Math score", min_value=0.0, max_value=100.0, value=70.0)
    reading = st.number_input("Reading score", min_value=0.0, max_value=100.0, value=75.0)
    writing = st.number_input("Writing score", min_value=0.0, max_value=100.0, value=80.0)

    if st.button("Predict Performance"):
        if perf_model is None:
            st.error("Performance model not loaded. Run train_models.py first.")
        else:
            # prepare a flexible values dict (many key variants)
            values = {
                "math": math, "math_score": math, "math score": math,
                "reading": reading, "reading_score": reading, "reading score": reading,
                "writing": writing, "writing_score": writing, "writing score": writing
            }
            X_input = build_input_df_for_model(perf_model, values)
            # check for any NaNs in required columns
            if X_input.isna().any(axis=None):
                st.warning("Could not fill some required feature columns — showing the DataFrame used for prediction:")
                st.write(X_input)
            try:
                pred = perf_model.predict(X_input)[0]
                st.success(f"🎯 Predicted performance (model output): {pred:.2f}")
            except Exception as e:
                st.error(f"Prediction failed: {e}")
                st.write("Input DataFrame used:")
                st.write(X_input)

# -------------------------
# 2) Course Recommendation
# -------------------------
elif menu == "📚 Course Recommendation":
    st.header("📚 Course Recommendation")
    st.write("Type your interests and skills; app will match with your course dataset.")

    interest = st.text_input("Interests (e.g., AI, web, data):")
    skills = st.text_input("Skills (e.g., python, sql):")

    if st.button("Recommend"):
        if tfidf_course is None or courses is None:
            st.error("Course model or course dataset not loaded. Run train_models.py first.")
        else:
            if "combined" not in courses.columns:
                # try to detect title/description columns
                cols = [c.lower() for c in courses.columns]
                if "course_title" in cols and "subject" in cols:
                    # keep as is (lowercase detection done earlier when saving)
                    courses["combined"] = courses.iloc[:, cols.index("course_title")].astype(str) + " " + courses.iloc[:, cols.index("subject")].astype(str)
                elif "course_name" in cols and "description" in cols:
                    courses["combined"] = courses.iloc[:, cols.index("course_name")].astype(str) + " " + courses.iloc[:, cols.index("description")].astype(str)
                else:
                    # fallback: combine all string columns
                    str_cols = courses.select_dtypes(include="object").columns.tolist()
                    if str_cols:
                        courses["combined"] = courses[str_cols].apply(lambda row: " ".join(row.values.astype(str)), axis=1)
                    else:
                        st.error("Course dataset doesn't contain textual columns to match against.")
                        st.stop()

            user_text = f"{interest} {skills}".strip()
            if not user_text:
                st.warning("Please enter interests or skills.")
            else:
                try:
                    user_vec = tfidf_course.transform([user_text])
                    course_vecs = tfidf_course.transform(courses["combined"])
                    sims = (user_vec @ course_vecs.T).toarray().flatten()
                    courses["_sim"] = sims
                    top = courses.sort_values("_sim", ascending=False).head(5)
                    st.write("Top matches:")
                    # try to print sensible columns for titles
                    title_col = None
                    for cand in ["course_title", "course_name", "title", "name"]:
                        if cand in [c.lower() for c in courses.columns]:
                            # find actual column name with that lowercase
                            for actual in courses.columns:
                                if actual.lower() == cand:
                                    title_col = actual
                                    break
                            break
                    for _, row in top.iterrows():
                        if title_col:
                            st.markdown(f"- **{row[title_col]}** (score: {row['_sim']:.3f})")
                        else:
                            st.markdown(f"- {row['combined'][:120]}... (score: {row['_sim']:.3f})")
                except Exception as e:
                    st.error(f"Recommendation failed: {e}")

# -------------------------
# 3) Dropout Risk Analysis
# -------------------------
elif menu == "⚠️ Dropout Risk Analysis":
    st.header("⚠️ Dropout Risk Predictor")
    st.write("Provide the inputs your dropout model expects. App will try to map common names.")

    # show both sem grades + gdp (used earlier)
    sem1 = st.slider("1st semester grade (0–20)", 0.0, 20.0, 12.0)
    sem2 = st.slider("2nd semester grade (0–20)", 0.0, 20.0, 13.0)
    gdp = st.number_input("GDP (or numeric socio-econ measure)", min_value=0.0, value=10000.0)

    if st.button("Predict Dropout Risk"):
        if dropout_model is None:
            st.error("Dropout model not loaded. Run train_models.py first.")
        else:
            values = {
                "curricular units 1st sem (grade)": sem1,
                "curricular units 2nd sem (grade)": sem2,
                "gdp": gdp,
                # also include common alt keys
                "sem1": sem1, "sem2": sem2, "grades": (sem1 + sem2) / 2
            }
            X_input = build_input_df_for_model(dropout_model, values)
            if X_input.isna().any(axis=None):
                st.warning("Some expected columns could not be filled automatically — showing DataFrame used:")
                st.write(X_input)
            try:
                prob = None
                if hasattr(dropout_model, "predict_proba"):
                    prob = dropout_model.predict_proba(X_input)[0, 1]
                pred = dropout_model.predict(X_input)[0]
                if prob is not None:
                    st.write(f"Dropout probability: {prob*100:.1f}%")
                if pred == 1:
                    st.error("⚠️ High dropout risk detected.")
                else:
                    st.success("✅ Low dropout risk.")
            except Exception as e:
                st.error(f"Dropout prediction failed: {e}")
                st.write("Data used for prediction:")
                st.write(X_input)

# -------------------------
# 4) Chatbot (simple)
# -------------------------
elif menu == "💬 Chatbot":
    st.header("💬 EduMate Chatbot")
    user = st.text_input("Ask your question")
    if user:
        txt = user.lower()
        if "score" in txt or "predict" in txt:
            st.write("To predict, click 'Performance Prediction' and input your marks.")
        elif "course" in txt or "recommend" in txt:
            st.write("To get course picks, go to 'Course Recommendation' and type your interests.")
        elif "dropout" in txt or "risk" in txt:
            st.write("Use 'Dropout Risk Analysis' and provide semester grades + socio-economic metric.")
        else:
            st.write("I can help with performance prediction, dropout risk and course recommendations. Try asking about those.")

st.sidebar.info("EduMate — adapted to your saved model feature names")
