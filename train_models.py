import pandas as pd
import joblib
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer

# ==========================
# 1️⃣ PERFORMANCE PREDICTION
# ==========================
print("Training Performance Prediction Model...")
perf_data = pd.read_csv("student_scores.csv")

# Normalize columns
perf_data.columns = perf_data.columns.str.strip().str.lower()

# Expect columns: math score, reading score, writing score
if all(col in perf_data.columns for col in ["math score", "reading score", "writing score"]):
    X = perf_data[["math score", "reading score", "writing score"]]
    # We'll predict an average performance score
    y = X.mean(axis=1)

    perf_model = LinearRegression()
    perf_model.fit(X, y)
    joblib.dump(perf_model, "performance_model.pkl")
    print("✅ performance_model.pkl saved")
else:
    print("⚠️ Please check 'student_scores.csv' column names!")

# ==========================
# 2️⃣ COURSE RECOMMENDER
# ==========================
print("Training Course Recommendation Model...")
courses = pd.read_csv("couse_data.csv")
courses.columns = courses.columns.str.strip().str.lower()

if all(col in courses.columns for col in ["course_title", "subject"]):
    courses["combined"] = courses["course_title"] + " " + courses["subject"]

    tfidf_course = TfidfVectorizer(stop_words="english", max_features=5000)
    tfidf_course.fit(courses["combined"])

    joblib.dump(tfidf_course, "tfidf_course.pkl")
    joblib.dump(courses, "course_dataset.pkl")
    print("✅ tfidf_course.pkl & course_dataset.pkl saved")
else:
    print("⚠️ Please check 'couse_data.csv' — it must contain: course_title & subject")

# ==========================
# 3️⃣ DROPOUT RISK MODEL
# ==========================
print("Training Dropout Risk Model...")
drop = pd.read_csv("dropout_data.csv")
drop.columns = drop.columns.str.strip().str.lower()

# We’ll use a few relevant numeric columns
required_cols = ["curricular units 1st sem (grade)", "curricular units 2nd sem (grade)", "gdp", "target"]
if all(col in drop.columns for col in required_cols):
    X = drop[["curricular units 1st sem (grade)", "curricular units 2nd sem (grade)", "gdp"]]
    y = drop["target"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    dropout_model = LogisticRegression(max_iter=500)
    dropout_model.fit(X_train, y_train)
    joblib.dump(dropout_model, "dropout_model.pkl")
    print("✅ dropout_model.pkl saved")
else:
    print("⚠️ Please check 'dropout_data.csv' — required columns missing")

print("\n🎉 All models trained and saved successfully in your folder!")