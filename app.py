import os
from datetime import datetime

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import (Image, Paragraph, SimpleDocTemplate, Spacer,
                                 Table, TableStyle)
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor

# -----------------------------------------------
# Session State Initialization
# -----------------------------------------------

if "results_ready" not in st.session_state:
    st.session_state.results_ready = False

# -----------------------------------------------
# Load Data
# -----------------------------------------------

df = pd.read_csv("data/processed_bp_lifestyle.csv")

features = [
    'Age', 'BMI', 'Waist',
    'DietCategory', 'ActivityLevel', 'SleepQuality'
]

X     = df[features]
y_sbp = df['SBP']
y_dbp = df['DBP']

# -----------------------------------------------
# Single Unified Train-Test Split
# (same random_state ensures same rows for SBP & DBP)
# -----------------------------------------------

X_train, X_test, \
y_sbp_train, y_sbp_test, \
y_dbp_train, y_dbp_test = train_test_split(
    X, y_sbp, y_dbp,
    test_size=0.2,
    random_state=42
)

# -----------------------------------------------
# Train All Models — SBP
# -----------------------------------------------

gb_sbp  = GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, random_state=42)
rf_sbp  = RandomForestRegressor(n_estimators=200, random_state=42)
xgb_sbp = XGBRegressor(n_estimators=200, learning_rate=0.05, max_depth=4,
                        random_state=42, verbosity=0)

gb_sbp.fit(X_train,  y_sbp_train)
rf_sbp.fit(X_train,  y_sbp_train)
xgb_sbp.fit(X_train, y_sbp_train)

# -----------------------------------------------
# Train All Models — DBP
# -----------------------------------------------

gb_dbp  = GradientBoostingRegressor(n_estimators=200, learning_rate=0.05, random_state=42)
rf_dbp  = RandomForestRegressor(n_estimators=200, random_state=42)
xgb_dbp = XGBRegressor(n_estimators=200, learning_rate=0.05, max_depth=4,
                        random_state=42, verbosity=0)

gb_dbp.fit(X_train,  y_dbp_train)
rf_dbp.fit(X_train,  y_dbp_train)
xgb_dbp.fit(X_train, y_dbp_train)

# -----------------------------------------------
# Evaluate All Models — SBP
# -----------------------------------------------

def evaluate(model, X_test, y_test):
    preds = model.predict(X_test)
    return mean_absolute_error(y_test, preds), r2_score(y_test, preds)

gb_sbp_mae,  gb_sbp_r2  = evaluate(gb_sbp,  X_test, y_sbp_test)
rf_sbp_mae,  rf_sbp_r2  = evaluate(rf_sbp,  X_test, y_sbp_test)
xgb_sbp_mae, xgb_sbp_r2 = evaluate(xgb_sbp, X_test, y_sbp_test)

# -----------------------------------------------
# Evaluate All Models — DBP
# -----------------------------------------------

gb_dbp_mae,  gb_dbp_r2  = evaluate(gb_dbp,  X_test, y_dbp_test)
rf_dbp_mae,  rf_dbp_r2  = evaluate(rf_dbp,  X_test, y_dbp_test)
xgb_dbp_mae, xgb_dbp_r2 = evaluate(xgb_dbp, X_test, y_dbp_test)

# -----------------------------------------------
# Select Best Model (lowest MAE on SBP test set)
# Same winner is used for both SBP & DBP predictions
# -----------------------------------------------

sbp_candidates = {
    "Gradient Boosting": (gb_sbp,  gb_dbp,  gb_sbp_mae,  gb_sbp_r2),
    "Random Forest":     (rf_sbp,  rf_dbp,  rf_sbp_mae,  rf_sbp_r2),
    "XGBoost":           (xgb_sbp, xgb_dbp, xgb_sbp_mae, xgb_sbp_r2),
}

best_model_name = min(sbp_candidates, key=lambda k: sbp_candidates[k][2])
sbp_model, dbp_model, best_sbp_mae, best_sbp_r2 = sbp_candidates[best_model_name]

# Pick corresponding DBP MAE / R² for the best model
dbp_perf = {
    "Gradient Boosting": (gb_dbp_mae,  gb_dbp_r2),
    "Random Forest":     (rf_dbp_mae,  rf_dbp_r2),
    "XGBoost":           (xgb_dbp_mae, xgb_dbp_r2),
}
best_dbp_mae, best_dbp_r2 = dbp_perf[best_model_name]

# -----------------------------------------------
# Recommendation Engine
# -----------------------------------------------

def generate_recommendations(age, bmi, activity, sleep, diet, sbp, dbp):
    recommendations = []

    if sbp >= 130 or dbp >= 85:
        recommendations.append(
            "High blood pressure detected. Lifestyle modification and medical consultation are recommended."
        )

    if bmi >= 25:
        recommendations.append(
            "Consider weight reduction strategies to improve blood pressure control."
        )

    if activity < 1.0:
        recommendations.append(
            "Increase physical activity to at least 150 minutes of moderate exercise per week."
        )

    if sleep == 0:
        recommendations.append(
            "Improve sleep quality to 7–8 hours per night for better cardiovascular health."
        )

    if diet == 2:
        recommendations.append(
            "Reduce sodium intake below 2300 mg/day to help manage blood pressure."
        )

    if not recommendations:
        recommendations.append(
            "Maintain your current healthy lifestyle habits to sustain optimal blood pressure."
        )

    return recommendations

# -----------------------------------------------
# Streamlit UI — Header
# -----------------------------------------------

st.title("🩺 Lifestyle Impact on Blood Pressure")

st.markdown("### 🧠 About This Project")
st.write(
    "This system uses multiple machine learning models (Gradient Boosting, Random Forest, and XGBoost) "
    "to predict blood pressure based on lifestyle factors such as BMI, diet, physical activity, and sleep quality. "
    "The best-performing model is automatically selected based on Mean Absolute Error (MAE)."
)
st.write("Enter your current and target lifestyle details below to predict the blood pressure change.")

# -----------------------------------------------
# Patient Input — Current Lifestyle
# -----------------------------------------------

st.header("👤 Current Lifestyle Details")

patient_name = st.text_input("Patient Name")
age          = st.number_input("Age", min_value=18, max_value=80, value=45)

height_cm = st.number_input("Height (cm)", min_value=120.0, max_value=220.0, value=170.0)
weight_kg = st.number_input("Current Weight (kg)", min_value=30.0, max_value=150.0, value=70.0)

height_m = height_cm / 100.0
bmi      = round(weight_kg / (height_m ** 2), 2)

st.write(f"📊 Calculated BMI (Current): **{bmi}**")

waist = st.number_input("Waist Circumference (cm)", min_value=60.0, max_value=140.0, value=100.0)
st.caption("💡 Measure around your abdomen at navel level using a measuring tape.")

diet = st.selectbox(
    "Current Diet Type",
    options=[0, 1, 2],
    format_func=lambda x: ["Low Salt", "Moderate Salt", "High Salt"][x]
)

activity = st.slider("Current Physical Activity Level (0 = inactive, 2 = very active)", 0.0, 2.0, 0.5)

sleep = st.selectbox(
    "Current Sleep Quality",
    options=[0, 1, 2],
    format_func=lambda x: ["Poor (<6 hrs)", "Good (6–8 hrs)", "Excessive (>8 hrs)"][x]
)

# -----------------------------------------------
# Patient Input — After Lifestyle Change
# -----------------------------------------------

st.header("🔄 Lifestyle After Change")

weight_new = st.number_input("Weight after lifestyle change (kg)", min_value=30.0, max_value=150.0, value=65.0)
bmi_new    = round(weight_new / (height_m ** 2), 2)
st.write(f"📊 BMI (After Change): **{bmi_new}**")

waist_new = st.number_input("Waist after lifestyle change (cm)", min_value=60.0, max_value=140.0, value=94.0)

diet_new = st.selectbox(
    "Diet after change",
    options=[0, 1, 2],
    index=0,
    format_func=lambda x: ["Low Salt", "Moderate Salt", "High Salt"][x]
)

activity_new = st.slider("Activity level after change (0 = inactive, 2 = very active)", 0.0, 2.0, 1.2)

sleep_new = st.selectbox(
    "Sleep quality after change",
    options=[0, 1, 2],
    index=1,
    format_func=lambda x: ["Poor (<6 hrs)", "Good (6–8 hrs)", "Excessive (>8 hrs)"][x]
)

# -----------------------------------------------
# Predict Button
# -----------------------------------------------

if st.button("🔍 Predict BP Change"):

    st.session_state.results_ready      = True
    st.session_state["patient_name"]    = patient_name

    before = pd.DataFrame([{
        'Age': age, 'BMI': bmi, 'Waist': waist,
        'DietCategory': diet, 'ActivityLevel': activity,
        'SleepQuality': sleep
    }])

    after = pd.DataFrame([{
        'Age': age, 'BMI': bmi_new, 'Waist': waist_new,
        'DietCategory': diet_new, 'ActivityLevel': activity_new,
        'SleepQuality': sleep_new
    }])

    st.session_state.before      = before
    st.session_state.after       = after
    st.session_state.sbp_before  = sbp_model.predict(before)[0]
    st.session_state.sbp_after   = sbp_model.predict(after)[0]
    st.session_state.dbp_before  = dbp_model.predict(before)[0]
    st.session_state.dbp_after   = dbp_model.predict(after)[0]

# -----------------------------------------------
# Results Section (Persistent across reruns)
# -----------------------------------------------

if st.session_state.results_ready:

    sbp_before = st.session_state.sbp_before
    sbp_after  = st.session_state.sbp_after
    dbp_before = st.session_state.dbp_before
    dbp_after  = st.session_state.dbp_after
    before     = st.session_state.before
    after      = st.session_state.after

    # -----------------------------------------------
    # Prediction Results
    # -----------------------------------------------

    st.subheader("📋 Prediction Results")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("SBP Before", f"{sbp_before:.1f} mmHg")
        st.metric("SBP After",  f"{sbp_after:.1f} mmHg",  delta=f"{sbp_after - sbp_before:.1f}")

    with col2:
        st.metric("DBP Before", f"{dbp_before:.1f} mmHg")
        st.metric("DBP After",  f"{dbp_after:.1f} mmHg",  delta=f"{dbp_after - dbp_before:.1f}")

    # -----------------------------------------------
    # Model Performance — SBP
    # -----------------------------------------------

    st.subheader("📉 Model Performance Comparison — SBP")

    sbp_perf_table = pd.DataFrame({
        "Model":    ["Gradient Boosting", "Random Forest", "XGBoost"],
        "MAE":      [round(gb_sbp_mae,  2), round(rf_sbp_mae,  2), round(xgb_sbp_mae, 2)],
        "R² Score": [round(gb_sbp_r2,   3), round(rf_sbp_r2,   3), round(xgb_sbp_r2,  3)],
    })
    st.dataframe(sbp_perf_table, use_container_width=True)
    st.success(f"✅ Best Model Selected (lowest MAE): **{best_model_name}**")

    # -----------------------------------------------
    # Model Performance — DBP
    # -----------------------------------------------

    st.subheader("📉 Model Performance Comparison — DBP")

    dbp_perf_table = pd.DataFrame({
        "Model":    ["Gradient Boosting", "Random Forest", "XGBoost"],
        "MAE":      [round(gb_dbp_mae,  2), round(rf_dbp_mae,  2), round(xgb_dbp_mae, 2)],
        "R² Score": [round(gb_dbp_r2,   3), round(rf_dbp_r2,   3), round(xgb_dbp_r2,  3)],
    })
    st.dataframe(dbp_perf_table, use_container_width=True)

    # -----------------------------------------------
    # Interpretation & Insights
    # -----------------------------------------------

    st.subheader("💡 Interpretation & Insights")

    bmi_change      = bmi - bmi_new
    activity_change = activity_new - activity
    diet_change     = diet - diet_new
    sleep_change    = sleep_new - sleep

    if diet_change > 0:
        st.write("• Reduction in dietary salt intake has contributed positively to blood pressure improvement.")
    elif diet_change < 0:
        st.write("• Increased dietary salt intake may negatively affect blood pressure.")

    if bmi_change > 0:
        st.write("• Reduction in body weight has supported better blood pressure control.")
    elif bmi_change < 0:
        st.write("• Increase in body weight may raise blood pressure levels.")

    if activity_change > 0.3:
        st.write("• Increased physical activity shows a moderate positive impact on blood pressure.")
    elif activity_change <= 0:
        st.write("• Low physical activity limits improvement in blood pressure.")

    if sleep_change > 0:
        st.write("• Improved sleep quality supports healthier blood pressure regulation.")
    elif sleep_change < 0:
        st.write("• Poor sleep quality can negatively influence blood pressure.")

    st.markdown(
        "**Overall Insight:** Lifestyle modifications collectively influence blood pressure, "
        "with dietary and weight-related changes often showing stronger impact."
    )

    # -----------------------------------------------
    # Risk Warning (thresholds: 130/85 and 120/80)
    # -----------------------------------------------

    st.subheader("⚠️ Health Advisory")

    if sbp_after >= 130 or dbp_after >= 85:
        st.error("🚨 High Blood Pressure — Risk Level. Please consult a healthcare professional.")
    elif sbp_after >= 120 or dbp_after >= 80:
        st.warning("⚠️ Elevated Blood Pressure. Monitor regularly and consider lifestyle adjustments.")
    else:
        st.success("✅ Normal Blood Pressure. Keep maintaining your healthy lifestyle!")

    # -----------------------------------------------
    # Personalized Recommendations
    # -----------------------------------------------

    st.subheader("🩺 Personalized Lifestyle Recommendations")

    recommendations = generate_recommendations(
        age, bmi_new, activity_new, sleep_new, diet_new,
        sbp_after, dbp_after
    )

    for rec in recommendations:
        st.write("•", rec)

    st.session_state["recommendations"] = recommendations

    # -----------------------------------------------
    # Graphs
    # -----------------------------------------------

    if not os.path.exists("results"):
        os.makedirs("results")

    sbp_path = "results/sbp.png"
    dbp_path = "results/dbp.png"

    fig1, ax1 = plt.subplots()
    bars1 = ax1.bar(["Before", "After"], [sbp_before, sbp_after], color=["#4C72B0", "#55A868"])
    ax1.set_title("SBP Before vs After Lifestyle Change")
    ax1.set_ylabel("SBP (mmHg)")
    ax1.bar_label(bars1, fmt="%.1f")
    fig1.savefig(sbp_path)
    st.pyplot(fig1)

    fig2, ax2 = plt.subplots()
    bars2 = ax2.bar(["Before", "After"], [dbp_before, dbp_after], color=["#C44E52", "#8172B2"])
    ax2.set_title("DBP Before vs After Lifestyle Change")
    ax2.set_ylabel("DBP (mmHg)")
    ax2.bar_label(bars2, fmt="%.1f")
    fig2.savefig(dbp_path)
    st.pyplot(fig2)

    # -----------------------------------------------
    # What-if Analysis (Individual Factor Impact)
    # -----------------------------------------------

    st.markdown("---")
    show_impact = st.checkbox("🔎 Show which lifestyle change had the most impact on SBP")

    if show_impact:
        st.subheader("Impact of Individual Lifestyle Changes on SBP")

        effects = {}

        diet_only             = before.copy()
        diet_only['DietCategory'] = diet_new
        effects['Diet Change'] = sbp_model.predict(diet_only)[0] - sbp_before

        activity_only                  = before.copy()
        activity_only['ActivityLevel'] = activity_new
        effects['Activity Change']     = sbp_model.predict(activity_only)[0] - sbp_before

        weight_only           = before.copy()
        weight_only['BMI']    = bmi_new
        weight_only['Waist']  = waist_new
        effects['Weight Change'] = sbp_model.predict(weight_only)[0] - sbp_before

        sleep_only                  = before.copy()
        sleep_only['SleepQuality']  = sleep_new
        effects['Sleep Change']     = sbp_model.predict(sleep_only)[0] - sbp_before

        sorted_effects = sorted(effects.items(), key=lambda x: x[1])

        for k, v in sorted_effects:
            direction = "↓" if v < 0 else "↑"
            st.write(f"**{k}**: {v:+.2f} mmHg {direction}")

        best_factor = sorted_effects[0][0]
        st.success(f"✅ Most impactful lifestyle change (largest BP reduction): **{best_factor}**")

    # -----------------------------------------------
    # Feature Importance
    # -----------------------------------------------

    st.subheader("📊 Feature Importance (Model Insight — SBP)")

    importance  = sbp_model.feature_importances_
    fig_imp, ax_imp = plt.subplots()
    ax_imp.barh(features, importance, color="#4C72B0")
    ax_imp.set_title(f"Feature Importance for SBP Prediction ({best_model_name})")
    ax_imp.set_xlabel("Importance Score")
    st.pyplot(fig_imp)

    # -----------------------------------------------
    # PDF Report Download
    # -----------------------------------------------

    if st.button("📄 Generate & Download PDF Report"):

        pdf_path = "results/BP_Lifestyle_Report.pdf"
        styles   = getSampleStyleSheet()
        story    = []

        # Title
        story.append(Paragraph(
            "<font color='darkblue'><b>Lifestyle Health Assessment Report</b></font>",
            styles['Title']
        ))
        story.append(Spacer(1, 6))
        story.append(Paragraph(
            "<font color='grey'><b>Department:</b> Preventive Cardiology</font>",
            styles['Normal']
        ))
        story.append(Spacer(1, 14))

        # Patient Info
        name = st.session_state.get("patient_name", "N/A")
        date = datetime.now().strftime("%Y-%m-%d")

        patient_data = [
            ["Patient Name", name],
            ["Age",          str(age)],
            ["Report Date",  date],
            ["Model Used",   best_model_name],
        ]

        tbl_patient = Table(patient_data, colWidths=[150, 280])
        tbl_patient.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (0, -1), colors.lightblue),
            ('FONTNAME',   (0, 0), (-1, -1), 'Helvetica'),
            ('GRID',       (0, 0), (-1, -1), 0.5, colors.grey),
        ]))

        story.append(Paragraph("<b>Patient Information</b>", styles['Heading2']))
        story.append(Spacer(1, 6))
        story.append(tbl_patient)
        story.append(Spacer(1, 14))

        # Clinical Measurements
        measurement_data = [
            ["Metric",        "Before",              "After",             "Change"],
            ["Systolic BP",   f"{sbp_before:.1f} mmHg", f"{sbp_after:.1f} mmHg",
             f"{sbp_after - sbp_before:+.1f} mmHg"],
            ["Diastolic BP",  f"{dbp_before:.1f} mmHg", f"{dbp_after:.1f} mmHg",
             f"{dbp_after - dbp_before:+.1f} mmHg"],
        ]

        tbl_meas = Table(measurement_data, colWidths=[130, 110, 110, 110])
        tbl_meas.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.lightgrey),
            ('FONTNAME',   (0, 0), (-1, -1), 'Helvetica'),
            ('GRID',       (0, 0), (-1, -1), 0.5, colors.black),
            ('ALIGN',      (1, 0), (-1, -1), 'CENTER'),
        ]))

        story.append(Paragraph("<b>Clinical Measurements</b>", styles['Heading2']))
        story.append(Spacer(1, 6))
        story.append(tbl_meas)
        story.append(Spacer(1, 14))

        # Model Performance Table
        perf_data = [
            ["Model",             "SBP MAE", "SBP R²", "DBP MAE", "DBP R²"],
            ["Gradient Boosting", f"{gb_sbp_mae:.2f}",  f"{gb_sbp_r2:.3f}",
                                   f"{gb_dbp_mae:.2f}", f"{gb_dbp_r2:.3f}"],
            ["Random Forest",     f"{rf_sbp_mae:.2f}",  f"{rf_sbp_r2:.3f}",
                                   f"{rf_dbp_mae:.2f}", f"{rf_dbp_r2:.3f}"],
            ["XGBoost",           f"{xgb_sbp_mae:.2f}", f"{xgb_sbp_r2:.3f}",
                                   f"{xgb_dbp_mae:.2f}", f"{xgb_dbp_r2:.3f}"],
        ]

        tbl_perf = Table(perf_data, colWidths=[120, 70, 70, 70, 70])
        tbl_perf.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.lightgrey),
            ('FONTNAME',   (0, 0), (-1, -1), 'Helvetica'),
            ('GRID',       (0, 0), (-1, -1), 0.5, colors.black),
            ('ALIGN',      (1, 0), (-1, -1), 'CENTER'),
        ]))

        story.append(Paragraph("<b>Model Performance Summary</b>", styles['Heading2']))
        story.append(Spacer(1, 6))
        story.append(tbl_perf)
        story.append(Spacer(1, 14))

        # Risk Classification
        if sbp_after >= 130 or dbp_after >= 85:
            risk_label = "High Risk"
            risk_score = 85
            risk_color = "red"
        elif sbp_after >= 120 or dbp_after >= 80:
            risk_label = "Elevated"
            risk_score = 60
            risk_color = "orange"
        else:
            risk_label = "Normal"
            risk_score = 20
            risk_color = "green"

        story.append(Paragraph(
            f"<font color='{risk_color}'><b>Risk Level: {risk_label}</b></font>",
            styles['Heading2']
        ))
        story.append(Spacer(1, 4))
        story.append(Paragraph(f"<b>Risk Score:</b> {risk_score}%", styles['Normal']))
        story.append(Spacer(1, 14))

        # Graphs
        story.append(Paragraph("<b>Blood Pressure Trends</b>", styles['Heading2']))
        story.append(Spacer(1, 6))
        story.append(Image(sbp_path, width=380, height=230))
        story.append(Spacer(1, 8))
        story.append(Image(dbp_path, width=380, height=230))
        story.append(Spacer(1, 14))

        # Recommendations
        recs = st.session_state.get("recommendations", [])
        story.append(Paragraph(
            "<font color='darkgreen'><b>Personalized Recommendations</b></font>",
            styles['Heading2']
        ))
        story.append(Spacer(1, 6))
        for rec in recs:
            story.append(Paragraph(f"• {rec}", styles['Normal']))
            story.append(Spacer(1, 4))
        story.append(Spacer(1, 14))

        # Advisory
        story.append(Paragraph(
            "<font color='darkred'><b>Medical Advisory</b></font>",
            styles['Heading2']
        ))
        story.append(Spacer(1, 6))
        if risk_label == "High Risk":
            story.append(Paragraph(
                "Patient shows high risk of hypertension. Immediate medical consultation is strongly advised.",
                styles['Normal']
            ))
        else:
            story.append(Paragraph(
                "Patient is within a manageable blood pressure range. Maintain healthy lifestyle habits.",
                styles['Normal']
            ))
        story.append(Spacer(1, 14))

        # Disclaimer
        story.append(Paragraph(
            "<i>This report is generated for decision support purposes only and does not replace "
            "professional medical diagnosis or clinical advice.</i>",
            styles['Italic']
        ))

        doc = SimpleDocTemplate(pdf_path)
        doc.build(story)

        with open(pdf_path, "rb") as f:
            st.download_button(
                label="⬇️ Click to Download Report",
                data=f,
                file_name="BP_Lifestyle_Report.pdf",
                mime="application/pdf"
            )