import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix

# ================= CONFIG =================
st.set_page_config(page_title="Credit Risk Dashboard", layout="wide")

# ================= LOAD =================
df = pd.read_csv('german_credit_data.csv', index_col=0)

# ================= CLEAN =================
df['Saving accounts'].fillna('little', inplace=True)
df['Checking account'].fillna('little', inplace=True)

# ================= TARGET =================
df['Risk'] = (df['Credit amount'] > df['Credit amount'].median()).astype(int)

# ================= ENCODE =================
le_sex = LabelEncoder()
le_housing = LabelEncoder()
le_saving = LabelEncoder()
le_checking = LabelEncoder()
le_purpose = LabelEncoder()

df['Sex'] = le_sex.fit_transform(df['Sex'])
df['Housing'] = le_housing.fit_transform(df['Housing'])
df['Saving accounts'] = le_saving.fit_transform(df['Saving accounts'])
df['Checking account'] = le_checking.fit_transform(df['Checking account'])
df['Purpose'] = le_purpose.fit_transform(df['Purpose'])

# ================= FEATURES =================
X = df.drop(['Risk', 'Credit amount'], axis=1)
y = df['Risk']

# ================= MODEL =================
model = RandomForestClassifier(random_state=42)
model.fit(X, y)

# ================= HEADER =================
st.title("💳 Credit Risk Dashboard")
st.markdown("### Smart Banking Decision System")
st.markdown("---")

st.info("👉 Enter customer details → Get risk score → Loan decision")

# ================= LAYOUT =================
left, right = st.columns([1, 1])

# ================= INPUT =================
with left:

    st.subheader("🧾 Customer Details")

    age = st.slider("Age", 18, 70)
    sex = st.selectbox("Sex", ["male", "female"])
    housing = st.selectbox("Housing", ["own", "rent"])

    saving = st.selectbox("Saving Account", ["little", "moderate", "rich"])
    checking = st.selectbox("Checking Account", ["little", "moderate", "rich"])
    purpose = st.selectbox("Purpose", ["car", "radio/TV", "education", "business", "furniture/equipment"])

# ================= PREDICTION =================
with right:

    st.subheader("📊 Prediction Result")

    if st.button("🔍 Predict Risk"):

        input_data = pd.DataFrame({
            'Age': [age],
            'Sex': [le_sex.transform([sex])[0]],
            'Job': [2],
            'Housing': [le_housing.transform([housing])[0]],
            'Saving accounts': [le_saving.transform([saving])[0]],
            'Checking account': [le_checking.transform([checking])[0]],
            'Duration': [24],
            'Purpose': [le_purpose.transform([purpose])[0]]
        })

        prob = model.predict_proba(input_data)[0][1]
        score = int(300 + (1 - prob) * 600)

        # 🔥 Visual Risk Bar
        st.progress(float(prob))

        st.write(f"**Risk Probability:** {prob:.2f}")
        st.write(f"**Credit Score:** {score}")

        # 🔥 Color Indicator
        if prob > 0.7:
            st.error("🔴 High Risk")
        elif prob > 0.4:
            st.warning("🟠 Medium Risk")
        else:
            st.success("🟢 Low Risk")

        # 🔥 Decision
        if score < 600:
            st.error("❌ Loan Rejected")
        else:
            st.success("✅ Loan Approved")

        # 🔥 Top Features
        st.write("### 🔍 Key Factors")
        importances = model.feature_importances_
        top = sorted(zip(X.columns, importances), key=lambda x: x[1], reverse=True)[:3]

        for f, v in top:
            st.write(f"{f}: {v:.2f}")

# ================= INSIGHTS =================
st.markdown("---")
st.subheader("📊 Data Insights")

col1, col2 = st.columns(2)

with col1:
    fig1, ax1 = plt.subplots()
    ax1.hist(df['Credit amount'], bins=30)
    ax1.set_title("Credit Distribution")
    st.pyplot(fig1)

    fig2, ax2 = plt.subplots()
    df['Risk'].value_counts().plot(kind='bar', ax=ax2)
    ax2.set_title("Risk Distribution")
    st.pyplot(fig2)

with col2:
    fig3, ax3 = plt.subplots()
    ax3.barh(X.columns, model.feature_importances_)
    ax3.set_title("Feature Importance")
    st.pyplot(fig3)

    fig4, ax4 = plt.subplots()
    sns.heatmap(df.corr(), annot=True, ax=ax4)
    ax4.set_title("Correlation")
    st.pyplot(fig4)

# ================= MODEL =================
st.markdown("---")
st.subheader("📈 Model Performance")

acc = accuracy_score(y, model.predict(X))
st.write(f"**Accuracy:** {acc:.2f}")

cm = confusion_matrix(y, model.predict(X))

fig5, ax5 = plt.subplots()
sns.heatmap(cm, annot=True, ax=ax5)
st.pyplot(fig5)