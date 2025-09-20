import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, classification_report

st.set_page_config(page_title="Heart Disease Dashboard", layout="wide")
st.title("Heart Disease Prediction & Analytics Dashboard")

@st.cache_data
def load_data():
    df = pd.read_csv("D:/Mini Projects/dataset.csv")
    df = df.rename(columns={
        'cp': 'chest_pain_type',
        'trestbps': 'resting_bp',
        'chol': 'cholesterol',
        'fbs': 'fasting_blood_sugar',
        'restecg': 'resting_ecg',
        'thalach': 'max_heart_rate',
        'exang': 'exercise_angina',
        'oldpeak': 'st_depression',
        'slope': 'st_slope',
        'ca': 'num_major_vessels',
        'thal': 'thalassemia'
    })
    df['sex'] = df['sex'].map({0: 'Female', 1: 'Male'})
    df['chest_pain_type'] = df['chest_pain_type'].map({
        0: 'Typical Angina', 1: 'Atypical Angina', 2: 'Non-anginal Pain', 3: 'Asymptomatic'})
    df['fasting_blood_sugar'] = df['fasting_blood_sugar'].map({0: '≤120 mg/dl', 1: '>120 mg/dl'})
    df['resting_ecg'] = df['resting_ecg'].map({0: 'Normal', 1: 'ST-T Abnormality', 2: 'LV Hypertrophy'})
    df['exercise_angina'] = df['exercise_angina'].map({0: 'No', 1: 'Yes'})
    df['st_slope'] = df['st_slope'].map({0: 'Upsloping', 1: 'Flat', 2: 'Downsloping'})
    df['thalassemia'] = df['thalassemia'].map({0: 'Unknown', 1: 'Normal', 2: 'Fixed Defect', 3: 'Reversible Defect'})
    df['target']=df['target'].map({0:'No Disease',1:'Disease'})
    return df

df = load_data()

st.sidebar.header("Patient Input Data")
def user_input_features():
    age = st.sidebar.slider("Age", 0, 100, 50)
    sex = st.sidebar.radio("Sex", ['Female', 'Male'])
    chest_pain_type = st.sidebar.selectbox("Chest Pain Type",
                                           ['Typical Angina', 'Atypical Angina', 'Non-anginal Pain', 'Asymptomatic'])
    resting_bp = st.sidebar.slider("Resting Blood Pressure", 90, 200, 120)
    cholesterol = st.sidebar.slider("Cholesterol", 100, 600, 200)
    fasting_blood_sugar = st.sidebar.radio("Fasting Blood Sugar", ['≤120 mg/dl', '>120 mg/dl'])
    resting_ecg = st.sidebar.selectbox("Rest ECG", ['Normal', 'ST-T Abnormality', 'LV Hypertrophy'])
    max_heart_rate = st.sidebar.slider("Max Heart Rate", 70, 210, 150)
    exercise_angina = st.sidebar.radio("Exercise Induced Angina", ['No', 'Yes'])
    st_depression = st.sidebar.slider("ST Depression", 0.0, 6.0, 1.0)
    st_slope = st.sidebar.selectbox("Slope", ['Upsloping', 'Flat', 'Downsloping'])
    num_major_vessels = st.sidebar.selectbox("Major Vessels Colored", [0, 1, 2, 3, 4])
    thalassemia = st.sidebar.selectbox("Thalassemia", ['Unknown', 'Normal', 'Fixed Defect', 'Reversible Defect'])
    
    data = {
        'age': age, 'sex': sex, 'chest_pain_type': chest_pain_type, 'resting_bp': resting_bp,
        'cholesterol': cholesterol, 'fasting_blood_sugar': fasting_blood_sugar,
        'resting_ecg': resting_ecg, 'max_heart_rate': max_heart_rate, 'exercise_angina': exercise_angina,
        'st_depression': st_depression, 'st_slope': st_slope, 'num_major_vessels': num_major_vessels,
        'thalassemia': thalassemia
    }
    return pd.DataFrame(data, index=[0])

input_df = user_input_features()

st.sidebar.markdown("---")
st.sidebar.subheader("Your Input Summary")
st.sidebar.write(input_df)

tab1, tab2, tab3 = st.tabs(["Data Overview", "Visual Analysis", "Prediction"])

with tab1:
    st.subheader("Raw Data")
    st.dataframe(df.head())
    st.subheader("Target Distribution")
    st.bar_chart(df["target"].value_counts())

with tab2:
    st.subheader("Age Distribution by Heart Disease")
    fig1, ax1 = plt.subplots()
    sns.histplot(data=df, x="age", hue="target", bins=20, kde=True, ax=ax1, palette="Set1")
    st.pyplot(fig1)

    st.subheader("Chest Pain Type by Heart Disease")
    fig2, ax2 = plt.subplots()
    sns.countplot(data=df, x="chest_pain_type", hue="target", ax=ax2, palette="Set2")
    st.pyplot(fig2)

    st.subheader("Cholesterol vs Age Colored by Target")
    fig3, ax3 = plt.subplots()
    sns.scatterplot(data=df, x="age", y="cholesterol", hue="target", palette="Set1", ax=ax3)
    st.pyplot(fig3)

    st.subheader("Max Heart Rate by Target")
    fig4, ax4 = plt.subplots()
    sns.boxplot(data=df, x="target", y="max_heart_rate", ax=ax4, palette="Pastel1")
    st.pyplot(fig4)

    st.subheader("Resting BP by Target")
    fig5, ax5 = plt.subplots()
    sns.boxplot(data=df, x="target", y="resting_bp", ax=ax5, palette="Pastel2")
    st.pyplot(fig5)

    st.subheader("ST Depression vs Max HR by Target")
    fig6, ax6 = plt.subplots()
    sns.scatterplot(data=df, x="st_depression", y="max_heart_rate", hue="target", palette="coolwarm", ax=ax6)
    st.pyplot(fig6)

    st.subheader("Gender Distribution by Target")
    fig7, ax7 = plt.subplots()
    sns.countplot(data=df, x="sex", hue="target", palette="Set3", ax=ax7)
    st.pyplot(fig7)

    st.subheader("Thalassemia Type Distribution")
    fig8, ax8 = plt.subplots()
    sns.countplot(data=df, x="thalassemia", hue="target", palette="husl", ax=ax8)
    st.pyplot(fig8)

    st.subheader("Correlation Heatmap")
    fig9, ax9 = plt.subplots(figsize=(12, 10))
    sns.heatmap(df.drop(columns='target').select_dtypes(include=['float64', 'int64']).corr(),
                annot=True, fmt=".2f", cmap="RdBu", center=0, ax=ax9)
    st.pyplot(fig9)

    st.subheader("Pairplot (Subset)")
    st.write("Due to performance, only a subset of features is plotted.")
    fig10 = sns.pairplot(df, vars=["age", "cholesterol", "resting_bp", "max_heart_rate"], hue="target", palette="Set1")
    st.pyplot(fig10)

with tab3:
    st.subheader("Train Random Forest Model")

    df_encoded = pd.get_dummies(df.drop(columns='target'))
    X = df_encoded
    y = df["target"].map({'No Disease':0,'Disease':1})
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    st.markdown("#### Model Performance")
    col1, col2 = st.columns(2)
    with col1:
        st.write("Confusion Matrix")
        st.write(confusion_matrix(y_test, y_pred))
    with col2:
        st.write("Classification Report")
        st.text(classification_report(y_test, y_pred))

    input_encoded = pd.get_dummies(input_df).reindex(columns=X.columns, fill_value=0)
    input_scaled = scaler.transform(input_encoded)
    prediction = model.predict(input_scaled)[0]
    prediction_proba = model.predict_proba(input_scaled)[0][1]

    st.markdown("### Prediction Result")
    if prediction == 1:
        st.error(f"High Risk of Heart Disease ({prediction_proba:.2%} confidence)")
    else:
        st.success(f"Low Risk of Heart Disease ({prediction_proba:.2%} confidence)")
