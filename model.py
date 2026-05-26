import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

# Load the dataset
diabetes_df = pd.read_csv('diabetes.csv', sep='\t')

#group the data by outcome to get a sense of the distribution of the target variable
diabetes_df_mean = diabetes_df.groupby('Outcome').mean()

# Split the data into input and target variables
X = diabetes_df.drop('Outcome', axis=1)
y = diabetes_df['Outcome']

# Scale the input variables using StandardScaler
scaler = StandardScaler()
scaler.fit(X)
X = scaler.transform(X)

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create models with a linear SVM, Logistic Regression, Decision Tree, and Random Forest
svm_model = SVC(kernel='linear', probability=True)
lr_model = LogisticRegression(max_iter=1000)
dt_model = DecisionTreeClassifier(random_state=42)
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)

# Train the models on the training set
svm_model.fit(X_train, y_train)
lr_model.fit(X_train, y_train)
dt_model.fit(X_train, y_train)
rf_model.fit(X_train, y_train)

# Make predictions on the testing set for all models
svm_train_pred = svm_model.predict(X_train)
svm_test_pred = svm_model.predict(X_test)
lr_train_pred = lr_model.predict(X_train)
lr_test_pred = lr_model.predict(X_test)
dt_train_pred = dt_model.predict(X_train)
dt_test_pred = dt_model.predict(X_test)
rf_train_pred = rf_model.predict(X_train)
rf_test_pred = rf_model.predict(X_test)

# Calculate the accuracy of each model
svm_train_accuracy = accuracy_score(y_train, svm_train_pred)
svm_test_accuracy = accuracy_score(y_test, svm_test_pred)
lr_train_accuracy = accuracy_score(y_train, lr_train_pred)
lr_test_accuracy = accuracy_score(y_test, lr_test_pred)
dt_train_accuracy = accuracy_score(y_train, dt_train_pred)
dt_test_accuracy = accuracy_score(y_test, dt_test_pred)
rf_train_accuracy = accuracy_score(y_train, rf_train_pred)
rf_test_accuracy = accuracy_score(y_test, rf_test_pred)

model_performance = {
    'SVM': svm_test_accuracy,
    'Logistic Regression': lr_test_accuracy,
    'Decision Tree': dt_test_accuracy,
    'Random Forest': rf_test_accuracy,
}

best_model_name = max(model_performance, key=model_performance.get)
models = {
    'SVM': svm_model,
    'Logistic Regression': lr_model,
    'Decision Tree': dt_model,
    'Random Forest': rf_model,
}
best_model = models[best_model_name]

if __name__ == "__main__":
    
    # Add a diabetes awareness image
    st.image("https://upload.wikimedia.org/wikipedia/commons/thumb/0/0b/Diabetes_symbol.svg/200px-Diabetes_symbol.svg.png", caption="Diabetes Awareness", width=200)
    
    st.title("🩺 Diabetes Prediction App")
    st.write("This app uses multiple machine learning classifiers to predict whether a person has diabetes based on their health data.")
    
    # Create tabs for better organization
    tab1, tab2, tab3 = st.tabs(["📊 Data Exploration", "🔮 Prediction", "ℹ️ Model Info"])
    
    with tab1:
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Dataset Preview")
            st.dataframe(diabetes_df.head())
        
        with col2:
            st.subheader("Distribution of Target Variable")
            fig, ax = plt.subplots()
            diabetes_df['Outcome'].value_counts().plot(kind='bar', ax=ax, color=['skyblue', 'salmon'])
            ax.set_xlabel('Outcome')
            ax.set_ylabel('Count')
            ax.set_title('Distribution of Target Variable')
            st.pyplot(fig)
    
    with tab2:
        st.sidebar.title('🔧 Input Features')
        pregnancies = st.sidebar.slider('Pregnancies', 0, 17, 0)
        glucose = st.sidebar.slider('Glucose', 0, 200, 0)
        blood_pressure = st.sidebar.slider('Blood Pressure', 0, 122, 0)
        skin_thickness = st.sidebar.slider('Skin Thickness', 0, 99, 0)
        insulin = st.sidebar.slider('Insulin', 0, 846, 0)
        bmi = st.sidebar.slider('BMI', 0.0, 67.1, 0.0)
        diabetes_pedigree_function = st.sidebar.slider('Diabetes Pedigree Function', 0.0, 2.42, 0.0)
        age = st.sidebar.slider('Age', 0, 81, 0)
        
        model_choice = st.sidebar.radio('Choose model', ['SVM', 'Logistic Regression', 'Decision Tree', 'Random Forest'])
        selected_model = models[model_choice]
        
        st.subheader("Make a Prediction")
        st.write("Adjust the sliders in the sidebar and click 'Predict' to get the result.")
        
        if st.button("🔍 Predict", type="primary"):
            with st.spinner("Analyzing..."):
                user_input = np.array([[pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, diabetes_pedigree_function, age]])
                user_input_scaled = scaler.transform(user_input)
                prediction = selected_model.predict(user_input_scaled)
                prediction_proba = selected_model.predict_proba(user_input_scaled)[0]
                confidence = float(max(prediction_proba) * 100)
                
                st.write(f"**Model used:** {model_choice}")
                st.write(f"**Confidence:** {confidence:.1f}%")
                
                if prediction[0] == 1:
                    st.error("⚠️ The model predicts that this person **has diabetes**.")
                else:
                    st.success("✅ The model predicts that this person **does not have diabetes**.")
    
    with tab3:
        st.subheader("Model Accuracy")
        st.write("### SVM")
        st.write(f"Training Accuracy: {svm_train_accuracy:.2f}")
        st.write(f"Testing Accuracy: {svm_test_accuracy:.2f}")
        st.write("### Logistic Regression")
        st.write(f"Training Accuracy: {lr_train_accuracy:.2f}")
        st.write(f"Testing Accuracy: {lr_test_accuracy:.2f}")
        st.write("### Decision Tree")
        st.write(f"Training Accuracy: {dt_train_accuracy:.2f}")
        st.write(f"Testing Accuracy: {dt_test_accuracy:.2f}")
        st.write("### Random Forest")
        st.write(f"Training Accuracy: {rf_train_accuracy:.2f}")
        st.write(f"Testing Accuracy: {rf_test_accuracy:.2f}")
        st.info(f"Best performing model on the test set: {best_model_name}")
        st.write("This app now compares SVM, Logistic Regression, Decision Tree, and Random Forest. Choose the model you want to use for prediction.")

        # Train the best model on the entire dataset for final predictions
        best_model.fit(X, y)

    

   

