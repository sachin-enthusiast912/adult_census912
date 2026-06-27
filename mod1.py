import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# Load the dataset
df1 =pd.read_csv("C:\\Users\\sachin\\Downloads\\adult.csv",na_values='?')

#print(df1.head())
#print(df1.info())
#print(df1.shape)
#print(df1.describe())
print(df1.isnull().sum())

#print(df1.columns)
df1 = df1.rename(columns={'education.num':'education_num','marital.status':'marital_status','capital.gain':'capital_gain','capital.loss':'capital_loss','hours.per.week':'hours_per_week' ,'native.country':'native_country'})
#print(df1.columns)

#print(df1.head())
df1 =df1.fillna("Unknown")
print(df1.head())

df1['income'] = df1['income'].map({
    '<=50K': 0,
    '>50K': 1
})

X = df1[
    [
        'age',
        'fnlwgt',
        'education_num',
        'capital_gain',
        'capital_loss',
        'hours_per_week',
        'workclass',
        'occupation',
        'marital_status',
        'relationship',
        'sex',
        'education'
    ]
]
numerical_features=['age', 'education_num', 'capital_gain', 'capital_loss', 'hours_per_week']
categorical_features=['workclass', 'occupation', 'marital_status', 'relationship', 'sex']
X = X.drop(['fnlwgt', 'education'], axis=1)
preprocessor = ColumnTransformer(
    transformers=[
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ],
    remainder="passthrough"
)
y =df1['income']
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("model", RandomForestClassifier(
        random_state=42,
        class_weight="balanced"
    ))
])
# Train the model
pipeline.fit(X_train, y_train)

# Make predictions
y_pred = pipeline.predict(X_test)

# Evaluate
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)

cm = confusion_matrix(y_test, y_pred)
print(cm)

print(classification_report(y_test, y_pred))

#importance = pd.DataFrame({
#    'feature': X.columns,
#    'importance': model.feature_importances_
#})

#print(
#    importance.sort_values(
#        'importance',
#        ascending=False
#    ).head(15)
#)

joblib.dump(pipeline, "adult_pline.pkl")
