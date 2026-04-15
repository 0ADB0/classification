import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,classification_report

#Load the dataset
data = load_breast_cancer()
X = pd.DataFrame(data.data,columns=data.feature_names)
y= data.target

#Split data into trainingn and testing sets
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2, random_state=42)

#Initialize the model 
model = RandomForestClassifier(n_estimators=100,random_state=42)

#Train model 
print("Training the classification model...")
model.fit(X_train,y_train)

#Make prediction
y_pred =model.predict(X_test)

#Evaluate model
accuracy = accuracy_score(y_test,y_pred)
print(f"\Model Accuracy: {accuracy*100.:2f} ")
print("\nDetailed classification Report: ")
print(classification_report(y_test,y_pred,target_names=data.target_names ))