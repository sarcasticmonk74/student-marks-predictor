import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.model_selection import LinearRegression
import joblib
df=pd.read_csv('data/Student_Marks.csv')
X = df[["number_courses", "time_study"]]
y = df["Marks"]
X_train, X_test, y_train, y_test = train_test_split(X,y)
model = LinearRegression()
model.fit(X_train,y_train)
joblib.dumb(model,"MARKS_PREDICTOR.apk")
