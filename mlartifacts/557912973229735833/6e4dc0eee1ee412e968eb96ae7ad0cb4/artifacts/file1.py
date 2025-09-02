import mlflow
import mlflow.sklearn
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

mlflow.set_tracking_uri("http://localhost:5000")

#for server side access using dashub
# pip install dagshub
# import dagshub
# dagshub.init(repo info given on dagshub)
# mlflow.set_tracking_uri(paste uri from dagshub)

wine = load_wine()
# print(wine.DESCR)
# print(wine.keys())
# print(wine.data[:5])
# print(wine.target[55:60])
# df = wine.frame
# print(df.head())

X = wine.data
y = wine.target

X_train, x_test, y_train, y_test = train_test_split(X, y, test_size=0.10, random_state=42)

max_depth = 5
n_estimators = 9

#Setting the experiment
mlflow.autolog()
mlflow.set_experiment('MLops-Exp1')

with mlflow.start_run():
    rf= RandomForestClassifier(max_depth=max_depth, n_estimators=n_estimators, random_state=42)
    rf.fit(X_train, y_train)
    
    y_pred = rf.predict(x_test)
    accuracy = accuracy_score(y_test, y_pred)
    
    # mlflow.log_metric('accuracy', accuracy)
    # mlflow.log_param('max_depth', max_depth)
    # mlflow.log_param('n_estimators', n_estimators)
    
    
    #creating a confusion matrics
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6,6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=wine.target_names, yticklabels=wine.target_names)
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.title('Confusion Matrics')
    
    plt.savefig("Confusion-matrix.png")
    
    #log artifacts with mlflow
    # mlflow.log_artifact("Confusion-matrix.png")
    mlflow.log_artifact(__file__)
    
    #tags
    mlflow.set_tags({"Author": "Himani", "Project": "Wine Classification"})
    
    #log model
    mlflow.sklearn.log_model(rf, "Randon-forest-model")
    
    print(accuracy)
    