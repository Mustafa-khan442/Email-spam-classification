import pandas as pd
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
import joblib

df = pd.read_csv("combined_enron.csv")


df = df.drop_duplicates()


df["text"] = df["text"].str.lower()

df["text"] = df["text"].apply(
    lambda x: re.sub(r'[^a-zA-Z0-9\s]', '', x)
)

X=df['text']
Y=df['label']
X_train,X_test,Y_train,Y_test=train_test_split(X,Y,test_size=0.2,random_state=32,stratify=Y)
tfidf=TfidfVectorizer(max_features=5000)
X_train_tfidf=tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)
model=MultinomialNB()
model.fit(X_train_tfidf,Y_train)
Y_pred=model.predict(X_test_tfidf)
accuracy=accuracy_score(Y_test,Y_pred)
print(confusion_matrix(Y_test,Y_pred))
print(model.classes_)
joblib.dump(model, "spam_model.pkl")
joblib.dump(tfidf, "tfidf_vectorizer.pkl")
import os
print(os.listdir())
loaded_model = joblib.load("spam_model.pkl")
loaded_tfidf = joblib.load("tfidf_vectorizer.pkl")
test_email = ["Congratulations! You have won a free cash prize. Claim now!"]
test_email_clean = [re.sub(r'[^a-zA-Z0-9\s]', '', email.lower()) for email in test_email]
email_tfidf = loaded_tfidf.transform(test_email_clean)
prediction = loaded_model.predict(email_tfidf)
print("Email Classification:", prediction[0])