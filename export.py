import json, base64
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder
from threadpoolctl import threadpool_limits

data = pd.read_csv("agro_dataset.csv")
texts = (data.title + " " + data.text).str.lower().str.replace("ё","е", regex=False)
train = data.split == "train"
test = data.split == "test"
tf = TfidfVectorizer(max_features=10000, min_df=2, sublinear_tf=True)
X = tf.fit_transform(texts[train])
enc = LabelEncoder()
y = enc.fit_transform(data.label[train])
net = MLPClassifier(hidden_layer_sizes=(128,64,32),batch_size=64,max_iter=60,
                    early_stopping=True,validation_fraction=0.15,n_iter_no_change=5,random_state=42)
with threadpool_limits(limits=2):
    net.fit(X,y)
p = net.predict_proba(tf.transform(texts[test]))
print('Верных ответов', (enc.inverse_transform(p.argmax(1)) == data.label[test]).sum())
def pack(a):
    return base64.b64encode(a.astype('<f4').tobytes()).decode()
model = dict(words=tf.get_feature_names_out().tolist(), idf=tf.idf_.tolist(),
             labels=[{'Животноводство и молочное дело': 'Животноводство',
                      'Ветеринарные науки': 'Ветеринария'}.get(label, label) for label in enc.classes_], weights=list(map(pack,net.coefs_)),
             biases=[a.tolist() for a in net.intercepts_])
Path('AgroText_retrained.html').write_text(Path('template.html').read_text(encoding='utf8').replace('MODEL_DATA',json.dumps(model,ensure_ascii=False)),encoding='utf8')
