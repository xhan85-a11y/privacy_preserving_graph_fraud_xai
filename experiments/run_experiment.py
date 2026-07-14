from src.data_generator import generate_transactions
from src.preprocessing import graph_features
from src.privacy import privatize
from src.baseline import train
from src.model import PrivacyGraphModel
from src.evaluation import evaluate

df=generate_transactions()
X,y=graph_features(df)

base=train(X,y)
print('baseline',evaluate(y,base.predict_proba(X)[:,1]))

PX=privatize(X)
model=PrivacyGraphModel().fit(PX,y)
print('privacy_graph',evaluate(y,model.predict_score(PX)))
