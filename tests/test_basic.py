from src.data_generator import generate_transactions
from src.preprocessing import graph_features

def test_data():
    X,y=graph_features(generate_transactions(100))
    assert len(X)==len(y)
