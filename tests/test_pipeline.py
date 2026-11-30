import os


def test_example():
    assert 1 + 1 == 2


def test_dataset_exists():
    assert os.path.exists("Churn_Modelling.csv")
