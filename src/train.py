import logging

import hydra
import mlflow
from omegaconf import DictConfig
import pandas as pd
import pandera.pandas as pa
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split

log = logging.getLogger(__name__)

INPUT_DATA_SCHEMA = pa.DataFrameSchema({
    'Age': pa.Column(int, pa.Check.ge(0)),
    'Gender': pa.Column(int, pa.Check.isin([0, 1])),
    'Heart rate': pa.Column(int, pa.Check.ge(0)),
    'Systolic blood pressure': pa.Column(int, pa.Check.ge(0)),
    'Diastolic blood pressure': pa.Column(int, pa.Check.ge(0)),
    'Blood sugar': pa.Column(float, pa.Check.ge(0)),
    'CK-MB': pa.Column(float, pa.Check.ge(0)),
    'Troponin': pa.Column(float, pa.Check.ge(0)),
    'Result': pa.Column(str, pa.Check.isin(['positive', 'negative']))
})


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig):
    mlflow.set_tracking_uri('file:///workspaces/mlflow_experiment/mlruns')
    mlflow.set_experiment('mlflow_experiment')

    df = pd.read_csv('data/train.csv')
    df = INPUT_DATA_SCHEMA.validate(df)
    print('input data validation succeeded')
    df['Result'] = df['Result'].map({'positive':1, 'negative':0})

    with mlflow.start_run():
        X_train, X_test, y_train, y_test = train_test_split(
            df.drop(columns=['Result']),
            df['Result'],
            test_size=0.2,
            random_state=42
        )

        solver = cfg.model.solver
        mlflow.log_param('solver', solver)
        lr = LogisticRegression(solver=solver)
        lr.fit(X_train, y_train)

        mlflow.log_param('coef', lr.coef_)
        mlflow.log_param('intercept', lr.intercept_)

        y_pred = lr.predict(X_test)
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1': f1_score(y_test, y_pred)
        }
        mlflow.log_metrics(metrics)


if __name__ == '__main__':
    main() # pylint: disable=no-value-for-parameter
