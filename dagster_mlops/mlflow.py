import os
from dagster import ConfigurableResource
import mlflow as _mlflow
from mlflow import MlflowClient


class MLflowResource(ConfigurableResource):
    tracking_uri: str
    experiment: str
    username: str = ""
    password: str = ""

    def get_client(self):
        _mlflow.set_tracking_uri(self.tracking_uri)
        if self.username:
            os.environ["MLFLOW_TRACKING_USERNAME"] = self.username
        if self.password:
            os.environ["MLFLOW_TRACKING_PASSWORD"] = self.password
        _mlflow.set_experiment(self.experiment)
        return _mlflow

    def get_registry_client(self) -> MlflowClient:
        return MlflowClient(tracking_uri=self.tracking_uri)
