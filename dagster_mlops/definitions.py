from dagster import Definitions, EnvVar, define_asset_job, load_assets_from_modules, AssetSelection

from .mlflow import MLflowResource
from .assets import dataset, landmark_extraction, model_lstm, model_mlp, model_alternatives

all_assets = load_assets_from_modules([
    dataset, landmark_extraction,
    model_lstm, model_mlp, model_alternatives
])

lse_pipeline = define_asset_job(
    "lse_pipeline",
    selection=AssetSelection.groups("dataset", "landmarks", "lstm"),
)

mlp_pipeline = define_asset_job(
    "mlp_pipeline",
    selection=AssetSelection.groups("dataset", "landmarks", "mlp"),
)

comparison_pipeline = define_asset_job(
    "comparison_pipeline",
    selection=AssetSelection.groups("dataset", "landmarks", "gru", "bilstm"),
)

defs = Definitions(
    assets=all_assets,
    resources={
        "mlflow_resource": MLflowResource(
            tracking_uri=EnvVar("MLFLOW_TRACKING_URI"),
            experiment="lse_recognition",
            username=EnvVar("MLFLOW_TRACKING_USERNAME"),
            password=EnvVar("MLFLOW_TRACKING_PASSWORD"),
        )
    },
    jobs=[lse_pipeline, mlp_pipeline, comparison_pipeline],
)