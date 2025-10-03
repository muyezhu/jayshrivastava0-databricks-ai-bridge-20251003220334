import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[2] / "integrations" / "langchain" / "src"),
)

from databricks_langchain.chat_models import ChatDatabricks
from mlflow.deployments import BaseDeploymentClient


class _DummyDeploymentClient(BaseDeploymentClient):
    def __init__(self) -> None:
        super().__init__(target_uri="databricks")

    def predict(self, deployment_name=None, inputs=None, endpoint=None):  # type: ignore[override]
        raise NotImplementedError

    def update_deployment(  # type: ignore[override]
        self, name, model_uri=None, flavor=None, config=None, endpoint=None
    ) -> None:
        raise NotImplementedError

    def get_deployment(self, name, endpoint=None):  # type: ignore[override]
        raise NotImplementedError

    def delete_deployment(self, name, config=None, endpoint=None) -> None:  # type: ignore[override]
        raise NotImplementedError

    def create_deployment(  # type: ignore[override]
        self, name, model_uri, flavor=None, config=None, endpoint=None
    ) -> None:
        raise NotImplementedError

    def list_deployments(self, endpoint=None):  # type: ignore[override]
        raise NotImplementedError


def test_chat_databricks_preserves_custom_client():
    custom_client = _DummyDeploymentClient()

    with patch("databricks_langchain.chat_models.get_deployment_client") as mock_get_client:
        model = ChatDatabricks(model="test-endpoint", client=custom_client)

    assert model.client is custom_client
    mock_get_client.assert_not_called()
