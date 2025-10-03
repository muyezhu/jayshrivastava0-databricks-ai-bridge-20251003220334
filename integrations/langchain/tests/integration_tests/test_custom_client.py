"""Integration test example showing custom client usage with ChatDatabricks."""

import logging
from typing import Any, Dict, Optional
from unittest.mock import MagicMock

import pytest
from langchain_core.messages import HumanMessage, SystemMessage

from databricks_langchain import ChatDatabricks

logger = logging.getLogger(__name__)


class CustomDeploymentClient:
    """
    Example custom deployment client that could be used with ChatDatabricks.
    
    This client demonstrates how to implement a custom client that:
    - Implements the required predict() method
    - Can add custom logic like logging, caching, or custom authentication
    - Can route to different backends or add middleware
    """
    
    def __init__(self, base_url: Optional[str] = None, api_key: Optional[str] = None):
        """Initialize custom client with optional configuration."""
        self.base_url = base_url or "https://custom-endpoint.example.com"
        self.api_key = api_key
        self.call_count = 0
        logger.info(f"Initialized CustomDeploymentClient with base_url: {self.base_url}")
    
    def predict(self, endpoint: str, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """
        Custom predict method that matches the interface expected by ChatDatabricks.
        
        Args:
            endpoint: The model endpoint name
            inputs: The input data containing messages and other parameters
            
        Returns:
            Response in the format expected by ChatDatabricks
        """
        self.call_count += 1
        logger.info(f"Custom predict called (call #{self.call_count}) for endpoint: {endpoint}")
        logger.debug(f"Inputs: {inputs}")
        
        # Here you would implement your custom logic
        # For example: custom authentication, request transformation, caching, etc.
        
        # For testing, return a mock response
        # In a real implementation, you would make an actual API call here
        response = {
            "id": f"custom-{self.call_count}",
            "object": "chat.completion",
            "created": 1721875529,
            "model": endpoint,
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": f"Custom response from {endpoint} via custom client (call #{self.call_count})",
                    },
                    "finish_reason": "stop",
                    "logprobs": None,
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 15, "total_tokens": 25},
        }
        
        logger.info(f"Custom predict returning response with id: {response['id']}")
        return response
    
    def predict_stream(self, endpoint: str, inputs: Dict[str, Any]):
        """
        Custom stream predict method for streaming responses.
        
        This would yield chunks of the response for streaming use cases.
        """
        # Implementation for streaming would go here
        # For now, just yield mock chunks
        for i in range(3):
            yield {
                "id": f"custom-stream-{self.call_count}-{i}",
                "object": "chat.completion.chunk",
                "created": 1721877054,
                "model": endpoint,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant", "content": f"Chunk {i} "},
                        "finish_reason": None if i < 2 else "stop",
                        "logprobs": None,
                    }
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": i+1, "total_tokens": 10+i+1},
            }


@pytest.mark.integration
def test_chat_databricks_with_custom_client():
    """
    Integration test demonstrating how to use ChatDatabricks with a custom client.
    
    This test shows:
    1. How to create a custom client
    2. How to pass it to ChatDatabricks
    3. That the custom client is used for predictions
    """
    # Create a custom client
    custom_client = CustomDeploymentClient(
        base_url="https://my-custom-endpoint.com",
        api_key="my-secret-key"
    )
    
    # Create ChatDatabricks with the custom client
    llm = ChatDatabricks(
        model="my-custom-model",
        target_uri="databricks",  # Still required but won't be used for client creation
        client=custom_client,  # Pass the custom client
        temperature=0.7,
        max_tokens=100
    )
    
    # Verify the custom client is being used
    assert llm.client is custom_client
    assert llm.client.call_count == 0
    
    # Use the model with the custom client
    messages = [
        SystemMessage(content="You are a helpful assistant."),
        HumanMessage(content="What is the capital of France?")
    ]
    
    response = llm.invoke(messages)
    
    # Verify the custom client was called
    assert custom_client.call_count == 1
    assert "Custom response" in response.content
    assert "my-custom-model" in response.content
    
    # Test streaming with custom client
    stream_response = list(llm.stream(messages))
    assert len(stream_response) == 3
    assert custom_client.call_count == 1  # Stream uses predict_stream, not predict


@pytest.mark.integration
def test_custom_client_with_middleware():
    """
    Example showing a custom client that adds middleware functionality.
    
    This could be useful for:
    - Adding custom authentication
    - Request/response logging
    - Caching
    - Rate limiting
    - Request transformation
    """
    
    class MiddlewareClient:
        """Custom client that adds middleware functionality."""
        
        def __init__(self, wrapped_client):
            self.wrapped_client = wrapped_client
            self.request_log = []
            self.response_log = []
        
        def predict(self, endpoint: str, inputs: Dict[str, Any]) -> Dict[str, Any]:
            # Log request
            self.request_log.append({
                "endpoint": endpoint,
                "inputs": inputs,
                "timestamp": "2024-01-01T00:00:00Z"  # Would use real timestamp
            })
            
            # Transform request if needed
            transformed_inputs = self._transform_request(inputs)
            
            # Call wrapped client (or make actual API call)
            response = {
                "id": "middleware-response",
                "object": "chat.completion",
                "created": 1721875529,
                "model": endpoint,
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "Response via middleware",
                        },
                        "finish_reason": "stop",
                        "logprobs": None,
                    }
                ],
                "usage": {"prompt_tokens": 5, "completion_tokens": 10, "total_tokens": 15},
            }
            
            # Log response
            self.response_log.append({
                "response_id": response["id"],
                "timestamp": "2024-01-01T00:00:01Z"  # Would use real timestamp
            })
            
            # Transform response if needed
            return self._transform_response(response)
        
        def _transform_request(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
            """Transform request before sending."""
            # Add any custom transformation logic
            return inputs
        
        def _transform_response(self, response: Dict[str, Any]) -> Dict[str, Any]:
            """Transform response before returning."""
            # Add any custom transformation logic
            return response
    
    # Create middleware client
    base_client = MagicMock()
    middleware_client = MiddlewareClient(base_client)
    
    # Use with ChatDatabricks
    llm = ChatDatabricks(
        model="test-model",
        target_uri="databricks",
        client=middleware_client
    )
    
    # Make a request
    response = llm.invoke([HumanMessage(content="Test message")])
    
    # Verify middleware was used
    assert len(middleware_client.request_log) == 1
    assert len(middleware_client.response_log) == 1
    assert middleware_client.request_log[0]["endpoint"] == "test-model"
    assert "Response via middleware" in response.content


if __name__ == "__main__":
    # Run the tests
    test_chat_databricks_with_custom_client()
    test_custom_client_with_middleware()
    print("All integration tests passed!")