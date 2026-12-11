"""Tests for the Streamlit-to-FastAPI HTTP helpers."""
from unittest.mock import Mock, patch

import pytest
import requests

from frontend.api import API_URL, REQUEST_TIMEOUT, get_api_data, post_api_data


@patch("frontend.api.requests.get")
def test_get_api_data_sends_http_get(mock_get):
    response = Mock()
    response.status_code = 200
    response.json.return_value = {"status": "healthy"}
    mock_get.return_value = response

    result = get_api_data("/health")

    assert result == {"status": "healthy"}
    mock_get.assert_called_once_with(
        f"{API_URL}/health",
        timeout=REQUEST_TIMEOUT,
    )


@patch("frontend.api.requests.post")
def test_post_api_data_sends_json_payload(mock_post):
    response = Mock()
    response.status_code = 200
    response.json.return_value = {"late_probability_pct": 38.6}
    mock_post.return_value = response
    payload = {"Order Region": "Central America"}

    result = post_api_data("/regional-risk/predict", payload)

    assert result == {"late_probability_pct": 38.6}
    mock_post.assert_called_once_with(
        f"{API_URL}/regional-risk/predict",
        json=payload,
        timeout=REQUEST_TIMEOUT,
    )


@patch("frontend.api.requests.post")
def test_post_api_data_shows_backend_validation_error(mock_post):
    response = Mock()
    response.status_code = 422
    response.text = '{"detail":"Invalid feature"}'
    response.json.return_value = {"detail": "Invalid feature"}
    mock_post.return_value = response

    with pytest.raises(RuntimeError, match="HTTP 422: Invalid feature"):
        post_api_data("/regional-risk/predict", {})


@patch("frontend.api.requests.get", side_effect=requests.ConnectionError("offline"))
def test_get_api_data_explains_how_to_start_backend(mock_get):
    with pytest.raises(RuntimeError, match="Start the backend"):
        get_api_data("/health")
