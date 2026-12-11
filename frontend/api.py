"""Small HTTP helpers for the Streamlit frontend."""
import requests


API_URL = "http://127.0.0.1:8000"
REQUEST_TIMEOUT = 120


def _request(method, path, data=None):
    url = f"{API_URL}{path}"

    try:
        if method == "GET":
            response = requests.get(url, timeout=REQUEST_TIMEOUT)
        else:
            response = requests.post(url, json=data, timeout=REQUEST_TIMEOUT)
    except requests.ConnectionError as error:
        raise RuntimeError(
            f"Cannot connect to FastAPI at {API_URL}. Start the backend with "
            "'python -m uvicorn backend.main:app --reload'."
        ) from error
    except requests.Timeout as error:
        raise RuntimeError(f"FastAPI request timed out: {path}") from error
    except requests.RequestException as error:
        raise RuntimeError(f"FastAPI request failed: {error}") from error

    if response.status_code >= 400:
        try:
            response_data = response.json()
        except ValueError:
            response_data = {}

        if isinstance(response_data, dict):
            detail = response_data.get("detail", response.text)
        else:
            detail = response.text
        raise RuntimeError(f"FastAPI returned HTTP {response.status_code}: {detail}")

    try:
        return response.json()
    except ValueError as error:
        raise RuntimeError("FastAPI returned an invalid JSON response.") from error


def get_api_data(path):
    return _request("GET", path)


def post_api_data(path, data):
    return _request("POST", path, data)
