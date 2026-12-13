from unittest.mock import patch, Mock
import requests
from rag.llm import generate_answer


def test_generation():
    response = Mock()
    response.json.return_value = {'response': 'Review safety stock.'}
    with patch('rag.llm.requests.post', return_value=response) as post:
        assert generate_answer('Stockout?', [{'excerpt': 'Review safety stock.'}]) == 'Review safety stock.'
        assert 'Review safety stock.' in post.call_args.kwargs['json']['prompt']


def test_fallback():
    with patch('rag.llm.requests.post', side_effect=requests.ConnectionError):
        assert generate_answer('Stockout?', [{'excerpt': 'Review safety stock.'}]) is None


def test_no_context():
    assert generate_answer('Stockout?', []) is None
