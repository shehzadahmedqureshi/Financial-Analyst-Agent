from __future__ import annotations

import os
import pytest
from unittest.mock import patch, MagicMock

from app.embeddings import GroqEmbedder, get_embeddings_retriever
from app.config import settings


@pytest.fixture
def mock_groq_client():
    with patch('app.embeddings.groq.Groq') as mock:
        mock_instance = MagicMock()
        mock.return_value = mock_instance
        
        # Mock embeddings response
        mock_response = MagicMock()
        mock_response.data = [MagicMock()]
        mock_response.data[0].embedding = [0.1, 0.2, 0.3]  # Mock embedding
        mock_instance.embeddings.create.return_value = mock_response
        
        yield mock_instance


@pytest.fixture
def mock_chromadb():
    with patch('app.embeddings.chromadb.PersistentClient') as mock:
        mock_client = MagicMock()
        mock.return_value = mock_client
        
        # Mock collection
        mock_collection = MagicMock()
        mock_collection.count.return_value = 0
        mock_client.get_collection.side_effect = Exception("Collection not found")
        mock_client.create_collection.return_value = mock_collection
        
        yield mock_collection


def test_groq_embedder_initialization(mock_groq_client, mock_chromadb):
    """Test GroqEmbedder initializes correctly"""
    with patch.dict(os.environ, {'GROQ_API_KEY': 'test_key'}):
        embedder = GroqEmbedder()
        assert embedder.model == settings.groq_model
        assert embedder.client is not None


def test_embed_text(mock_groq_client, mock_chromadb):
    """Test text embedding generation"""
    with patch.dict(os.environ, {'GROQ_API_KEY': 'test_key'}):
        embedder = GroqEmbedder()
        embedding = embedder.embed_text("test query")
        assert embedding == [0.1, 0.2, 0.3]


def test_embeddings_retriever_without_key():
    """Test embeddings retriever returns None without API key"""
    with patch.dict(os.environ, {'GROQ_API_KEY': ''}):
        retriever = get_embeddings_retriever()
        assert retriever is None


def test_embeddings_retriever_with_key(mock_groq_client, mock_chromadb):
    """Test embeddings retriever returns instance with API key"""
    with patch.dict(os.environ, {'GROQ_API_KEY': 'test_key'}):
        retriever = get_embeddings_retriever()
        assert retriever is not None
        assert isinstance(retriever, GroqEmbedder)
