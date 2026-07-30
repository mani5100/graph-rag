class GraphRAGException(Exception):
    """Base exception for all Graph RAG errors"""
    pass


class DocumentLoadError(GraphRAGException):
    """Raised when a PDF fails to load"""
    pass


class ExtractionError(GraphRAGException):
    """Raised when LLM fails to extract triplets"""
    pass


class Neo4jWriteError(GraphRAGException):
    """Raised when writing to Neo4j fails"""
    pass


class CypherGenerationError(GraphRAGException):
    """Raised when LLM fails to generate a Cypher query"""
    pass


class QueryExecutionError(GraphRAGException):
    """Raised when a Cypher query fails to execute"""
    pass


class AnswerGenerationError(GraphRAGException):
    """Raised when LLM fails to generate an answer"""
    pass