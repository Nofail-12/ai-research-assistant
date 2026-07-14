"""Custom application exceptions."""


class UnsupportedFileTypeError(Exception):
    """Raised when an uploaded file's content type is not allowed."""


class FileTooLargeError(Exception):
    """Raised when an uploaded file exceeds the configured size limit."""


class EmptyFileError(Exception):
    """Raised when an uploaded file has zero bytes."""


class DocumentNotFoundError(Exception):
    """Raised when a requested document ID does not exist on disk."""


class CorruptedPDFError(Exception):
    """Raised when a PDF file cannot be opened or parsed at all."""


class NoExtractableTextError(Exception):
    """Raised when a PDF has zero pages with any extractable text."""


class EmbeddingModelUnavailableError(Exception):
    """Raised when the embedding model dependency cannot be loaded."""


class VectorStoreUnavailableError(Exception):
    """Raised when a requested vector store backend cannot be created."""
