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
    """Raised when a PDF file cannot be opened/parsed at all."""


class NoExtractableTextError(Exception):
    """Raised when a PDF has zero pages with any extractable text.

    This typically means the PDF is a scanned image with no OCR text
    layer. We surface this clearly rather than silently returning
    empty results, since the caller needs to know OCR would be
    required — a feature we are not building in this milestone.
    """