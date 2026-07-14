"""Custom application exceptions.

Defining our own exception types (instead of raising generic Exception
or HTTPException everywhere) lets us distinguish *why* something failed,
and centralize how each failure type maps to an HTTP response.
"""


class UnsupportedFileTypeError(Exception):
    """Raised when an uploaded file's content type is not allowed."""


class FileTooLargeError(Exception):
    """Raised when an uploaded file exceeds the configured size limit."""


class EmptyFileError(Exception):
    """Raised when an uploaded file has zero bytes."""