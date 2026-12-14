"""Small HTTP payload helpers shared by the desktop client and replay tools."""

from __future__ import annotations

import uuid


def multipart(fields: dict[str, tuple[str | None, bytes, str]]) -> tuple[bytes, str]:
    """Encode multipart fields using a fresh boundary and explicit content types."""
    boundary = f"phase1-{uuid.uuid4().hex}"
    chunks = []
    for name, (filename, value, content_type) in fields.items():
        chunks.append(f"--{boundary}\r\n".encode())
        disposition = f'Content-Disposition: form-data; name="{name}"'
        if filename:
            disposition += f'; filename="{filename}"'
        chunks.append(f"{disposition}\r\nContent-Type: {content_type}\r\n\r\n".encode())
        chunks.append(value)
        chunks.append(b"\r\n")
    chunks.append(f"--{boundary}--\r\n".encode())
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"
