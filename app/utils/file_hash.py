import hashlib


def generate_file_hash(file_bytes: bytes) -> str:
    """
    Generate stable SHA256 hash for uploaded file.
    Same file => same hash.
    Modified file => different hash.
    """
    return hashlib.sha256(file_bytes).hexdigest()

