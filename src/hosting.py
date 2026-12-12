"""Explicit public-host boundary; local research behavior remains the default."""

import os


def public_readonly():
    return os.environ.get("PARTICLEAI_PUBLIC_READONLY") == "1"
