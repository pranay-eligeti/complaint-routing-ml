"""Text cleaning shared by training and serving.

It lives in its own module so that a saved model can always import it by this name.
"""

from __future__ import annotations

import re

REDACTION = re.compile(r"x{2,}")


def clean(text: str) -> str:
    """Lower case without the X runs the publisher put over personal details."""
    return REDACTION.sub(" ", text.lower())
