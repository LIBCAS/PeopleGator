"""Save engine results and load trusted local checkpoints."""

import json
import logging
from pathlib import Path
import pickle


logger = logging.getLogger(__name__)


def save_checkpoint(path, document, metadata):
    """Write the complete document followed by its JSON metadata.

    Args:
        path: New stage directory.
        document: Document at the completed or unfinished engine boundary.
        metadata: JSON-serializable dictionary supplied by the caller.
    """
    stage = Path(path)
    logger.debug("Saving checkpoint stage %s", stage.name)
    stage.mkdir(mode=0o700, parents=True)
    with (stage / 'document.pkl').open('wb') as stream:
        pickle.dump(document, stream)
    with (stage / 'checkpoint.json').open('w', encoding='utf-8') as stream:
        json.dump(metadata, stream, ensure_ascii=False, indent=2)
    logger.debug("Saved checkpoint stage %s", stage.name)


def load_checkpoint(path):
    """Return the document and metadata. Load only trusted files: Pickle can execute code.

    Args:
        path: Stage directory or its checkpoint.json.
    """
    marker = Path(path)
    if marker.is_dir():
        marker = marker / 'checkpoint.json'
    logger.debug("Reading metadata for checkpoint stage %s", marker.parent.name)
    with marker.open(encoding='utf-8') as stream:
        metadata = json.load(stream)
    logger.debug("Restoring document for checkpoint stage %s", marker.parent.name)
    with (marker.parent / 'document.pkl').open('rb') as stream:
        document = pickle.load(stream)
    return document, metadata
