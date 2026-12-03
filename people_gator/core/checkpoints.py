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
        document: Document returned by the completed engine.
        metadata: JSON-serializable dictionary supplied by the caller.
    """
    stage = Path(path)
    step = "create stage directory"
    try:
        stage.mkdir(mode=0o700, parents=True)
        step = "write document Pickle"
        with (stage / 'document.pkl').open('wb') as stream:
            pickle.dump(document, stream)
        step = "write checkpoint JSON"
        with (stage / 'checkpoint.json').open('w', encoding='utf-8') as stream:
            json.dump(metadata, stream, ensure_ascii=False, indent=2)
    except Exception as exc:
        logger.error("Checkpoint %s: failed to %s (%s)", stage.name, step, type(exc).__name__)
        raise
    logger.debug("Checkpoint %s: saved document Pickle and JSON metadata", stage.name)


def load_checkpoint(path):
    """Return the document and metadata. Load only trusted files: Pickle can execute code.

    Args:
        path: Stage directory or its checkpoint.json.
    """
    marker = Path(path)
    step = "locate checkpoint JSON"
    try:
        if marker.is_dir():
            marker = marker / 'checkpoint.json'
        step = "read checkpoint JSON"
        with marker.open(encoding='utf-8') as stream:
            metadata = json.load(stream)
        step = "restore document Pickle"
        with (marker.parent / 'document.pkl').open('rb') as stream:
            document = pickle.load(stream)
    except Exception as exc:
        logger.error("Checkpoint %s: failed to %s (%s)", marker.name, step, type(exc).__name__)
        raise
    return document, metadata
