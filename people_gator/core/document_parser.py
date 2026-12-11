import logging
from pathlib import Path
from time import perf_counter
from uuid import UUID, uuid4

from requests.exceptions import RequestException

from people_gator.core.checkpoints import load_checkpoint, save_checkpoint
from people_gator.core.layout import PeopleGatorDocument, PeopleGatorFaceRegionLayout
from people_gator.engines import (
    EntityMatchingEngine, FaceDetectionYoloEngine, FaceEmbeddingEngine,
    LLMBatchFaceAssignmentEngine, LLMFaceAssignmentEngine,
    LLMTextEntityClusteringEngine, LLMTextEntityDetectionEngine,
)
from people_gator.engines.text_entity_detection import TextEntityDetectionError
from people_gator.core.services import DateTimeService, UuidService
from people_gator.core.connector import AuthenticationError
from people_gator.core.db import AppPersonResponse, DatabaseApiService, FaceModelListResponse

logger = logging.getLogger(__name__)


class DocumentParser:
    """Configured engines in execution order and an optional app connection."""

    def __init__(self, config, device, config_path):
        """Initialize DocumentParser from the supplied settings and data.

        Args:
            config: INI configuration or engine section for this component.
            device: Processing device (torch device or cpu/gpu selection).
            config_path: Base directory for relative engine resource paths.
        """
        self.config = config
        self.device = device
        self.config_path = config_path

        self.db_api_service = None

        self.init_db_api_service()
        self.engines = load_engines(self.config, self.device, self.config_path, db_api_service=self.db_api_service)

    def init_db_api_service(self):
        """Initialize the app connection when a DB_API section exists."""
        if self.config.has_section("DB_API"):
            self.db_api_service = DatabaseApiService(self.config["DB_API"])

    def process_document(self, document: PeopleGatorDocument | None, import_from_app: bool = False, export_to_app: bool = False, drop_existing_annotations: bool = False, *, resume_from_checkpoint=None) -> PeopleGatorDocument:
        """Process the document with the configured engine and return it.

        Args:
            document: Document to process or transfer; updated in place.
            import_from_app: Whether to import app annotations first; defaults to False.
            export_to_app: Whether to export processing results; defaults to False.
            drop_existing_annotations: Whether to remove stored annotations before export; defaults to False.
            resume_from_checkpoint: Trusted stage directory or checkpoint.json. Loading a Pickle can execute code.

        Returns:
            The processed document (the same instance for the built-in engines).
        """
        start = 0
        if resume_from_checkpoint:
            document, metadata = load_checkpoint(resume_from_checkpoint)
            start = metadata['next_step']
            if metadata.get('unfinished') and (
                    not 0 <= start < len(self.engines)
                    or not isinstance(self.engines[start], LLMTextEntityDetectionEngine)):
                logger.warning("Unfinished text detection checkpoint: next_step=%d does not point to "
                               "a text detection engine in the current configuration", start)

        logger.info("Processing document %s: %d pages, %d engines",
                    document.id, len(document.page_layouts), len(self.engines))
        if not document.page_layouts:
            logger.debug("Document %s has no pages", document.id)
        if (import_from_app or export_to_app) and self.db_api_service is None:
            logger.warning("Document %s: requested app operation skipped; DB_API is not configured", document.id)
        if import_from_app and self.db_api_service is not None and not resume_from_checkpoint:
            logger.info("Importing document %s from PeopleGatorApp", document.id)
            document = import_document(document, self.db_api_service)
        if self.db_api_service is not None:
            refresh_linked_text_identities(document, self.db_api_service)

        directory = self.config.get('PARSE_FOLDER', 'PROCESSING_CHECKPOINTS', fallback='').strip()
        run_dir = None
        if directory:
            timestamp = DateTimeService.get_datetime_now().strftime('%Y-%m-%d-%H-%M-%S')
            run_dir = Path(directory) / f'{timestamp}_{uuid4().hex}'
        for index, engine in enumerate(self.engines[start:], start=start):
            engine_name = type(engine).__name__
            stage = run_dir / f'{index + 1:04d}-{engine_name}' if run_dir is not None else None
            logger.debug("Document %s: running engine %s", document.id, engine_name)
            engine_start = perf_counter()
            try:
                document = engine.process_document(document)
            except TextEntityDetectionError:
                if stage is not None:
                    save_checkpoint(stage, document, {
                        'document_id': document.id,
                        'engine': engine_name,
                        'last_completed': index - 1,
                        'next_step': index,
                        'unfinished': True,
                    })
                    logger.warning("Saved unfinished text detection checkpoint to %s", stage)
                raise
            elapsed_seconds = perf_counter() - engine_start
            logger.info("Document %s: engine %s completed in %.2f s", document.id, engine_name, elapsed_seconds)
            if stage is not None:
                save_checkpoint(stage, document, {
                    'document_id': document.id,
                    'engine': engine_name,
                    'last_completed': index,
                    'next_step': index + 1,
                })

        if export_to_app and self.db_api_service is not None:
            logger.info("Exporting document %s to PeopleGatorApp", document.id)
            export_document(document, self.db_api_service, drop_existing_annotations=drop_existing_annotations)

        logger.info("Completed processing document %s", document.id)
        return document


def engine_factory(config, config_path, device, db_api_service=None):
    """Create the selected engine, or return None for missing/unknown METHOD.

    Args:
        config: INI configuration or engine section for this component.
        config_path: Base directory for relative engine resource paths.
        device: Processing device (torch device or cpu/gpu selection).
        db_api_service: Optional authenticated PeopleGatorApp client.
    """
    method = config.get("METHOD", None)
    if method is None:
        logger.warning("No METHOD specified in config section.")
        return None

    engine = None

    if method == "FACE_DETECTION_YOLO":
        logger.info("Creating FaceDetectionYoloEngine engine")
        engine = FaceDetectionYoloEngine(config, device, config_path=config_path)

    elif method == "FACE_EMBEDDING":
        engine = FaceEmbeddingEngine(config, device, config_path=config_path)

    elif method == "LLM_FACE_ASSIGNMENT":
        logger.info("Creating FaceAssignmentEngine engine")
        engine = LLMFaceAssignmentEngine(config, device, config_path=config_path)

    elif method == "LLM_BATCH_FACE_ASSIGNMENT":
        logger.info("Creating LLMBatchFaceAssignmentEngine engine")
        engine = LLMBatchFaceAssignmentEngine(config, device, config_path=config_path)

    elif method == "TEXT_ENTITY_DETECTION":
        engine = LLMTextEntityDetectionEngine(config, device, config_path=config_path)

    elif method == "TEXT_ENTITY_CLUSTERING":
        engine = LLMTextEntityClusteringEngine(config, device, config_path=config_path)

    elif method == "ENTITY_MATCHING":
        logger.info("Creating EntityMatchingEngine engine")
        engine = EntityMatchingEngine(config, device, config_path=config_path, db_api_service=db_api_service)

    else:
        logger.warning('Unknown METHOD specified in config section: %s', method)

    return engine


def load_engines(config, device, config_path, db_api_service=None):
    """Return supported engines in configuration section order.

    Args:
        config: INI configuration or engine section for this component.
        device: Processing device (torch device or cpu/gpu selection).
        config_path: Base directory for relative engine resource paths.
        db_api_service: Optional authenticated PeopleGatorApp client.
    """
    engines = []
    for section_name in config.sections():
        if not section_name.startswith("ENGINE_"):
            continue

        logger.info('Loading engine for section: %s', section_name)
        engine = engine_factory(config[section_name], config_path=config_path, device=device, db_api_service=db_api_service)
        if engine is not None:
            engines.append(engine)
        else:
            logger.info('Engine for section %s could not be created.', section_name)

    return engines


def refresh_linked_text_identities(document: PeopleGatorDocument, db_api_service: DatabaseApiService):
    """Refresh existing linked text groups once per app person before processing or export.

    Args:
        document: Original document with loaded or previously processed text clusters.
        db_api_service: Authenticated app client used for person details.
    """
    groups = {}
    for cluster in document.text_entity_clusters:
        ids = {identity.peoplegator_id for identity in cluster.linked_member_identities()}
        if cluster.identity is not None and cluster.identity.peoplegator_id is not None:
            ids.add(cluster.identity.peoplegator_id)
        if not ids:
            continue
        if len(ids) != 1:
            logger.warning("Conflicting protected IDs; linked text identity refresh skipped")
            continue
        entity_id, = ids
        try:
            UUID(entity_id)
        except (ValueError, AttributeError, TypeError):
            logger.warning("Invalid app ID; linked text identity refresh skipped")
            continue
        groups.setdefault(entity_id, []).append(cluster)

    for entity_id, clusters in groups.items():
        try:
            person = AppPersonResponse.model_validate(db_api_service.get_person_info(entity_id))
            if person.entity_id != entity_id:
                raise ValueError("Person detail returned a different app ID")
        except Exception as exc:
            logger.warning("Linked text identity refresh failed (%s); existing snapshots preserved",
                           type(exc).__name__)
            continue

        document.distribute_confirmed_text_identity(clusters, person.to_identity(None), person.authority_ids())


def import_document(document: PeopleGatorDocument, db_api_service: DatabaseApiService) -> PeopleGatorDocument:
    """Append app face annotations to pages; log failures and preserve other pages.

    Args:
        document: Document to process or transfer; updated in place.
        db_api_service: Optional authenticated PeopleGatorApp client.
    """
    if document.library is None:
        logger.error("Document %s: app import stopped; library is missing", document.id)
        return document

    if document.id is None:
        logger.error("Library %s: app import stopped; document ID is missing", document.library)
        return document

    db_document = db_api_service.get_document_info(document.id, library=document.library)
    if not db_document:
        logger.error("Document %s: app import stopped; document lookup returned no usable record", document.id)
        return document

    for page_layout in document.page_layouts:
        db_page = db_api_service.get_page_info(document.id, page_layout.id, library=document.library)
        if not db_page:
            logger.warning("Document %s page %s: app import skipped; page lookup returned no usable record",
                           document.id, page_layout.id)
            continue

        db_faces = db_api_service.get_faces_for_page(db_page['source_id'])
        if db_faces is None:
            logger.warning("Document %s page %s: app import skipped; face retrieval failed",
                           document.id, page_layout.id)
            continue

        for db_face in db_faces['items']:
            db_entity = None
            try:
                entity_id = db_face["entity_id"]
            except KeyError:
                logger.warning("App face import received a face record without an entity reference")
                raise
            if entity_id is not None:
                db_entity = db_api_service.get_entity_info(entity_id)
                if not db_entity:
                    logger.warning("Document %s page %s: app face import skipped; linked entity lookup returned no usable record",
                                   document.id, page_layout.id)
                    continue

            try:
                face_region = PeopleGatorFaceRegionLayout.from_app_dict(db_face, db_entity, page_layout)
            except (KeyError, TypeError, IndexError, ValueError, AttributeError) as exc:
                logger.warning("App face import received an unusable face or entity record (%s)", type(exc).__name__)
                raise
            page_layout.regions.append(face_region)
            logger.debug("Document %s page %s: imported face %s", document.id, page_layout.id, face_region.id)

    logger.info("Finished import operations for document %s", document.id)
    return document


def export_document(document: PeopleGatorDocument, db_api_service: DatabaseApiService, drop_existing_annotations: bool = False):
    """Export pages, faces, linked text occurrences and artifacts, logging failures.

    The app registry is read once before page export to determine accepted embeddings.
    Each face with a valid recorded UUID is looked up before export.
    Text occurrences require a usable recorded name and are exported unlinked
    when no entity UUID is resolved. Failures are isolated per mention. Re-export
    can append duplicate text rows because the app create contract has no external
    occurrence ID or OCR offsets.

    Args:
        document: Document to process or transfer; updated in place.
        db_api_service: Optional authenticated PeopleGatorApp client.
        drop_existing_annotations: Whether to remove stored faces before export;
            defaults to False. Existing text mentions are not deleted.
    """
    if document.library is None:
        logger.error("Document %s: app export stopped; library is missing", document.id)
        return

    if document.id is None:
        logger.error("Library %s: app export stopped; document ID is missing", document.library)
        return

    if document.name is None:
        logger.error("Document %s: app export stopped; document name is missing", document.id)
        return

    db_document = db_api_service.get_document_info(document.id, library=document.library, allow_missing=True)
    if not db_document:
        logger.info("Document %s: app lookup returned no usable record; attempting creation", document.id)
        db_document = db_api_service.create_document(document.id, document.name, library=document.library)
        if not db_document:
            logger.error("Document %s: app export stopped; document creation returned no usable record", document.id)
            return
    else:
        if drop_existing_annotations:
            logger.info('Dropping existing annotations for document %s in PeopleGator App', document.id)
            result = db_api_service.delete_document_annotations(document.id, library=document.library)
            if not result:
                logger.warning("Document %s: app annotation deletion failed; continuing export", document.id)

    try:
        face_models = db_api_service.get_face_models(response_model=FaceModelListResponse)
    except (RequestException, AuthenticationError, ValueError):
        face_models = None

    accepted_face_models = None
    if face_models is None:
        logger.warning("Could not retrieve face models for document %s. Exporting without embeddings.", document.id)
    else:
        accepted_face_models = {model.model_stub: model.embedding_dim for model in face_models.items}

    for page_number, (page_image, page_layout) in enumerate(document.pages_iterator(), start=1):
        db_page = db_api_service.get_page_info(
            document.id, page_layout.id, library=document.library, allow_missing=True)
        if not db_page:
            logger.debug("Document %s page %s: app lookup returned no usable record; attempting creation",
                         document.id, page_layout.id)
            db_page = db_api_service.create_page(
                page_layout.id, document.id, library=document.library, page_number=page_number)
            if not db_page:
                logger.warning("Document %s page %s: app creation returned no usable record; skipping page",
                               document.id, page_layout.id)
                continue
        else:
            logger.debug("Document %s page %s: using the existing app page for export", document.id, page_layout.id)

        for face_region in page_layout.faces:
            metadata = face_region.face_metadata
            page_identity = metadata.page_identity if metadata is not None else None
            identity = page_identity.identity if page_identity is not None else None
            face_entity_id = identity.peoplegator_id if identity is not None else None
            if isinstance(face_entity_id, str):
                try:
                    UUID(face_entity_id)
                except ValueError:
                    face_entity_id = None
                if face_entity_id is not None:
                    db_entity = db_api_service.get_entity_info(face_entity_id)
                    if db_entity is None:
                        db_entity = db_api_service.put_person_entity(face_entity_id, identity)
                    if db_entity is None:
                        logger.warning("Failed to resolve entity %s for document %s page %s face %s; skipping face export",
                                       face_entity_id, document.id, page_layout.id, face_region.id)
                        continue

            db_face = db_api_service.create_face(
                face_region, db_page["source_id"], accepted_face_models=accepted_face_models)
            if not db_face:
                logger.warning("Document %s page %s: failed to create app face %s; continuing export",
                               document.id, page_layout.id, face_region.id)
            else:
                logger.debug("Created face %s in PeopleGatorApp for document %s page %s",
                             face_region.id, document.id, page_layout.id)

        exported_mentions = skipped_mentions = failed_mentions = 0
        for mention in page_layout.text_entities:
            page_identity = mention.page_identity
            identity = page_identity.identity if page_identity is not None else None
            entity_id = identity.peoplegator_id if identity is not None else None
            if not isinstance(mention.name, str) or not mention.name.strip():
                skipped_mentions += 1
                logger.debug("Document %s page %s: text mention #%d skipped; recorded name is missing",
                             document.id, page_layout.id, exported_mentions + failed_mentions + skipped_mentions)
                continue
            if entity_id is not None:
                if not isinstance(entity_id, str):
                    skipped_mentions += 1
                    logger.debug("Document %s page %s: text mention #%d skipped; entity ID is not text",
                                 document.id, page_layout.id, exported_mentions + failed_mentions + skipped_mentions)
                    continue
                try:
                    UUID(entity_id)
                except ValueError:
                    skipped_mentions += 1
                    logger.debug("Document %s page %s: text mention #%d skipped; entity ID is not a UUID",
                                 document.id, page_layout.id, exported_mentions + failed_mentions + skipped_mentions)
                    continue

            try:
                db_mention = db_api_service.create_text_mention(
                    name=mention.name, context=mention.context or None,
                    entity_id=entity_id, source_id=db_page['source_id'])
            except Exception as exc:
                failed_mentions += 1
                logger.warning("Document %s page %s: text mention #%d export failed (%s); continuing",
                               document.id, page_layout.id, exported_mentions + failed_mentions + skipped_mentions,
                               type(exc).__name__)
                continue
            if db_mention is None:
                failed_mentions += 1
                logger.warning("Document %s page %s: text mention #%d export failed; no valid create response; continuing",
                               document.id, page_layout.id, exported_mentions + failed_mentions + skipped_mentions)
            else:
                exported_mentions += 1
        if skipped_mentions:
            logger.warning('Page %s: skipped %d invalid text mentions', page_layout.id, skipped_mentions)
        if page_layout.text_entities:
            logger.info('Page %s: exported %d text mentions; %d failed; %d skipped',
                        page_layout.id, exported_mentions, failed_mentions, skipped_mentions)

        result = db_api_service.put_page_image(page_image, db_page['source_id'])
        if not result:
            logger.warning("Document %s page %s: app image upload failed; attempting layout upload",
                           document.id, page_layout.id)
        else:
            logger.debug('Uploaded page image for page %s in PeopleGator App', page_layout.id)

        result = db_api_service.put_page_layout(page_layout.to_app_dict(), db_page['source_id'])
        if not result:
            logger.warning("Document %s page %s: app layout upload failed; continuing export",
                           document.id, page_layout.id)
        else:
            logger.debug('Uploaded page layout for page %s in PeopleGator App', page_layout.id)

    logger.info("Finished export operations for document %s", document.id)
