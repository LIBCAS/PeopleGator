import logging
from pathlib import Path
from uuid import UUID, uuid4

from requests.exceptions import RequestException

from people_gator.core.checkpoints import load_checkpoint, save_checkpoint
from people_gator.core.layout import PeopleGatorDocument, PeopleGatorFaceRegionLayout
from people_gator.engines import (
    EntityMatchingEngine, FaceDetectionYoloEngine, FaceEmbeddingEngine,
    LLMBatchFaceAssignmentEngine, LLMFaceAssignmentEngine,
    LLMTextEntityClusteringEngine, LLMTextEntityDetectionEngine,
)
from people_gator.core.services import DateTimeService, UuidService
from people_gator.core.connector import AuthenticationError
from people_gator.core.db import DatabaseApiService, FaceModelListResponse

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
            logger.info("Document %s: resumed processing from checkpoint at engine index %s", document.id, start)
            if import_from_app:
                logger.debug("Document %s: app import skipped when resuming from a checkpoint", document.id)

        logger.info("Processing document %s: %d pages, %d engines",
                    document.id, len(document.page_layouts), len(self.engines))
        if not document.page_layouts:
            logger.debug("Document %s has no pages", document.id)
        if (import_from_app or export_to_app) and self.db_api_service is None:
            logger.warning("Document %s: requested app operation skipped; DB_API is not configured", document.id)
        if import_from_app and self.db_api_service is not None and not resume_from_checkpoint:
            logger.info("Importing document %s from PeopleGatorApp", document.id)
            document = import_document(document, self.db_api_service)

        directory = self.config.get('PARSE_FOLDER', 'PROCESSING_CHECKPOINTS', fallback='').strip()
        run_dir = None
        if directory:
            timestamp = DateTimeService.get_datetime_now().strftime('%Y-%m-%d-%H-%M-%S')
            run_dir = Path(directory) / f'{timestamp}_{uuid4().hex}'
        for index, engine in enumerate(self.engines[start:], start=start):
            engine_name = type(engine).__name__
            logger.debug("Document %s: running engine %s", document.id, engine_name)
            try:
                document = engine.process_document(document)
            except Exception as exc:
                logger.error("Document %s: engine %s failed (%s); processing stopped",
                             document.id, engine_name, type(exc).__name__)
                raise
            if run_dir is not None:
                save_checkpoint(run_dir / f'{index + 1:04d}-{engine_name}', document, {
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


def import_document(document: PeopleGatorDocument, db_api_service: DatabaseApiService) -> PeopleGatorDocument:
    """Append app face annotations to pages; log failures and preserve other pages.

    Args:
        document: Document to process or transfer; updated in place.
        db_api_service: Optional authenticated PeopleGatorApp client.
    """
    if document.library is None:
        logger.error("Document %s: app import aborted; library is missing", document.id)
        return document

    if document.id is None:
        logger.error("App import aborted for library %s; document ID is missing", document.library)
        return document

    db_document = db_api_service.get_document_info(document.id, library=document.library)
    if not db_document:
        logger.error("Document %s: app import aborted; document lookup returned no usable record", document.id)
        return document

    imported_faces = skipped_faces = skipped_pages = 0
    for page_layout in document.page_layouts:
        logger.debug("Document %s page %s: importing app faces", document.id, page_layout.id)
        db_page = db_api_service.get_page_info(document.id, page_layout.id, library=document.library)
        if not db_page:
            logger.warning("Document %s page %s: app import skipped; page lookup returned no usable record",
                           document.id, page_layout.id)
            skipped_pages += 1
            continue

        db_faces = db_api_service.get_faces_for_page(db_page['source_id'])
        if db_faces is None:
            logger.warning("Document %s page %s: app import skipped; face retrieval failed",
                           document.id, page_layout.id)
            skipped_pages += 1
            continue

        for face_number, db_face in enumerate(db_faces['items'], start=1):
            db_entity = None
            if db_face["entity_id"] is not None:
                db_entity = db_api_service.get_entity_info(db_face["entity_id"])
                if not db_entity:
                    logger.warning("Document %s page %s: skipped app face #%d; linked entity could not be retrieved",
                                   document.id, page_layout.id, face_number)
                    skipped_faces += 1
                    continue

            try:
                face_region = PeopleGatorFaceRegionLayout.from_app_dict(db_face, db_entity, page_layout)
            except Exception as exc:
                logger.error("Document %s page %s: cannot reconstruct app face #%d (%s); import aborted",
                             document.id, page_layout.id, face_number, type(exc).__name__)
                raise
            page_layout.regions.append(face_region)
            imported_faces += 1
            logger.debug("Document %s page %s: imported face %s", document.id, page_layout.id, face_region.id)

    logger.info("Finished import operations for document %s: %d faces imported, %d faces skipped, %d pages skipped",
                document.id, imported_faces, skipped_faces, skipped_pages)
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
        logger.error("Document %s: app export aborted; library is missing", document.id)
        return

    if document.id is None:
        logger.error("App export aborted for library %s; document ID is missing", document.library)
        return

    if document.name is None:
        logger.error("Document %s: app export aborted; name is missing", document.id)
        return

    export_warnings = 0
    db_document = db_api_service.get_document_info(document.id, library=document.library)
    if not db_document:
        logger.info("Document %s: app lookup returned no usable record; attempting creation", document.id)
        db_document = db_api_service.create_document(document.id, document.name, library=document.library)
        if not db_document:
            logger.error("Document %s: app export aborted; document creation returned no usable record", document.id)
            return
    else:
        if drop_existing_annotations:
            logger.info('Dropping existing annotations for document %s in PeopleGator App', document.id)
            result = db_api_service.delete_document_annotations(document.id, library=document.library)
            if not result:
                export_warnings += 1
                logger.warning("Document %s: app annotation deletion failed; continuing export", document.id)

    try:
        face_models = db_api_service.get_face_models(response_model=FaceModelListResponse)
    except (RequestException, AuthenticationError, ValueError):
        face_models = None

    accepted_face_models = None
    if face_models is None:
        export_warnings += 1
        logger.warning("Could not retrieve face models for document %s. Exporting without embeddings.", document.id)
    else:
        accepted_face_models = {model.model_stub: model.embedding_dim for model in face_models.items}

    pages_completed = pages_with_issues = pages_skipped = 0
    for page_number, (page_image, page_layout) in enumerate(document.pages_iterator(), start=1):
        logger.debug("Document %s page %s: exporting app annotations and artifacts", document.id, page_layout.id)
        page_issues = False
        db_page = db_api_service.get_page_info(document.id, page_layout.id, library=document.library)
        if not db_page:
            logger.debug("Document %s page %s: lookup returned no usable record; attempting page creation",
                         document.id, page_layout.id)
            db_page = db_api_service.create_page(
                page_layout.id, document.id, library=document.library, page_number=page_number)
            if not db_page:
                logger.warning("Document %s page %s: page creation returned no usable record; skipping page",
                               document.id, page_layout.id)
                pages_skipped += 1
                continue
        else:
            logger.debug("Document %s page %s: found app page; exporting to its existing source",
                         document.id, page_layout.id)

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
                        logger.warning("Document %s page %s face %s: skipping export; could not resolve app entity %s",
                                       document.id, page_layout.id, face_region.id, face_entity_id)
                        page_issues = True
                        continue

            logger.debug("Document %s page %s face %s: creating app face", document.id, page_layout.id, face_region.id)
            db_face = db_api_service.create_face(
                face_region, db_page["source_id"], accepted_face_models=accepted_face_models)
            if not db_face:
                logger.warning("Document %s page %s face %s: app export failed; continuing page export",
                               document.id, page_layout.id, face_region.id)
                page_issues = True
            else:
                logger.debug("Document %s page %s face %s: app export confirmed",
                             document.id, page_layout.id, face_region.id)

        exported_mentions = skipped_mentions = failed_mentions = 0
        for mention_number, mention in enumerate(page_layout.text_entities, start=1):
            page_identity = mention.page_identity
            identity = page_identity.identity if page_identity is not None else None
            entity_id = identity.peoplegator_id if identity is not None else None
            if not isinstance(mention.name, str) or not mention.name.strip():
                logger.debug("Document %s page %s mention #%d: skipped; missing recorded name",
                             document.id, page_layout.id, mention_number)
                skipped_mentions += 1
                continue
            if entity_id is not None:
                if not isinstance(entity_id, str):
                    logger.debug("Document %s page %s mention #%d: skipped; entity identifier is not text",
                                 document.id, page_layout.id, mention_number)
                    skipped_mentions += 1
                    continue
                try:
                    UUID(entity_id)
                except ValueError:
                    logger.debug("Document %s page %s mention #%d: skipped; entity identifier is not a UUID",
                                 document.id, page_layout.id, mention_number)
                    skipped_mentions += 1
                    continue

            logger.debug("Document %s page %s mention #%d: creating app text mention",
                         document.id, page_layout.id, mention_number)
            try:
                db_mention = db_api_service.create_text_mention(
                    name=mention.name, context=mention.text or None,
                    entity_id=entity_id, source_id=db_page['source_id'])
            except Exception as exc:
                failed_mentions += 1
                logger.warning("Document %s page %s: text mention export failed (mention #%d, %s); continuing",
                               document.id, page_layout.id, mention_number, type(exc).__name__)
                continue
            if db_mention is None:
                failed_mentions += 1
                logger.warning("Document %s page %s: text mention export failed (mention #%d); continuing",
                               document.id, page_layout.id, mention_number)
            else:
                exported_mentions += 1
        if skipped_mentions or failed_mentions:
            page_issues = True
        if skipped_mentions:
            logger.warning('Page %s: skipped %d invalid text mentions', page_layout.id, skipped_mentions)
        if page_layout.text_entities:
            logger.info('Page %s: exported %d text mentions; %d failed; %d skipped',
                        page_layout.id, exported_mentions, failed_mentions, skipped_mentions)

        result = db_api_service.put_page_image(page_image, db_page['source_id'])
        if not result:
            logger.warning("Document %s page %s: image upload failed; attempting layout upload",
                           document.id, page_layout.id)
            page_issues = True
        else:
            logger.debug("Document %s page %s: image upload confirmed", document.id, page_layout.id)

        try:
            layout_dict = page_layout.to_app_dict()
        except Exception as exc:
            logger.error("Document %s page %s: app layout serialization failed (%s); export aborted",
                         document.id, page_layout.id, type(exc).__name__)
            raise
        result = db_api_service.put_page_layout(layout_dict, db_page['source_id'])
        if not result:
            logger.warning("Document %s page %s: layout upload failed; continuing document export",
                           document.id, page_layout.id)
            page_issues = True
        else:
            logger.debug("Document %s page %s: layout upload confirmed", document.id, page_layout.id)

        if page_issues:
            pages_with_issues += 1
        else:
            pages_completed += 1

    logger.info("Finished export operations for document %s: %d pages completed, %d with failed or skipped "
                "operations, %d pages skipped, %d document-level preparation failures",
                document.id, pages_completed, pages_with_issues, pages_skipped, export_warnings)
