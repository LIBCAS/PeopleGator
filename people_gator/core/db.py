import cv2
import logging

from http import HTTPStatus
from urllib.parse import urljoin
from uuid import UUID

from pydantic import BaseModel, Field, ValidationError
from requests.exceptions import InvalidJSONError, JSONDecodeError, RequestException

from people_gator.core.connector import AuthenticationError, Connector
from people_gator.core.layout import PeopleGatorFaceRegionLayout, PeopleGatorIdentity
from people_gator.core.utils import PYDANTIC_VALIDATION_TYPES


logger = logging.getLogger(__name__)


# Static PeopleGatorApp request and response fields. Never render unknown keys
# from server locations, even if they look like ordinary identifiers.
_APP_FIELDS = frozenset("""
    body path query file items limit query.text filter.source_id filter.library
    filter.document_id source_id document_id library page_id page_number name
    identifier bounding_box x y width height keypoints type confidence embeddings
    model_identifier model_stub embedding_dim vector entity_id entity_type
    entity_link_state description short_description aliases wikidata_id
    nlcr_authority_id source_entity_ids context mention_id detection_id
    page_size regions lines polygon
""".split())
_VALIDATION_TYPES = PYDANTIC_VALIDATION_TYPES | {
    # Codes emitted by Pydantic v1 request validation.
    "value_error.missing", "value_error.uuid", "type_error.integer",
    "type_error.str", "type_error.list", "type_error.dict",
}


def _validation_details(errors, fields=_APP_FIELDS):
    """Render a bounded set of known validation codes and field paths.

    Args:
        errors: Structured error items from the app or a Pydantic response model.
        fields: Known endpoint and schema field names eligible for logging.
    """
    if not isinstance(errors, list):
        return ""
    details = []
    for error in errors[:5]:
        if not isinstance(error, dict):
            continue
        error_type = error.get("type")
        location = error.get("loc")
        path = []
        if isinstance(location, (list, tuple)):
            for part in location:
                if type(part) is int or (type(part) is str and part in fields):
                    path.append(str(part))
                else:
                    path.append("<unknown>")
                    break
        detail = []
        if path and path != ["<unknown>"]:
            detail.append("field=" + ".".join(path))
        if type(error_type) is str and error_type in _VALIDATION_TYPES:
            detail.append("type=" + error_type)
        if detail:
            details.append(" ".join(detail))
    return "; ".join(details)


def _server_error_details(response):
    """Read optional structured validation details without risking the original failure.

    Args:
        response: Rejected HTTP response.
    """
    try:
        body = response.json()
        details = _validation_details(body.get("detail")) if isinstance(body, dict) else ""
    except Exception:
        details = ""
    return details or "no safe server error details available"


def _log_entity_id(value):
    """Report entity UUIDs without logging arbitrary text passed as an identifier.

    Args:
        value: Entity identifier supplied by a caller.
    """
    if value is None or isinstance(value, UUID):
        return value
    if isinstance(value, str):
        try:
            UUID(value)
        except ValueError:
            pass
        else:
            return value
    return "<invalid UUID>"


class FaceModelResponse(BaseModel):
    """Model identifier and vector dimension from the app registry."""

    model_stub: str = Field(strict=True, min_length=1, max_length=255, pattern=r"\S")
    embedding_dim: int = Field(strict=True, gt=0)


class FaceModelListResponse(BaseModel):
    """Response from the app's read-only face model endpoint."""

    items: list[FaceModelResponse]


class DatabaseApiService:
    """PeopleGatorApp client for documents, pages, faces, and person entities."""

    def __init__(self, config):
        """Initialize DatabaseApiService from the supplied settings and data.

        Args:
            config: INI configuration or engine section for this component.

        Raises:
            AuthenticationError: If the initial app login fails.
        """
        logger.debug("Initializing PeopleGatorApp connection")
        self.api_url = config.get("api_url")
        self.username = config.get("username")
        self.password = config.get("password")

        self.connector = Connector(username=self.username,
                                   password=self.password,
                                   login_route=f"{self.api_url}/token/login",
                                   refresh_route=f"{self.api_url}/token/refresh",
                                   scopes=["people-gator:browse",
                                           "people-gator:annotate",
                                           "people-gator:ingest",
                                           "people-gator:admin"])

    def _request(self, operation, send, url, expected, *, lookup=False, **kwargs):
        """Send a request and report its outcome using the endpoint's safe context.

        Args:
            operation: Safe operation label with method, route template and identifiers.
            send: Connector method that performs the request.
            url: Actual request URL, excluded from logging.
            expected: Tuple of successful HTTP status codes.
            lookup: Whether 404 represents an expected lookup miss.
            **kwargs: Arguments forwarded to the connector.
        """
        logger.debug("%s: sending request", operation)
        try:
            response = send(url, **kwargs)
        except AuthenticationError as exc:
            logger.error("%s: authentication failed (%s)", operation, type(exc).__name__)
            raise
        except JSONDecodeError as exc:
            logger.error("%s: invalid JSON in authentication response (%s)", operation, type(exc).__name__)
            raise
        except InvalidJSONError as exc:
            logger.error("%s: request JSON serialization failed (%s)",
                         operation, type(exc).__name__)
            raise
        except RequestException as exc:
            logger.error("%s: HTTP transport failed (%s)", operation, type(exc).__name__)
            raise
        except Exception as exc:
            logger.error("%s: could not send request (%s)", operation, type(exc).__name__)
            raise

        status = response.status_code
        if status in expected:
            logger.debug("%s: received HTTP %s", operation, status)
            return response
        if lookup and status == HTTPStatus.NOT_FOUND:
            logger.debug("%s: no matching record (HTTP %s)", operation, status)
        else:
            logger.warning("%s: HTTP %s rejected (expected %s); %s", operation, status,
                           " or ".join(str(int(code)) for code in expected), _server_error_details(response))
        return None

    @staticmethod
    def _decode_json(operation, response):
        """Decode success responses, preserving JSON error propagation.

        Args:
            operation: Safe endpoint context used in diagnostics.
            response: Successful HTTP response.
        """
        try:
            return response.json()
        except ValueError as exc:
            logger.error("%s: invalid JSON response (HTTP %s, %s)",
                         operation, response.status_code, type(exc).__name__)
            raise

    @staticmethod
    def _response_model(operation, response, result, response_model):
        """Apply the optional response model, retaining the existing failure result.

        Args:
            operation: Safe endpoint context used in diagnostics.
            response: HTTP response that supplied the result.
            result: Decoded response JSON.
            response_model: Optional model constructor.
        """
        if response_model:
            try:
                return response_model(**result)
            except ValidationError as exc:
                try:
                    fields = _APP_FIELDS
                    if isinstance(response_model, type) and issubclass(response_model, BaseModel):
                        fields = fields | response_model.model_fields.keys()
                    details = _validation_details(exc.errors(include_input=False, include_context=False,
                                                             include_url=False), fields)
                except Exception:
                    details = ""
                logger.error("%s: invalid response model (HTTP %s); %s", operation, response.status_code,
                             details or "no safe field details available")
                return None
            except Exception as exc:
                logger.error("%s: invalid response shape/model (HTTP %s, %s)",
                             operation, response.status_code, type(exc).__name__)
                return None
        return result

    def compose_url(self, *args):
        """Join normalized route components to the configured API URL.

        Args:
            *args: Route components, stripped of surrounding slashes.

        Returns:
            The absolute app API URL.
        """
        args = [str(arg).strip("/") for arg in args]
        route = "/".join(args)
        return urljoin(self.api_url, route)

    def search_entities(self, query, route="/api/v1/search-entities", response_model=None):
        """Search entities through the PeopleGatorApp API.

        Args:
            query: Person-name search text or a sequence of unique nonblank search terms.
            route: API route template; defaults to the operation's app endpoint.
            response_model: Optional Pydantic response class; None returns decoded JSON.

        Returns:
            Decoded JSON or the requested response model; None on an unsuccessful status or model-validation failure.

        Raises:
            ValueError: If an otherwise successful response contains invalid JSON.
        """
        operation = "Database operation search_entities: GET /api/v1/search-entities"
        url = self.compose_url(route)
        if not isinstance(query, str):
            if not isinstance(query, (list, tuple)) or any(not isinstance(q, str) for q in query):
                logger.error("%s: Search requires text or a sequence of text terms; request skipped", operation)
                raise ValueError("Search requires text or a sequence of text terms")
            query = list(dict.fromkeys(q.strip() for q in query if q.strip()))
            if not query:
                logger.error("%s: Search requires at least one nonblank term; request skipped", operation)
                raise ValueError("Search requires at least one nonblank term")
        params = {"query.text": query}
        response = self._request(operation, self.connector.get, url,
                                 (HTTPStatus.OK,), params=params)
        if response is None:
            return None

        result = self._decode_json(operation, response)
        return self._response_model(operation, response, result, response_model)

    def create_entity(self, name, route="/api/v1/entities", response_model=None, *,
                      aliases=None, description="", short_description=""):
        """Create entity through the PeopleGatorApp API.

        Args:
            name: Proposed person name, or None when unknown.
            route: API route template; defaults to the operation's app endpoint.
            response_model: Optional Pydantic response class; None returns decoded JSON.
            aliases: Optional source-grounded alternative names; duplicates are removed.
            description: Source-grounded long description; defaults to an empty string.
            short_description: Source-grounded brief description; defaults to an empty string.

        Returns:
            Decoded JSON or the requested response model; None on an unsuccessful status or model-validation failure.

        Raises:
            ValueError: If an otherwise successful response contains invalid JSON.
        """
        operation = "Database operation create_entity: POST /api/v1/entities"
        url = self.compose_url(route)
        payload = {
            'entity_type': 'person',
            'name': name,
            'description': description,
            'short_description': short_description,
            'aliases': list(dict.fromkeys(aliases or [])),
            'wikidata_id': '',
            'nlcr_authority_id': ''
        }

        response = self._request(operation, self.connector.post, url,
                                 (HTTPStatus.CREATED,), json=payload)
        if response is None:
            return None

        result = self._decode_json(operation, response)
        return self._response_model(operation, response, result, response_model)

    def create_document(self, document_id, document_name, library, route="/api/v1/documents", response_model=None):
        """Create document through the PeopleGatorApp API.

        Args:
            document_id: Document identifier within the library.
            document_name: Document display name.
            library: Library identifier used for app document lookup.
            route: API route template; defaults to the operation's app endpoint.
            response_model: Optional Pydantic response class; None returns decoded JSON.

        Returns:
            Decoded JSON or the requested response model; None on an unsuccessful status or model-validation failure.

        Raises:
            ValueError: If an otherwise successful response contains invalid JSON.
        """
        operation = f"Database operation create_document: POST /api/v1/documents library={library!r} document_id={document_id!r}"
        url = self.compose_url(route)
        payload = {
            "library": library,
            "document_id": str(document_id),
            "name": document_name,
        }

        response = self._request(operation, self.connector.post, url,
                                 (HTTPStatus.CREATED,), json=payload)
        if response is None:
            return None

        result = self._decode_json(operation, response)
        return self._response_model(operation, response, result, response_model)

    def create_page(self, page_id, document_id, library, route="/api/v1/pages", response_model=None,
                    *, page_number: int | None = None):
        """Create page through the PeopleGatorApp API.

        Args:
            page_id: Page identifier (app source ID for image/layout uploads).
            document_id: Document identifier within the library.
            library: Library identifier used for app document lookup.
            route: API route template; defaults to the operation's app endpoint.
            response_model: Optional Pydantic response class; None returns decoded JSON.
            page_number: One-based document position; None omits the field.

        Returns:
            Decoded JSON or the requested response model; None on an unsuccessful status or model-validation failure.

        Raises:
            ValueError: If an otherwise successful response contains invalid JSON.
        """
        operation = f"Database operation create_page: POST /api/v1/pages library={library!r} document_id={document_id!r} page_id={page_id!r}"
        url = self.compose_url(route)
        payload = {
            "library": library,
            "document_id": str(document_id),
            "page_id": str(page_id),
        }

        if page_number is not None:
            payload["page_number"] = page_number

        response = self._request(operation, self.connector.post, url,
                                 (HTTPStatus.CREATED,), json=payload)
        if response is None:
            return None

        result = self._decode_json(operation, response)
        return self._response_model(operation, response, result, response_model)

    def create_face(self, face_region: PeopleGatorFaceRegionLayout, source_id, route="/api/v1/faces",
                    response_model=None, *, accepted_face_models: dict[str, int] | None = None):
        """Create face through the PeopleGatorApp API.

        Args:
            face_region: Face region to export or assign.
            source_id: App source identifier for a page or document.
            route: API route template; defaults to the operation's app endpoint.
            response_model: Optional Pydantic response class; None returns decoded JSON.
            accepted_face_models: Registered model identifiers and vector dimensions.
                None means the registry is unavailable. An empty dict is a verified empty registry.

        Returns:
            Decoded JSON or the requested response model; None on an unsuccessful status or model-validation failure.

        Raises:
            ValueError: If an otherwise successful response contains invalid JSON.
        """
        operation = f"Database operation create_face: POST /api/v1/faces source_id={source_id!r} face={face_region.id!r}"
        url = self.compose_url(route)

        try:
            face_x_min, face_y_min, face_x_max, face_y_max = face_region.get_polygon_bounding_box()
            face_width = face_x_max - face_x_min
            face_height = face_y_max - face_y_min

            payload = {
                "source_id": source_id,

                "identifier": face_region.id,
                "bounding_box": {
                    "x": face_x_min,
                    "y": face_y_min,
                    "width": face_width,
                    "height": face_height,
                },
                "keypoints": [
                    {
                      "type": "left_eye",
                      "x": face_region.face_metadata.left_eye_position.x,
                      "y": face_region.face_metadata.left_eye_position.y
                    },
                    {
                      "type": "right_eye",
                      "x": face_region.face_metadata.right_eye_position.x,
                      "y": face_region.face_metadata.right_eye_position.y
                    },
                    {
                      "type": "nose",
                      "x": face_region.face_metadata.nose_position.x,
                      "y": face_region.face_metadata.nose_position.y
                    },
                    {
                      "type": "left_mouth_corner",
                      "x": face_region.face_metadata.left_mouth_corner_position.x,
                      "y": face_region.face_metadata.left_mouth_corner_position.y
                    },
                    {
                      "type": "right_mouth_corner",
                      "x": face_region.face_metadata.right_mouth_corner_position.x,
                      "y": face_region.face_metadata.right_mouth_corner_position.y
                    }
                  ],
                "confidence": 1,
            }

            if accepted_face_models is not None:
                embeddings = []
                emitted_models = set()
                for embedding in face_region.embeddings:
                    model_identifier = embedding.processing_info.model
                    dimension = accepted_face_models.get(model_identifier)
                    if dimension is None:
                        logger.warning("Face %s has an embedding from unsupported model %s",
                                       face_region.id, model_identifier)
                        continue
                    vector = embedding.embedding
                    if len(vector) != dimension:
                        logger.debug("%s: omitted embedding with %d components; registry expects %d",
                                     operation, len(vector), dimension)
                        continue
                    if not any(vector):
                        logger.warning("Face %s has an all-zero embedding for model %s", face_region.id, model_identifier)
                        continue
                    if model_identifier in emitted_models:
                        logger.warning("Face %s has a duplicate embedding for model %s", face_region.id, model_identifier)
                        continue
                    embeddings.append({"model_identifier": model_identifier, "vector": vector})
                    emitted_models.add(model_identifier)
                if embeddings:
                    payload["embeddings"] = embeddings

            if face_region.face_metadata.page_identity.identity.peoplegator_id is not None:
                payload["entity_id"] = face_region.face_metadata.page_identity.identity.peoplegator_id
                payload["entity_link_state"] = "automatic"
        except Exception as exc:
            logger.error("%s: could not prepare face payload (%s); request skipped", operation, type(exc).__name__)
            raise

        response = self._request(operation, self.connector.post, url,
                                 (HTTPStatus.CREATED,), json=payload)
        if response is None:
            return None

        result = self._decode_json(operation, response)
        return self._response_model(operation, response, result, response_model)

    def create_text_mention(self, name, entity_id, source_id, context=None, route="/api/v1/text-mentions", response_model=None):
        """Create one linked or unlinked OCR occurrence through the shared authenticated connector.

        Args:
            name: Original recorded OCR spelling.
            entity_id: Previously resolved app entity UUID string, or None for an unlinked mention.
            source_id: Registered app page source UUID string.
            context: Existing OCR context, or None when unavailable.
            route: API route; defaults to the single text-mention create endpoint.
            response_model: Optional Pydantic response class; None returns decoded JSON.

        Returns:
            Decoded create response or the requested model; None on unsuccessful
            status, malformed response fields or model-validation failure.

        Raises:
            ValueError: If an otherwise successful response contains invalid JSON.
            Exception: If the connector request fails; callers isolate each occurrence.
        """
        operation = f"Database operation create_text_mention: POST /api/v1/text-mentions source_id={source_id!r} entity_id={_log_entity_id(entity_id)!r}"
        payload = {
            'name': name, 'context': context, 'source_id': source_id,
        }
        if entity_id is not None:
            payload['entity_id'] = entity_id
            payload['entity_link_state'] = 'automatic'
        response = self._request(operation, self.connector.post, self.compose_url(route),
                                 (HTTPStatus.CREATED,), json=payload)
        if response is None:
            return None

        result = self._decode_json(operation, response)
        # A 201 error object/invalid shape is not a confirmed annotation create.
        try:
            field = 'mention_id'
            UUID(result[field])
            field = 'entity_id'
            returned_entity_id = result[field]
            if entity_id is not None or returned_entity_id is not None:
                UUID(returned_entity_id)
            field = 'source_id'
            UUID(result[field])
            field = 'name'
            if not isinstance(result[field], str) or not result[field].strip():
                raise ValueError('Missing recorded name')
            field = 'context'
            if result[field] is not None and not isinstance(result[field], str):
                raise ValueError('Invalid context')
        except (KeyError, TypeError, AttributeError, ValueError) as exc:
            logger.error('%s: invalid create response (HTTP %s, field=%s, %s)',
                         operation, response.status_code, field, type(exc).__name__)
            return None
        return self._response_model(operation, response, result, response_model)

    def put_page_image(self, page_image, page_id, route="/api/v1/pages/{page_id}/image", response_model=None):
        """Put page image through the PeopleGatorApp API.

        Args:
            page_image: Page image array in page-layout coordinates.
            page_id: Page identifier (app source ID for image/layout uploads).
            route: API route template; defaults to the operation's app endpoint.
            response_model: Optional Pydantic response class; None returns decoded JSON.

        Returns:
            Decoded JSON or the requested response model; None on an unsuccessful status or model-validation failure.

        Raises:
            ValueError: If an otherwise successful response contains invalid JSON.
        """
        operation = f"Database operation put_page_image: PUT /api/v1/pages/{{page_id}}/image page_id={page_id!r}"
        url = self.compose_url(route.format(page_id=page_id))

        try:
            encoded_image = cv2.imencode('.jpg', page_image)[1].tobytes()
        except Exception as exc:
            logger.error("%s: could not encode JPEG (%s); request skipped", operation, type(exc).__name__)
            raise

        files = {
            "file": (f"{page_id}.jpg", encoded_image, "image/jpeg")
        }

        response = self._request(operation, self.connector.put, url,
                                 (HTTPStatus.OK,), files=files)
        if response is None:
            return None

        result = self._decode_json(operation, response)
        return self._response_model(operation, response, result, response_model)

    def put_page_layout(self, page_layout_dict, page_id, route="/api/v1/pages/{page_id}/page-layout", response_model=None):
        """Put page layout through the PeopleGatorApp API.

        Args:
            page_layout_dict: App-compatible page-layout mapping.
            page_id: Page identifier (app source ID for image/layout uploads).
            route: API route template; defaults to the operation's app endpoint.
            response_model: Optional Pydantic response class; None returns decoded JSON.

        Returns:
            Decoded JSON or the requested response model; None on an unsuccessful status or model-validation failure.

        Raises:
            ValueError: If an otherwise successful response contains invalid JSON.
        """
        operation = f"Database operation put_page_layout: PUT /api/v1/pages/{{page_id}}/page-layout page_id={page_id!r}"
        url = self.compose_url(route.format(page_id=page_id))

        response = self._request(operation, self.connector.put, url,
                                 (HTTPStatus.OK,), json=page_layout_dict)
        if response is None:
            return None

        result = self._decode_json(operation, response)
        return self._response_model(operation, response, result, response_model)

    def get_document_info(self, document_id, library, route="/api/v1/documents/lookup", response_model=None):
        """Get document info through the PeopleGatorApp API.

        Args:
            document_id: Document identifier within the library.
            library: Library identifier used for app document lookup.
            route: API route template; defaults to the operation's app endpoint.
            response_model: Optional Pydantic response class; None returns decoded JSON.

        Returns:
            Decoded JSON or the requested response model; None on an unsuccessful status or model-validation failure.

        Raises:
            ValueError: If an otherwise successful response contains invalid JSON.
        """
        operation = f"Database operation get_document_info: GET /api/v1/documents/lookup library={library!r} document_id={document_id!r}"
        url = self.compose_url(route)
        params = {
            "library": library,
            "document_id": str(document_id),
        }

        response = self._request(operation, self.connector.get, url,
                                 (HTTPStatus.OK,), lookup=True, params=params)
        if response is None:
            return None

        result = self._decode_json(operation, response)
        return self._response_model(operation, response, result, response_model)

    def get_page_info(self, document_id, page_id, library, route="/api/v1/pages/lookup", response_model=None):
        """Get page info through the PeopleGatorApp API.

        Args:
            document_id: Document identifier within the library.
            page_id: Page identifier (app source ID for image/layout uploads).
            library: Library identifier used for app document lookup.
            route: API route template; defaults to the operation's app endpoint.
            response_model: Optional Pydantic response class; None returns decoded JSON.

        Returns:
            Decoded JSON or the requested response model; None on an unsuccessful status or model-validation failure.

        Raises:
            ValueError: If an otherwise successful response contains invalid JSON.
        """
        operation = f"Database operation get_page_info: GET /api/v1/pages/lookup library={library!r} document_id={document_id!r} page_id={page_id!r}"
        url = self.compose_url(route)
        params = {
            "library": library,
            "document_id": str(document_id),
            "page_id": str(page_id),
        }

        response = self._request(operation, self.connector.get, url,
                                 (HTTPStatus.OK,), lookup=True, params=params)
        if response is None:
            return None

        result = self._decode_json(operation, response)
        return self._response_model(operation, response, result, response_model)

    def get_face_models(self, route="/api/v1/face-models", response_model=None):
        """List registered face embedding models through the PeopleGatorApp API.

        Args:
            route: API route template; defaults to the operation's app endpoint.
            response_model: Optional Pydantic response class; None returns decoded JSON.

        Returns:
            Decoded JSON or the requested response model; None on an unsuccessful status or model-validation failure.

        Raises:
            ValueError: If an otherwise successful response contains invalid JSON.
        """
        operation = "Database operation get_face_models: GET /api/v1/face-models"
        url = self.compose_url(route)
        response = self._request(operation, self.connector.get, url,
                                 (HTTPStatus.OK,))
        if response is None:
            return None

        result = self._decode_json(operation, response)
        return self._response_model(operation, response, result, response_model)

    def get_faces_for_page(self, source_id, route="/api/v1/faces", response_model=None):
        """Get faces for page through the PeopleGatorApp API.

        Args:
            source_id: App source identifier for a page or document.
            route: API route template; defaults to the operation's app endpoint.
            response_model: Optional Pydantic response class; None returns decoded JSON.

        Returns:
            Decoded JSON or the requested response model; None on an unsuccessful status or model-validation failure.

        Raises:
            ValueError: If an otherwise successful response contains invalid JSON.
        """
        operation = f"Database operation get_faces_for_page: GET /api/v1/faces source_id={source_id!r}"
        url = self.compose_url(route)
        params = {
            "filter.source_id": str(source_id),
            "limit": 1_000_000,
        }

        response = self._request(operation, self.connector.get, url,
                                 (HTTPStatus.OK,), params=params)
        if response is None:
            return None

        result = self._decode_json(operation, response)
        return self._response_model(operation, response, result, response_model)

    def get_text_mentions_for_page(self, source_id, route="/api/v1/text-mentions", response_model=None):
        """Get text mentions for page through the PeopleGatorApp API.

        Args:
            source_id: App source identifier for a page or document.
            route: API route template; defaults to the operation's app endpoint.
            response_model: Optional Pydantic response class; None returns decoded JSON.

        Returns:
            Decoded JSON or the requested response model; None on an unsuccessful status or model-validation failure.

        Raises:
            ValueError: If an otherwise successful response contains invalid JSON.
        """
        operation = f"Database operation get_text_mentions_for_page: GET /api/v1/text-mentions source_id={source_id!r}"
        url = self.compose_url(route)
        params = {
            "filter.source_id": str(source_id),
            "limit": 1_000_000,
        }

        response = self._request(operation, self.connector.get, url,
                                 (HTTPStatus.OK,), params=params)
        if response is None:
            return None

        result = self._decode_json(operation, response)
        return self._response_model(operation, response, result, response_model)

    def get_entities_for_page(self, source_id, route="/api/v1/entities", response_model=None):
        """Get entities for page through the PeopleGatorApp API.

        Args:
            source_id: App source identifier for a page or document.
            route: API route template; defaults to the operation's app endpoint.
            response_model: Optional Pydantic response class; None returns decoded JSON.

        Returns:
            Decoded JSON or the requested response model; None on an unsuccessful status or model-validation failure.

        Raises:
            ValueError: If an otherwise successful response contains invalid JSON.
        """
        operation = f"Database operation get_entities_for_page: GET /api/v1/entities source_id={source_id!r}"
        url = self.compose_url(route)
        params = {
            "filter.source_id": str(source_id),
            "limit": 1_000_000,
        }

        response = self._request(operation, self.connector.get, url,
                                 (HTTPStatus.OK,), params=params)
        if response is None:
            return None

        result = self._decode_json(operation, response)
        return self._response_model(operation, response, result, response_model)

    def get_text_mentions_for_document(self, source_id, route="/api/v1/text-mentions", response_model=None):
        """Get text mentions for document through the PeopleGatorApp API.

        Args:
            source_id: App source identifier for a page or document.
            route: API route template; defaults to the operation's app endpoint.
            response_model: Optional Pydantic response class; None returns decoded JSON.

        Returns:
            Decoded JSON or the requested response model; None on an unsuccessful status or model-validation failure.

        Raises:
            ValueError: If an otherwise successful response contains invalid JSON.
        """
        operation = f"Database operation get_text_mentions_for_document: GET /api/v1/text-mentions source_id={source_id!r}"
        url = self.compose_url(route)
        params = {
            "filter.document_source_id": str(source_id),
            "limit": 1_000_000,
        }

        response = self._request(operation, self.connector.get, url,
                                 (HTTPStatus.OK,), params=params)
        if response is None:
            return None

        result = self._decode_json(operation, response)
        return self._response_model(operation, response, result, response_model)

    def get_faces_for_document(self, source_id, route="/api/v1/faces", response_model=None):
        """Get faces for document through the PeopleGatorApp API.

        Args:
            source_id: App source identifier for a page or document.
            route: API route template; defaults to the operation's app endpoint.
            response_model: Optional Pydantic response class; None returns decoded JSON.

        Returns:
            Decoded JSON or the requested response model; None on an unsuccessful status or model-validation failure.

        Raises:
            ValueError: If an otherwise successful response contains invalid JSON.
        """
        operation = f"Database operation get_faces_for_document: GET /api/v1/faces source_id={source_id!r}"
        url = self.compose_url(route)
        params = {
            "filter.document_source_id": str(source_id),
            "limit": 1_000_000,
        }

        response = self._request(operation, self.connector.get, url,
                                 (HTTPStatus.OK,), params=params)
        if response is None:
            return None

        result = self._decode_json(operation, response)
        return self._response_model(operation, response, result, response_model)

    def get_entities_for_document(self, source_id, route="/api/v1/entities", response_model=None):
        """Get entities for document through the PeopleGatorApp API.

        Args:
            source_id: App source identifier for a page or document.
            route: API route template; defaults to the operation's app endpoint.
            response_model: Optional Pydantic response class; None returns decoded JSON.

        Returns:
            Decoded JSON or the requested response model; None on an unsuccessful status or model-validation failure.

        Raises:
            ValueError: If an otherwise successful response contains invalid JSON.
        """
        operation = f"Database operation get_entities_for_document: GET /api/v1/entities source_id={source_id!r}"
        url = self.compose_url(route)
        params = {
            "filter.document_source_id": str(source_id),
            "limit": 1_000_000,
        }

        response = self._request(operation, self.connector.get, url,
                                 (HTTPStatus.OK,), params=params)
        if response is None:
            return None

        result = self._decode_json(operation, response)
        return self._response_model(operation, response, result, response_model)

    def put_person_entity(self, entity_id: str, identity: PeopleGatorIdentity):
        """Create or replace a person at a specified UUID through PeopleGatorApp.

        Args:
            entity_id: Recorded app identity UUID.
            identity: Source identity supplying the person's name and supported authority IDs.

        Returns:
            Decoded JSON on HTTP 201 or 200, or None on an unsuccessful status.

        Raises:
            ValueError: If an otherwise successful response contains invalid JSON.
        """
        operation = f"Database operation put_person_entity: PUT /api/v1/entities/{{entity_id}} entity_id={_log_entity_id(entity_id)!r}"
        url = self.compose_url("/api/v1/entities", entity_id)
        payload = {
            "entity_type": "person",
            "name": identity.name if identity.name is not None else "",
        }
        if identity.other_ids and identity.other_ids.get("wikidata"):
            payload["wikidata_id"] = identity.other_ids["wikidata"]

        response = self._request(operation, self.connector.put, url,
                                 (HTTPStatus.CREATED, HTTPStatus.OK), json=payload)
        if response is None:
            return None

        return self._decode_json(operation, response)

    def update_entity_descriptions(self, entity_id, *, description=None, short_description=None):
        """Patch the supplied description fields of an existing app entity.

        Args:
            entity_id: App person identifier.
            description: Updated long description, or None to omit the field.
            short_description: Updated short description, or None to omit the field.

        Returns:
            The updated entity, or None when the response does not confirm the update.

        Raises:
            ValueError: If an otherwise successful response contains invalid JSON.
        """
        operation = f"Database operation update_entity_descriptions: PATCH /api/v1/entities/{{entity_id}} entity_id={_log_entity_id(entity_id)!r}"
        url = self.compose_url("/api/v1/entities", entity_id)
        payload = {}
        if description is not None:
            payload["description"] = description
        if short_description is not None:
            payload["short_description"] = short_description

        response = self._request(operation, self.connector.patch, url,
                                 (HTTPStatus.OK,), json=payload)
        if response is None:
            return None

        result = self._decode_json(operation, response)

        if (not isinstance(result, dict) or result.get("entity_id") != entity_id
                or any(result.get(key) != value for key, value in payload.items())):
            logger.warning("%s: response did not confirm the requested entity update (HTTP %s)",
                           operation, response.status_code)
            return None
        return result

    def get_entity_info(self, entity_id, route="/api/v1/entities/{entity_id}", response_model=None):
        """Get entity info through the PeopleGatorApp API.

        Args:
            entity_id: App person identifier.
            route: API route template; defaults to the operation's app endpoint.
            response_model: Optional Pydantic response class; None returns decoded JSON.

        Returns:
            Decoded JSON or the requested response model; None on an unsuccessful status or model-validation failure.

        Raises:
            ValueError: If an otherwise successful response contains invalid JSON.
        """
        operation = f"Database operation get_entity_info: GET /api/v1/entities/{{entity_id}} entity_id={_log_entity_id(entity_id)!r}"
        url = self.compose_url(route.format(entity_id=entity_id))

        response = self._request(operation, self.connector.get, url,
                                 (HTTPStatus.OK,))
        if response is None:
            return None

        result = self._decode_json(operation, response)
        return self._response_model(operation, response, result, response_model)

    def get_document_pages(self, document_id, library, route="/api/v1/pages", response_model=None):
        """Get document pages through the PeopleGatorApp API.

        Args:
            document_id: Document identifier within the library.
            library: Library identifier used for app document lookup.
            route: API route template; defaults to the operation's app endpoint.
            response_model: Optional Pydantic response class; None returns decoded JSON.

        Returns:
            Decoded JSON or the requested response model; None on an unsuccessful status or model-validation failure.

        Raises:
            ValueError: If an otherwise successful response contains invalid JSON.
        """
        operation = f"Database operation get_document_pages: GET /api/v1/pages library={library!r} document_id={document_id!r}"
        url = self.compose_url(route)
        params = {
            "filter.library": library,
            "filter.document_id": str(document_id),
            "limit": 1_000_000,
        }

        response = self._request(operation, self.connector.get, url,
                                 (HTTPStatus.OK,), params=params)
        if response is None:
            return None

        result = self._decode_json(operation, response)
        return self._response_model(operation, response, result, response_model)

    def delete_face(self, detection_id, route="/api/v1/faces/{detection_id}", response_model=None):
        """Delete face through the PeopleGatorApp API.

        Args:
            detection_id: App face detection identifier.
            route: API route template; defaults to the operation's app endpoint.
            response_model: Compatibility argument; unused for deletion.

        Returns:
            True on success, False on failure.
        """
        operation = f"Database operation delete_face: DELETE /api/v1/faces/{{detection_id}} detection_id={detection_id!r}"
        url = self.compose_url(route.format(detection_id=detection_id))

        response = self._request(operation, self.connector.delete, url,
                                 (HTTPStatus.NO_CONTENT,))
        if response is None:
            return False

        return True

    def delete_document(self, source_id, route="/api/v1/documents/{source_id}", response_model=None):
        """Delete document through the PeopleGatorApp API.

        Args:
            source_id: App source identifier for a page or document.
            route: API route template; defaults to the operation's app endpoint.
            response_model: Compatibility argument; unused for deletion.

        Returns:
            True on success, False on failure.
        """
        operation = f"Database operation delete_document: DELETE /api/v1/documents/{{source_id}} source_id={source_id!r}"
        url = self.compose_url(route.format(source_id=source_id))

        response = self._request(operation, self.connector.delete, url,
                                 (HTTPStatus.NO_CONTENT,))
        if response is None:
            return False

        return True

    def delete_page(self, source_id, route="/api/v1/pages/{source_id}", response_model=None):
        """Delete page through the PeopleGatorApp API.

        Args:
            source_id: App source identifier for a page or document.
            route: API route template; defaults to the operation's app endpoint.
            response_model: Compatibility argument; unused for deletion.

        Returns:
            True on success, False on failure.
        """
        operation = f"Database operation delete_page: DELETE /api/v1/pages/{{source_id}} source_id={source_id!r}"
        url = self.compose_url(route.format(source_id=source_id))

        response = self._request(operation, self.connector.delete, url,
                                 (HTTPStatus.NO_CONTENT,))
        if response is None:
            return False

        return True

    def delete_document_annotations(self, document_id, library):
        """Delete document annotations through the PeopleGatorApp API.

        Args:
            document_id: Document identifier within the library.
            library: Library identifier used for app document lookup.

        Returns:
            True on success, False on failure.
        """
        db_document_pages = self.get_document_pages(document_id, library)
        if db_document_pages is None:
            logger.error('Failed to get pages for document_id %s in library %s. Cannot delete annotations.', document_id, library)
            return False

        faces_deleted = failures = 0
        for db_page in db_document_pages["items"]:
            page_id = db_page["page_id"]
            source_id = db_page["source_id"]

            db_faces = self.get_faces_for_page(source_id)
            if db_faces is None:
                logger.warning("Document %s page %s: skipping annotation deletion; app face retrieval failed",
                               document_id, page_id)
                failures += 1
                continue

            for db_face in db_faces["items"]:
                detection_id = db_face["detection_id"]
                if self.delete_face(detection_id):
                    faces_deleted += 1
                else:
                    failures += 1

        log = logger.warning if failures else logger.debug
        log("Document %s: annotation deletion traversed all pages; %d faces deleted, %d operations failed",
            document_id, faces_deleted, failures)
        return True

    def merge_entities(self, target_entity_id, other_entity_ids, description=None, short_description=None, route="/api/v1/entities/{target_entity_id}:merge-batch", response_model=None):
        """Merge entities through the PeopleGatorApp API.

        Args:
            target_entity_id: App entity that receives merged records.
            other_entity_ids: App entity identifiers to merge into the target.
            description: Optional long person or cluster description.
            short_description: Optional concise person description.
            route: API route template; defaults to the operation's app endpoint.
            response_model: Optional Pydantic response class; None returns decoded JSON.

        Returns:
            Decoded JSON or the requested response model; None on an unsuccessful status or model-validation failure.

        Raises:
            ValueError: If an otherwise successful response contains invalid JSON.
        """
        operation = f"Database operation merge_entities: POST /api/v1/entities/{{target_entity_id}}:merge-batch target_entity_id={_log_entity_id(target_entity_id)!r}"
        url = self.compose_url(route.format(target_entity_id=target_entity_id))

        payload = {
            "source_entity_ids": other_entity_ids,
            "description": description,
            "short_description": short_description
        }

        response = self._request(operation, self.connector.post, url,
                                 (HTTPStatus.OK,), json=payload)
        if response is None:
            return None

        result = self._decode_json(operation, response)
        return self._response_model(operation, response, result, response_model)
