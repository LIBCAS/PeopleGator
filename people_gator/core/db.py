import cv2
import logging

from http import HTTPStatus
from typing import Literal
from urllib.parse import urljoin
from uuid import UUID

from pydantic import BaseModel, Field, ValidationError

from people_gator.core.connector import Connector
from people_gator.core.layout import PeopleGatorFaceRegionLayout, PeopleGatorIdentity


logger = logging.getLogger(__name__)


class AppPersonResponse(BaseModel):
    """Confirmed fields shared by the app's GET, POST and PATCH person responses."""

    entity_id: str = Field(strict=True, pattern=r"\S")
    entity_type: Literal["person"]
    name: str = Field(strict=True, pattern=r"\S")
    aliases: list[str] | None = None
    description: str | None
    short_description: str | None
    wikidata_id: str | None
    nlcr_authority_id: str | None
    first_name: str | None
    middle_names: str | None
    surname: str | None
    birth_date: str | None
    death_date: str | None

    def authority_ids(self):
        """Return the confirmed authority fields, including explicit nulls."""
        return {"wikidata_id": self.wikidata_id, "nlcr_authority_id": self.nlcr_authority_id}

    def to_identity(self, other_ids):
        """Decode confirmed person fields into an identity.

        Args:
            other_ids: Authority dictionary to store on the identity.
        """
        return PeopleGatorIdentity(self.name, self.entity_id, other_ids,
                                   description=self.description, short_description=self.short_description,
                                   first_name=self.first_name, middle_names=self.middle_names, surname=self.surname,
                                   birth_date=self.birth_date, death_date=self.death_date)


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

    @staticmethod
    def _search_params(query, operation):
        """Prepare the search text parameters shared by entity and person search.

        Args:
            query: Search text or a sequence of unique nonblank search terms.
            operation: Service method name for diagnostics.
        """
        if not isinstance(query, str):
            if not isinstance(query, (list, tuple)) or any(not isinstance(q, str) for q in query):
                logger.debug("Database operation %s: request rejected locally; expected text or a sequence of text terms",
                             operation)
                raise ValueError("Search requires text or a sequence of text terms")
            query = list(dict.fromkeys(q.strip() for q in query if q.strip()))
            if not query:
                logger.debug("Database operation %s: request rejected locally; no nonblank search term", operation)
                raise ValueError("Search requires at least one nonblank term")
        return {"query.text": query}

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
        url = self.compose_url(route)
        params = self._search_params(query, "search_entities")
        response = self.connector.get(url, params=params)

        if response.status_code != HTTPStatus.OK:
            logger.warning("Database operation search_entities failed (HTTP %s); expected %d [GET "
                           "search-entities endpoint]; API response: %s",
                           response.status_code, HTTPStatus.OK, response.text)
            return None

        try:
            result = response.json()
        except ValueError:
            logger.error("Database operation search_entities: invalid JSON response (HTTP %s) [GET "
                         "search-entities endpoint]; API response: %s",
                         response.status_code, response.text)
            raise
        if response_model:
            try:
                result = response_model(**result)
            except Exception as e:
                logger.error("Database operation search_entities: invalid response model (%s, HTTP %s) [GET "
                             "search-entities endpoint]; validation error count: %s; API response: %s",
                             type(e).__name__, response.status_code,
                             e.error_count() if isinstance(e, ValidationError) else "unavailable", response.text)
                return None
        elif (not isinstance(result, dict) or not isinstance(result.get("items"), list)
              or any(not isinstance(item, dict) or not isinstance(item.get("entity_id"), str)
                     or not item["entity_id"].strip() for item in result["items"])):
            logger.warning("Database operation search_entities: unusable response list (HTTP %s)",
                           response.status_code)

        return result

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

        response = self.connector.post(url, json=payload)

        if response.status_code != HTTPStatus.CREATED:
            logger.warning("Database operation create_entity failed (HTTP %s); expected %d [POST entities endpoint]"
                           "; API response: %s",
                           response.status_code, HTTPStatus.CREATED, response.text)
            return None

        try:
            result = response.json()
        except ValueError:
            logger.error("Database operation create_entity: invalid JSON response (HTTP %s) [POST entities endpoint]"
                         "; API response: %s",
                         response.status_code, response.text)
            raise
        if response_model:
            try:
                result = response_model(**result)
            except Exception as e:
                logger.error("Database operation create_entity: invalid response model (%s, HTTP %s) [POST "
                             "entities endpoint]; validation error count: %s; API response: %s",
                             type(e).__name__, response.status_code,
                             e.error_count() if isinstance(e, ValidationError) else "unavailable", response.text)
                return None
        elif (not isinstance(result, dict)
              or any(not isinstance(result.get(field), str) for field in ("entity_id", "entity_type", "name"))
              or not result["entity_id"].strip()):
            logger.warning("Database operation create_entity: unusable response object (HTTP %s)",
                           response.status_code)

        return result

    def create_person(
        self, name: str, route="/api/v1/people", response_model=None, *,
        first_name: str | None = None, middle_names: str | None = None, surname: str | None = None,
        birth_date: str | None = None, death_date: str | None = None,
        description: str | None = None, short_description: str | None = None,
        aliases: list[str] | None = None, wikidata_id: str | None = None, nlcr_authority_id: str | None = None,
    ):
        """Create a person through the PeopleGatorApp people endpoint.

        Args:
            name: Full person name.
            route: API route override for the people endpoint.
            response_model: Optional Pydantic response class. None returns decoded JSON.
            first_name: Given name, or None when unknown.
            middle_names: Space-separated middle names, or None when unknown.
            surname: Family name, or None when unknown.
            birth_date: Birth date string sent unchanged, or None when unknown.
            death_date: Death date string sent unchanged, or None when unknown.
            description: Detailed person description, or None when unknown.
            short_description: Brief person description, or None when unknown.
            aliases: Alternative names. None sends an empty list.
            wikidata_id: Wikidata identifier, or None when unknown.
            nlcr_authority_id: National Library authority identifier, or None when unknown.

        Returns:
            Decoded JSON or the requested response model. Returns None on a status
            other than HTTP 201 or on response-model validation failure.

        Raises:
            ValueError: If an HTTP 201 response contains invalid JSON.
        """
        url = self.compose_url(route)
        payload = {
            "name": name,
            "first_name": first_name,
            "middle_names": middle_names,
            "surname": surname,
            "birth_date": birth_date,
            "death_date": death_date,
            "description": description,
            "short_description": short_description,
            "aliases": aliases if aliases is not None else [],
            "wikidata_id": wikidata_id,
            "nlcr_authority_id": nlcr_authority_id,
        }
        response = self.connector.post(url, json=payload)

        if response.status_code != HTTPStatus.CREATED:
            logger.warning("Database operation create_person failed (HTTP %s); expected %d [POST people endpoint]"
                           "; API response: %s",
                           response.status_code, HTTPStatus.CREATED, response.text)
            return None

        try:
            result = response.json()
        except ValueError:
            logger.error("Database operation create_person: invalid JSON response (HTTP %s) [POST people endpoint]"
                         "; API response: %s",
                         response.status_code, response.text)
            raise
        if response_model:
            try:
                result = response_model(**result)
            except Exception as e:
                logger.error("Database operation create_person: invalid response model (%s, HTTP %s) [POST "
                             "people endpoint]; validation error count: %s; API response: %s",
                             type(e).__name__, response.status_code,
                             e.error_count() if isinstance(e, ValidationError) else "unavailable", response.text)
                return None
        else:
            try:
                AppPersonResponse.model_validate(result)
            except ValidationError:
                logger.warning("Database operation create_person: unusable response object (HTTP %s)",
                               response.status_code)

        return result

    def search_people(self, query, response_model=None):
        """Search person records using the app's text query parameters.

        Args:
            query: Name or a sequence of search terms.
            response_model: Optional Pydantic response class. None returns decoded JSON.
        """
        params = self._search_params(query, "search_people")
        response = self.connector.get(self.compose_url("/api/v1/search-people"), params=params)
        result = self._decode_person_response(response, "search_people", response_model)
        if response.status_code == HTTPStatus.OK and response_model is None and (
            not isinstance(result, dict) or not isinstance(result.get("items"), list)
            or any(not isinstance(item, dict) or not isinstance(item.get("entity_id"), str)
                   or not item["entity_id"].strip() for item in result["items"])
        ):
            logger.warning("Database operation search_people: unusable response list (HTTP %s)", response.status_code)
        return result

    def get_person_info(self, entity_id, response_model=None):
        """Retrieve a complete person record by its app ID.

        Args:
            entity_id: App person identifier.
            response_model: Optional Pydantic response class. None returns decoded JSON.
        """
        response = self.connector.get(self.compose_url("/api/v1/people", entity_id))
        return self._decode_person_response(response, "get_person_info", response_model, raw_model=AppPersonResponse)

    def update_person(self, entity_id, **changes):
        """Patch a person and return the app's complete response.

        Args:
            entity_id: App person identifier.
            **changes: Supplied person PATCH fields. Omission preserves a value and None clears it.
        """
        response = self.connector.patch(self.compose_url("/api/v1/people", entity_id), json=changes)
        return self._decode_person_response(response, "update_person", None, raw_model=AppPersonResponse)

    @staticmethod
    def _decode_person_response(response, operation, response_model, *, raw_model=None):
        """Decode the HTTP 200 response of a person search, lookup or update.

        Args:
            response: Connector response.
            operation: Service method name for diagnostics.
            response_model: Optional Pydantic response class.
            raw_model: Expected person record model used to diagnose an unusable raw response.

        Returns:
            Decoded JSON or the requested model. None on status or model failure.

        Raises:
            ValueError: If a successful response contains invalid JSON.
        """
        if response.status_code != HTTPStatus.OK:
            logger.warning("Database operation %s failed (HTTP %s); expected %d",
                           operation, response.status_code, HTTPStatus.OK)
            return None
        try:
            result = response.json()
        except ValueError:
            logger.error("Database operation %s: invalid JSON response (HTTP %s)", operation, response.status_code)
            raise
        if response_model:
            try:
                result = response_model(**result)
            except Exception as exc:
                logger.error("Database operation %s: invalid response model (%s, HTTP %s)",
                             operation, type(exc).__name__, response.status_code)
                return None
        elif raw_model is not None:
            try:
                raw_model.model_validate(result)
            except ValidationError:
                logger.warning("Database operation %s: unusable response object (HTTP %s)",
                               operation, response.status_code)
        return result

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
        url = self.compose_url(route)
        payload = {
            "library": library,
            "document_id": str(document_id),
            "name": document_name,
        }

        response = self.connector.post(url, json=payload)

        if response.status_code != HTTPStatus.CREATED:
            logger.warning("Database operation create_document failed (HTTP %s); expected %d [POST documents "
                           "endpoint] for document %s in library %s; API response: %s",
                           response.status_code, HTTPStatus.CREATED, document_id, library, response.text)
            return None

        try:
            result = response.json()
        except ValueError:
            logger.error("Database operation create_document: invalid JSON response (HTTP %s) [POST documents "
                         "endpoint] for document %s in library %s; API response: %s",
                         response.status_code, document_id, library, response.text)
            raise
        if response_model:
            try:
                result = response_model(**result)
            except Exception as e:
                logger.error("Database operation create_document: invalid response model (%s, HTTP %s) [POST "
                             "documents endpoint] for document %s in library %s"
                             "; validation error count: %s; API response: %s",
                             type(e).__name__, response.status_code, document_id, library,
                             e.error_count() if isinstance(e, ValidationError) else "unavailable", response.text)
                return None
        elif (not isinstance(result, dict) or not isinstance(result.get("source_id"), str)
              or not result["source_id"].strip()):
            logger.warning("Database operation create_document: unusable response object (HTTP %s)",
                           response.status_code)

        return result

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
        url = self.compose_url(route)
        payload = {
            "library": library,
            "document_id": str(document_id),
            "page_id": str(page_id),
        }

        if page_number is not None:
            payload["page_number"] = page_number

        response = self.connector.post(url, json=payload)

        if response.status_code != HTTPStatus.CREATED:
            logger.warning("Database operation create_page failed (HTTP %s); expected %d [POST pages endpoint] "
                           "for page %s of document %s; API response: %s",
                           response.status_code, HTTPStatus.CREATED, page_id, document_id, response.text)
            return None

        try:
            result = response.json()
        except ValueError:
            logger.error("Database operation create_page: invalid JSON response (HTTP %s) [POST pages endpoint] "
                         "for page %s of document %s; API response: %s",
                         response.status_code, page_id, document_id, response.text)
            raise
        if response_model:
            try:
                result = response_model(**result)
            except Exception as e:
                logger.error("Database operation create_page: invalid response model (%s, HTTP %s) [POST pages "
                             "endpoint] for page %s of document %s; validation error count: %s; API response: %s",
                             type(e).__name__, response.status_code, page_id, document_id,
                             e.error_count() if isinstance(e, ValidationError) else "unavailable", response.text)
                return None
        elif (not isinstance(result, dict) or not isinstance(result.get("source_id"), str)
              or not result["source_id"].strip()):
            logger.warning("Database operation create_page: unusable response object (HTTP %s)",
                           response.status_code)

        return result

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
        url = self.compose_url(route)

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

        response = self.connector.post(url, json=payload)

        if response.status_code != HTTPStatus.CREATED:
            logger.warning("Database operation create_face failed (HTTP %s); expected %d [POST faces endpoint] "
                           "for face %s; API response: %s",
                           response.status_code, HTTPStatus.CREATED, face_region.id, response.text)
            return None

        try:
            result = response.json()
        except ValueError:
            logger.error("Database operation create_face: invalid JSON response (HTTP %s) [POST faces endpoint] "
                         "for face %s; API response: %s",
                         response.status_code, face_region.id, response.text)
            raise
        if response_model:
            try:
                result = response_model(**result)
            except Exception as e:
                logger.error("Database operation create_face: invalid response model (%s, HTTP %s) [POST faces "
                             "endpoint] for face %s; validation error count: %s; API response: %s",
                             type(e).__name__, response.status_code, face_region.id,
                             e.error_count() if isinstance(e, ValidationError) else "unavailable", response.text)
                return None
        elif (not isinstance(result, dict) or not isinstance(result.get("detection_id"), str)
              or not result["detection_id"].strip()):
            logger.warning("Database operation create_face: unusable response object (HTTP %s)",
                           response.status_code)

        return result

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
        payload = {
            'name': name, 'context': context, 'source_id': source_id,
        }
        if entity_id is not None:
            payload['entity_id'] = entity_id
            payload['entity_link_state'] = 'automatic'
        response = self.connector.post(self.compose_url(route), json=payload)
        if response.status_code != HTTPStatus.CREATED:
            logger.warning("Database operation create_text_mention failed (HTTP %s); expected %d [POST "
                           "text-mentions endpoint]; API response: %s",
                           response.status_code, HTTPStatus.CREATED, response.text)
            return None

        try:
            result = response.json()
        except ValueError:
            logger.error("Database operation create_text_mention: invalid JSON response (HTTP %s) [POST "
                         "text-mentions endpoint]; API response: %s",
                         response.status_code, response.text)
            raise
        # A 201 error object/invalid shape is not a confirmed annotation create.
        try:
            UUID(result['mention_id'])
            returned_entity_id = result['entity_id']
            if entity_id is not None or returned_entity_id is not None:
                UUID(returned_entity_id)
            UUID(result['source_id'])
            if not isinstance(result['name'], str) or not result['name'].strip():
                raise ValueError('Missing recorded name')
            if result['context'] is not None and not isinstance(result['context'], str):
                raise ValueError('Invalid context')
        except (KeyError, TypeError, AttributeError, ValueError) as exc:
            logger.error("Database operation create_text_mention: invalid create response (%s, HTTP %s) [POST "
                         "text-mentions endpoint]; API response: %s",
                         type(exc).__name__, response.status_code, response.text)
            return None
        if response_model:
            try:
                result = response_model(**result)
            except Exception as exc:
                logger.error("Database operation create_text_mention: invalid response model (%s, HTTP %s) [POST "
                             "text-mentions endpoint]; validation error count: %s; API response: %s",
                             type(exc).__name__, response.status_code,
                             exc.error_count() if isinstance(exc, ValidationError) else "unavailable", response.text)
                return None
        return result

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
        url = self.compose_url(route.format(page_id=page_id))

        encoded_image = cv2.imencode('.jpg', page_image)[1].tobytes()

        files = {
            "file": (f"{page_id}.jpg", encoded_image, "image/jpeg")
        }

        response = self.connector.put(url, files=files)

        if response.status_code != HTTPStatus.OK:
            logger.warning("Database operation put_page_image failed (HTTP %s); expected %d [PUT pages endpoint]"
                           "; API response: %s",
                           response.status_code, HTTPStatus.OK, response.text)
            return None

        try:
            result = response.json()
        except ValueError:
            logger.error("Database operation put_page_image: invalid JSON response (HTTP %s) [PUT pages endpoint]"
                         "; API response: %s",
                         response.status_code, response.text)
            raise
        if response_model:
            try:
                result = response_model(**result)
            except Exception as e:
                logger.error("Database operation put_page_image: invalid response model (%s, HTTP %s) [PUT pages "
                             "endpoint]; validation error count: %s; API response: %s",
                             type(e).__name__, response.status_code,
                             e.error_count() if isinstance(e, ValidationError) else "unavailable", response.text)
                return None
        elif (not isinstance(result, dict) or not isinstance(result.get("source_id"), str)
              or not result["source_id"].strip()):
            logger.warning("Database operation put_page_image: unusable response object (HTTP %s)",
                           response.status_code)

        return result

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
        url = self.compose_url(route.format(page_id=page_id))

        response = self.connector.put(url, json=page_layout_dict)

        if response.status_code != HTTPStatus.OK:
            logger.warning("Database operation put_page_layout failed (HTTP %s); expected %d [PUT pages endpoint]"
                           "; API response: %s",
                           response.status_code, HTTPStatus.OK, response.text)
            return None

        try:
            result = response.json()
        except ValueError:
            logger.error("Database operation put_page_layout: invalid JSON response (HTTP %s) [PUT pages endpoint]"
                         "; API response: %s",
                         response.status_code, response.text)
            raise
        if response_model:
            try:
                result = response_model(**result)
            except Exception as e:
                logger.error("Database operation put_page_layout: invalid response model (%s, HTTP %s) [PUT "
                             "pages endpoint]; validation error count: %s; API response: %s",
                             type(e).__name__, response.status_code,
                             e.error_count() if isinstance(e, ValidationError) else "unavailable", response.text)
                return None
        elif (not isinstance(result, dict) or not isinstance(result.get("source_id"), str)
              or not result["source_id"].strip()):
            logger.warning("Database operation put_page_layout: unusable response object (HTTP %s)",
                           response.status_code)

        return result

    def get_document_info(self, document_id, library, route="/api/v1/documents/lookup", response_model=None,
                          *, allow_missing: bool = False):
        """Get document info through the PeopleGatorApp API.

        Args:
            document_id: Document identifier within the library.
            library: Library identifier used for app document lookup.
            route: API route template; defaults to the operation's app endpoint.
            response_model: Optional Pydantic response class; None returns decoded JSON.
            allow_missing: Whether an HTTP 404 is expected and should return None without a warning.

        Returns:
            Decoded JSON or the requested response model; None on an unsuccessful status or model-validation failure.

        Raises:
            ValueError: If an otherwise successful response contains invalid JSON.
        """
        url = self.compose_url(route)
        params = {
            "library": library,
            "document_id": str(document_id),
        }

        response = self.connector.get(url, params=params)

        if allow_missing and response.status_code == HTTPStatus.NOT_FOUND:
            return None

        if response.status_code != HTTPStatus.OK:
            logger.warning("Database operation get_document_info lookup returned no usable record (HTTP %s; expected %d) "
                           "[GET documents endpoint] for document %s in library %s%s",
                           response.status_code, HTTPStatus.OK, document_id, library,
                           "" if response.status_code == HTTPStatus.NOT_FOUND else f"; API response: {response.text}")
            return None

        try:
            result = response.json()
        except ValueError:
            logger.error("Database operation get_document_info: invalid JSON response (HTTP %s) [GET documents "
                         "endpoint] for document %s in library %s; API response: %s",
                         response.status_code, document_id, library, response.text)
            raise
        if response_model:
            try:
                result = response_model(**result)
            except Exception as e:
                logger.error("Database operation get_document_info: invalid response model (%s, HTTP %s) [GET "
                             "documents endpoint] for document %s in library %s"
                             "; validation error count: %s; API response: %s",
                             type(e).__name__, response.status_code, document_id, library,
                             e.error_count() if isinstance(e, ValidationError) else "unavailable", response.text)
                return None
        elif (not isinstance(result, dict) or not isinstance(result.get("source_id"), str)
              or not result["source_id"].strip()):
            logger.warning("Database operation get_document_info: unusable response object (HTTP %s)",
                           response.status_code)

        return result

    def get_page_info(self, document_id, page_id, library, route="/api/v1/pages/lookup", response_model=None,
                      *, allow_missing: bool = False):
        """Get page info through the PeopleGatorApp API.

        Args:
            document_id: Document identifier within the library.
            page_id: Page identifier (app source ID for image/layout uploads).
            library: Library identifier used for app document lookup.
            route: API route template; defaults to the operation's app endpoint.
            response_model: Optional Pydantic response class; None returns decoded JSON.
            allow_missing: Whether an HTTP 404 is expected and should return None without a warning.

        Returns:
            Decoded JSON or the requested response model; None on an unsuccessful status or model-validation failure.

        Raises:
            ValueError: If an otherwise successful response contains invalid JSON.
        """
        url = self.compose_url(route)
        params = {
            "library": library,
            "document_id": str(document_id),
            "page_id": str(page_id),
        }

        response = self.connector.get(url, params=params)

        if allow_missing and response.status_code == HTTPStatus.NOT_FOUND:
            return None

        if response.status_code != HTTPStatus.OK:
            logger.warning("Database operation get_page_info lookup returned no usable record (HTTP %s; expected %d) "
                           "[GET pages endpoint] for page %s of document %s%s",
                           response.status_code, HTTPStatus.OK, page_id, document_id,
                           "" if response.status_code == HTTPStatus.NOT_FOUND else f"; API response: {response.text}")
            return None

        try:
            result = response.json()
        except ValueError:
            logger.error("Database operation get_page_info: invalid JSON response (HTTP %s) [GET pages endpoint] "
                         "for page %s of document %s; API response: %s",
                         response.status_code, page_id, document_id, response.text)
            raise
        if response_model:
            try:
                result = response_model(**result)
            except Exception as e:
                logger.error("Database operation get_page_info: invalid response model (%s, HTTP %s) [GET pages "
                             "endpoint] for page %s of document %s; validation error count: %s; API response: %s",
                             type(e).__name__, response.status_code, page_id, document_id,
                             e.error_count() if isinstance(e, ValidationError) else "unavailable", response.text)
                return None
        elif (not isinstance(result, dict) or not isinstance(result.get("source_id"), str)
              or not result["source_id"].strip()):
            logger.warning("Database operation get_page_info: unusable response object (HTTP %s)",
                           response.status_code)

        return result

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
        url = self.compose_url(route)
        response = self.connector.get(url)

        if response.status_code != HTTPStatus.OK:
            logger.warning("Database operation get_face_models failed (HTTP %s); expected %d [GET face-models "
                           "endpoint]; API response: %s",
                           response.status_code, HTTPStatus.OK, response.text)
            return None

        try:
            result = response.json()
        except ValueError:
            logger.error("Database operation get_face_models: invalid JSON response (HTTP %s) [GET face-models "
                         "endpoint]; API response: %s",
                         response.status_code, response.text)
            raise
        if response_model:
            try:
                result = response_model(**result)
            except Exception as e:
                logger.error("Database operation get_face_models: invalid response model (%s, HTTP %s) [GET "
                             "face-models endpoint]; validation error count: %s; API response: %s",
                             type(e).__name__, response.status_code,
                             e.error_count() if isinstance(e, ValidationError) else "unavailable", response.text)
                return None
        else:
            try:
                FaceModelListResponse.model_validate(result)
            except ValidationError:
                logger.warning("Database operation get_face_models: unusable response list (HTTP %s)",
                               response.status_code)

        return result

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
        url = self.compose_url(route)
        params = {
            "filter.source_id": str(source_id),
            "limit": 1_000_000,
        }

        response = self.connector.get(url, params=params)

        if response.status_code != HTTPStatus.OK:
            logger.warning("Database operation get_faces_for_page failed (HTTP %s); expected %d [GET faces endpoint]"
                           "; API response: %s",
                           response.status_code, HTTPStatus.OK, response.text)
            return None

        try:
            result = response.json()
        except ValueError:
            logger.error("Database operation get_faces_for_page: invalid JSON response (HTTP %s) [GET faces endpoint]"
                         "; API response: %s",
                         response.status_code, response.text)
            raise
        if response_model:
            try:
                result = response_model(**result)
            except Exception as e:
                logger.error("Database operation get_faces_for_page: invalid response model (%s, HTTP %s) [GET "
                             "faces endpoint]; validation error count: %s; API response: %s",
                             type(e).__name__, response.status_code,
                             e.error_count() if isinstance(e, ValidationError) else "unavailable", response.text)
                return None
        elif (not isinstance(result, dict) or not isinstance(result.get("items"), list)
              or any(not isinstance(item, dict) or not isinstance(item.get("detection_id"), str)
                     or not item["detection_id"].strip() for item in result["items"])):
            logger.warning("Database operation get_faces_for_page: unusable response list (HTTP %s)",
                           response.status_code)

        return result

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
        url = self.compose_url(route)
        params = {
            "filter.source_id": str(source_id),
            "limit": 1_000_000,
        }

        response = self.connector.get(url, params=params)

        if response.status_code != HTTPStatus.OK:
            logger.warning("Database operation get_text_mentions_for_page failed (HTTP %s); expected %d [GET "
                           "text-mentions endpoint]; API response: %s",
                           response.status_code, HTTPStatus.OK, response.text)
            return None

        try:
            result = response.json()
        except ValueError:
            logger.error("Database operation get_text_mentions_for_page: invalid JSON response (HTTP %s) [GET "
                         "text-mentions endpoint]; API response: %s",
                         response.status_code, response.text)
            raise
        if response_model:
            try:
                result = response_model(**result)
            except Exception as e:
                logger.error("Database operation get_text_mentions_for_page: invalid response model (%s, HTTP "
                             "%s) [GET text-mentions endpoint]; validation error count: %s; API response: %s",
                             type(e).__name__, response.status_code,
                             e.error_count() if isinstance(e, ValidationError) else "unavailable", response.text)
                return None
        elif (not isinstance(result, dict) or not isinstance(result.get("items"), list)
              or any(not isinstance(item, dict) or not isinstance(item.get("mention_id"), str)
                     or not item["mention_id"].strip() for item in result["items"])):
            logger.warning("Database operation get_text_mentions_for_page: unusable response list (HTTP %s)",
                           response.status_code)

        return result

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
        url = self.compose_url(route)
        params = {
            "filter.source_id": str(source_id),
            "limit": 1_000_000,
        }

        response = self.connector.get(url, params=params)

        if response.status_code != HTTPStatus.OK:
            logger.warning("Database operation get_entities_for_page failed (HTTP %s); expected %d [GET entities "
                           "endpoint]; API response: %s",
                           response.status_code, HTTPStatus.OK, response.text)
            return None

        try:
            result = response.json()
        except ValueError:
            logger.error("Database operation get_entities_for_page: invalid JSON response (HTTP %s) [GET "
                         "entities endpoint]; API response: %s",
                         response.status_code, response.text)
            raise
        if response_model:
            try:
                result = response_model(**result)
            except Exception as e:
                logger.error("Database operation get_entities_for_page: invalid response model (%s, HTTP %s) "
                             "[GET entities endpoint]; validation error count: %s; API response: %s",
                             type(e).__name__, response.status_code,
                             e.error_count() if isinstance(e, ValidationError) else "unavailable", response.text)
                return None
        elif (not isinstance(result, dict) or not isinstance(result.get("items"), list)
              or any(not isinstance(item, dict) or not isinstance(item.get("entity_id"), str)
                     or not item["entity_id"].strip() or not isinstance(item.get("name"), str)
                     or any(key not in item or not isinstance(item[key], (str, type(None)))
                            for key in ("description", "short_description")) for item in result["items"])):
            logger.warning("Database operation get_entities_for_page: unusable response list (HTTP %s)",
                           response.status_code)

        return result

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
        url = self.compose_url(route)
        params = {
            "filter.document_source_id": str(source_id),
            "limit": 1_000_000,
        }

        response = self.connector.get(url, params=params)

        if response.status_code != HTTPStatus.OK:
            logger.warning("Database operation get_text_mentions_for_document failed (HTTP %s); expected %d [GET "
                           "text-mentions endpoint]; API response: %s",
                           response.status_code, HTTPStatus.OK, response.text)
            return None

        try:
            result = response.json()
        except ValueError:
            logger.error("Database operation get_text_mentions_for_document: invalid JSON response (HTTP %s) "
                         "[GET text-mentions endpoint]; API response: %s",
                         response.status_code, response.text)
            raise
        if response_model:
            try:
                result = response_model(**result)
            except Exception as e:
                logger.error("Database operation get_text_mentions_for_document: invalid response model (%s, "
                             "HTTP %s) [GET text-mentions endpoint]; validation error count: %s; API response: %s",
                             type(e).__name__, response.status_code,
                             e.error_count() if isinstance(e, ValidationError) else "unavailable", response.text)
                return None
        elif (not isinstance(result, dict) or not isinstance(result.get("items"), list)
              or any(not isinstance(item, dict) or not isinstance(item.get("mention_id"), str)
                     or not item["mention_id"].strip() for item in result["items"])):
            logger.warning("Database operation get_text_mentions_for_document: unusable response list (HTTP %s)",
                           response.status_code)

        return result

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
        url = self.compose_url(route)
        params = {
            "filter.document_source_id": str(source_id),
            "limit": 1_000_000,
        }

        response = self.connector.get(url, params=params)

        if response.status_code != HTTPStatus.OK:
            logger.warning("Database operation get_faces_for_document failed (HTTP %s); expected %d [GET faces "
                           "endpoint]; API response: %s",
                           response.status_code, HTTPStatus.OK, response.text)
            return None

        try:
            result = response.json()
        except ValueError:
            logger.error("Database operation get_faces_for_document: invalid JSON response (HTTP %s) [GET faces "
                         "endpoint]; API response: %s",
                         response.status_code, response.text)
            raise
        if response_model:
            try:
                result = response_model(**result)
            except Exception as e:
                logger.error("Database operation get_faces_for_document: invalid response model (%s, HTTP %s) "
                             "[GET faces endpoint]; validation error count: %s; API response: %s",
                             type(e).__name__, response.status_code,
                             e.error_count() if isinstance(e, ValidationError) else "unavailable", response.text)
                return None
        elif (not isinstance(result, dict) or not isinstance(result.get("items"), list)
              or any(not isinstance(item, dict) or not isinstance(item.get("detection_id"), str)
                     or not item["detection_id"].strip() for item in result["items"])):
            logger.warning("Database operation get_faces_for_document: unusable response list (HTTP %s)",
                           response.status_code)

        return result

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
        url = self.compose_url(route)
        params = {
            "filter.document_source_id": str(source_id),
            "limit": 1_000_000,
        }

        response = self.connector.get(url, params=params)

        if response.status_code != HTTPStatus.OK:
            logger.warning("Database operation get_entities_for_document failed (HTTP %s); expected %d [GET "
                           "entities endpoint]; API response: %s",
                           response.status_code, HTTPStatus.OK, response.text)
            return None

        try:
            result = response.json()
        except ValueError:
            logger.error("Database operation get_entities_for_document: invalid JSON response (HTTP %s) [GET "
                         "entities endpoint]; API response: %s",
                         response.status_code, response.text)
            raise
        if response_model:
            try:
                result = response_model(**result)
            except Exception as e:
                logger.error("Database operation get_entities_for_document: invalid response model (%s, HTTP %s) "
                             "[GET entities endpoint]; validation error count: %s; API response: %s",
                             type(e).__name__, response.status_code,
                             e.error_count() if isinstance(e, ValidationError) else "unavailable", response.text)
                return None
        elif (not isinstance(result, dict) or not isinstance(result.get("items"), list)
              or any(not isinstance(item, dict) or not isinstance(item.get("entity_id"), str)
                     or not item["entity_id"].strip() for item in result["items"])):
            logger.warning("Database operation get_entities_for_document: unusable response list (HTTP %s)",
                           response.status_code)

        return result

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
        url = self.compose_url("/api/v1/entities", entity_id)
        payload = {
            "entity_type": "person",
            "name": identity.name if identity.name is not None else "",
        }
        if identity.other_ids:
            for key in ("wikidata_id", "nlcr_authority_id"):
                if identity.other_ids.get(key):
                    payload[key] = identity.other_ids[key]

        response = self.connector.put(url, json=payload)
        if response.status_code not in (HTTPStatus.CREATED, HTTPStatus.OK):
            logger.warning("Database operation put_person_entity failed (HTTP %s); expected %d or %d [PUT "
                           "/api/v1/entities/{entity_id}]; API response: %s",
                           response.status_code, HTTPStatus.CREATED, HTTPStatus.OK, response.text)
            return None

        try:
            result = response.json()
        except ValueError:
            logger.error("Database operation put_person_entity: invalid JSON response (HTTP %s) [PUT "
                         "/api/v1/entities/{entity_id}]; API response: %s",
                         response.status_code, response.text)
            raise
        if (not isinstance(result, dict) or not isinstance(result.get("entity_id"), str)
                or not result["entity_id"].strip() or result.get("entity_type") != "person"
                or not isinstance(result.get("name"), str)):
            logger.warning("Database operation put_person_entity: unusable response object (HTTP %s)",
                           response.status_code)
        return result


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
        url = self.compose_url("/api/v1/entities", entity_id)
        payload = {}
        if description is not None:
            payload["description"] = description
        if short_description is not None:
            payload["short_description"] = short_description

        response = self.connector.patch(url, json=payload)
        if response.status_code != HTTPStatus.OK:
            logger.warning("Database operation update_entity_descriptions failed (HTTP %s); expected %d [PATCH "
                           "/api/v1/entities/{entity_id}]; API response: %s",
                           response.status_code, HTTPStatus.OK, response.text)
            return None

        try:
            result = response.json()
        except ValueError:
            logger.error("Database operation update_entity_descriptions: invalid JSON response (HTTP %s) [PATCH "
                         "/api/v1/entities/{entity_id}]; API response: %s",
                         response.status_code, response.text)
            raise

        if (not isinstance(result, dict) or result.get("entity_id") != entity_id
                or any(result.get(key) != value for key, value in payload.items())):
            logger.warning("Database operation update_entity_descriptions: response did not confirm the requested update "
                           "(HTTP %s) [PATCH /api/v1/entities/{entity_id}]; API response: %s", response.status_code, response.text)
            return None
        if not isinstance(result.get("entity_type"), str) or not isinstance(result.get("name"), str):
            logger.warning("Database operation update_entity_descriptions: unusable response object (HTTP %s)",
                           response.status_code)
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
        url = self.compose_url(route.format(entity_id=entity_id))

        response = self.connector.get(url)

        if response.status_code != HTTPStatus.OK:
            logger.warning("Database operation get_entity_info failed (HTTP %s); expected %d [GET entities endpoint]"
                           "; API response: %s",
                           response.status_code, HTTPStatus.OK, response.text)
            return None

        try:
            result = response.json()
        except ValueError:
            logger.error("Database operation get_entity_info: invalid JSON response (HTTP %s) [GET entities endpoint]"
                         "; API response: %s",
                         response.status_code, response.text)
            raise
        if response_model:
            try:
                result = response_model(**result)
            except Exception as e:
                logger.error("Database operation get_entity_info: invalid response model (%s, HTTP %s) [GET "
                             "entities endpoint]; validation error count: %s; API response: %s",
                             type(e).__name__, response.status_code,
                             e.error_count() if isinstance(e, ValidationError) else "unavailable", response.text)
                return None
        elif (not isinstance(result, dict)
              or any(not isinstance(result.get(field), str) for field in ("entity_id", "entity_type", "name"))
              or not result["entity_id"].strip()):
            logger.warning("Database operation get_entity_info: unusable response object (HTTP %s)",
                           response.status_code)

        return result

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
        url = self.compose_url(route)
        params = {
            "filter.library": library,
            "filter.document_id": str(document_id),
            "limit": 1_000_000,
        }

        response = self.connector.get(url, params=params)

        if response.status_code != HTTPStatus.OK:
            logger.warning("Database operation get_document_pages failed (HTTP %s); expected %d [GET pages "
                           "endpoint] for document %s in library %s; API response: %s",
                           response.status_code, HTTPStatus.OK, document_id, library, response.text)
            return None

        try:
            result = response.json()
        except ValueError:
            logger.error("Database operation get_document_pages: invalid JSON response (HTTP %s) [GET pages "
                         "endpoint] for document %s in library %s; API response: %s",
                         response.status_code, document_id, library, response.text)
            raise
        if response_model:
            try:
                result = response_model(**result)
            except Exception as e:
                logger.error("Database operation get_document_pages: invalid response model (%s, HTTP %s) [GET "
                             "pages endpoint] for document %s in library %s"
                             "; validation error count: %s; API response: %s",
                             type(e).__name__, response.status_code, document_id, library,
                             e.error_count() if isinstance(e, ValidationError) else "unavailable", response.text)
                return None
        elif (not isinstance(result, dict) or not isinstance(result.get("items"), list)
              or any(not isinstance(item, dict)
                     or not all(isinstance(item.get(key), str) and item[key].strip()
                                for key in ("source_id", "page_id")) for item in result["items"])):
            logger.warning("Database operation get_document_pages: unusable response list (HTTP %s)",
                           response.status_code)

        return result

    def delete_face(self, detection_id, route="/api/v1/faces/{detection_id}", response_model=None):
        """Delete face through the PeopleGatorApp API.

        Args:
            detection_id: App face detection identifier.
            route: API route template; defaults to the operation's app endpoint.
            response_model: Compatibility argument; unused for deletion.

        Returns:
            True on success, False on failure.
        """
        url = self.compose_url(route.format(detection_id=detection_id))

        response = self.connector.delete(url)

        if response.status_code != HTTPStatus.NO_CONTENT:
            logger.warning("Database operation delete_face failed (HTTP %s); expected %d [DELETE faces endpoint]"
                           "; API response: %s",
                           response.status_code, HTTPStatus.NO_CONTENT, response.text)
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
        url = self.compose_url(route.format(source_id=source_id))

        response = self.connector.delete(url)

        if response.status_code != HTTPStatus.NO_CONTENT:
            logger.warning("Database operation delete_document failed (HTTP %s); expected %d [DELETE documents "
                           "endpoint]; API response: %s",
                           response.status_code, HTTPStatus.NO_CONTENT, response.text)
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
        url = self.compose_url(route.format(source_id=source_id))

        response = self.connector.delete(url)

        if response.status_code != HTTPStatus.NO_CONTENT:
            logger.warning("Database operation delete_page failed (HTTP %s); expected %d [DELETE pages endpoint]"
                           "; API response: %s",
                           response.status_code, HTTPStatus.NO_CONTENT, response.text)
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

        for db_page in db_document_pages["items"]:
            page_id = db_page["page_id"]
            source_id = db_page["source_id"]

            db_faces = self.get_faces_for_page(source_id)
            if db_faces is None:
                logger.error('Document %s page %s: skipping annotation deletion; app face retrieval failed', document_id, page_id)
                continue

            for db_face in db_faces["items"]:
                detection_id = db_face["detection_id"]
                self.delete_face(detection_id)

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
        url = self.compose_url(route.format(target_entity_id=target_entity_id))

        payload = {
            "source_entity_ids": other_entity_ids,
            "description": description,
            "short_description": short_description
        }

        response = self.connector.post(url, json=payload)

        if response.status_code != HTTPStatus.OK:
            logger.warning("Database operation merge_entities failed (HTTP %s); expected %d [POST entities endpoint]"
                           "; API response: %s",
                           response.status_code, HTTPStatus.OK, response.text)
            return None

        try:
            result = response.json()
        except ValueError:
            logger.error("Database operation merge_entities: invalid JSON response (HTTP %s) [POST entities endpoint]"
                         "; API response: %s",
                         response.status_code, response.text)
            raise
        if response_model:
            try:
                result = response_model(**result)
            except Exception as e:
                logger.error("Database operation merge_entities: invalid response model (%s, HTTP %s) [POST "
                             "entities endpoint]; validation error count: %s; API response: %s",
                             type(e).__name__, response.status_code,
                             e.error_count() if isinstance(e, ValidationError) else "unavailable", response.text)
                return None
        elif (not isinstance(result, dict) or not isinstance(result.get("target_entity_id"), str)
              or not isinstance(result.get("source_entity_ids"), list)
              or not isinstance(result.get("merged_entity"), dict)):
            logger.warning("Database operation merge_entities: unusable response object (HTTP %s)",
                           response.status_code)

        return result
