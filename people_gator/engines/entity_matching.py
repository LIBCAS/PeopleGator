"""Conservative document-wide resolution of clustered text and named faces."""

from dataclasses import dataclass, field
import logging
import unicodedata
from typing import Literal

from pydantic import BaseModel, ConfigDict, ValidationError, field_validator, model_validator

from people_gator.engines import DocumentProcessingEngine, LLMBasedEngine
from people_gator.engines.llm import LLMRequestError, LLMResponseError
from people_gator.core.utils import assigned_caption, caption_mentions, usable_life_dates
from people_gator.text.chunking import is_valid_text
from people_gator.core.layout import PeopleGatorDocument, PeopleGatorIdentity


logger = logging.getLogger(__name__)


def _text(value):
    """Return usable source text without exposing it in diagnostics.

    Args:
        value: Optional name, description or context.
    """
    return value.strip() if is_valid_text(value) else ''


def _strings(values):
    """Deduplicate nonblank strings in source order using comparison copies.

    Args:
        values: Source strings; stored annotations are never rewritten.
    """
    result, seen = [], set()
    for value in values:
        value = _text(value)
        key = ' '.join(value.casefold().split())
        if value and key not in seen:
            seen.add(key)
            result.append(value)
    return result


def _name_keys(names):
    """Return exact normalized names for retrieval and caption reconciliation.

    Args:
        names: Proposed names and observed aliases.
    """
    return {' '.join(unicodedata.normalize('NFKC', n).casefold().split()) for n in _strings(names)}


class _MatchingValidationError(ValueError):
    """A locally authored reason safe to log without private response content."""


class EntityMatchingResult(BaseModel):
    """An explicit selection, justified creation or unresolved person decision."""

    action: Literal['select', 'create', 'unresolved']
    source_is_person: bool
    item_id: int | None
    name: str | None
    reason: str
    short_description: str
    description: str
    first_name: str | None
    middle_names: str | None
    surname: str | None
    birth_date: str | None
    death_date: str | None
    model_config = ConfigDict(extra='forbid', strict=True, revalidate_instances='always')

    @field_validator('reason')
    @classmethod
    def validate_reason(cls, value):
        """Require an explanation without logging private decision text.

        Args:
            value: Model explanation based only on supplied evidence.
        """
        if not _text(value):
            raise ValueError('A nonblank reason is required')
        return value

    @field_validator('short_description', 'description')
    @classmethod
    def validate_description(cls, value):
        """Normalize description whitespace and reject unusable nonblank text.

        Args:
            value: Consolidated description, or an empty string.
        """
        value = value.strip()
        if value and not is_valid_text(value):
            raise ValueError('Consolidated description contains invalid characters')
        return value

    @model_validator(mode='after')
    def validate_action(self):
        """Reject contradictory action fields, even without provider enforcement."""
        if self.action == 'unresolved':
            if self.item_id is not None or self.name is not None:
                raise ValueError('Unresolved decisions must not specify a candidate')
        elif not self.source_is_person or not _text(self.name):
            raise ValueError('Linking requires a named person source')
        elif self.action == 'select' and (self.item_id is None or self.item_id < 0):
            raise ValueError('Selection requires a nonnegative candidate index')
        elif self.action == 'create' and self.item_id is not None:
            raise ValueError('Creation cannot select an existing candidate')
        return self

    @model_validator(mode='after')
    def validate_creation_dates(self):
        """Require complete, chronologically consistent dates for person creation."""
        if self.action == 'create':
            dates = (self.birth_date, self.death_date)
            if usable_life_dates(*dates) != dates:
                raise ValueError('Person creation requires complete, chronologically consistent life dates')
        return self


@dataclass(eq=False)
class _LinkUnit:
    """Original references that have explicit or unique caption identity evidence."""

    order: int = 0
    clusters: list = field(default_factory=list)
    faces: list = field(default_factory=list)

    def identities(self):
        """Return distinct existing person objects, retaining their metadata."""
        values = [c.identity for c in self.clusters]
        values.extend(m.page_identity.identity for c in self.clusters for m in c.text_entities
                      if m.page_identity is not None)
        values.extend(f.face_metadata.page_identity.identity for _, f in self.faces)
        return list({id(i): i for i in values if i is not None}.values())


class EntityMatchingEngine(DocumentProcessingEngine, LLMBasedEngine):
    """Resolve document identities without treating retrieval as identity proof."""

    def __init__(self, config, device, config_path, db_api_service=None):
        """Initialize the existing engine key, external prompt and shared app client.

        Args:
            config: Engine INI section.
            device: Standard processing device; linking requires no GPU.
            config_path: Base directory for external JSON/Jinja prompt resources.
            db_api_service: Optional authenticated PeopleGatorApp client.
        """
        super().__init__(config, device, config_path)
        self.db_api_service = db_api_service
        self.llm_prompter.raise_on_failure = True

    @staticmethod
    def _names(unit, identities):
        """Select ordered matching names without constructing source/prompt evidence.

        Args:
            unit: Original cluster/face reference group.
            identities: Current distinct identities; never cached across propagation.
        """
        names = [c.name for c in unit.clusters]
        names.extend(i.name for i in identities)
        names.extend(n for c in unit.clusters for m in c.text_entities for n in (m.proposed_name, m.name))
        return _strings(names)

    def _evidence(self, unit, identities, pages, membership):
        """Construct matching-specific source payloads from original model references.

        Args:
            unit: Original cluster/face reference group.
            identities: Current identities, read before this unit is processed.
            pages: First source page/index keyed by original mention identity.
            membership: First owning text cluster keyed by original mention identity.
        """
        names = self._names(unit, identities)
        descriptions = _strings([d for c in unit.clusters for d in (c.short_description, c.description)] +
                                [m.description for c in unit.clusters for m in c.text_entities])
        sources = []
        for cluster in unit.clusters:
            for mention in cluster.text_entities:
                if id(mention) not in pages:
                    continue
                index, page = pages[id(mention)]
                record = mention.to_evidence_record(page, index, mention.resolve_sources(page, index),
                                                    'text', membership.get(id(mention)))
                sources.append(record)
        identity_evidence = []
        for identity in identities:
            attributes = {key: value for key, value in {
                'first_name': identity.first_name, 'middle_names': identity.middle_names,
                'surname': identity.surname, 'birth_date': identity.birth_date, 'death_date': identity.death_date,
            }.items() if value is not None}
            if attributes:
                identity_evidence.append({'name': identity.name, 'person_attributes': attributes})
        return {'name': names[0] if names else '', 'aliases': names[1:],
                'short_description': next((_text(c.short_description) for c in unit.clusters
                                           if _text(c.short_description)), ''),
                'description': next((_text(c.description) for c in unit.clusters if _text(c.description)),
                                    '\n'.join(_strings(m.description for c in unit.clusters for m in c.text_entities))),
                'descriptions': descriptions, 'sources': sources,
                'identities': identity_evidence,
                'captions': _strings(assigned_caption(f.source_region) for _, f in unit.faces)}

    def _units(self, document):
        """Gather clusters once, group shared objects and reconcile unique captions.

        Args:
            document: Original document whose clustering must remain unchanged.
        """
        clusters = list(dict.fromkeys(document.text_entity_clusters))
        try:
            document.validate_text_entity_clusters(clusters)
        except ValueError:
            raise ValueError('Entity matching requires nonempty, disjoint original cluster members') from None
        units = [_LinkUnit(order=i, clusters=[c]) for i, c in enumerate(clusters)]
        for page in document.page_layouts:
            for face in page.faces:
                metadata = face.face_metadata
                page_identity = metadata.page_identity if metadata is not None else None
                identity = page_identity.identity if page_identity is not None else None
                if identity is not None and _text(identity.name):
                    units.append(_LinkUnit(order=len(units), faces=[(page, face)]))
        # Object identity, never name equality, establishes explicit shared links.
        owners = {}
        for unit in list(units):
            matches = list(dict.fromkeys(owners[id(i)] for i in unit.identities() if id(i) in owners))
            for other in matches:
                unit.order = min(unit.order, other.order)
                unit.clusters = other.clusters + unit.clusters
                unit.faces = other.faces + unit.faces
                units.remove(other)
                for key, owner in list(owners.items()):
                    if owner is other:
                        owners[key] = unit
            for identity in unit.identities():
                owners[id(identity)] = unit
        # A named face may join one relevant caption cluster. Page co-occurrence
        # and non-caption/background entities never establish this relationship.
        membership = {id(m): u for u in units for c in u.clusters for m in c.text_entities}
        page_sources = {}
        for unit in list(units) if membership else ():
            if unit.clusters or not unit.faces:
                continue
            supported = set()
            for page, face in unit.faces:
                caption = assigned_caption(face.source_region)
                if id(page) not in page_sources:
                    index = next(i for i, p in enumerate(document.page_layouts) if p is page)
                    page_sources[id(page)] = page.resolve_text_entities(index)[1]
                name_keys = _name_keys([face.face_metadata.page_identity.identity.name])
                relevant = set()
                for mention, sources in caption_mentions(page, face.source_region, caption, page_sources[id(page)]):
                    target = membership.get(id(mention))
                    if target is not None and sources and name_keys & _name_keys(self._names(target, target.identities())):
                        relevant.add(target)
                if len(relevant) == 1:
                    supported.update(relevant)
            if len(supported) == 1:
                target = next(iter(supported))
                ids = {i.peoplegator_id for u in (unit, target) for i in u.identities()
                       if i.peoplegator_id is not None}
                if len(ids) <= 1:
                    target.faces.extend(unit.faces)
                    units.remove(unit)
        # Preserve source order even when several explicit reference groups join.
        cluster_order = {id(c): i for i, c in enumerate(clusters)}
        face_order = {id(f): (pi, ri) for pi, p in enumerate(document.page_layouts)
                      for ri, f in enumerate(p.regions)}
        for unit in units:
            unit.clusters.sort(key=lambda c: cluster_order[id(c)])
            unit.faces.sort(key=lambda pair: face_order[id(pair[1])])
        return sorted(units, key=lambda u: u.order)

    def process_document(self, document: PeopleGatorDocument):
        """Resolve stable source units and propagate only successful app operations.

        Args:
            document: Original document, updated in place and returned unchanged in identity.

        Recoverable read, model and create failures leave the unit unresolved and
        continue. Invalid document invariants and propagation errors still raise;
        uncertain writes remain blocked on retry.
        """
        if self.db_api_service is None:
            logger.warning('Database API service is not initialized. Skipping entity matching.')
            return document
        units = self._units(document)
        pages = document.text_entity_pages()
        membership = document.text_entity_membership()
        cache = {}
        known = []
        for unit in units:
            identities = unit.identities()
            resolved = [i.peoplegator_id for i in identities if i.peoplegator_id is not None]
            if resolved:
                source = self._evidence(unit, identities, pages, membership)
                known.extend((source, entity_id) for entity_id in resolved)
        logger.info('Entity matching: %d document identity units', len(units))
        linked = failed = skipped = 0
        for position, unit in enumerate(units):
            identities = unit.identities()
            protected = {i.peoplegator_id for i in identities if i.peoplegator_id is not None}
            if len(protected) > 1:
                logger.warning('Entity unit %d: conflicting protected IDs; unchanged', position)
                skipped += 1
                continue
            if protected and not all(_text(value) for value in protected):
                logger.warning('Entity unit %d: unusable protected ID; unchanged', position)
                skipped += 1
                continue
            if protected:
                self._apply(document, unit, next(iter(protected)))
                linked += 1
                continue
            source = self._evidence(unit, identities, pages, membership)
            name = source['name']
            if (not name or not any(c.isalpha() for c in name)
                    or name.casefold() in {'none', 'null', 'unknown', 'unnamed', 'unidentified', 'person'}):
                logger.debug('Entity unit %d: no usable person proposal', position)
                skipped += 1
                continue
            pending = document.entity_linking_journal
            targets = [*unit.clusters, *identities]
            receipts = [r for r in pending if any(a is b for a in targets for b in r['targets'])]
            names = _name_keys([name, *source['aliases']])
            if any(record['state'] == 'uncertain' and (record in receipts or
                   names & _name_keys([record['source']['name'], *record['source']['aliases']]))
                   for record in pending):
                logger.warning('Entity unit %d: uncertain prior create; manual reconciliation with app required before retry', position)
                skipped += 1
                continue
            completed = next((r for r in receipts if r['state'] == 'created'), None)
            if completed is not None:
                self._apply(document, unit, completed['entity_id'], completed['created_person'])
                known.append((source, completed['entity_id']))
                linked += 1
                continue
            operation = 'candidate retrieval'
            interactions = None
            created_person = None
            try:
                candidates = self._candidates(source, known, cache)
                logger.debug('Entity unit %d: %d candidate entities', position, len(candidates))
                operation = 'LLM decision'
                interactions = [] if unit.faces else None
                decision = self.match_entity(name, source, candidates, interactions=interactions)
                if decision.action == 'unresolved':
                    logger.debug('Entity unit %d: unresolved', position)
                    skipped += 1
                    continue
                if decision.action == 'select':
                    entity = candidates[decision.item_id]
                else:
                    created_person = PeopleGatorIdentity(
                        name, None, first_name=decision.first_name, middle_names=decision.middle_names,
                        surname=decision.surname, birth_date=decision.birth_date, death_date=decision.death_date)
                    record = {
                        'state': 'uncertain', 'targets': tuple(targets), 'source': source, 'entity_id': None,
                        'description': decision.description, 'short_description': decision.short_description,
                        'created_person': created_person,
                    }
                    pending.append(record)  # Journal before POST: its success may be unknowable.
                    operation = 'entity creation'
                    created = self.db_api_service.create_person(
                        name=name, aliases=source['aliases'], description=record['description'],
                        short_description=record['short_description'],
                        first_name=created_person.first_name, middle_names=created_person.middle_names,
                        surname=created_person.surname, birth_date=created_person.birth_date,
                        death_date=created_person.death_date)
                    if (not isinstance(created, dict) or not _text(created.get('entity_id'))
                            or created.get('entity_type', 'person') != 'person'
                            or created.get('name', name) != name):
                        raise _MatchingValidationError('invalid entity create response')
                    entity = dict(entity_type='person', entity_id=created['entity_id'], name=name,
                                  aliases=source['aliases'], description=decision.description,
                                  short_description=decision.short_description)
                    record.update(state='created', entity_id=entity['entity_id'])
                    logger.debug('Entity unit %d: created an entity', position)
            except Exception as exc:
                failed += 1
                # Only local validation reasons are safe; SDK/Pydantic messages
                # can contain names, prompts, credentials or raw response bodies.
                if isinstance(exc, _MatchingValidationError):
                    reason = str(exc)
                elif isinstance(exc, LLMResponseError):
                    reason = 'invalid/unusable LLM response after retries'
                elif isinstance(exc, LLMRequestError):
                    reason = 'LLM request exhausted without a usable response'
                elif isinstance(exc, ValidationError):
                    reason = 'invalid/unusable response schema'
                else:
                    reason = 'external request or response processing error'
                logger.error('Entity unit %d: %s failed (%s): %s; unchanged',
                             position, operation, type(exc).__name__, reason)
                if operation == 'entity creation':
                    logger.warning('Entity unit %d: uncertain create retained; manual reconciliation '
                                   'with app required before retry', position)
                continue
            finally:
                # Diagnostic storage is document state, outside request recovery.
                if interactions is not None:
                    for _, face in unit.faces:
                        metadata = face.face_metadata
                        metadata.record_interactions("ENTITY_MATCHING", interactions)
            # Propagation is outside the recoverable request boundary: broken
            # document state must still fail fast. Successful create receipts can
            # replay on retry without repeating the POST.
            self._apply(document, unit, entity['entity_id'], created_person)
            if decision.action == 'select':
                self._update_descriptions(position, entity, decision)
            cache[entity['entity_id']] = entity
            known.append((source, entity['entity_id']))
            linked += 1
        log_summary = logger.warning if failed or skipped else logger.info
        log_summary('Entity matching summary: %d processed; %d linked; %d failed; %d skipped',
                    len(units), linked, failed, skipped)
        return document

    def _update_descriptions(self, position, entity, decision):
        """Persist changed descriptions without undoing a successful link.

        Args:
            position: Document unit index used in safe diagnostics.
            entity: Selected candidate record shared with the existing run cache.
            decision: Validated matching result.
        """
        changes = {key: value for key, value in (
            ('short_description', decision.short_description), ('description', decision.description)
        ) if value and value != entity[key]}
        if not changes:
            return
        try:
            updated = self.db_api_service.update_entity_descriptions(entity['entity_id'], **changes)
        except Exception as exc:
            logger.warning('Entity unit %d: description update failed (%s); identity linked',
                           position, type(exc).__name__)
            return
        if updated is None:
            logger.warning('Entity unit %d: description update failed; identity linked', position)
            return
        entity.update(changes)

    def process_page(self, page_layout):
        """Retain face-only page callers through the document-wide implementation.

        Args:
            page_layout: Original PeopleGator page, returned after processing.
        """
        document = PeopleGatorDocument(page_layouts=[page_layout])
        if page_layout._entity_linking_journal is None:
            page_layout._entity_linking_journal = []
        document.entity_linking_journal = page_layout._entity_linking_journal
        self.process_document(document)
        return page_layout

    def _candidates(self, source, known, cache):
        """Retrieve and hydrate unique candidates; failures never become zero hits.

        Args:
            source: Source names, aliases and contextual facts.
            known: Earlier resolved/created source records and protected IDs.
            cache: Validated app records already read during this run.
        """
        queries = _strings([source['name'], *source['aliases'], *source['descriptions']])
        response = self.db_api_service.search_entities(query=queries)
        if not isinstance(response, dict) or not isinstance(response.get('items'), list):
            raise _MatchingValidationError('invalid candidate search response')
        ids = []
        for hit in response['items']:
            if not isinstance(hit, dict) or not _text(hit.get('entity_id')):
                raise _MatchingValidationError('invalid candidate search hit')
            ids.append(hit['entity_id'])
        names = _name_keys([source['name'], *source['aliases']])
        ids.extend(entity_id for previous, entity_id in known
                   if names & _name_keys([previous['name'], *previous['aliases']]))
        result = []
        for entity_id in dict.fromkeys(ids):
            if entity_id not in cache:
                detail = self.db_api_service.get_entity_info(entity_id)
                if (not isinstance(detail, dict) or detail.get('entity_id') != entity_id
                        or not _text(detail.get('name')) or not _text(detail.get('entity_type'))
                        or not isinstance(detail.get('aliases', []), (list, type(None)))
                        or any(not isinstance(a, str) for a in (detail.get('aliases') or []))
                        or any(detail.get(k) is not None and not isinstance(detail[k], str)
                               for k in ('description', 'short_description'))):
                    raise _MatchingValidationError('invalid candidate details response')
                cache[entity_id] = {k: detail.get(k) for k in
                                    ('entity_id', 'entity_type', 'name', 'aliases', 'description', 'short_description')}
            result.append(cache[entity_id])
        return result

    def match_entity(self, name, caption, db_entities, interactions=None):
        """Supply evidence to the LLM and validate decision structure and references.

        Args:
            name: Canonical source proposal.
            caption: Source evidence mapping, or caption string for legacy callers.
            db_entities: Hydrated app candidates in request-local order.
            interactions: Optional output list of rendered prompts and raw response attempts.

        Returns:
            A validated explicit decision; invalid decisions raise safely.
        """
        source = caption if isinstance(caption, dict) else {'captions': [caption] if caption else []}
        entities = [dict(entity, item_id=index) for index, entity in enumerate(db_entities)]
        source_has_description = (any(_text(source.get(key)) for key in ('short_description', 'description'))
                                  or any(_text(value) for value in (source.get('descriptions') or [])))

        # Bind evidence to this request's response validation so missing
        # descriptions use the shared prompter's schema retry path.
        class MatchingResponse(EntityMatchingResult):
            """Matching decision validated against the current request's evidence."""

            @model_validator(mode='after')
            def validate_description_evidence(self):
                """Require both descriptions when the linked records supply evidence."""
                if self.action == 'unresolved':
                    return self
                has_description = source_has_description
                if self.action == 'select' and self.item_id < len(entities):
                    candidate = entities[self.item_id]
                    has_description = has_description or any(
                        _text(candidate.get(key)) for key in ('short_description', 'description'))
                if has_description and not (self.short_description and self.description):
                    raise ValueError('Both consolidated descriptions are required when descriptive evidence exists')
                return self

        result = self.llm_prompter(data={'name': name, 'context': source, 'entities': entities},
                                   response_model=MatchingResponse, interactions=interactions)
        try:
            result = MatchingResponse.model_validate(result)
        except ValidationError:
            raise _MatchingValidationError(
                f'invalid/unusable LLM decision schema; candidate_count={len(entities)}') from None
        if result.action == 'unresolved':
            return result
        # The response model guarantees person/action consistency and index type.
        # Only references to this request's candidates/source remain to validate.
        if result.action == 'select':
            index = result.item_id
            if index >= len(entities):
                raise _MatchingValidationError(
                    f'invalid/unavailable candidate index; candidate_count={len(entities)}; candidate_index={index}')
            if result.name != entities[index]['name']:
                raise _MatchingValidationError(
                    f'candidate name mismatch; candidate_count={len(entities)}; candidate_index={index}')
            if entities[index]['entity_type'] != 'person':
                raise _MatchingValidationError(
                    f'non-person candidate; candidate_count={len(entities)}; candidate_index={index}')
        elif result.name != name:
            raise _MatchingValidationError('invalid create proposal: source name mismatch')
        return result

    @staticmethod
    def _apply(document, unit, entity_id, created_person=None):
        """Apply one successful app ID while retaining local objects and metadata.

        Args:
            document: Original document for page-local identity allocation.
            unit: Explicitly or contextually reconciled original references.
            entity_id: Successfully resolved/created app identifier.
            created_person: Optional person information sent in the successful create request.
        """
        for identity in unit.identities():
            if identity.peoplegator_id is None:
                if created_person is not None:
                    identity.first_name = created_person.first_name
                    identity.middle_names = created_person.middle_names
                    identity.surname = created_person.surname
                    identity.birth_date = created_person.birth_date
                    identity.death_date = created_person.death_date
                identity.peoplegator_id = entity_id
        for cluster in unit.clusters:
            if cluster.identity is None:
                name = cluster.name or next((m.proposed_name or m.name for m in cluster.text_entities), None)
                if created_person is None:
                    cluster.identity = PeopleGatorIdentity(name, entity_id)
                else:
                    cluster.identity = PeopleGatorIdentity(
                        name, entity_id, first_name=created_person.first_name, middle_names=created_person.middle_names,
                        surname=created_person.surname, birth_date=created_person.birth_date,
                        death_date=created_person.death_date)
        document.distribute_text_entity_identities(clusters=unit.clusters)
