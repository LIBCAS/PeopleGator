"""Extract person-like beings while retaining exact OCR occurrence addresses."""

import json
import logging
import re
from difflib import SequenceMatcher
from typing import Literal

from pydantic import BaseModel, ConfigDict, PrivateAttr, ValidationError, field_validator, model_validator

from people_gator.engines import DocumentProcessingEngine, LLMBasedEngine
from people_gator.engines.llm import LLMPrompter
from people_gator.enums import ProcessingMode
from people_gator.core.layout import (
    PeopleGatorDocument, PeopleGatorIdentity, PeopleGatorPageIdentity, PeopleGatorTextEntityMention,
    new_text_identity_ids,
)
from people_gator.text import text_chunker_factory
from people_gator.text.chunking import normalize_ocr

logger = logging.getLogger(__name__)


class TextEntityMentionResult(BaseModel):
    """Verbatim name and contiguous context proposed for one OCR occurrence."""

    name: str
    context: str
    model_config = ConfigDict(extra='forbid', strict=True)

    @field_validator('name', 'context')
    @classmethod
    def require_evidence(cls, value):
        """Reject empty evidence without stripping or rewriting source characters.

        Args:
            value: Validated string from the LLM result.
        """
        if not value.strip():
            raise ValueError('Evidence must contain non-whitespace characters')
        return value


class TextEntityResult(BaseModel):
    """A person-like entity proposal with individually validated mention evidence."""

    name: str
    type: Literal['being']
    info: str | None
    first_name: str | None
    middle_names: str | None
    surname: str | None
    birth_date: str | None
    death_date: str | None
    mentions: list[TextEntityMentionResult]
    model_config = ConfigDict(extra='forbid', strict=True)
    _rejected_mentions: int = PrivateAttr(default=0)

    @field_validator('name')
    @classmethod
    def require_name(cls, value):
        """Reject an empty canonical proposal while retaining its original spelling.

        Args:
            value: Validated proposed entity name.
        """
        if not value.strip():
            raise ValueError('Entity name must contain non-whitespace characters')
        return value

    @model_validator(mode='wrap')
    @classmethod
    def validate_mentions(cls, value, handler):
        """Validate entity metadata, skipping malformed mentions independently.

        Args:
            value: Raw candidate mapping or already validated entity.
            handler: Pydantic validation continuation.
        """
        if not isinstance(value, dict) or not isinstance(value.get('mentions'), list):
            return handler(value)
        result = handler({**value, 'info': value.get('info'), 'mentions': []})
        for mention in value['mentions']:
            try:
                result.mentions.append(TextEntityMentionResult.model_validate(mention))
            except ValidationError:
                result._rejected_mentions += 1
        return result


class TextEntityDetectionResult(BaseModel):
    """Typed extraction response retaining valid candidates and safe rejection counts."""

    entities: list[TextEntityResult]
    model_config = ConfigDict(extra='forbid', strict=True)
    _rejected_candidates: int = PrivateAttr(default=0)

    @model_validator(mode='wrap')
    @classmethod
    def validate_entities(cls, value, handler):
        """Normalize legacy arrays and skip only malformed entity candidates.

        Args:
            value: Raw JSON response or already validated extraction result.
            handler: Pydantic validation continuation.
        """
        if isinstance(value, list):
            value = {'entities': value}
        if not isinstance(value, dict) or not isinstance(value.get('entities'), list):
            return handler(value)
        result = handler({**value, 'entities': []})
        for entity in value['entities']:
            try:
                candidate = TextEntityResult.model_validate(entity)
            except ValidationError:
                result._rejected_candidates += 1
                continue
            result.entities.append(candidate)
            result._rejected_candidates += candidate._rejected_mentions
        return result


def _occurrences(text, needle):
    """Return all overlapping exact intervals.

    Args:
        text: Searchable source.
        needle: Nonempty evidence string.
    """
    return [(m.start(), m.start() + len(needle))
            for m in re.finditer('(?=' + re.escape(needle) + ')', text)] if needle else []



def _locate(text, evidence, cutoff):
    """Find exact, normalized, then bounded fuzzy evidence, rejecting ties.

    Args:
        text: Source search window.
        evidence: Requested extractive evidence.
        cutoff: Minimum fuzzy similarity percentage.
    """
    exact = _occurrences(text, evidence)
    if exact:
        return exact
    normalized, offsets = normalize_ocr(text, casefold=True)
    wanted, _ = normalize_ocr(evidence, casefold=True)
    if not wanted.strip():
        return []
    matches = _occurrences(normalized, wanted)
    if matches:
        return list(dict.fromkeys((offsets[a][0], offsets[b - 1][1]) for a, b in matches))
    # Fuzzy matching is deliberately limited to word-boundary windows and
    # evidence of >=5 characters. At most 512 starts and 32 ends per start.
    if len(wanted) < 5 or len(wanted) > 512:
        return []
    starts = [m.start() for m in re.finditer(r'\w+', normalized)]
    ends = [m.end() for m in re.finditer(r'\w+', normalized)]
    if len(starts) > 512:
        return []
    scored = []
    for start in starts:
        candidates = [end for end in ends if end > start and
                      .8 * len(wanted) <= end - start <= 1.2 * len(wanted)]
        for end in candidates[:32]:
            score = 100 * SequenceMatcher(None, wanted, normalized[start:end], autojunk=False).ratio()
            if score >= cutoff:
                scored.append((score, offsets[start][0], offsets[end - 1][1]))
    if not scored:
        return []
    best = max(score for score, _, _ in scored)
    winners = {(a, b) for score, a, b in scored if score >= best - 2}
    return list(winners) if len(winners) == 1 else []


def spans_overlap(spans, other):
    """Test whether two mention span lists share characters of the same original line.

    Args:
        spans: Ordered ``(TextLine, start, end)`` tuples with half-open offsets.
        other: Spans of another mention, in the same form.
    """
    return any(line is other_line and start < other_end and other_start < end
               for line, start, end in spans for other_line, other_start, other_end in other)


def match_mention(text, name, context, cutoff=80):
    """Resolve a unique name occurrence inside uniquely supported context.

    Args:
        text: Chunk OCR text.
        name: Mention evidence (not canonical name).
        context: Supporting contiguous evidence.
        cutoff: Minimum fuzzy score; defaults to 80.

    Returns:
        Name and context intervals, or None for absent/ambiguous evidence.
    """
    contexts = _locate(text, context, cutoff)
    candidates = []
    for a, b in contexts:
        for start, end in _locate(text[a:b], name, cutoff):
            candidates.append((a + start, a + end, a, b))
    candidates = list(dict.fromkeys(candidates))
    return candidates[0] if len(candidates) == 1 else None


class TextEntityDetectionError(RuntimeError):
    """A required chunk did not receive a usable LLM response."""


class LLMTextEntityDetectionEngine(DocumentProcessingEngine, LLMBasedEngine):
    """Stage unresolved OCR mentions atomically; never assign app identities."""

    def __init__(self, config, device, config_path):
        """Configure the shared LLM service and an independent chunker.

        Args:
            config: Engine ConfigParser section.
            device: Existing engine device setting; inference is remote.
            config_path: Base directory for configured LLM resource paths.
        """
        super().__init__(config, device, config_path)
        self.processing_mode = ProcessingMode.from_string(self.config.get('processing_mode', 'sequential'))
        if self.processing_mode == ProcessingMode.PAGE_PARALLEL:
            raise ValueError('TEXT_ENTITY_DETECTION does not support PROCESSING_MODE=page_parallel')
        self.chunker = text_chunker_factory({key.upper().removeprefix('CHUNKING_'): value
                                            for key, value in self.config.items()
                                            if key.upper().startswith('CHUNKING_')})
        self.match_cutoff = self.config.getfloat('mention_match_score_cutoff', 80.0)
        if not 0 <= self.match_cutoff <= 100:
            raise ValueError('MENTION_MATCH_SCORE_CUTOFF must be numeric in 0–100')

    def process_document(self, document: PeopleGatorDocument) -> PeopleGatorDocument:
        """Process all chunks before appending any new mentions.

        Args:
            document: Source document; OCR/layout objects are retained.

        Raises:
            TextEntityDetectionError: A required chunk failed to produce a usable response.
        """
        if document.text_chunks is None:
            document.text_chunks = self.chunker.chunk_document(document)
        chunks = document.text_chunks.chunks

        results = []
        for chunk in chunks:
            result = None
            if chunk.text.strip():
                for interaction in reversed(chunk.llm_interactions):
                    raw_response = interaction['response']
                    if not interaction['accepted'] or not isinstance(raw_response, str):
                        continue
                    try:
                        result = LLMPrompter.decode_response(raw_response, TextEntityDetectionResult)
                    except (json.JSONDecodeError, ValidationError):
                        continue
                    break
            results.append(result)

        parallel = self.processing_mode == ProcessingMode.DOCUMENT_PARALLEL
        if parallel:
            pending_chunks = [chunk for chunk, result in zip(chunks, results)
                              if result is None and chunk.text.strip()]
            histories = []
            parallel_results = iter(self.llm_prompter.process_parallel(
                [{'text': chunk.text} for chunk in pending_chunks],
                response_model=TextEntityDetectionResult, interactions=histories,
                stop_on_failure=True))
            for chunk, history in zip(pending_chunks, histories):
                chunk.llm_interactions.extend(history)

        for number, (chunk, result) in enumerate(zip(chunks, results)):
            if not chunk.text.strip() or result is not None:
                continue
            if parallel:
                result = next(parallel_results)
            else:
                result = self.llm_prompter({'text': chunk.text}, response_model=TextEntityDetectionResult,
                                           interactions=chunk.llm_interactions)
            if result is not None:
                try:
                    results[number] = TextEntityDetectionResult.model_validate(result)
                    continue
                except ValidationError:
                    pass
            logger.error('Document %s: text detection page=%s chunk=%d failed; detection stopped',
                         document.id, chunk.page.id, number)
            raise TextEntityDetectionError(f'Text detection failed at page {chunk.page.id}, chunk {number}; '
                                           'check LLM service and response format')

        staged = []
        # Malformed existing annotations validate to no spans and stay outside the deduplication index.
        existing_spans = {id(page): [mention.validated_spans(page) for mention in page.text_entities]
                          for page in document.page_layouts}
        for number, (chunk, result) in enumerate(zip(chunks, results)):
            if result is None:
                continue
            rejected = result._rejected_candidates
            for entity in result.entities:
                for mention in entity.mentions:
                    match = match_mention(chunk.text, mention.name, mention.context, self.match_cutoff)
                    if match is None:
                        rejected += 1
                        continue
                    start, end, a, b = match
                    spans = chunk.source_spans(start, end)
                    if not spans:
                        rejected += 1
                        continue
                    page = chunk.page
                    if any(spans_overlap(spans, existing) for existing in existing_spans[id(page)]):
                        continue
                    # Chunk overlap can yield a truncated and a complete reading of one occurrence.
                    overlapping = [entry for entry in staged
                                   if entry[0] is page and spans_overlap(spans, entry[1].spans)]
                    length = sum(end - start for _, start, end in spans)
                    if any(sum(end - start for _, start, end in entry[1].spans) >= length
                           for entry in overlapping):
                        continue
                    detected_mention = PeopleGatorTextEntityMention(
                        name=chunk.text[start:end], context=chunk.text[a:b], spans=spans)
                    identity = PeopleGatorIdentity(
                        entity.name, None, description=entity.info, first_name=entity.first_name,
                        middle_names=entity.middle_names, surname=entity.surname,
                        birth_date=entity.birth_date, death_date=entity.death_date)
                    candidate = (page, detected_mention, identity)
                    if overlapping:
                        replaced = overlapping[0]
                        staged = [candidate if entry is replaced else entry for entry in staged
                                  if entry is replaced or all(entry is not other for other in overlapping)]
                    else:
                        staged.append(candidate)
            logger.debug('Text detection page=%s chunk=%d entities=%d rejected=%d',
                         chunk.page.id, number, len(result.entities), rejected)
        for page, mention, identity in staged:
            tag_id, mods_id = new_text_identity_ids(page)
            mention.page_identity = PeopleGatorPageIdentity(tag_id, mods_id, identity)
            page.text_entities.append(mention)
        document.text_chunks = None
        logger.info('Text detection added %d mentions', len(staged))
        return document
