"""Resolve document-wide mention candidates without changing OCR or identities."""

import json
import math
import re
import unicodedata

from pydantic import BaseModel, ConfigDict, ValidationError, field_validator
from rapidfuzz.fuzz import partial_token_sort_ratio

from people_gator.core.layout import PeopleGatorDocument, PeopleGatorIdentity, PeopleGatorTextEntityCluster
from people_gator.engines.base import DocumentProcessingEngine
from people_gator.engines.llm import LLMBasedEngine
from people_gator.enums import ProcessingMode
from people_gator.text.chunking import is_valid_text


class TextEntityClusterResult(BaseModel):
    """One resolved group with a supplied name and request-local member indices."""

    name: str
    short_description: str | None
    long_description: str | None
    first_name: str | None
    middle_names: str | None
    surname: str | None
    birth_date: str | None
    death_date: str | None
    entity_indices: list[int]
    model_config = ConfigDict(extra='forbid', strict=True, revalidate_instances='always')

    @field_validator('name', 'short_description', 'long_description')
    @classmethod
    def validate_text(cls, value):
        """Validate output strings without rewriting their spelling.

        Args:
            value: Name or nullable description.
        """
        if value is not None and not is_valid_text(value):
            raise ValueError('Expected nonblank text without control characters')
        return value


class TextEntityClusteringResult(BaseModel):
    """Strict typed partition; membership is also checked against each request."""

    clusters: list[TextEntityClusterResult]
    model_config = ConfigDict(extra='forbid', strict=True, revalidate_instances='always')


def _normalized_name(value):
    """Normalize only comparison copies, retaining Unicode letters and numbers.

    Args:
        value: Name or OCR variant; original evidence is never changed.
    """
    return ' '.join(re.findall(r'\w+', unicodedata.normalize('NFKC', value).casefold()))


def _names(mention):
    """Return the canonical proposal and verbatim alias for a single record.

    Args:
        mention: Existing source mention, without a separate NER entity object.
    """
    identity = mention.page_identity.identity if mention.page_identity is not None else None
    proposal = identity.name if identity is not None else None
    canonical = proposal if proposal and proposal.strip() else mention.name
    return canonical, mention.name


class LLMTextEntityClusteringEngine(DocumentProcessingEngine, LLMBasedEngine):
    """Stage a complete partition, protecting existing clusters and assignments."""

    def __init__(self, config, device, config_path):
        """Validate candidate options and initialize the shared external LLM config.

        Args:
            config: Engine ConfigParser section.
            device: Standard engine device; clustering requires no GPU.
            config_path: Base directory for externally supplied prompt resources.
        """
        super().__init__(config, device, config_path)
        self.processing_mode = ProcessingMode.from_string(self.config.get('processing_mode', 'sequential'))
        if self.processing_mode == ProcessingMode.PAGE_PARALLEL:
            raise ValueError('TEXT_ENTITY_CLUSTERING does not support PROCESSING_MODE=page_parallel')
        self.threshold = self.config.getfloat('cluster_threshold', 92.0)
        if not 0 <= self.threshold <= 100:
            raise ValueError('CLUSTER_THRESHOLD must be in 0–100')
        self.name_weight = self.config.getfloat('name_weight', 0.7)
        self.mention_weight = self.config.getfloat('mention_weight', 0.3)
        total_weight = self.name_weight + self.mention_weight
        if (self.name_weight < 0 or self.mention_weight < 0
                or not math.isfinite(total_weight) or total_weight <= 0):
            raise ValueError('NAME_WEIGHT and MENTION_WEIGHT must be nonnegative with a finite positive sum')
        self.aggregation = self.config.get('similarity_aggregation', 'max')
        if self.aggregation not in {'max', 'mean', 'min'}:
            raise ValueError('SIMILARITY_AGGREGATION must be max, mean or min')

    def similarity(self, first, second):
        """Compare canonical/alias pairs using the reference weighted fuzzy score.

        Args:
            first: First original mention.
            second: Second original mention.

        Returns:
            A candidate score from 0 to 100, never an identity decision.
        """
        total = self.name_weight + self.mention_weight
        weights = [self.name_weight / total, self.mention_weight / total]
        denominator = 2 * max(weights)
        first_names = [_normalized_name(name) for name in _names(first)]
        second_names = [_normalized_name(name) for name in _names(second)]
        scores = [partial_token_sort_ratio(a, b) *
                  ((weights[i] + weights[j]) / denominator)
                  for i, a in enumerate(first_names) for j, b in enumerate(second_names)]
        if self.aggregation == 'max':
            return max(scores)
        if self.aggregation == 'min':
            return min(scores)
        return sum(scores) / len(scores)

    def _candidate_groups(self, mentions):
        """Return threshold-graph components in input order (DBSCAN min_samples=1).

        Args:
            mentions: Unprotected mentions in document/page/mention order.
        """
        parents = list(range(len(mentions)))
        for i, first in enumerate(mentions):
            for j in range(i):
                if self.similarity(first, mentions[j]) >= self.threshold:
                    # Path compression keeps the graph representation linear in size.
                    a, b = i, j
                    while parents[a] != a:
                        a = parents[a]
                    while parents[b] != b:
                        b = parents[b]
                    parents[a] = b
        groups = {}
        for i, mention in enumerate(mentions):
            root = i
            while parents[root] != root:
                root = parents[root]
            parents[i] = root
            groups.setdefault(root, []).append(mention)
        return list(groups.values())

    @staticmethod
    def _singleton(mention):
        """Create a consolidated identity for an unlinked singleton.

        Args:
            mention: Original mention object; never mutated.
        """
        identity = mention.page_identity.identity if mention.page_identity is not None else None
        name, _ = _names(mention)
        if identity is None:
            consolidated = PeopleGatorIdentity(name, None)
        else:
            consolidated = PeopleGatorIdentity(
                name, None, other_ids=identity.other_ids.copy() if identity.other_ids is not None else None,
                description=identity.description, short_description=identity.short_description,
                first_name=identity.first_name, middle_names=identity.middle_names, surname=identity.surname,
                birth_date=identity.birth_date, death_date=identity.death_date)
        return PeopleGatorTextEntityCluster([mention], consolidated)

    @staticmethod
    def _protected(document):
        """Validate and preserve existing groups; reject ambiguous prior membership.

        Args:
            document: Document with optional prior clusters.

        Raises:
            ValueError: Existing groups contain foreign/duplicate members or app-ID conflicts.
        """
        try:
            covered = document.validate_text_entity_clusters(document.text_entity_clusters)
        except ValueError:
            raise ValueError('Existing text clusters have empty, foreign or duplicate membership') from None
        for cluster in document.text_entity_clusters:
            identities = [cluster.identity] + [m.page_identity.identity for m in cluster.text_entities if m.page_identity]
            app_ids = {i.peoplegator_id for i in identities if i is not None and i.peoplegator_id is not None}
            if len(app_ids) > 1:
                raise ValueError('Existing text cluster has conflicting app identities')
        return list(document.text_entity_clusters), covered

    @staticmethod
    def _request_data(mentions):
        """Serialize one candidate group with request-local member numbers.

        Args:
            mentions: Original mentions in candidate group order.
        """
        records = []
        for index, mention in enumerate(mentions, start=1):
            canonical, alias = _names(mention)
            identity = mention.page_identity.identity if mention.page_identity is not None else None
            records.append(dict(index=index, name=canonical,
                                aliases=[] if alias == canonical else [alias],
                                description=identity.description if identity is not None else None,
                                context=mention.context,
                                first_name=identity.first_name if identity is not None else None,
                                middle_names=identity.middle_names if identity is not None else None,
                                surname=identity.surname if identity is not None else None,
                                birth_date=identity.birth_date if identity is not None else None,
                                death_date=identity.death_date if identity is not None else None))
        return {'entities': json.dumps(records, ensure_ascii=False)}

    def _resolve(self, mentions, group_number, result):
        """Validate one LLM partition or conservatively keep every record separate.

        Args:
            mentions: Original mentions in candidate group order.
            group_number: Position of the candidate group for diagnostics.
            result: Returned partition or None on request failure.
        """
        if result is None:
            self.logger.warning('Text clustering request failed for candidate group %d; retaining %d singletons',
                                group_number, len(mentions))
            return [self._singleton(m) for m in mentions]
        try:
            result = TextEntityClusteringResult.model_validate(result)
            indices = [i for c in result.clusters for i in c.entity_indices]
            if sorted(indices) != list(range(1, len(mentions) + 1)):
                self.logger.debug('Rejected text clustering partition: Partition must cover each request record exactly once')
                raise ValueError('Partition must cover each request record exactly once')
            clusters = []
            for resolved in result.clusters:
                if not resolved.entity_indices:
                    self.logger.debug('Rejected text clustering partition: Empty cluster')
                    raise ValueError('Empty cluster')
                members = [mentions[i - 1] for i in sorted(resolved.entity_indices)]
                observed = {_normalized_name(n) for m in members for n in _names(m)}
                name_key = _normalized_name(resolved.name)
                if not name_key or name_key not in observed:
                    self.logger.debug('Rejected text clustering partition: Unsupported cluster name')
                    raise ValueError('Unsupported cluster name')
                identity = PeopleGatorIdentity(
                    resolved.name, None, description=resolved.long_description or resolved.short_description,
                    short_description=resolved.short_description,
                    first_name=resolved.first_name, middle_names=resolved.middle_names, surname=resolved.surname,
                    birth_date=resolved.birth_date, death_date=resolved.death_date)
                clusters.append(PeopleGatorTextEntityCluster(members, identity))
            return clusters
        except (ValidationError, ValueError):
            self.logger.warning('Rejected text clustering partition for candidate group %d; retaining %d singletons',
                                group_number, len(mentions))
            return [self._singleton(m) for m in mentions]

    def process_document(self, document: PeopleGatorDocument) -> PeopleGatorDocument:
        """Commit a complete partition after resolving groups or falling back to singletons.

        Args:
            document: Source document, returned unchanged except its cluster list.

        Raises:
            ValueError: Prior annotations cannot form a safe partition.
        """
        mentions = document.text_entities
        if len({id(m) for m in mentions}) != len(mentions):
            raise ValueError('A text mention object occurs more than once in the document')
        staged, covered = self._protected(document)
        candidates = []
        for mention in mentions:
            if id(mention) in covered:
                continue
            identity = mention.page_identity.identity if mention.page_identity is not None else None
            if identity is not None and identity.peoplegator_id is not None:
                staged.append(PeopleGatorTextEntityCluster([mention], identity))
            else:
                candidates.append(mention)
        groups = self._candidate_groups(candidates)
        self.logger.info('Text clustering: %d records, %d protected clusters, %d candidate groups',
                         len(mentions), len(staged), len(groups))
        parallel = self.processing_mode == ProcessingMode.DOCUMENT_PARALLEL
        if parallel:
            parallel_results = iter(self.llm_prompter.process_parallel(
                [self._request_data(group) for group in groups if len(group) > 1],
                response_model=TextEntityClusteringResult))

        for group_number, group in enumerate(groups, start=1):
            if len(group) == 1:
                staged.append(self._singleton(group[0]))
                continue
            if parallel:
                result = next(parallel_results)
            else:
                result = self.llm_prompter(self._request_data(group), response_model=TextEntityClusteringResult)
            staged.extend(self._resolve(group, group_number, result))
        order = {id(m): i for i, m in enumerate(mentions)}
        staged.sort(key=lambda c: min(order[id(m)] for m in c.text_entities))
        document.text_entity_clusters = staged
        self.logger.info('Text clustering completed: %d clusters, %d records', len(staged), len(mentions))
        return document
