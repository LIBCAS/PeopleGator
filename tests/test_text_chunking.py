"""Character coverage, provenance and real ALTO/PAGE adapter regressions."""

from collections import Counter
from configparser import ConfigParser
from copy import deepcopy
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS

import pytest

from people_gator.text import (
    ChunkMapping, LineAwareTextChunker,
    TextChunkCollection, TextChunker, text_chunker_factory,
)


def document(*pages):
    return NS(page_layouts=list(pages), text_entity_clusters=["existing"])


def region(*texts, id="r", category="text"):
    return NS(id=id, category=category,
              lines=[NS(id="line", transcription=text) for text in texts])


def page(*regions, id="p", reading_order=None):
    return NS(id=id, regions=list(regions), reading_order=reading_order,
              text_entities=["existing mention"])


@pytest.mark.parametrize('casefold,expected', [(False, 'Straße Čapek'), (True, 'strasse čapek')])
def test_shared_ocr_normalization_preserves_case_policy_and_expansion_offsets(casefold, expected):
    from people_gator.text.chunking import normalize_ocr
    text = 'Straße \tČa-\n pek'
    normalized, offsets = normalize_ocr(text, casefold=casefold)
    assert normalized == expected
    prefix = [(i, i + 1) for i in range(6)]
    if casefold:
        prefix.insert(5, (4, 5))
    assert offsets == prefix + [(6, 8), (8, 9), (9, 10), (13, 14), (14, 15), (15, 16)]
    assert normalize_ocr('A\u00ad\n  B', casefold=casefold) == ('ab' if casefold else 'AB', [(0, 1), (5, 6)])


@pytest.mark.parametrize('value,valid', [
    (None, False), (4, False), ('', False), (' \t\n', False),
    (' Čapek\n\t ', True), ('bad\x00text', False), ('bad\ud800text', False),
])
def test_shared_text_validity_does_not_rewrite_evidence(value, valid):
    from people_gator.text.chunking import is_valid_text
    assert is_valid_text(value) is valid


def test_canonical_page_text_filters_original_lines_in_reading_order():
    from people_gator.text.chunking import page_text
    last, middle, first = region('Čapek', id='last'), region('article'), region('Karel', id='first')
    p = page(last, middle, first, reading_order={'first': 0, 'r': 1, 'last': 2})
    text, mappings, ends = page_text(p, lines=[last.lines[0], first.lines[0], first.lines[0]])
    assert text == 'Karel\nČapek' and ends == [5, 11]
    assert [(m.start, m.end) for m in mappings] == [(0, 5), (5, 6), (6, 11)]
    assert mappings[0].line is first.lines[0]
    assert mappings[1].line is None
    assert mappings[2].line is last.lines[0]


@pytest.mark.parametrize('start,end,expected', [(0, 0, []), (1, 6, [(11, 14), (20, 21)]), (4, 5, [])])
def test_direct_mapping_span_resolution_matches_chunk_contract(start, end, expected):
    from people_gator.text.chunking import TextChunk, resolve_mappings, mapping_source_spans
    a, b = region('abcd', 'ef').lines
    original_page = page()
    mappings = (ChunkMapping(0, 2, a, 10, 12), ChunkMapping(2, 4, a, 12, 14),
                ChunkMapping(4, 5), ChunkMapping(5, 7, b, 20, 22))
    direct = mapping_source_spans(resolve_mappings(mappings, start, end))
    assert direct == TextChunk('abcd\nef', original_page, mappings).source_spans(start, end)
    assert [(start, end) for _, start, end in direct] == expected
    if direct:
        assert direct[0][0] is a
        assert direct[1][0] is b


@pytest.mark.parametrize("method", ["LINES", "LINE_AWARE"])
def test_public_contract_and_factory(method):
    chunker = text_chunker_factory({})
    assert isinstance(chunker, TextChunker)
    assert isinstance(chunker, LineAwareTextChunker)
    assert (chunker.max_chars, chunker.overlap_chars) == (4096, 0)
    config = ConfigParser()
    config.read_dict({"chunker": {"METHOD": method, "MAX_CHARS": " 12 ", "OVERLAP_CHARS": "3"}})
    configured = text_chunker_factory(config["chunker"])
    assert (configured.max_chars, configured.overlap_chars) == (12, 3)
    assert configured.chunk_document(document()) == TextChunkCollection(())
    with pytest.raises(TypeError):
        TextChunker()


@pytest.mark.parametrize("settings,expected", [
    ({"CHUNKING_METHOD": "LINES", "CHUNKING_MAX_CHARS": "4000",
      "CHUNKING_OVERLAP_CHARS": "400"}, (4000, 400)),
    ({"chunking_max_chars": "12"}, (12, 0)),
    ({}, (4096, 0)),
])
def test_future_ner_configuration_boundary(settings, expected):
    config = ConfigParser()
    config.read_dict({"ENGINE_1": {
        "METHOD": "TEXT_ENTITY_DETECTION", "model_name": "example-model",
        "max_output_tokens": "1000", **settings,
    }})
    engine_config = config["ENGINE_1"]
    original = dict(engine_config)
    # Example adapter belongs in the future detector, not DocumentParser.
    chunker_config = {
        key.upper().removeprefix("CHUNKING_"): value
        for key, value in engine_config.items()
        if key.upper().startswith("CHUNKING_")
    }
    assert set(chunker_config) <= {"METHOD", "MAX_CHARS", "OVERLAP_CHARS"}
    assert chunker_config.get("METHOD") != engine_config["METHOD"]
    chunker = text_chunker_factory(chunker_config)
    assert isinstance(chunker, LineAwareTextChunker)
    assert (chunker.max_chars, chunker.overlap_chars) == expected
    assert dict(engine_config) == original
    with pytest.raises(ValueError):
        text_chunker_factory(engine_config)


def test_future_ner_unknown_chunking_option():
    config = ConfigParser()
    config.read_dict({"ENGINE_1": {
        "METHOD": "TEXT_ENTITY_DETECTION", "CHUNKING_MAX_CHAR": "4000",
    }})
    chunker_config = {
        key.upper().removeprefix("CHUNKING_"): value
        for key, value in config["ENGINE_1"].items()
        if key.upper().startswith("CHUNKING_")
    }
    with pytest.raises(ValueError, match="Unknown chunker option 'MAX_CHAR'"):
        text_chunker_factory(chunker_config)


@pytest.mark.parametrize("config,match", [
    (None, "mapping"), ([], "mapping"), ("LINE_AWARE", "mapping"),
    ({"METHOD": "unknown"}, "METHOD"), ({"METHOD": None}, "METHOD"),
    ({"CHUNKING_METHOD": "LINES"}, "Unknown chunker option"),
    ({"max_chars": 1, "MAX_CHARS": 2}, "Duplicate"),
    ({"MAX_CHAR": 2}, "Unknown"), ({1: 2}, "Unknown"),
    ({"MAX_CHARS": 0}, "MAX_CHARS"), ({"MAX_CHARS": -2}, "MAX_CHARS"),
    ({"MAX_CHARS": True}, "MAX_CHARS"), ({"MAX_CHARS": 2.0}, "MAX_CHARS"),
    ({"MAX_CHARS": "2.0"}, "MAX_CHARS"), ({"MAX_CHARS": "abc"}, "MAX_CHARS"),
    ({"MAX_CHARS": None}, "MAX_CHARS"), ({"OVERLAP_CHARS": -1}, "OVERLAP_CHARS"),
    ({"OVERLAP_CHARS": False}, "OVERLAP_CHARS"),
    ({"MAX_CHARS": 3, "OVERLAP_CHARS": 3}, "OVERLAP_CHARS"),
    ({"MAX_CHARS": 3, "OVERLAP_CHARS": 4}, "OVERLAP_CHARS"),
])
def test_factory_invalid(config, match):
    with pytest.raises(ValueError, match=match):
        text_chunker_factory(config)


@pytest.mark.parametrize("maximum,overlap", [(0, 0), (True, 0), (3, 3), (3, -1), (3, "1")])
def test_direct_constructor_invalid(maximum, overlap):
    with pytest.raises(ValueError):
        LineAwareTextChunker(maximum, overlap)


@pytest.mark.parametrize("texts", [
    ["a", "b", "c"], ["abcdefghi"], ["ab", "cdefghijkl", "m"],
    [" Karel\t", "Čapek 😀e\u0301", " \n\t ", "last"],
    ["\n", "\n"], [""], [],
])
@pytest.mark.parametrize("maximum", range(1, 13))
def test_exhaustive_coverage_and_exact_overlap(texts, maximum):
    source_region = region(*texts)
    source_page = page(source_region)
    source = document(source_page)
    canonical = "\n".join(text for text in texts if text)
    for overlap in range(maximum):
        chunks = LineAwareTextChunker(maximum, overlap).chunk_document(source).chunks
        assert len(chunks) <= len(canonical)
        reconstructed = ""
        counts = Counter()
        for index, chunk in enumerate(chunks):
            assert 0 < len(chunk.text) <= maximum
            assert chunk.page is source_page
            window_start = len(reconstructed) - overlap if index else 0
            assert chunk.text == canonical[window_start:window_start + len(chunk.text)]
            assert chunk.mappings[0].start == 0
            assert chunk.mappings[-1].end == len(chunk.text)
            assert all(a.end == b.start for a, b in zip(chunk.mappings, chunk.mappings[1:]))
            if index:
                previous = chunks[index - 1]
                assert len(chunk.text) > overlap
                assert previous.text[-overlap:] == chunk.text[:overlap] if overlap else True
                reconstructed += chunk.text[overlap:]
            else:
                reconstructed += chunk.text
            for mapping in chunk.mappings:
                value = chunk.text[mapping.start:mapping.end]
                if mapping.line is None:
                    assert value == "\n"
                    assert mapping.line_start is mapping.line_end is None
                else:
                    assert any(mapping.line is line for line in source_region.lines)
                    original = mapping.line.transcription
                    assert value == original[mapping.line_start:mapping.line_end]
                    assert len(value) == mapping.line_end - mapping.line_start
                    counts.update((id(mapping.line), i) for i in range(mapping.line_start, mapping.line_end))
        assert reconstructed == canonical
        assert set(counts) == {(id(line), offset) for line in source_region.lines
                               for offset in range(len(line.transcription))}


def test_line_boundaries_and_page_policy():
    source = document(page(region("abcd", "ef", "gh")), page(region("ij")), page())
    chunks = LineAwareTextChunker(7, 0).chunk_document(source).chunks
    assert [c.text for c in chunks] == ["abcd\nef", "\ngh", "ij"]
    first, second, _ = source.page_layouts
    assert chunks[0].page is chunks[1].page is first
    assert chunks[2].page is second
    assert chunks[1].mappings[0].line is None


def test_substring_mapping_and_overlap_keys():
    chunks = LineAwareTextChunker(12, 6).chunk_document(
        document(page(region("Karel Čapek", "Marie")))).chunks
    first, second = chunks[:2]
    start = first.text.index("Čapek")
    other_start = second.text.index("Čapek")
    assert first.source_spans(start, start + 5) == second.source_spans(other_start, other_start + 5)
    original_region = region("Karel", "Čapek")
    all_text = LineAwareTextChunker().chunk_document(document(page(original_region))).chunks[0]
    first_line, second_line = original_region.lines
    assert all_text.text == "Karel\nČapek"
    assert all_text.resolve(3, 8) == (
        ChunkMapping(3, 5, first_line, 3, 5),
        ChunkMapping(5, 6),
        ChunkMapping(6, 8, second_line, 0, 2),
    )
    assert all_text.source_spans(3, 8) == (
        (first_line, 3, 5),
        (second_line, 0, 2),
    )
    assert all_text.source_spans(5, 6) == ()
    assert all_text.resolve(2, 2) == ()
    for start, end in [(-1, 2), (2, 1), (0, 12), (0.0, 1), (False, 1)]:
        with pytest.raises(ValueError):
            all_text.resolve(start, end)
    split = LineAwareTextChunker(4).chunk_document(document(page(region("abcdefgh")))).chunks[1]
    (line, start, end), = split.source_spans(1, 3)
    assert line is split.page.regions[0].lines[0]
    assert (start, end) == (5, 7)


def test_empty_irregular_nontext_and_immutability():
    text = region(None, "", 42, ["bad"], " \t", "Čapek😀")
    text.lines.insert(0, NS(id=None, transcription=None))
    empty_region = region()
    source = document(page(region(), region("ignored", category="image"),
                           region("ignored", category="face"), text,
                           empty_region), page())
    original = deepcopy(source)
    chunker = LineAwareTextChunker(6, 2)
    first = chunker.chunk_document(source)
    assert first == chunker.chunk_document(source)
    assert source == original
    assert first.chunks[0].text.startswith(" \t\n")
    assert first.chunks[0].mappings[0].line is text.lines[5]
    assert all(not chunk.llm_interactions for chunk in first.chunks)
    first.chunks[0].llm_interactions.append({'prompt': 'test', 'response': None, 'accepted': False})
    assert all(not chunk.llm_interactions for chunk in first.chunks[1:])
    assert all(not chunk.llm_interactions for chunk in chunker.chunk_document(source).chunks)
    assert source == original
    empty_page = page()
    assert chunker.chunk_document(document(page(region()), empty_page)).chunks == ()


def test_reading_order_ids_objects_and_original_line_identity():
    a, b, c = region("A", id="a"), region("B", id="b"), region("C", id="c")
    layout = page(a, b, c, reading_order={"b": 0, "a": 1})
    source = document(layout, page(region("A", id="a")))
    original = deepcopy(source)
    chunks = LineAwareTextChunker().chunk_document(source).chunks
    assert [c.text for c in chunks] == ["B\nA\nC", "A"]
    assert source == original
    mapped_lines = [m.line for m in chunks[0].mappings if m.line is not None]
    assert [id(line) for line in mapped_lines] == [id(r.lines[0]) for r in (b, a, c)]
    assert chunks[0].source_spans(2, 3)[0][0] is not chunks[1].source_spans(0, 1)[0][0]
    # Upstream also supports object keys for reading order.
    class HashableRegion:
        id = "x"
        category = None
        lines = [NS(id=None, transcription="X")]
    obj = HashableRegion()
    layout.regions.append(obj)
    layout.reading_order = {obj: -1, "b": 0}
    assert LineAwareTextChunker().chunk_document(source).chunks[0].text == "X\nB\nA\nC"
    duplicate_ids = document(page(region("a"), region("a")), page(region("a")),
                             page(region("a", "a"), id=None))
    expected_lines = [line for p in duplicate_ids.page_layouts for r in p.regions for line in r.lines]
    mapped_lines = [m.line for c in LineAwareTextChunker().chunk_document(duplicate_ids).chunks
                    for m in c.mappings if m.line is not None]
    assert [id(line) for line in mapped_lines] == [id(line) for line in expected_lines]
    assert len({id(line) for line in mapped_lines}) == 5


def test_import_and_chunking_without_runtime_dependencies(tmp_path):
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run([sys.executable, "-I", "-S", "-c", f"""
import sys
sys.path.insert(0, {str(root)!r})
from types import SimpleNamespace as N
from people_gator.text import text_chunker_factory
line = N(id='line', transcription='OCR')
region = N(id='region', category='text', lines=[line])
page = N(id='page', reading_order=None, regions=[region])
document = N(page_layouts=[page])
assert text_chunker_factory({{}}).chunk_document(document).chunks[0].text == 'OCR'
assert not any(name in sys.modules for name in ('torch', 'cv2', 'numpy', 'openai', 'requests'))
"""], cwd=tmp_path, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("format", ["alto", "page"])
@pytest.mark.parametrize("page_count", [1, 2])
def test_real_xml_layouts(format, page_count, tmp_path, runtime_mode):
    if runtime_mode == "client":
        pytest.skip("XML layout loading requires processing extras")
    from people_gator.core.layout import PeopleGatorDocument

    fixtures = Path(__file__).parent / "resources" / "text_chunking"
    for index in range(page_count):
        (tmp_path / f"p{index}.xml").write_text((fixtures / f"input.{format}.xml").read_text())
    kwargs = {"alto_xmls_dir" if format == "alto" else "page_xmls_dir": str(tmp_path)}
    source = PeopleGatorDocument(**kwargs)
    snapshots = [(p.id, list(p.regions), [(r.id, [(l.id, l.transcription) for l in r.lines])
                  for r in p.regions]) for p in source.page_layouts]
    first = LineAwareTextChunker().chunk_document(source)
    assert first == LineAwareTextChunker().chunk_document(source)
    assert [c.text for c in first.chunks] == ["Čapek 😀\n Karel \nMarie"] * page_count
    for chunk, source_page in zip(first.chunks, source.page_layouts):
        assert chunk.page is source_page
        regions = {region.id: region for region in source_page.regions}
        expected_lines = [regions["r2"].lines[0], *regions["r1"].lines]
        mappings = [mapping for mapping in chunk.mappings if mapping.line is not None]
        assert [m.line.id for m in mappings] == ["l3", "l1", "l2"]
        for mapping, line in zip(mappings, expected_lines):
            assert mapping.line is line
            assert chunk.text[mapping.start:mapping.end] == line.transcription[mapping.line_start:mapping.line_end]
    assert snapshots == [(p.id, list(p.regions), [(r.id, [(l.id, l.transcription) for l in r.lines])
                         for r in p.regions]) for p in source.page_layouts]
    assert source.page_images == {}
