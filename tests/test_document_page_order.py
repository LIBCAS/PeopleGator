"""Page order is resolved from source filenames before any page processing."""

import json
import logging
from pathlib import Path
from unittest.mock import Mock

import pytest


@pytest.fixture(autouse=True)
def processing_only(runtime_mode):
    if runtime_mode == 'client':
        pytest.skip('Document XML loading requires processing extras')


@pytest.fixture(params=['alto', 'page'])
def xml_input(request, tmp_path):
    fmt = request.param
    directory = tmp_path / 'xml'
    directory.mkdir()
    source = (Path(__file__).parent / 'resources' / 'text_chunking' / f'input.{fmt}.xml').read_text(encoding='utf-8')
    for stem, page_id, name in [('archive.003', 'inside-A', 'Čapek'), ('A02', 'inside-B', 'Novák')]:
        xml_id = f'id_{page_id}.jpg' if fmt == 'alto' else f'{page_id}.jpg'
        page = source.replace('repeated-page', xml_id).replace('Čapek', name)
        (directory / f'{stem}.xml').write_text(page, encoding='utf-8')
    return directory, fmt, 'alto_xmls_dir' if fmt == 'alto' else 'page_xmls_dir'


@pytest.mark.parametrize('direct', [False, True])
def test_loads_metadata_order_with_original_identifiers_and_ocr(xml_input, tmp_path, monkeypatch, direct):
    from people_gator.core import layout
    from people_gator.text import text_chunker_factory

    directory, fmt, param = xml_input
    order = ['archive.003', 'A02']
    # Direct-load entry points retain the original suffix; the constructor retains
    # its existing JPEG normalization before matching per-page metadata.
    expected_ids = ['inside-A', 'inside-B']
    if direct:
        expected_ids = [f'{page_id}.jpg' for page_id in expected_ids]
    source_metadata = {
        'document': {'id': 'doc', 'name': 'Newspaper', 'library': 'archive'},
        'pages_metadata': {expected_ids[0]: {'label': 'front'}, expected_ids[1]: {'label': 'back'}},
        'page_order': order,
        'unrelated': {'scan_id': 3},
    }
    meta = tmp_path / 'metadata.json'
    meta.write_text(json.dumps(source_metadata), encoding='utf-8')
    read = Mock(wraps=json.load)
    monkeypatch.setattr(layout.json, 'load', read)
    if direct:
        doc = layout.PeopleGatorDocument(metadata_path=meta)
        loader = doc.from_altoxml if fmt == 'alto' else doc.from_pagexml
        loader(directory)
    else:
        loaded_images = []

        def load_page_image(document, page):
            assert page.metadata['people_gator_metadata'] == source_metadata['pages_metadata'][page.id]
            loaded_images.append(page.id)
            document.page_images[page.id] = page.id
            return page.id

        monkeypatch.setattr(layout.PeopleGatorDocument, 'load_page_image', load_page_image)
        doc = layout.PeopleGatorDocument(metadata_path=meta, page_images_dir='images',
                                         load_images=True, keep_images_in_memory=True, **{param: directory})
        assert loaded_images == expected_ids
        assert [(image, page.id) for image, page in doc.pages_iterator()] == [
            (page_id, page_id) for page_id in expected_ids]

    read.assert_called_once()
    assert (doc.id, doc.name, doc.library) == ('doc', 'Newspaper', 'archive')
    assert doc.source_metadata == source_metadata
    assert doc.page_order == order
    assert [page.id for page in doc.page_layouts] == expected_ids
    assert [page.metadata['people_gator_metadata']['label'] for page in doc.page_layouts] == ['front', 'back']
    chunks = list(text_chunker_factory({}).chunk_document(doc).chunks)
    assert [chunk.text for chunk in chunks] == ['Čapek 😀\n Karel \nMarie', 'Novák 😀\n Karel \nMarie']
    for page, chunk in zip(doc.page_layouts, chunks):
        assert chunk.page is page
        (line, start, end), = chunk.source_spans(0, 5)
        assert line is next(line for line in page.lines_iterator() if line.id == 'l3')
        assert (start, end) == (0, 5)


@pytest.mark.parametrize('metadata', [[], 'text', 1, True, None],
                         ids=['array', 'string', 'number', 'boolean', 'null'])
def test_rejects_non_object_document_metadata_root(tmp_path, metadata):
    from people_gator.core.layout import PeopleGatorDocument

    meta = tmp_path / 'metadata.json'
    meta.write_text('{"document": {"id": "original"}}', encoding='utf-8')
    doc = PeopleGatorDocument(metadata_path=meta)
    original_metadata = doc.source_metadata
    meta.write_text(json.dumps(metadata), encoding='utf-8')

    with pytest.raises(ValueError, match=r'^Document metadata JSON must be an object\.$'):
        doc.load_metadata()

    assert doc.source_metadata is original_metadata
    assert doc.id == 'original'


def test_fallback_sorts_filenames_and_preserves_input_metadata(xml_input, tmp_path, monkeypatch):
    from people_gator.core import layout

    directory, _, param = xml_input
    names = ['archive.003.xml', 'A02.xml', 'unrelated.txt']
    original_listdir = layout.os.listdir
    monkeypatch.setattr(layout.os, 'listdir',
                        lambda path: names if path == directory else original_listdir(path))
    meta = tmp_path / 'metadata.json'
    meta.write_text('{"extra": 1}', encoding='utf-8')
    doc = layout.PeopleGatorDocument(metadata_path=meta, **{param: directory})
    assert doc.page_order == ['A02', 'archive.003']
    assert [page.id for page in doc.page_layouts] == ['inside-B', 'inside-A']
    assert doc.source_metadata == {'extra': 1}


@pytest.mark.parametrize(('value', 'error', 'diagnostic'), [
    (None, 'must be an array', 'page_order must be an array'),
    ({}, 'must be an array', 'page_order must be an array'),
    ('archive.003', 'must be an array', 'page_order must be an array'),
    ([3], r'page_order\[0\]', 'page_order[0] must be a nonempty filename stem without a path'),
    ([''], r'page_order\[0\]', 'page_order[0] must be a nonempty filename stem without a path'),
    (['directory/archive.003'], 'without a path', 'page_order[0] must be a nonempty filename stem without a path'),
    ([r'directory\archive.003'], 'without a path', 'page_order[0] must be a nonempty filename stem without a path'),
    (['A02', 'A02'], "duplicate stem 'A02'", 'page_order[1] repeats a filename stem'),
    (['A02'], r"Missing stems: \['archive.003'\]", 'unknown stems: 0, missing stems: 1'),
    ([], 'Missing stems', 'unknown stems: 0, missing stems: 2'),
    (['A02', 'Archive.003'], r"Unknown stems: \['Archive.003'\]", 'unknown stems: 1, missing stems: 1'),
    (['A02', 'archive.003.xml'], r"Unknown stems: \['archive.003.xml'\]", 'unknown stems: 1, missing stems: 1'),
])
def test_rejects_bad_explicit_page_order_before_loading_xml(xml_input, tmp_path, value, error, diagnostic, caplog):
    from people_gator.core.layout import PageOrderError, PeopleGatorDocument

    directory, _, param = xml_input
    (directory / 'A02.xml').write_text('invalid XML')
    meta = tmp_path / 'metadata.json'
    meta.write_text(json.dumps({'page_order': value}), encoding='utf-8')
    with caplog.at_level(logging.ERROR), pytest.raises(PageOrderError, match=error):
        PeopleGatorDocument(metadata_path=meta, **{param: directory})

    assert diagnostic in caplog.text
    assert all(stem not in caplog.text for stem in ('A02', 'archive.003', 'Archive.003', 'directory'))


@pytest.mark.parametrize('explicit', [False, True])
def test_rejects_ambiguous_stems_before_loading_xml(xml_input, tmp_path, monkeypatch, explicit, caplog):
    from people_gator.core import layout

    directory, _, param = xml_input
    # Simulate a case-sensitive filesystem even when this test runs on Windows.
    original_listdir = layout.os.listdir
    monkeypatch.setattr(layout.os, 'listdir',
                        lambda path: ['A02.xml', 'A02.XML'] if path == directory else original_listdir(path))
    meta = tmp_path / 'metadata.json'
    meta.write_text(json.dumps({'page_order': ['A02']} if explicit else {}), encoding='utf-8')
    with caplog.at_level(logging.ERROR), pytest.raises(layout.PageOrderError, match="Ambiguous source XML stem 'A02'"):
        layout.PeopleGatorDocument(metadata_path=meta, **{param: directory})

    assert "ambiguous source XML filename stems" in caplog.text
    assert "A02" not in caplog.text


def test_empty_file_inputs_and_in_memory_layouts_keep_existing_order(xml_input, tmp_path):
    from people_gator.core.layout import PeopleGatorDocument, PeopleGatorPageLayout

    _, _, param = xml_input
    empty = tmp_path / 'empty'
    empty.mkdir()
    meta = tmp_path / 'metadata.json'
    meta.write_text('{"page_order": []}', encoding='utf-8')
    doc = PeopleGatorDocument(metadata_path=meta, **{param: empty})
    assert doc.page_order == doc.page_layouts == []
    layouts = [PeopleGatorPageLayout('z'), PeopleGatorPageLayout(None), PeopleGatorPageLayout('z')]
    doc = PeopleGatorDocument(page_layouts=layouts)
    assert doc.page_layouts is layouts
    assert doc.page_order == []
