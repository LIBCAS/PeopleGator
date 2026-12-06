"""Verify standalone face embedding files through the local processing CLI."""

import json
import sys
from unittest.mock import Mock

import pytest


@pytest.fixture(autouse=True)
def processing_only(runtime_mode):
    if runtime_mode == 'client':
        pytest.skip('Face embedding export requires the processing extras')


@pytest.fixture
def document():
    import numpy as np
    from anno_page.core.embedding import ObjectEmbedding, ProcessingInfo
    from pero_ocr.core.layout import RegionLayout
    from people_gator.core.layout import (
        PeopleGatorDocument, PeopleGatorFaceMetadata, PeopleGatorFaceRegionLayout, PeopleGatorPageLayout,
    )

    first, second, empty = (PeopleGatorPageLayout(page_id) for page_id in ('page-1', 'stránka-2', 'empty'))
    polygon = np.array([(1, 1), (12, 1), (12, 10), (1, 10)])
    first_face, unembedded_face, second_face = (
        PeopleGatorFaceRegionLayout(
            face_id, polygon, PeopleGatorFaceMetadata(face_id, f'mods-{face_id}', None, *([None] * 5)),
            None, category='face',
        )
        for face_id in ('face-1', 'face-2', 'face-3')
    )
    illustration = RegionLayout(id='illustration', polygon=polygon, category='illustration')
    first.regions.extend([first_face, illustration, unembedded_face])
    second.regions.append(second_face)

    for index, (page, region, model) in enumerate([
        (first, first_face, 'model-a'),
        (first, first_face, 'unregistered-model'),
        (first, illustration, 'illustration-model'),
        (second, second_face, 'model-b'),
    ]):
        region.embeddings.append(ObjectEmbedding(
            id=f'uuid:{index}', tag_id=region.id, page_uuid=page.id, category=region.category,
            source='výřez', embedding=[index + 0.12345678901234567, -0.024],
            processing_info=ProcessingInfo(system='PeopleGator', version='test',
                                           datetime='2026-01-01T00:00:00Z', model=model,
                                           decimal_places=None, precision='torch.float32'),
        ))

    return PeopleGatorDocument(id='document', page_layouts=[first, second, empty])


@pytest.mark.parametrize('jsonlines', [False, True])
@pytest.mark.parametrize('destination', ['path', 'file'])
def test_cli_exports_all_face_embeddings(tmp_path, monkeypatch, document, destination, jsonlines):
    from user_scripts import parse_folder

    config = tmp_path / 'config.ini'
    config.write_text('', encoding='utf-8')
    target = tmp_path / 'output' / ('pages' if destination == 'path' else 'chosen-name')
    argv = ['peoplegator', '--config', str(config), f'--output-embeddings-{destination}', str(target)]
    if jsonlines:
        argv.append('--embeddings-jsonlines')
    monkeypatch.setattr(sys, 'argv', argv)
    monkeypatch.setattr(parse_folder, 'load_document', Mock(return_value=document))

    regions = [region for page in document.page_layouts for region in page.regions]
    original_lists = [region.embeddings for region in regions]
    original_records = [tuple(records) for records in original_lists]
    original_values = [[record.model_dump() for record in records] for records in original_records]
    expected_pages = [
        [record.model_dump() for face in page.faces for record in face.embeddings]
        for page in document.page_layouts
    ]

    assert parse_folder.main() == 0

    if destination == 'path':
        suffix = 'jsonl' if jsonlines else 'json'
        files = [target / f'{page.id}.{suffix}' for page in document.page_layouts]
        assert set(target.iterdir()) == set(files)
        expected = expected_pages
    else:
        files = [target]
        expected = [expected_pages[0] + expected_pages[1]]

    for path, records in zip(files, expected):
        raw = path.read_text(encoding='utf-8')
        if jsonlines:
            assert raw == '' or raw.endswith('\n')
            assert [json.loads(line) for line in raw.splitlines()] == records
        else:
            assert json.loads(raw) == records

    for region, embeddings, records, values in zip(regions, original_lists, original_records, original_values):
        assert region.embeddings is embeddings
        assert len(embeddings) == len(records)
        assert all(record is original for record, original in zip(embeddings, records))
        assert [record.model_dump() for record in embeddings] == values


@pytest.mark.parametrize('destination', ['path', 'file'])
@pytest.mark.parametrize('mode', ['ini', 'override', 'disabled', 'absent'])
def test_cli_embedding_destination_precedence(tmp_path, monkeypatch, document, destination, mode):
    from user_scripts import parse_folder

    config = tmp_path / 'config.ini'
    configured = tmp_path / 'configured'
    override = tmp_path / 'override'
    config.write_text(
        f'[PARSE_FOLDER]\nOUTPUT_EMBEDDINGS_{destination.upper()} = {configured}\n' if mode != 'absent' else '',
        encoding='utf-8',
    )
    argv = ['peoplegator', '--config', str(config), '--embeddings-jsonlines']
    if mode == 'override':
        argv.extend([f'--output-embeddings-{destination}', str(override)])
    elif mode == 'disabled':
        argv.append(f'--output-embeddings-{destination}=')
    monkeypatch.setattr(sys, 'argv', argv)
    monkeypatch.setattr(parse_folder, 'load_document', Mock(return_value=document))

    assert parse_folder.main() == 0
    if mode in ('ini', 'override'):
        selected = configured if mode == 'ini' else override
        assert set(tmp_path.iterdir()) == {config, selected}
        output = selected / 'page-1.jsonl' if destination == 'path' else selected
        assert json.loads(output.read_text(encoding='utf-8').splitlines()[0]) == document.faces[0].embeddings[0].model_dump()
    else:
        assert set(tmp_path.iterdir()) == {config}


@pytest.mark.parametrize('source', ['cli', 'ini', 'mixed'])
def test_cli_rejects_conflicting_embedding_destinations(tmp_path, monkeypatch, capsys, caplog, source):
    from user_scripts import parse_folder

    config = tmp_path / 'config.ini'
    directory = tmp_path / 'pages'
    output_file = tmp_path / 'embeddings.json'
    config.write_text(
        '[PARSE_FOLDER]\n'
        + (f'OUTPUT_EMBEDDINGS_PATH = {directory}\n' if source != 'cli' else '')
        + (f'OUTPUT_EMBEDDINGS_FILE = {output_file}\n' if source == 'ini' else ''),
        encoding='utf-8',
    )
    argv = ['peoplegator', '--config', str(config)]
    if source == 'cli':
        argv.extend(['--output-embeddings-path', str(directory)])
    if source != 'ini':
        argv.extend(['--output-embeddings-file', str(output_file)])
    monkeypatch.setattr(sys, 'argv', argv)
    create_parser = Mock()
    monkeypatch.setattr(parse_folder, 'create_document_parser', create_parser)

    if source == 'cli':
        with pytest.raises(SystemExit) as exc:
            parse_folder.main()
        assert exc.value.code == 2
        assert 'not allowed with argument' in capsys.readouterr().err
    else:
        assert parse_folder.main() == 2
        assert 'Choose only one embedding destination' in caplog.text
    create_parser.assert_not_called()
    assert set(tmp_path.iterdir()) == {config}


@pytest.mark.parametrize('metadata_option', ['cli', 'ini'])
def test_embedding_order_and_prompt_filenames_follow_resolved_pages(tmp_path, monkeypatch, document, metadata_option):
    from people_gator.core.document_parser import DocumentParser
    from people_gator.core.layout import PeopleGatorPageLayout
    from user_scripts import parse_folder

    pages = tmp_path / 'xml'
    pages.mkdir()
    for page in document.page_layouts[:2]:
        PeopleGatorPageLayout(page.id, (100, 100)).to_pagexml(pages / f'{page.id}.xml')
    meta = tmp_path / 'meta.json'
    order = ['stránka-2', 'page-1']
    meta.write_text(json.dumps({'page_order': order}), encoding='utf-8')
    output = tmp_path / 'embeddings.json'
    prompts = tmp_path / 'prompts'
    config = tmp_path / 'config.ini'
    config_text = '[PARSE_FOLDER]\n'
    argv = ['peoplegator', '--config', str(config), '--input-xml-path', str(pages),
            '--output-embeddings-file', str(output), '--output-face-prompts-path', str(prompts)]
    if metadata_option == 'cli':
        argv.extend(['--input-metadata-path', str(meta)])
    else:
        config_text += f'INPUT_METADATA_PATH = {meta}\n'
    config.write_text(config_text, encoding='utf-8')
    monkeypatch.setattr(sys, 'argv', argv)

    # Simulate the embeddings and prompts attached by processing, while loading
    # the actual source XML, metadata and page order through the CLI.
    faces_by_page = {p.id: p.faces for p in document.page_layouts}
    original_process_document = DocumentParser.process_document

    def process_document(parser, loaded, **options):
        for page in loaded.page_layouts:
            page.regions.extend(faces_by_page[page.id])
        return original_process_document(parser, loaded, **options)

    monkeypatch.setattr(DocumentParser, 'process_document', process_document)
    first, second = [faces_by_page[page_id][0] for page_id in order]
    first.face_metadata.prompts = [{'prompt': 'first page'}]
    second.face_metadata.prompts = [{'prompt': 'second page'}]

    assert parse_folder.main() == 0
    records = json.loads(output.read_text(encoding='utf-8'))
    assert [item['id'] for item in records] == [
        item.id for face in (first, second) for item in face.embeddings]
    saved = {path.name: json.loads(path.read_text(encoding='utf-8')) for path in prompts.iterdir()}
    assert saved == {
        'str%C3%A1nka-2_face-3.json': first.face_metadata.prompts,
        'page-1_face-1.json': second.face_metadata.prompts,
        'page-1_face-2.json': [],
    }
