"""Face embeddings through the configured pipeline and native checkpoints."""

from configparser import ConfigParser
from datetime import datetime
import json
from pathlib import Path
from unittest.mock import Mock

import pytest


MODEL = 'gaunernst/vit_small_patch8_gap_112.cosface_ms1mv3'
REFERENCE = [(38.2946, 51.6963), (73.5318, 51.5014), (56.0252, 71.7366),
             (41.5493, 92.3655), (70.7299, 92.2041)]


@pytest.fixture(autouse=True)
def processing_only(runtime_mode):
    if runtime_mode == 'client':
        pytest.skip('Face embeddings require the processing extras')


@pytest.fixture
def inference(monkeypatch):
    import timm
    import torch

    model = torch.nn.Linear(3, 512)

    def forward(pixels):
        assert not torch.is_grad_enabled()
        assert not model.training
        assert model.weight.device == pixels.device == torch.device('cpu')
        assert model.weight.dtype == pixels.dtype
        features = pixels.new_zeros((1, 512))
        features[0, 0] = 1
        features[0, 1] = 3 if pixels[0, 0, 50, 50] > 0 else -3
        return features

    model.forward = Mock(side_effect=forward)
    load = Mock(return_value=model)
    monkeypatch.setattr(timm, 'create_model', load)
    return load, model.forward


def config(**settings):
    ini = ConfigParser()
    ini['ENGINE_FACE_EMBEDDING'] = {'METHOD': 'FACE_EMBEDDING', 'MODEL': MODEL, **settings}
    return ini


def add_face(page, source, face_id, polygon, landmarks, name=None):
    from people_gator.core.layout import (
        PeopleGatorFaceMetadata, PeopleGatorFaceRegionLayout,
        PeopleGatorIdentity, PeopleGatorPageIdentity,
    )

    identity = PeopleGatorPageIdentity(f'person-{face_id}', f'mods-person-{face_id}',
                                       PeopleGatorIdentity(name, peoplegator_id=None))
    metadata = PeopleGatorFaceMetadata(face_id, f'mods-{face_id}', identity, *landmarks)
    face = PeopleGatorFaceRegionLayout(face_id, polygon, metadata, source, category='face')
    page.regions.append(face)
    return face


def test_configured_order_embeddings_and_checkpoint(tmp_path, monkeypatch, inference):
    import numpy as np
    from anno_page.core.embedding import ObjectEmbedding, ProcessingInfo
    from pero_ocr.core.layout import RegionLayout
    from people_gator import globals
    from people_gator.core import document_parser
    from people_gator.core.checkpoints import load_checkpoint
    from people_gator.core.layout import PeopleGatorDocument, PeopleGatorPageLayout, Position

    load, forward = inference
    polygon = np.array([(35, 45), (95, 45), (95, 115), (35, 115)])
    landmarks = [Position(x + 10, y + 15) for x, y in REFERENCE]
    first, second, no_faces = (PeopleGatorPageLayout(f'page-{i}', (150, 150)) for i in range(3))
    illustration = RegionLayout(id='source', polygon=polygon, category='illustration')
    first.regions.append(illustration)
    face = add_face(first, illustration, 'face-1', polygon, landmarks)
    other_face = add_face(second, None, 'face-2', polygon, [None] * 5, name='Named face')
    identity = other_face.face_metadata.page_identity.identity
    face.face_metadata.prompts.append({'prompt': 'original'})
    original_embeddings = face.embeddings
    existing = ObjectEmbedding(
        id='prior', tag_id=face.id, page_uuid=first.id, category='face', embedding=[1.0],
        processing_info=ProcessingInfo(datetime='2026-01-01T00:00:00Z', model='prior',
                                       decimal_places=None, precision='torch.float32'),
    )
    original_embeddings.append(existing)

    # The small patch lands at (50, 50) only after shifting by the landmarks.
    first_pixels = np.zeros((150, 150, 3), dtype=np.uint8)
    first_pixels[63:68, 58:63] = (0, 128, 255)
    second_pixels = np.zeros_like(first_pixels)
    doc = PeopleGatorDocument(id='doc', page_layouts=[first, second, no_faces],
                              page_images={first.id: first_pixels, second.id: second_pixels})
    without_embedding = document_parser.DocumentParser(ConfigParser(), 'cpu', tmp_path)
    assert without_embedding.process_document(doc) is doc
    load.assert_not_called()

    ini = ConfigParser()
    ini['ENGINE_Z_FIRST'] = {'METHOD': 'FACE_DETECTION_YOLO'}
    ini.read_dict(config())
    ini['ENGINE_A_LAST'] = {'METHOD': 'FACE_DETECTION_YOLO'}
    ini['PARSE_FOLDER'] = {'PROCESSING_CHECKPOINTS': str(tmp_path / 'checkpoints')}

    def check_stage(expected_calls):
        assert forward.call_count == expected_calls
        return doc

    before = Mock(side_effect=lambda _: check_stage(0))
    after = Mock(side_effect=lambda _: check_stage(2))
    monkeypatch.setattr(document_parser, 'FaceDetectionYoloEngine', Mock(side_effect=[
        Mock(process_document=before), Mock(process_document=after),
    ]))
    parser = document_parser.DocumentParser(ini, 'cpu', tmp_path)
    assert parser.process_document(doc) is doc
    before.assert_called_once_with(doc)
    after.assert_called_once_with(doc)
    load.assert_called_once_with(f'hf-hub:{MODEL}', pretrained=True)

    pixels = forward.call_args_list[0].args[0]
    assert pixels.shape == (1, 3, 112, 112)
    assert str(pixels.dtype) == 'torch.float32'
    assert pixels[0, :, 50, 50].tolist() == pytest.approx([1, 128 / 127.5 - 1, -1], abs=1e-7)
    assert face.embeddings is original_embeddings
    assert face.embeddings[0] is existing
    assert face.source_region is illustration and not illustration.embeddings
    assert face.face_metadata.left_eye_position is landmarks[0]
    assert face.face_metadata.prompts == [{'prompt': 'original'}]
    assert other_face.face_metadata.page_identity.identity is identity
    assert first.faces[0] is face and second.faces[0] is other_face

    for index, (page, region) in enumerate(((first, face), (second, other_face))):
        result = region.embeddings[-1]
        assert isinstance(result, ObjectEmbedding)
        assert result.id == f'uuid:{region.face_metadata.mods_uuid}'
        assert (result.tag_id, result.page_uuid, result.category, result.source) == (
            region.id, page.id, 'face', None,
        )
        assert len(result.embedding) == 512
        assert all(type(value) is float for value in result.embedding)
        assert np.linalg.norm(result.embedding) == pytest.approx(1)
        assert result.embedding[:2] == pytest.approx([1 / np.sqrt(10), (-1)**index * 3 / np.sqrt(10)])
        info = result.processing_info
        assert isinstance(info, ProcessingInfo)
        assert (info.system, info.version) == (globals.software_name, globals.software_version)
        assert (info.model, info.precision, info.decimal_places) == (MODEL, 'torch.float32', None)
        assert datetime.fromisoformat(info.datetime).utcoffset() is not None

    stage, = (tmp_path / 'checkpoints').glob('*/0002-FaceEmbeddingEngine')
    restored, info = load_checkpoint(stage)
    assert info['next_step'] == 2
    assert restored.page_layouts[0].faces[0].source_region is restored.page_layouts[0].regions[0]
    for original, reloaded in zip(doc.faces, restored.faces, strict=True):
        assert isinstance(reloaded.embeddings[-1], ObjectEmbedding)
        assert reloaded.embeddings == original.embeddings

    parser.engines[1].process_document(doc)
    assert len(face.embeddings) == 3 and face.embeddings[0] is existing
    load.assert_called_once()


@pytest.mark.parametrize(('method', 'failure'), [
    (method, failure)
    for method in ('OPENCV', 'DCGM')
    for failure in ('missing', 'nonfinite', 'duplicate', 'collinear', 'page-origin',
                    'source-origin', 'outside', 'no-transform', 'alignment-error')
])
def test_bbox_fallback_skips_empty_crop_and_honors_precision(
    tmp_path, monkeypatch, inference, method, failure,
):
    import cv2
    import numpy as np
    import torch
    from pero_ocr.core.layout import RegionLayout
    from people_gator.core.document_parser import DocumentParser
    from people_gator.core.layout import PeopleGatorDocument, PeopleGatorPageLayout, Position

    _, forward = inference
    landmarks = [Position(x, y) for x, y in REFERENCE]
    source = None
    if failure == 'missing':
        landmarks[0] = None
    elif failure == 'nonfinite':
        landmarks[0] = Position(float('nan'), 0)
    elif failure == 'duplicate':
        landmarks[0] = landmarks[1]
    elif failure == 'collinear':
        landmarks = [Position(x, 58) for x in range(40, 90, 10)]
    elif failure == 'page-origin':
        landmarks = [Position(x, y) for x, y in [(0, 0), (5, 6), (3, 7), (2, 8), (5, 8)]]
    elif failure == 'source-origin':
        source = RegionLayout(id='source', polygon=np.array([(20, 20), (110, 110)]))
        landmarks[0] = Position(20, 20)
    elif failure == 'outside':
        landmarks = [Position(x + 120, y) for x, y in REFERENCE]
    elif method == 'OPENCV':
        estimator = (Mock(return_value=(None, None)) if failure == 'no-transform'
                     else Mock(side_effect=cv2.error('alignment failed')))
        monkeypatch.setattr(cv2, 'estimateAffinePartial2D', estimator)
    elif failure == 'no-transform':
        # The source nose is exactly at the centroid, so DCGM cannot form all ratios.
        landmarks = [Position(x, y) for x, y in [(35, 40), (65, 40), (50, 50), (40, 60), (60, 60)]]
    else:
        monkeypatch.setattr(np.linalg, 'svd', Mock(side_effect=np.linalg.LinAlgError('SVD failed')))

    page = PeopleGatorPageLayout('page', (120, 120))
    polygon = np.array([(-3, 1), (6, 1), (6, 6), (-3, 6)])
    face = add_face(page, source, 'visible', polygon, landmarks)
    empty = add_face(page, None, 'outside', polygon - 10, [None] * 5)
    page_pixels = np.zeros((120, 120, 3), dtype=np.uint8)
    page_pixels[:6, :6] = (0, 0, 255)
    doc = PeopleGatorDocument(page_layouts=[page], page_images={page.id: page_pixels})
    parser = DocumentParser(config(ALIGNMENT_METHOD=method, PRECISION='BF16', DECIMAL_PLACES='1'), 'cpu', tmp_path)
    assert parser.process_document(doc) is doc
    forward.assert_called_once()
    pixels = forward.call_args.args[0]
    assert pixels.dtype == torch.bfloat16
    assert pixels[0, :, 50, 50].tolist() == [1, -1, -1]
    assert not empty.embeddings
    result, = face.embeddings
    assert result.embedding == [0.3, 0.9] + [0.0] * 510
    assert result.processing_info.precision == 'torch.bfloat16'
    assert result.processing_info.decimal_places == 1


@pytest.mark.parametrize('decimal_places', [None, 0])
def test_zero_decimal_places_warns_once_and_preserves_rounding(tmp_path, inference, caplog, decimal_places):
    import numpy as np
    from people_gator.core.document_parser import DocumentParser
    from people_gator.core.layout import PeopleGatorDocument, PeopleGatorPageLayout

    _, forward = inference
    forward.side_effect = lambda pixels: pixels.new_ones((1, 512))
    page = PeopleGatorPageLayout('page', (20, 20))
    polygon = np.array([(0, 0), (10, 0), (10, 10), (0, 10)])
    for name in ('first', 'second'):
        add_face(page, None, name, polygon, [None] * 5)
    doc = PeopleGatorDocument(page_layouts=[page],
                              page_images={page.id: np.zeros((20, 20, 3), dtype=np.uint8)})
    ini = config() if decimal_places is None else config(DECIMAL_PLACES=str(decimal_places))
    parser = DocumentParser(ini, 'cpu', tmp_path)
    assert parser.process_document(doc) is doc

    warnings = [record.getMessage() for record in caplog.records
                if record.name == 'people_gator.engines.embedding' and record.levelname == 'WARNING']
    if decimal_places == 0:
        assert warnings == ['DECIMAL_PLACES = 0 can round normalized face embeddings to all-zero vectors']
    else:
        assert warnings == []
    assert forward.call_count == len(page.faces) == 2
    expected = [0.0] * 512 if decimal_places == 0 else pytest.approx([1 / np.sqrt(512)] * 512)
    for face in page.faces:
        result, = face.embeddings
        assert result.processing_info.decimal_places == decimal_places
        assert result.embedding == expected


@pytest.mark.parametrize('method', ['OPENCV', 'DCGM'])
def test_empty_document_and_inference_failure(tmp_path, inference, method):
    import numpy as np
    from people_gator.core.document_parser import DocumentParser
    from people_gator.core.layout import PeopleGatorDocument, PeopleGatorPageLayout

    _, forward = inference
    parser = DocumentParser(config(ALIGNMENT_METHOD=method), 'cpu', tmp_path)
    empty = PeopleGatorDocument()
    assert parser.process_document(empty) is empty
    forward.assert_not_called()

    page = PeopleGatorPageLayout('page', (20, 20))
    polygon = np.array([(0, 0), (10, 0), (10, 10), (0, 10)])
    face = add_face(page, None, 'face-1', polygon, [None] * 5)
    doc = PeopleGatorDocument(page_layouts=[page],
                              page_images={page.id: np.zeros((20, 20, 3), dtype=np.uint8)})
    forward.side_effect = RuntimeError('model failed')
    with pytest.raises(RuntimeError, match='model failed'):
        parser.process_document(doc)
    forward.assert_called_once()
    assert not face.embeddings


@pytest.mark.parametrize(('method', 'size', 'shift', 'expected_bgr'), [
    ('DCGM', (112, 112), (0, 0), [[0, 0, 0], [214, 250, 50], [32, 168, 111],
                                [134, 232, 48], [179, 122, 240]]),
    ('DCGM', (96, 128), (8, -4), [[0, 0, 0], [57, 237, 76], [235, 174, 193],
                                [90, 236, 110], [150, 121, 158]]),
    ('OPENCV', (96, 128), (8, -4), None),
])
def test_selected_alignment_matches_reference(tmp_path, inference, method, size, shift, expected_bgr):
    import cv2
    import numpy as np
    from people_gator.core.document_parser import DocumentParser
    from people_gator.core.layout import PeopleGatorDocument, PeopleGatorPageLayout, Position

    _, forward = inference
    points = [(70, 139), (145, 105), (119, 152), (105, 187), (165, 179)]
    reference = np.array(REFERENCE, dtype=np.float32) + np.array(shift, dtype=np.float32)
    y, x = np.indices((260, 260))
    bgr = np.stack(((7*x+3*y)%256, (x+y)%256, (2*x+5*y)%256), axis=-1).astype(np.uint8)
    page = PeopleGatorPageLayout('page', bgr.shape[:2])
    polygon = np.array([(60, 95), (175, 95), (175, 195), (60, 195)])
    face = add_face(page, None, 'face', polygon, [Position(*point) for point in points])
    doc = PeopleGatorDocument(page_layouts=[page], page_images={page.id: bgr})
    ini = config(ALIGNMENT_METHOD=method, PRECISION='unrecognized')
    if size != (112, 112):
        ini['ENGINE_FACE_EMBEDDING'].update({
            'ALIGNMENT_SIZE': json.dumps(size),
            'ALIGNMENT_REFERENCE_LANDMARKS': json.dumps(reference.tolist()),
        })
    DocumentParser(ini, 'cpu', tmp_path).process_document(doc)
    tensor = forward.call_args.args[0]
    assert tensor.shape == (1, 3, size[1], size[0])
    assert str(tensor.dtype) == 'torch.float32'
    rgb = (tensor[0].permute(1, 2, 0).numpy() + 1) * 127.5

    if method == 'OPENCV':
        transform, _ = cv2.estimateAffinePartial2D(
            np.asarray(points, dtype=np.float32), reference, ransacReprojThreshold=float('inf'),
        )
        expected = cv2.warpAffine(bgr, transform, size, flags=cv2.INTER_CUBIC)
        np.testing.assert_allclose(rgb, expected[..., ::-1], atol=1e-4)
    else:
        # Golden samples from the DCGM service's affine crop and antialiased tensor resize.
        actual = rgb[[10, 78, 40, 56, 93], [14, 23, 45, 59, 90]]
        np.testing.assert_allclose(actual, np.array(expected_bgr)[:, ::-1], atol=1.01)
        if size == (112, 112):
            DocumentParser(config(), 'cpu', tmp_path).process_document(doc)
            np.testing.assert_array_equal(forward.call_args.args[0].numpy(), tensor.numpy())
            assert face.embeddings[-1].embedding == face.embeddings[-2].embedding


@pytest.mark.parametrize('method', ['OPENCV', 'DCGM'])
def test_landmark_at_page_origin_can_align(tmp_path, inference, method):
    import numpy as np
    from people_gator.core.document_parser import DocumentParser
    from people_gator.core.layout import PeopleGatorDocument, PeopleGatorPageLayout, Position

    _, forward = inference
    points = [Position(x - REFERENCE[0][0], y - REFERENCE[0][1] + 1) for x, y in REFERENCE]
    points[0] = Position(0, 0)
    page = PeopleGatorPageLayout('page', (100, 100))
    polygon = np.array([(0, 0), (40, 0), (40, 46), (0, 46)])
    add_face(page, None, 'face', polygon, points)
    bgr = np.zeros((100, 100, 3), dtype=np.uint8)
    bgr[:46, :40] = 255
    doc = PeopleGatorDocument(page_layouts=[page], page_images={page.id: bgr})
    DocumentParser(config(ALIGNMENT_METHOD=method), 'cpu', tmp_path).process_document(doc)
    rgb = forward.call_args.args[0]
    assert rgb[0, :, 15, 15].tolist() == [-1, -1, -1]


def test_enabling_example_uses_dcgm_without_rounding(tmp_path, inference):
    from people_gator.core.document_parser import DocumentParser

    path = Path(__file__).resolve().parents[1] / 'resources' / 'config.example.ini'
    lines = path.read_text().splitlines()
    section = lines.index('# [ENGINE_FACE_EMBEDDING]')
    enablement = lines[section:lines.index('', section)]
    ini = ConfigParser()
    ini.read_string('\n'.join(line.removeprefix('# ') for line in enablement))
    parser = DocumentParser(ini, 'cpu', tmp_path)
    assert parser.engines[0].alignment_method == 'DCGM'
    assert parser.engines[0].decimal_places is None


@pytest.mark.parametrize(('value', 'expected_dtype'), [
    ('FLOAT32', 'float32'), ('Fp32', 'float32'),
    ('Float16', 'float16'), ('FP16', 'float16'),
    ('BFloat16', 'bfloat16'), ('BF16', 'bfloat16'),
])
def test_config_get_dtype_accepts_case_insensitive_aliases(value, expected_dtype):
    import torch
    from people_gator.core.utils import config_get_dtype

    section = config(PRECISION=value)['ENGINE_FACE_EMBEDDING']
    result = config_get_dtype(section, 'PRECISION', fallback=torch.float64)
    assert str(result) == f'torch.{expected_dtype}'


@pytest.mark.parametrize('settings', [{}, {'PRECISION': 'unknown'}])
def test_config_get_dtype_uses_default_or_caller_fallback(settings):
    import torch
    from people_gator.core.utils import config_get_dtype

    section = config(**settings)['ENGINE_FACE_EMBEDDING']
    assert config_get_dtype(section, 'PRECISION') is torch.float32
    assert config_get_dtype(section, 'PRECISION', fallback=torch.float64) is torch.float64
