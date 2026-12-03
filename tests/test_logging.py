"""Observability and processing regressions using synthetic data and services."""

import configparser
import importlib
import json
import logging
import re
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from processing_fixtures import responses_result


@pytest.fixture
def processing(runtime_mode):
    if runtime_mode == "client":
        pytest.skip("Processing stack is outside client-only mode")
    return importlib.import_module("people_gator.core.layout")


@pytest.mark.parametrize("module_name", [
    "user_scripts.merge_document_entities",
    "processing_api.client", "processing_api.worker",
])
@pytest.mark.parametrize("existing", [False, True])
def test_repeated_logging_setup(module_name, existing, tmp_path, runtime_mode):
    if runtime_mode == "client" and module_name.startswith("user_scripts"):
        pytest.skip("Processing stack is outside client-only mode")
    if runtime_mode == "tool" and module_name.startswith("processing_api"):
        pytest.skip("DocAPI is outside tool-only mode")
    module = importlib.import_module(module_name)
    root = logging.getLogger()
    saved_handlers, saved_level = root.handlers[:], root.level
    root.handlers = []
    if existing:
        root.addHandler(logging.StreamHandler())
    try:
        kwargs = {"log_file_path": str(tmp_path / "worker.log")} if module_name.endswith("worker") else {}
        module.setup_logging("DEBUG", **kwargs)
        handlers = root.handlers[:]
        module.setup_logging("ERROR", **kwargs)
        assert root.handlers == handlers
        assert root.level == logging.ERROR
        assert len(handlers) == (2 if kwargs else 1)
        logging.getLogger(module_name).error("unique-test-record")
        if kwargs:
            assert (tmp_path / "worker.log").read_text().count("unique-test-record") == 1
    finally:
        for handler in root.handlers:
            handler.close()
        root.handlers = saved_handlers
        root.setLevel(saved_level)


@pytest.fixture
def processing_cli(processing):
    module = importlib.import_module("user_scripts.parse_folder")
    root = logging.getLogger()
    ultralytics = logging.getLogger("ultralytics")
    saved_handlers, saved_level = root.handlers[:], root.level
    saved_filters = ultralytics.filters[:]
    root.handlers = []
    try:
        yield module
    finally:
        for handler in root.handlers:
            handler.close()
        root.handlers = saved_handlers
        root.setLevel(saved_level)
        ultralytics.filters[:] = saved_filters


@pytest.mark.parametrize("existing", [False, True])
def test_processing_destinations_append_and_reinitialization(processing_cli, existing, tmp_path, capsys):
    path = tmp_path / "nested" / "logs" / "run.log"
    if existing:
        logging.getLogger().addHandler(logging.StreamHandler())
        path.parent.mkdir(parents=True)
        path.write_text("previous run\n", encoding="utf-8")

    processing_cli.setup_logging(log_file_path=path)
    processing_cli.setup_logging(log_file_path=path)
    project_logger = logging.getLogger("people_gator.test")
    third_party = logging.getLogger("dependency.test")
    for level in ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"):
        project_logger.log(logging.getLevelName(level), "project %s Ž", level)
        third_party.log(logging.getLevelName(level), "dependency %s", level)

    captured = capsys.readouterr()
    contents = path.read_text(encoding="utf-8")
    assert captured.out == ""
    for level in ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"):
        visible_on_console = int(level in {"WARNING", "ERROR", "CRITICAL"})
        assert captured.err.count(f"project {level} Ž") == visible_on_console
        assert captured.err.count(f"dependency {level}") == visible_on_console
        assert contents.count(f"project {level} Ž") == 1
        assert contents.count(f"dependency {level}") == visible_on_console
    assert re.search(r"\[DEBUG\|\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}\|test_logging.py:people_gator.test\]: project DEBUG Ž", contents)
    assert contents.startswith("previous run\n") == existing

    processing_cli.setup_logging()
    project_logger.error("console after disabling file logging")
    assert "console after disabling file logging" in capsys.readouterr().err
    assert path.read_text(encoding="utf-8") == contents
    assert not any(isinstance(handler, logging.FileHandler) for handler in logging.getLogger().handlers)


def test_ultralytics_logs_follow_processing_destinations(runtime_mode, tmp_path, monkeypatch):
    if runtime_mode == "client":
        pytest.skip("Processing stack is outside client-only mode")
    monkeypatch.setenv("YOLO_CONFIG_DIR", str(tmp_path / "ultralytics"))
    monkeypatch.setenv("YOLO_VERBOSE", "True")
    log_path = tmp_path / "processing.log"
    result = subprocess.run(
        [sys.executable, "-c", """
import logging
import sys
from user_scripts.parse_folder import setup_logging

setup_logging(console_logging_level="ERROR", log_file_path=sys.argv[1])
from ultralytics.utils import LOGGER

# Ultralytics installs its own stdout handler during import.
assert not LOGGER.propagate
assert any(handler.stream is sys.stdout for handler in LOGGER.handlers)
LOGGER.setLevel(logging.DEBUG)
for level in ("DEBUG", "INFO", "WARNING", "ERROR"):
    LOGGER.log(logging.getLevelName(level), "Ultralytics probe %s", level)
""", str(log_path)],
        capture_output=True, text=True,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout == ""
    contents = log_path.read_text(encoding="utf-8")
    assert contents.count(":ultralytics]: Ultralytics probe WARNING") == 1
    assert contents.count(":ultralytics]: Ultralytics probe ERROR") == 1
    assert result.stderr.count(":ultralytics]: Ultralytics probe ERROR") == 1
    assert "Ultralytics probe WARNING" not in result.stderr
    for level in ("DEBUG", "INFO"):
        assert f"Ultralytics probe {level}" not in contents
        assert f"Ultralytics probe {level}" not in result.stderr


@pytest.mark.parametrize("source", ["default", "ini", "cli"])
def test_processing_logging_precedence(processing_cli, source, tmp_path, monkeypatch, capsys):
    config = tmp_path / "config.ini"
    ini_log = tmp_path / "ini.log"
    cli_log = tmp_path / "cli.log"
    arguments = ["peoplegator", "--config", str(config)]
    if source == "default":
        config.write_text("", encoding="utf-8")
    else:
        config.write_text(
            "[PARSE_FOLDER]\nCONSOLE_LOGGING_LEVEL = INFO\nFILE_LOGGING_LEVEL = ERROR\n"
            f"LOG_FILE_PATH = {ini_log}\n",
            encoding="utf-8",
        )
    if source == "cli":
        arguments += ["--console-logging-level", "DEBUG", "--file-logging-level", "CRITICAL",
                      "--log-file-path", str(cli_log)]
    monkeypatch.setattr(sys, "argv", arguments)
    project_logger = logging.getLogger("people_gator.test")

    def process_document(document, **options):
        project_logger.debug("sample debug")
        project_logger.info("sample info")
        project_logger.warning("sample warning")
        project_logger.error("sample error")
        project_logger.critical("sample critical")
        return document

    monkeypatch.setattr(processing_cli, "load_document", Mock())
    monkeypatch.setattr(processing_cli, "create_document_parser",
                        Mock(return_value=SimpleNamespace(process_document=process_document)))
    assert processing_cli.main() == 0

    captured = capsys.readouterr()
    assert captured.out == ""
    assert "sample warning" in captured.err
    assert ("sample info" in captured.err) == (source != "default")
    assert ("sample debug" in captured.err) == (source == "cli")
    assert ini_log.exists() == (source == "ini")
    assert cli_log.exists() == (source == "cli")
    if source != "default":
        contents = (ini_log if source == "ini" else cli_log).read_text(encoding="utf-8")
        assert "sample warning" not in contents
        assert "sample critical" in contents
        assert ("sample error" in contents) == (source == "ini")


@pytest.mark.parametrize("failure", ["create_directory", "open_file"])
def test_unavailable_processing_log_stops_before_processing(
        processing_cli, failure, tmp_path, monkeypatch):
    config = tmp_path / "config.ini"
    config.write_text("", encoding="utf-8")
    blocked = tmp_path / "blocked"
    if failure == "create_directory":
        blocked.write_text("ordinary file", encoding="utf-8")
        path = blocked / "processing.log"
    else:
        blocked.mkdir()
        path = blocked
    monkeypatch.setattr(sys, "argv", ["peoplegator", "--config", str(config), "--log-file-path", str(path)])
    load_document = Mock()
    monkeypatch.setattr(processing_cli, "load_document", load_document)

    with pytest.raises(SystemExit, match=f"Cannot open processing log {str(path)!r}"):
        processing_cli.main()
    load_document.assert_not_called()


def test_legacy_processing_logging_option_is_rejected(processing_cli, monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["peoplegator", "--config", "config.ini", "--logging-level", "INFO"])
    with pytest.raises(SystemExit) as exc:
        processing_cli.main()
    assert exc.value.code == 2
    assert "unrecognized arguments: --logging-level INFO" in capsys.readouterr().err


def test_document_milestones_and_engine_order(processing, caplog):
    from people_gator.core.document_parser import DocumentParser

    config = configparser.ConfigParser()
    parser = DocumentParser(config, "cpu", ".")
    document = processing.PeopleGatorDocument(id="doc-1")
    calls = []

    class Engine:
        def process_document(self, document):
            calls.append(self)
            return document

    parser.engines = [Engine(), Engine()]
    with caplog.at_level(logging.DEBUG):
        assert parser.process_document(document, import_from_app=True) is document
    assert calls == parser.engines
    assert "doc-1: 0 pages, 2 engines" in caplog.text
    assert "has no pages" in caplog.text
    assert "DB_API is not configured" in caplog.text
    assert "Completed processing document doc-1" in caplog.text
    assert [r.levelno for r in caplog.records if "processing document" in r.message.lower()] == [logging.INFO, logging.INFO]


@pytest.mark.parametrize("count", [0, 1, 3])
@pytest.mark.parametrize("level", [logging.INFO, logging.DEBUG])
def test_detection_preserves_coordinates_and_counts(processing, count, level, caplog):
    import numpy as np
    from people_gator.engines.face_detection import FaceDetectionYoloEngine

    engine = object.__new__(FaceDetectionYoloEngine)
    engine.categories = ["photograph"]
    engine.uuid_service = lambda: "fixed-uuid"
    source = SimpleNamespace(id="photo", category="photograph", get_polygon_bounding_box=lambda: (10, 20, 50, 60))
    empty = SimpleNamespace(id="empty", category="photograph", get_polygon_bounding_box=lambda: (0, 0, 0, 0))
    filtered = SimpleNamespace(id="text", category="text")
    page = processing.PeopleGatorPageLayout(id="P1", page_size=(80, 80))
    page.regions = [source, empty, filtered]
    tensor = lambda data: SimpleNamespace(cpu=lambda: np.array(data))
    result = SimpleNamespace(
        boxes=SimpleNamespace(data=tensor([[1, 2, 9, 10, .8, 0]] * count)),
        keypoints=SimpleNamespace(data=tensor([[[2, 3, 1]] * 5] * count)),
    )
    engine.detect_faces = Mock(return_value=[result])
    with caplog.at_level(level):
        assert engine.process_page(np.zeros((80, 80, 3), dtype=np.uint8), page) is page
    assert len(page.faces) == count
    for face in page.faces:
        assert face.get_polygon_bounding_box() == (11, 22, 19, 30)
        assert face.face_metadata.left_eye_position.to_json() == {"x": 12, "y": 23}
        assert face.source_region is source
    if level == logging.DEBUG:
        assert "P1: 1 eligible regions, 1 empty crops skipped" in caplog.text
        assert f"detected {count} faces" in caplog.text
    else:
        assert not caplog.records


def test_no_eligible_detection_regions(processing, caplog):
    import numpy as np
    from people_gator.engines.face_detection import FaceDetectionYoloEngine

    engine = object.__new__(FaceDetectionYoloEngine)
    engine.categories = None
    engine.detect_faces = Mock()
    page = processing.PeopleGatorPageLayout(id="empty-page")
    with caplog.at_level(logging.DEBUG):
        assert engine.process_page(np.zeros((5, 5, 3)), page) is page
    engine.detect_faces.assert_not_called()
    assert "empty-page: no eligible nonempty regions" in caplog.text


@pytest.mark.parametrize("failure", ["http", "model", "json"])
def test_database_failures_are_safe(processing, caplog, failure):
    from people_gator.core.db import DatabaseApiService

    secret = "secret-token-personal-payload"
    service = object.__new__(DatabaseApiService)
    service.api_url = "https://example.invalid"
    response = Mock(status_code=503 if failure == "http" else 200, text=secret)
    response.json.return_value = {"private": secret}
    service.connector = Mock()
    service.connector.get.return_value = response
    model = Mock(side_effect=ValueError(secret)) if failure == "model" else None
    with caplog.at_level(logging.DEBUG):
        if failure == "json":
            response.json.side_effect = ValueError(secret)
            with pytest.raises(ValueError, match=secret):
                service.search_entities(secret)
        else:
            assert service.search_entities(secret, response_model=model) is None
    assert secret not in caplog.text
    assert "Database" in caplog.text
    assert any(r.levelno >= logging.WARNING for r in caplog.records)


@pytest.mark.parametrize("failure", ["network", "json", "schema"])
def test_llm_failures_are_safe_and_keep_retry_semantics(processing, monkeypatch, caplog, failure):
    from people_gator.engines import llm

    secret = "secret-person-and-api-key"
    request = Mock()
    if failure == "network":
        request.side_effect = RuntimeError(secret)
    else:
        request.return_value = responses_result(status='completed', output_text=secret if failure == "json" else '{"private": "' + secret + '"}')
    monkeypatch.setattr(llm, "OpenAI", Mock(return_value=SimpleNamespace(responses=SimpleNamespace(create=request))))
    schema = {"type": "object", "required": ["missing"]} if failure == "schema" else None
    with caplog.at_level(logging.DEBUG):
        result = llm.LLMPrompter._send_request("https://example.invalid", secret, {}, 2, schema)
    # A decoded dictionary survives schema failure in the existing implementation.
    assert result == ({"private": secret} if failure == "schema" else None)
    assert request.call_count == 2
    assert secret not in caplog.text
    assert "exhausted 2 attempts" in caplog.text
    assert "LLM request completed" not in caplog.text


def test_llm_success_after_retry(processing, monkeypatch, caplog):
    from people_gator.engines import llm

    request = Mock(side_effect=[RuntimeError("private"), responses_result(status='completed', output_text='```json\n{"ok": true}\n```')])
    monkeypatch.setattr(llm, "OpenAI", Mock(return_value=SimpleNamespace(responses=SimpleNamespace(create=request))))
    with caplog.at_level(logging.DEBUG):
        assert llm.LLMPrompter._send_request("https://example.invalid", "secret", {}, 2, None) == {"ok": True}
    assert "LLM request completed" in caplog.text
    assert "private" not in caplog.text


@pytest.mark.parametrize("count", [0, 1, 3])
def test_matching_candidates_preserve_identity(processing, count, caplog):
    from people_gator.engines.entity_matching import EntityMatchingEngine

    from anno_page.core.layout import AnnoPageRegionLayout
    from anno_page.core.metadata import GraphicalObjectMetadata

    source = AnnoPageRegionLayout("image", None, graphical_metadata=GraphicalObjectMetadata(
        "image", "MODS_IMAGE", title="Czech writer"))
    face = processing.PeopleGatorFaceRegionLayout("face1", None, None, source)
    identity = processing.PeopleGatorIdentity("private-name", None)
    face.face_metadata = processing.PeopleGatorFaceMetadata("face1", "MODS_FACE", SimpleNamespace(identity=identity), *[processing.Position(0, 0) for _ in range(5)])
    page = processing.PeopleGatorPageLayout("P1", (100, 100))
    page.regions = [face]
    engine = object.__new__(EntityMatchingEngine)
    candidates = [{"entity_id": str(i), "entity_type": "person", "name": "private-name",
                   "description": "Czech writer", "aliases": []} for i in range(count)]
    engine.db_api_service = Mock()
    engine.db_api_service.search_entities.return_value = {"items": candidates}
    engine.db_api_service.get_entity_info.side_effect = lambda i: candidates[int(i)]
    engine.db_api_service.create_entity.return_value = {"entity_id": "new"}
    action = "create" if count == 0 else "select" if count == 1 else "unresolved"
    engine.llm_prompter = Mock(return_value=dict(
        action=action, source_is_person=True, item_id=0 if count == 1 else None,
        name="private-name" if count != 3 else None, reason="Supplied source evidence",
        short_description="Český spisovatel." if count == 1 else "",
        description="Byl českým spisovatelem." if count == 1 else ""))
    with caplog.at_level(logging.DEBUG):
        assert engine.process_page(page) is page
    assert identity.peoplegator_id == ("new" if count == 0 else "0" if count == 1 else None)
    assert f"{count} candidate entities" in caplog.text
    assert "private-name" not in caplog.text


def test_assignment_updates_and_missing_results(processing, caplog):
    from people_gator.engines.face_assignment import (
        LLMFaceAssignmentEngine, LLMBatchFaceAssignmentEngine,
        FaceAssignmentData, FaceAssignmentResult, BatchFaceAssignmentData,
        BatchFaceAssignmentResult, BatchFaceAssignmentResultItem,
    )

    identity = processing.PeopleGatorIdentity("before", None)
    face = SimpleNamespace(id="f1", face_metadata=processing.PeopleGatorFaceMetadata("f1", "MODS_FACE", SimpleNamespace(identity=identity), *[processing.Position(0, 0) for _ in range(5)]))
    page = SimpleNamespace(id="P1")
    single = object.__new__(LLMFaceAssignmentEngine)
    data = FaceAssignmentData(face, None, (10, 20), None)
    with caplog.at_level(logging.DEBUG):
        assert single.update_layout(page, [data]) is page
    assert identity.name == "before"
    data.result = FaceAssignmentResult(name_normalized="after", name_in_text=None)
    single.update_layout(page, [data])
    assert identity.name == "after"
    batch = object.__new__(LLMBatchFaceAssignmentEngine)
    data = BatchFaceAssignmentData(faces=[{"id": 0, "coordinates": (10, 20)}], face_regions=[face])
    batch.update_layout([data])
    assert identity.name == "after"
    data.result = BatchFaceAssignmentResult(faces=[BatchFaceAssignmentResultItem(id=0, coordinates=[10, 20], name_normalized="batch", name_in_text=None)])
    batch.update_layout([data])
    assert identity.name == "batch"
    assert "after" not in caplog.text and "before" not in caplog.text


@pytest.mark.parametrize("exit_status", [0, 7])
def test_worker_completion_keeps_response_contract(exit_status, monkeypatch, caplog, runtime_mode, tmp_path):
    if runtime_mode == "tool":
        pytest.skip("DocAPI is outside tool-only mode")
    from processing_api import worker

    process = Mock(returncode=exit_status)
    process.communicate.return_value = ("private-stdout", "secret-token")
    monkeypatch.setattr(worker.subprocess, "Popen", Mock(return_value=process))
    instance = object.__new__(worker.PeopleGatorWorker)
    instance.device = "cpu"
    instance.gpu_id = None
    job = SimpleNamespace(id="job1", alto_required=False, page_required=False, meta_json_required=False, engine_settings={}, images=[])
    with caplog.at_level(logging.DEBUG):
        result = instance.process_job(job, None, "images", str(tmp_path / "results"), engine_dir="engine")
    expected = worker.WorkerResponse.ok() if exit_status == 0 else worker.WorkerResponse.fail(
        f"peoplegator processing for job job1 failed with return code {exit_status}"
    )
    assert result == expected
    assert "job1" in caplog.text
    assert (f"exit status {exit_status}" if exit_status == 0 else f"return code {exit_status}") in caplog.text
    assert "private-stdout" not in caplog.text and "secret-token" not in caplog.text
    assert any(r.levelno == (logging.INFO if exit_status == 0 else logging.ERROR) and ("exit status" in r.message or "return code" in r.message) for r in caplog.records)


def test_worker_arguments_never_logged(monkeypatch, caplog, runtime_mode):
    if runtime_mode == "tool":
        pytest.skip("DocAPI is outside tool-only mode")
    from processing_api import worker

    monkeypatch.setattr("sys.argv", ["worker", "--api-key", "secret-token"])
    with caplog.at_level(logging.DEBUG):
        assert worker.parse_arguments().api_key == "secret-token"
    assert "secret-token" not in caplog.text


def test_populated_xml_is_independent_of_logging_level(processing, caplog):
    import numpy as np
    from lxml import etree as ET
    from pero_ocr.core.layout import ALTOVersion

    identity = processing.PeopleGatorIdentity("Synthetic Person", "entity-1")
    page_identity = processing.PeopleGatorPageIdentity("person_001", "MODS_PERSON_0001", identity, creation_date_time="2026-01-01T00:00:00Z")
    metadata = processing.PeopleGatorFaceMetadata(
        "face_001", "MODS_FACE_0001", page_identity,
        *[processing.Position(12, 23) for _ in range(5)],
        creation_date_time="2026-01-01T00:00:00Z",
    )
    face = processing.PeopleGatorFaceRegionLayout(
        "face_001", np.array([[10, 20], [10, 40], [30, 40], [30, 20], [10, 20]]),
        metadata, None, category="face", detection_confidence=.8,
    )
    outputs = []
    for level in (logging.WARNING, logging.DEBUG):
        with caplog.at_level(level):
            page = ET.Element("Page")
            face.to_pagexml(page)
            root = ET.Element("alto", nsmap={None: "http://www.loc.gov/standards/alto/ns-v4#"})
            layout = ET.SubElement(root, "Layout")
            alto_page = ET.SubElement(layout, "Page", ID="P1")
            print_space = ET.SubElement(alto_page, "PrintSpace")
            coords = face.to_altoxml(print_space, None, 0, (0, 0, 0, 0), ALTOVersion.ALTO_v4_4)
            outputs.append((ET.tostring(page), ET.tostring(root), coords))
    assert outputs[0] == outputs[1]
    page = ET.fromstring(outputs[0][0])
    assert page.find("ImageRegion/Coords").get("points") == "10,20 10,40 30,40 30,20 10,20"
    root = ET.fromstring(outputs[0][1])
    assert root.xpath("//*[local-name()='ComposedBlock']/@TAGREFS") == ["face_001"]
    assert root.xpath("//*[local-name()='nameIdentifier']/text()") == ["uuid:entity-1"]
    assert root.xpath("//*[local-name()='points']/@x") == ["12.00"] * 5
    assert outputs[0][2] == (40, 30, 0, 0)


def test_import_export_keeps_app_contract(processing, monkeypatch, caplog):
    from people_gator.core import document_parser
    import numpy as np

    image = np.zeros((10, 10, 3), dtype=np.uint8)
    page = processing.PeopleGatorPageLayout(id="P1", page_size=(10, 10))
    document = processing.PeopleGatorDocument(
        id="doc1", name="private-document-title", library="library1",
        page_layouts=[page], page_images={"P1": image},
    )
    service = Mock()
    service.get_document_info.return_value = {"source_id": "document-source"}
    service.get_page_info.return_value = {"source_id": "page-source"}
    service.get_face_models.return_value = None
    service.get_faces_for_page.return_value = {"items": [{"entity_id": None, "detection_id": "face1"}]}
    imported = processing.PeopleGatorFaceRegionLayout("face1", None, None, None)
    factory = Mock(return_value=imported)
    monkeypatch.setattr(processing.PeopleGatorFaceRegionLayout, "from_app_dict", factory)
    with caplog.at_level(logging.DEBUG):
        assert document_parser.import_document(document, service) is document
        assert document_parser.export_document(document, service) is None
    assert page.regions == [imported]
    factory.assert_called_once_with({"entity_id": None, "detection_id": "face1"}, None, page)
    service.create_face.assert_called_once_with(imported, "page-source", accepted_face_models=None)
    assert service.put_page_image.call_args.args[0] is image
    service.put_page_layout.assert_called_once_with(page.to_app_dict(), "page-source")
    assert "private-document-title" not in caplog.text
    assert "Finished import operations for document doc1" in caplog.text
    assert "Finished export operations for document doc1" in caplog.text


def test_authentication_failure_does_not_log_response(processing, monkeypatch, caplog):
    from people_gator.core.connector import Connector, AuthenticationError

    connector = Connector("private-user", "secret-password", "login", "refresh", [], login=False)
    connector.session = Mock()
    connector.session.post.return_value = SimpleNamespace(status_code=403, text="secret-response")
    with caplog.at_level(logging.DEBUG), pytest.raises(AuthenticationError):
        connector.login()
    assert "HTTP 403" in caplog.text
    assert not any(secret in caplog.text for secret in ("private-user", "secret-password", "secret-response"))


def test_single_assignment_request_contract(processing, caplog, tmp_path):
    from people_gator.engines.face_assignment import LLMFaceAssignmentEngine, FaceAssignmentData, FaceAssignmentResult

    identity = processing.PeopleGatorIdentity("before", None)
    face = SimpleNamespace(id="f1", face_metadata=processing.PeopleGatorFaceMetadata("f1", "MODS_FACE", SimpleNamespace(identity=identity), *[processing.Position(0, 0) for _ in range(5)]))
    data = FaceAssignmentData(face, None, (10, 20), None, context_text="private OCR")
    page = SimpleNamespace(id="P1")
    prompt = tmp_path / 'single-prompt.json'
    prompt.write_text(json.dumps({'user': '{{ face_coordinates }} {{ context_text }} {{ caption_text }}'}))
    config = configparser.ConfigParser()
    config.read_dict({'engine': {'PROMPT_TEMPLATE_PATH': str(prompt)}})
    engine = LLMFaceAssignmentEngine(config['engine'], 'cpu', str(tmp_path))
    engine.prepare_face_data = Mock(return_value=[data])
    engine.llm_prompter = Mock(return_value=None)
    with caplog.at_level(logging.DEBUG):
        assert engine.process_page(None, page) is page
    assert identity.name == "before"
    result = FaceAssignmentResult(name_normalized="after", name_in_text=None)
    engine.llm_prompter.return_value = result
    assert engine.process_page(None, page) is page
    assert identity.name == "after"
    assert engine.llm_prompter.call_args.kwargs["data"]["context_text"] == "private OCR"
    engine.llm_prompter.return_value = None
    assert engine.process_page(None, page) is page
    assert identity.name == "after"
    assert "private OCR" not in caplog.text


@pytest.mark.parametrize("parallel", [False, True])
def test_batch_assignment_page_requests(processing, parallel, caplog, tmp_path):
    from people_gator.engines.face_assignment import LLMBatchFaceAssignmentEngine, BatchFaceAssignmentData, BatchFaceAssignmentResult, BatchFaceAssignmentResultItem
    from people_gator.enums import ProcessingMode

    identity = processing.PeopleGatorIdentity("before", None)
    face = SimpleNamespace(id="f1", face_metadata=processing.PeopleGatorFaceMetadata("f1", "MODS_FACE", SimpleNamespace(identity=identity), *[processing.Position(0, 0) for _ in range(5)]))
    data = BatchFaceAssignmentData(faces=[{"id": 0, "coordinates": (10, 20)}], face_regions=[face])
    page = SimpleNamespace(id="P1")
    prompt = tmp_path / 'batch-prompt.json'
    prompt.write_text(json.dumps({'user': '{{ faces }} {{ context_text }} {{ caption_text }}'}))
    config = configparser.ConfigParser()
    config.read_dict({'engine': {'PROMPT_TEMPLATE_PATH': str(prompt)}})
    engine = LLMBatchFaceAssignmentEngine(config['engine'], 'cpu', str(tmp_path))
    engine.processing_mode = ProcessingMode.PAGE_PARALLEL if parallel else ProcessingMode.SEQUENTIAL
    engine.prepare_face_data = Mock(return_value=[data])
    result = BatchFaceAssignmentResult(faces=[BatchFaceAssignmentResultItem(id=0, coordinates=[10, 20], name_normalized="after", name_in_text=None)])
    engine.llm_prompter = Mock()
    engine.llm_prompter.process.return_value = result
    engine.llm_prompter.process_parallel.return_value = [result]
    with caplog.at_level(logging.DEBUG):
        assert engine.process_page(None, page) is page
    assert identity.name == "after"
    assert "P1: prepared 1 LLM assignment requests" in caplog.text
    assert "after" not in caplog.text


def test_database_lookup_not_found_is_debug(processing, caplog):
    from people_gator.core.db import DatabaseApiService

    service = object.__new__(DatabaseApiService)
    service.api_url = "https://example.invalid"
    service.connector = Mock()
    service.connector.get.return_value = SimpleNamespace(status_code=404)
    with caplog.at_level(logging.DEBUG):
        assert service.get_document_info("doc1", "library1") is None
    assert "get_document_info: GET /api/v1/documents/lookup" in caplog.text
    assert "no matching record (HTTP 404)" in caplog.text
    assert all(record.levelno == logging.DEBUG for record in caplog.records)


def test_http_transport_failure_propagates_without_payload(processing, caplog):
    import requests
    from people_gator.core.connector import Connector

    connector = Connector("user", "password", "login", "refresh", [], login=False)
    connector.session = Mock()
    failure = requests.ConnectionError("secret-url-and-token")
    connector.session.get.side_effect = failure
    with caplog.at_level(logging.DEBUG), pytest.raises(requests.ConnectionError) as caught:
        connector.get("https://example.invalid")
    assert caught.value is failure
    assert "HTTP operation get failed (ConnectionError)" in caplog.text
    assert "secret-url-and-token" not in caplog.text


def test_llm_last_invalid_response_is_not_logged_as_success(processing, monkeypatch, caplog):
    from people_gator.engines import llm

    request = Mock(side_effect=[responses_result(status='completed', output_text="{}"), responses_result(status='completed', output_text='{"unexpected": true}')])
    monkeypatch.setattr(llm, "OpenAI", Mock(return_value=SimpleNamespace(responses=SimpleNamespace(create=request))))
    with caplog.at_level(logging.DEBUG):
        result = llm.LLMPrompter._send_request("https://example.invalid", "secret", {}, 2, {"type": "object", "additionalProperties": False})
    assert result == {"unexpected": True}  # Preserve the existing return contract.
    assert "exhausted 2 attempts" in caplog.text
    assert "LLM request completed" not in caplog.text


@pytest.mark.parametrize("page_count", [0, 3, 25])
def test_entity_merge_progress_at_info(processing, monkeypatch, caplog, page_count):
    from user_scripts import merge_document_entities as merge

    args = SimpleNamespace(
        config="config.ini", prompt="prompt.json", metadata="metadata.json",
        logging_level="INFO", api_url="https://example.invalid", api_key="secret-key",
        model="test-model", reasoning_effort="low", max_output_tokens=1000,
    )
    monkeypatch.setattr(merge, "parse_arguments", lambda: args)
    monkeypatch.setattr(merge, "setup_logging", Mock())
    monkeypatch.setattr(merge, "load_config", Mock(return_value={"DB_API": {}}))
    monkeypatch.setattr(merge, "load_prompt", Mock(return_value={"system": "", "user": ""}))
    monkeypatch.setattr(merge, "load_metadata", Mock(return_value={"document": {
        "id": "doc1", "name": "private-title", "library": "library1",
    }}))
    service = Mock()
    service.get_document_pages.return_value = {"items": [{"source_id": f"page-{i}"} for i in range(page_count)]}
    service.get_entities_for_page.return_value = {"items": [{"entity_id": "entity1"}, {"entity_id": "entity2"}]}
    monkeypatch.setattr(merge, "DatabaseApiService", Mock(return_value=service))
    monkeypatch.setattr(merge, "LLMPrompter", Mock())
    monkeypatch.setattr(merge, "evaluate_page_entities", Mock(return_value=SimpleNamespace(groups=[
        SimpleNamespace(entity_ids=[0, 1], long_description="private-description", short_description="private-name"),
    ])))
    with caplog.at_level(logging.INFO):
        assert merge.main() == 0
    assert f"Document doc1: merging entities across {page_count} pages" in caplog.text
    assert f"Document doc1 entity merging completed ({page_count} pages)" in caplog.text
    progress = [r.message for r in caplog.records if "processed" in r.message]
    assert len(progress) <= 10
    if page_count:
        assert progress[-1] == f"Document doc1: processed {page_count}/{page_count} pages"
    else:
        assert not progress
    assert service.merge_entities.call_count == page_count
    if page_count:
        service.merge_entities.assert_called_with(
            "entity1", ["entity2"], description="private-description", short_description="private-name",
        )
    for private in ("secret-key", "private-title", "private-name", "private-description", "page-0"):
        assert private not in caplog.text


@pytest.fixture
def diagnostic_db(processing):
    from people_gator.core.db import DatabaseApiService

    service = object.__new__(DatabaseApiService)
    service.api_url = "https://private-url@example.invalid"
    service.connector = Mock()
    return service


@pytest.mark.parametrize("operation, args, method, route, identifier, expected", [
    ("create_document", ("doc-3", "private-title", "lib"), "POST", "/api/v1/documents", "doc-3", 201),
    ("create_page", ("page-3", "doc-3", "lib"), "POST", "/api/v1/pages", "page-3", 201),
    ("create_text_mention", ("private-name", None, "source-3", "private-ocr"),
     "POST", "/api/v1/text-mentions", "source-3", 201),
    ("put_page_layout", ({"text": "private-ocr"}, "source-3"), "PUT", "/api/v1/pages/{page_id}/page-layout",
     "source-3", 200),
    ("get_entity_info", ("00000000-0000-0000-0000-000000000003",), "GET", "/api/v1/entities/{entity_id}",
     "00000000-0000-0000-0000-000000000003", 200),
    ("delete_face", ("detection-3",), "DELETE", "/api/v1/faces/{detection_id}", "detection-3", 204),
    ("merge_entities", ("00000000-0000-0000-0000-000000000003", ["entity-4"], "private-desc"),
     "POST", "/api/v1/entities/{target_entity_id}:merge-batch", "00000000-0000-0000-0000-000000000003", 200),
])
def test_database_rejection_uses_known_fields_and_never_renders_the_body(
        diagnostic_db, caplog, operation, args, method, route, identifier, expected):
    response = Mock(status_code=422)
    response.json.return_value = {"detail": [
        {"loc": ["body", "entity_id"], "type": "uuid_parsing", "msg": "private-msg", "input": "private-input"},
        {"loc": ["body", "private-key"], "type": "private-type", "ctx": {"value": "private-context"}},
        {"loc": ["body", "embeddings", 0, "vector"], "type": "missing"},
    ]}
    send = getattr(diagnostic_db.connector, method.lower())
    send.return_value = response
    with caplog.at_level(logging.DEBUG):
        result = getattr(diagnostic_db, operation)(*args)
    assert result is (False if method == "DELETE" else None)
    send.assert_called_once()
    assert f"{operation}: {method} {route}" in caplog.text
    assert identifier in caplog.text
    assert f"HTTP 422 rejected (expected {expected})" in caplog.text
    assert "field=body.entity_id type=uuid_parsing" in caplog.text
    assert "field=body.embeddings.0.vector type=missing" in caplog.text
    assert "private-" not in caplog.text


@pytest.mark.parametrize("body", [None, "private-html", {"detail": "private-text"}, {"detail": ["private-value"]}])
def test_database_rejection_without_safe_details_preserves_failure_result(diagnostic_db, caplog, body):
    response = Mock(status_code=500)
    response.json.return_value = body
    if isinstance(body, str):
        response.json.side_effect = ValueError(body)
    diagnostic_db.connector.put.return_value = response
    assert diagnostic_db.put_page_layout({}, "source-1") is None
    assert "HTTP 500 rejected (expected 200); no safe server error details available" in caplog.text
    assert "private-" not in caplog.text


@pytest.mark.parametrize("failure", ["transport", "authentication", "serialize", "decode", "shape", "model"])
def test_database_distinguishes_failure_stages(diagnostic_db, caplog, failure):
    import requests
    from people_gator.core.connector import AuthenticationError
    from people_gator.core.db import FaceModelListResponse

    response = Mock(status_code=200)
    diagnostic_db.connector.get.return_value = response
    error, stage = {
        "transport": (requests.ConnectionError("private-url"), "HTTP transport failed"),
        "authentication": (AuthenticationError("private-response"), "authentication failed"),
        "serialize": (requests.exceptions.InvalidJSONError("private-value"), "request JSON serialization failed"),
        "decode": (ValueError("private-invalid-json"), "invalid JSON response"),
        "shape": (None, "invalid response shape/model"),
        "model": (None, "field=items.0.embedding_dim type=missing"),
    }[failure]
    with caplog.at_level(logging.DEBUG):
        if error is not None:
            fail_at = response.json if failure == "decode" else diagnostic_db.connector.get
            fail_at.side_effect = error
            with pytest.raises(type(error)) as caught:
                diagnostic_db.get_face_models(response_model=FaceModelListResponse)
            assert caught.value is error
        else:
            response.json.return_value = [] if failure == "shape" else {"items": [{"model_stub": "private-value"}]}
            assert diagnostic_db.get_face_models(response_model=FaceModelListResponse) is None
    diagnostic_db.connector.get.assert_called_once_with("https://private-url@example.invalid/api/v1/face-models")
    assert "get_face_models: GET /api/v1/face-models" in caplog.text
    assert stage in caplog.text
    assert "private-" not in caplog.text


def test_import_summary_counts_skipped_pages_and_faces(processing, caplog, monkeypatch):
    from people_gator.core.document_parser import import_document

    pages = [processing.PeopleGatorPageLayout(id=key, page_size=(10, 10)) for key in ("missing", "page-2", "empty")]
    document = processing.PeopleGatorDocument(id="doc-1", library="library", page_layouts=pages)
    service = Mock()
    service.get_page_info.side_effect = [None, {"source_id": "source-2"}, {"source_id": "source-3"}]
    service.get_faces_for_page.side_effect = [
        {"items": [{"entity_id": "entity-2"}, {"entity_id": None}]}, {"items": []},
    ]
    service.get_entity_info.return_value = None
    face = processing.PeopleGatorFaceRegionLayout("face-2", None, None, None)
    monkeypatch.setattr(processing.PeopleGatorFaceRegionLayout, "from_app_dict", Mock(return_value=face))

    with caplog.at_level(logging.DEBUG):
        assert import_document(document, service) is document
    assert pages[1].regions == [face]
    assert "page missing: app import skipped" in caplog.text
    assert "page page-2: skipped app face #1" in caplog.text
    assert "1 faces imported, 1 faces skipped, 1 pages skipped" in caplog.text
    assert not any(record.levelno >= logging.WARNING and "empty" in record.message for record in caplog.records)
