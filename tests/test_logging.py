"""Observability and processing regressions using synthetic data and services."""

import configparser
import importlib
import json
import logging
import re
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import ANY, Mock, call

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
    if runtime_mode == "client" and module_name == "processing_api.worker":
        pytest.skip("DocAPI worker is outside client-only mode")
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
from people_gator.user_scripts.parse_folder import setup_logging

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


def test_document_milestones_and_engine_order(processing, caplog, monkeypatch):
    from people_gator.core import document_parser

    config = configparser.ConfigParser()
    parser = document_parser.DocumentParser(config, "cpu", ".")
    document = processing.PeopleGatorDocument(id="doc-1")
    calls = []
    clock_values = iter([10.0, 11.25, 30.0, 32.5])

    def read_clock():
        calls.append("clock")
        return next(clock_values)

    monkeypatch.setattr(document_parser, "perf_counter", read_clock)

    class Engine:
        def process_document(self, document):
            calls.append(self)
            return document

    parser.engines = [Engine(), Engine()]
    with caplog.at_level(logging.DEBUG):
        assert parser.process_document(document, import_from_app=True) is document
    assert calls == ["clock", parser.engines[0], "clock", "clock", parser.engines[1], "clock"]
    assert [(level, message) for _, level, message in caplog.record_tuples
            if "engine Engine completed" in message] == [
        (logging.INFO, "Document doc-1: engine Engine completed in 1.25 s"),
        (logging.INFO, "Document doc-1: engine Engine completed in 2.50 s"),
    ]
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
    document = processing.PeopleGatorDocument(
        page_layouts=[page], page_images={page.id: np.zeros((80, 80, 3), dtype=np.uint8)})
    with caplog.at_level(level):
        assert engine.process_document(document) is document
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
    document = processing.PeopleGatorDocument(
        page_layouts=[page], page_images={page.id: np.zeros((5, 5, 3))})
    with caplog.at_level(logging.DEBUG):
        assert engine.process_document(document) is document
    engine.detect_faces.assert_not_called()
    assert "empty-page: no eligible nonempty regions" in caplog.text


@pytest.mark.parametrize("failure", ["http", "model", "json"])
def test_database_failures_log_complete_response_without_request_data(processing, caplog, failure):
    from people_gator.core.db import DatabaseApiService

    secret = "private-request-query"
    body = "PeopleGatorApp returned the following detail:\n" + "é" * 4096 + "\nend of response"
    service = object.__new__(DatabaseApiService)
    service.api_url = "https://example.invalid"
    response = Mock(status_code=503 if failure == "http" else 200, text=body)
    response.json.return_value = {"items": []}
    service.connector = Mock()
    service.connector.get.return_value = response
    exception = ValueError("private-exception-detail")
    model = Mock(side_effect=exception) if failure == "model" else None
    with caplog.at_level(logging.DEBUG):
        if failure == "json":
            response.json.side_effect = exception
            with pytest.raises(ValueError) as caught:
                service.search_entities(secret)
            assert caught.value is exception
        else:
            assert service.search_entities(secret, response_model=model) is None
    service.connector.get.assert_called_once_with(
        "https://example.invalid/api/v1/search-entities", params={"query.text": secret})
    assert secret not in caplog.text
    assert "private-exception-detail" not in caplog.text
    record, = (r for r in caplog.records if r.levelno >= logging.WARNING)
    assert record.getMessage().endswith("; API response: " + body)
    assert response.json.call_count == (0 if failure == "http" else 1)


@pytest.mark.parametrize("failure", ["network", "json", "schema"])
def test_llm_failures_are_safe_and_keep_retry_semantics(processing, monkeypatch, caplog, failure):
    from people_gator.engines import llm

    secret = "secret-person-and-api-key"
    request = Mock()
    if failure == "network":
        request.side_effect = OSError(secret)
    else:
        request.return_value = responses_result(status='completed', output_text=secret if failure == "json" else '{"private": "' + secret + '"}')
    monkeypatch.setattr(llm, "OpenAI", Mock(return_value=SimpleNamespace(responses=SimpleNamespace(create=request))))
    schema = {"type": "object", "required": ["missing"]} if failure == "schema" else None
    with caplog.at_level(logging.DEBUG):
        result = llm.LLMPrompter._send_request(
            "https://example.invalid", secret, {}, 2, schema, output_tokens_multiplier=1.5)
    assert result is None
    assert request.call_count == 2
    assert secret not in caplog.text
    assert "exhausted 2 attempts" in caplog.text
    assert "LLM request completed" not in caplog.text


def test_llm_success_after_retry(processing, monkeypatch, caplog):
    from people_gator.engines import llm

    request = Mock(side_effect=[OSError("private"), responses_result(status='completed', output_text='```json\n{"ok": true}\n```')])
    monkeypatch.setattr(llm, "OpenAI", Mock(return_value=SimpleNamespace(responses=SimpleNamespace(create=request))))
    with caplog.at_level(logging.DEBUG):
        assert llm.LLMPrompter._send_request(
            "https://example.invalid", "secret", {}, 2, None, output_tokens_multiplier=1.5) == {"ok": True}
    assert "LLM request completed" in caplog.text
    assert "private" not in caplog.text


@pytest.mark.parametrize("count", [0, 1, 3])
def test_matching_candidates_preserve_identity(processing, count, caplog):
    from people_gator.engines.entity_matching import EntityMatchingEngine
    from processing_fixtures import UNKNOWN_PERSON_FIELDS
    from test_entity_matching import candidate

    from anno_page.core.layout import AnnoPageRegionLayout
    from anno_page.core.metadata import GraphicalObjectMetadata

    source = AnnoPageRegionLayout("image", None, graphical_metadata=GraphicalObjectMetadata(
        "image", "MODS_IMAGE", title="Czech writer"))
    face = processing.PeopleGatorFaceRegionLayout("face1", None, None, source)
    identity = processing.PeopleGatorIdentity("private-name", None)
    wrapper = processing.PeopleGatorPageIdentity("person_001", "MODS_PERSON_0001", identity)
    face.face_metadata = processing.PeopleGatorFaceMetadata(
        "face1", "MODS_FACE", wrapper, *[processing.Position(0, 0) for _ in range(5)])
    page = processing.PeopleGatorPageLayout("P1", (100, 100))
    page.regions = [face]
    engine = object.__new__(EntityMatchingEngine)
    candidates = [candidate(str(i), "private-name", aliases=[]) for i in range(count)]
    engine.db_api_service = Mock()
    engine.db_api_service.search_people.return_value = {"items": candidates}
    engine.db_api_service.get_person_info.side_effect = lambda i: candidates[int(i)]
    engine.db_api_service.create_person.return_value = candidate("new", "private-name", description="")
    action = "create" if count == 0 else "select" if count == 1 else "unresolved"
    engine.llm_prompter = Mock(return_value=dict(
        action=action, source_is_person=True, item_id=0 if count == 1 else None,
        name="private-name" if count != 3 else None, reason="Supplied source evidence",
        short_description="Český spisovatel." if count == 1 else "",
        description="Byl českým spisovatelem." if count == 1 else "", **UNKNOWN_PERSON_FIELDS))
    document = processing.PeopleGatorDocument(page_layouts=[page])
    with caplog.at_level(logging.DEBUG):
        assert engine.process_document(document) is document
    assert identity.peoplegator_id == ("new" if count == 0 else "0" if count == 1 else None)
    assert f"{count} candidate entities" in caplog.text
    assert "private-name" not in caplog.text


def test_assignment_updates_and_missing_results(processing, caplog):
    from people_gator.engines.face_assignment import (
        LLMFaceAssignmentEngine, LLMBatchFaceAssignmentEngine,
        FaceAssignmentData, FaceAssignmentResult, BatchFaceAssignmentData,
        BatchFaceAssignmentResult, BatchFaceAssignmentResultItem,
    )

    from test_entity_matching import face as add_face

    identity = processing.PeopleGatorIdentity("before", None)
    page = processing.PeopleGatorPageLayout("P1")
    face = add_face(page, identity)
    document = processing.PeopleGatorDocument(page_layouts=[page])
    identity_counts = document.identity_reference_counts()
    single = object.__new__(LLMFaceAssignmentEngine)
    data = FaceAssignmentData(face, None, (10, 20), None)
    with caplog.at_level(logging.DEBUG):
        assert single.update_layout(page, [data], document, identity_counts) is page
    assert identity.name == "before"
    data.result = FaceAssignmentResult(name_normalized="after", name_in_text=None)
    single.update_layout(page, [data], document, identity_counts)
    assert identity.name == "after"
    batch = object.__new__(LLMBatchFaceAssignmentEngine)
    data = BatchFaceAssignmentData(faces=[{"id": 0, "coordinates": (10, 20)}], face_regions=[face])
    batch.update_layout(page, [data], document, identity_counts)
    assert identity.name == "after"
    data.result = BatchFaceAssignmentResult(faces=[BatchFaceAssignmentResultItem(id=0, coordinates=[10, 20], name_normalized="batch", name_in_text=None)])
    batch.update_layout(page, [data], document, identity_counts)
    assert identity.name == "batch"
    assert "after" not in caplog.text and "before" not in caplog.text


@pytest.mark.parametrize("exit_status", [0, 7])
def test_worker_completion_keeps_response_contract(exit_status, monkeypatch, caplog, runtime_mode, tmp_path):
    if runtime_mode != "full":
        pytest.skip("DocAPI worker is outside this installation mode")
    from processing_api import worker

    process = Mock(returncode=exit_status)
    process.communicate.return_value = ("private-stdout", "secret-token")
    monkeypatch.setattr(worker.subprocess, "Popen", Mock(return_value=process))
    instance = object.__new__(worker.PeopleGatorWorker)
    instance.device = "cpu"
    instance.gpu_id = None
    job = SimpleNamespace(id="job1", alto_required=False, page_required=False, meta_json_required=False, engine_settings={}, images=[])
    with caplog.at_level(logging.DEBUG):
        result = instance.process_job(job, "images", str(tmp_path / "results"), engine_dir="engine")
    message = f"peoplegator processing for job job1 failed with return code {exit_status}"
    expected = worker.WorkerResponse.ok() if exit_status == 0 else worker.WorkerResponse.fail(
        final_log=message, final_log_user=message
    )
    assert result == expected
    assert "job1" in caplog.text
    assert (f"exit status {exit_status}" if exit_status == 0 else f"return code {exit_status}") in caplog.text
    assert "private-stdout" not in caplog.text and "secret-token" not in caplog.text
    assert any(r.levelno == (logging.INFO if exit_status == 0 else logging.ERROR) and ("exit status" in r.message or "return code" in r.message) for r in caplog.records)


def test_worker_arguments_never_logged(monkeypatch, caplog, runtime_mode):
    if runtime_mode != "full":
        pytest.skip("DocAPI worker is outside this installation mode")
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
    assert root.xpath("//*[local-name()='ComposedBlock']/@TAGREFS") == ["person_001 face_001"]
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
    assert service.get_page_info.call_args_list == [
        call("doc1", "P1", library="library1"),
        call("doc1", "P1", library="library1", allow_missing=True),
    ]
    factory.assert_called_once_with({"entity_id": None, "detection_id": "face1"}, None, page)
    service.create_face.assert_called_once_with(imported, "page-source", accepted_face_models=None)
    assert service.put_page_image.call_args.args[0] is image
    service.put_page_layout.assert_called_once_with(page.to_app_dict(), "page-source")
    assert "private-document-title" not in caplog.text
    assert "Document doc1 page P1: imported face face1" in caplog.text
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

    from test_entity_matching import face as add_face

    identity = processing.PeopleGatorIdentity("before", None)
    page = processing.PeopleGatorPageLayout(id="P1")
    face = add_face(page, identity)
    data = FaceAssignmentData(face, None, (10, 20), None, context_text="private OCR")
    document = processing.PeopleGatorDocument(page_layouts=[page], page_images={page.id: None})
    prompt = tmp_path / 'single-prompt.json'
    prompt.write_text(json.dumps({'user': '{{ face_coordinates }} {{ context_text }} {{ caption_text }}'}))
    config = configparser.ConfigParser()
    config.read_dict({'engine': {'PROMPT_TEMPLATE_PATH': str(prompt)}})
    engine = LLMFaceAssignmentEngine(config['engine'], 'cpu', str(tmp_path))
    engine.prepare_face_data = Mock(return_value=[data])
    engine.llm_prompter = Mock(return_value=None)
    with caplog.at_level(logging.DEBUG):
        assert engine.process_document(document) is document
    assert identity.name == "before"
    result = FaceAssignmentResult(name_normalized="after", name_in_text=None)
    engine.llm_prompter.return_value = result
    assert engine.process_document(document) is document
    assert identity.name == "after"
    assert engine.llm_prompter.call_args.kwargs["data"]["context_text"] == "private OCR"
    engine.llm_prompter.return_value = None
    assert engine.process_document(document) is document
    assert identity.name == "after"
    assert "private OCR" not in caplog.text


@pytest.mark.parametrize("parallel", [False, True])
def test_batch_assignment_page_requests(processing, parallel, caplog, tmp_path):
    from people_gator.engines.face_assignment import LLMBatchFaceAssignmentEngine, BatchFaceAssignmentData, BatchFaceAssignmentResult, BatchFaceAssignmentResultItem
    from people_gator.enums import ProcessingMode

    from test_entity_matching import face as add_face

    identity = processing.PeopleGatorIdentity("before", None)
    page = processing.PeopleGatorPageLayout(id="P1")
    face = add_face(page, identity)
    data = BatchFaceAssignmentData(faces=[{"id": 0, "coordinates": (10, 20)}], face_regions=[face])
    document = processing.PeopleGatorDocument(page_layouts=[page], page_images={page.id: None})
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
        assert engine.process_document(document) is document
    assert identity.name == "after"
    assert "P1: prepared 1 LLM assignment requests" in caplog.text
    assert "after" not in caplog.text


@pytest.mark.parametrize("resource, page_args, extra_params", [
    ("document", (), {}),
    ("page", ("P1",), {"page_id": "P1"}),
], ids=["document", "page"])
@pytest.mark.parametrize("lookup_options", [{}, {"allow_missing": False}, {"allow_missing": True}],
                         ids=["default", "required", "allow-missing"])
@pytest.mark.parametrize("status, data", [
    (200, {"source_id": "app-document"}),
    (200, {}),
    (403, None),
    (404, None),
    (503, None),
], ids=["found", "unusable-record", "forbidden", "missing", "server-error"])
def test_lookup_warning_policy(processing, caplog, resource, page_args, extra_params, status, data, lookup_options):
    from people_gator.core.db import DatabaseApiService

    service = object.__new__(DatabaseApiService)
    service.api_url = "https://example.invalid"
    service.connector = Mock()
    body = "private-lookup-response"
    response = Mock(status_code=status, text=body)
    response.json.return_value = data
    service.connector.get.return_value = response

    lookup = service.get_document_info if resource == "document" else service.get_page_info
    with caplog.at_level(logging.DEBUG):
        assert lookup("doc1", *page_args, "library1", **lookup_options) is data

    service.connector.get.assert_called_once_with(
        f"https://example.invalid/api/v1/{resource}s/lookup",
        params={"document_id": "doc1", "library": "library1", **extra_params},
    )

    warnings = [record for record in caplog.records if record.levelno >= logging.WARNING]
    if status in (403, 503):
        record, = warnings
        assert f"(HTTP {status};" in record.message
        assert record.message.endswith("; API response: " + body)
    elif status == 404 and not lookup_options.get("allow_missing"):
        record, = warnings
        assert "lookup returned no usable record (HTTP 404" in record.message
        assert body not in record.message
    elif data == {}:
        record, = warnings
        assert f"get_{resource}_info: unusable response object (HTTP 200)" in record.message
    else:
        assert not warnings
    assert response.json.call_count == (1 if status == 200 else 0)


@pytest.mark.parametrize("allow_missing", [False, True])
def test_page_lookup_retains_positional_route_and_response_model(processing, caplog, allow_missing):
    from pydantic import BaseModel

    from people_gator.core.db import DatabaseApiService

    class PageRecord(BaseModel):
        source_id: str

    service = object.__new__(DatabaseApiService)
    service.api_url = "https://example.invalid"
    service.connector = Mock()
    response = Mock(status_code=200, text="lookup response")
    response.json.side_effect = [{"source_id": "app-page"}, {}]
    service.connector.get.return_value = response
    args = ("doc1", "P1", "library1", "/custom/page-lookup", PageRecord)

    with pytest.raises(TypeError):
        service.get_page_info(*args, allow_missing)
    service.connector.get.assert_not_called()

    assert service.get_page_info(*args, allow_missing=allow_missing) == PageRecord(source_id="app-page")
    assert service.get_page_info(*args, allow_missing=allow_missing) is None
    assert service.connector.get.call_args_list == [
        call("https://example.invalid/custom/page-lookup",
             params={"library": "library1", "document_id": "doc1", "page_id": "P1"}),
    ] * 2
    record, = (record for record in caplog.records if record.levelno >= logging.WARNING)
    assert "get_page_info: invalid response model (ValidationError, HTTP 200)" in record.message


@pytest.mark.parametrize("document_status", [200, 404], ids=["document-found", "document-missing"])
@pytest.mark.parametrize("page_status", [200, 404, 503], ids=["page-found", "page-missing", "page-error"])
def test_export_lookup_and_conditional_creation(processing, caplog, document_status, page_status):
    import numpy as np

    from people_gator.core.db import DatabaseApiService
    from people_gator.core.document_parser import export_document

    page = processing.PeopleGatorPageLayout(id="P1", page_size=(10, 10))
    image = np.zeros((10, 10, 3), dtype=np.uint8)
    document = processing.PeopleGatorDocument(
        id="doc1", name="Example document", library="library1",
        page_layouts=[page], page_images={page.id: image},
    )
    service = object.__new__(DatabaseApiService)
    service.api_url = "https://example.invalid"
    service.connector = Mock()
    document_record = {"source_id": "app-document"}
    lookup_data = document_record if document_status == 200 else {
        "detail": {"code": "not_found", "message": "Document not found"},
    }
    page_record = {"source_id": "app-page"}
    service.connector.get.side_effect = [
        Mock(status_code=document_status, json=Mock(return_value=lookup_data)),
        Mock(status_code=200, json=Mock(return_value={"items": []})),
        Mock(status_code=page_status, text="lookup response", json=Mock(return_value=page_record)),
    ]
    create_responses = []
    if document_status == 404:
        create_responses.append(Mock(status_code=201, json=Mock(return_value=document_record)))
    if page_status != 200:
        create_responses.append(Mock(status_code=201, json=Mock(return_value=page_record)))
    service.connector.post.side_effect = create_responses
    service.connector.put.side_effect = [
        Mock(status_code=200, json=Mock(return_value=page_record)),
        Mock(status_code=200, json=Mock(return_value=page_record)),
    ]

    assert export_document(document, service) is None
    warnings = [record for record in caplog.records if record.levelno >= logging.WARNING]
    if page_status == 503:
        record, = warnings
        assert "get_page_info lookup returned no usable record (HTTP 503" in record.message
    else:
        assert not warnings

    expected_requests = [
        call.get("https://example.invalid/api/v1/documents/lookup",
                 params={"library": "library1", "document_id": "doc1"}),
    ]
    if document_status == 404:
        expected_requests.append(call.post("https://example.invalid/api/v1/documents",
                                           json={"library": "library1", "document_id": "doc1",
                                                 "name": "Example document"}))
    expected_requests += [
        call.get("https://example.invalid/api/v1/face-models"),
        call.get("https://example.invalid/api/v1/pages/lookup",
                 params={"library": "library1", "document_id": "doc1", "page_id": "P1"}),
    ]
    if page_status != 200:
        expected_requests.append(call.post("https://example.invalid/api/v1/pages",
                                           json={"library": "library1", "document_id": "doc1",
                                                 "page_id": "P1", "page_number": 1}))
    expected_requests += [
        call.put("https://example.invalid/api/v1/pages/app-page/image",
                 files={"file": ("app-page.jpg", ANY, "image/jpeg")}),
        call.put("https://example.invalid/api/v1/pages/app-page/page-layout", json=page.to_app_dict()),
    ]
    assert service.connector.mock_calls == expected_requests


@pytest.mark.parametrize("resource, page_args", [("document", ()), ("page", ("P1",))])
@pytest.mark.parametrize("allow_missing", [False, True])
def test_http_transport_failure_propagates_without_payload(processing, caplog, resource, page_args, allow_missing):
    import requests
    from people_gator.core.connector import Connector
    from people_gator.core.db import DatabaseApiService

    service = object.__new__(DatabaseApiService)
    service.api_url = "https://example.invalid"
    service.connector = Connector("user", "password", "login", "refresh", [], login=False)
    service.connector.session = Mock()
    failure = requests.ConnectionError("secret-url-and-token")
    service.connector.session.get.side_effect = failure
    lookup = service.get_document_info if resource == "document" else service.get_page_info
    with caplog.at_level(logging.DEBUG), pytest.raises(requests.ConnectionError) as caught:
        lookup("doc1", *page_args, "library1", allow_missing=allow_missing)
    assert caught.value is failure
    service.connector.session.get.assert_called_once()
    record, = [record for record in caplog.records if record.levelno >= logging.WARNING]
    assert "HTTP operation get failed (ConnectionError)" in record.message
    assert "secret-url-and-token" not in caplog.text


def test_llm_last_invalid_response_is_not_logged_as_success(processing, monkeypatch, caplog):
    from people_gator.engines import llm

    request = Mock(side_effect=[responses_result(status='completed', output_text='{"unexpected": false}'), responses_result(status='completed', output_text='{"unexpected": true}')])
    monkeypatch.setattr(llm, "OpenAI", Mock(return_value=SimpleNamespace(responses=SimpleNamespace(create=request))))
    with caplog.at_level(logging.DEBUG):
        result = llm.LLMPrompter._send_request(
            "https://example.invalid", "secret", {}, 2,
            {"type": "object", "additionalProperties": False}, output_tokens_multiplier=1.5)
    assert result is None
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


def test_database_rejection_context_omits_route_override(processing, caplog):
    from people_gator.core.db import DatabaseApiService

    service = object.__new__(DatabaseApiService)
    service.api_url = "https://example.invalid"
    service.connector = Mock()
    response = Mock(status_code=422, text="private-server-body")
    service.connector.post.return_value = response
    route = "https://private-url@example.invalid/private-path?api_key=private-token"
    with caplog.at_level(logging.DEBUG):
        assert service.create_document("doc-1", "private-title", "archive", route=route) is None

    service.connector.post.assert_called_once_with(
        route, json={"document_id": "doc-1", "name": "private-title", "library": "archive"})
    response.json.assert_not_called()
    assert "create_document failed (HTTP 422); expected 201 [POST documents endpoint]" in caplog.text
    assert "for document doc-1 in library archive" in caplog.text
    assert "/api/v1/documents" not in caplog.text
    assert "API response: private-server-body" in caplog.text
    assert all(value not in caplog.text for value in ("private-url", "private-path", "private-token", "private-title"))


@pytest.mark.parametrize("allow_missing", [False, True])
def test_database_invalid_json_logs_operation_and_preserves_exception(processing, caplog, allow_missing):
    from people_gator.core.db import DatabaseApiService

    service = object.__new__(DatabaseApiService)
    service.api_url = "https://example.invalid"
    service.connector = Mock()
    failure = ValueError("private-exception")
    response = Mock(status_code=200, text="private-invalid-response-body")
    response.json.side_effect = failure
    service.connector.get.return_value = response
    with caplog.at_level(logging.DEBUG), pytest.raises(ValueError) as caught:
        service.get_page_info("doc-1", "page-2", "archive", allow_missing=allow_missing)
    assert caught.value is failure
    assert service.connector.get.call_count == 1
    assert "get_page_info: invalid JSON response (HTTP 200) [GET pages endpoint]" in caplog.text
    assert "for page page-2 of document doc-1" in caplog.text
    assert "API response: private-invalid-response-body" in caplog.text
    assert "private-exception" not in caplog.text


@pytest.mark.parametrize('operation', ['login', 'refresh'])
@pytest.mark.parametrize('failure', ['transport', 'invalid-json', 'invalid-shape', 'missing-token', 'invalid-token'])
def test_authentication_response_failures_keep_behavior_and_log_safely(processing, caplog, operation, failure):
    import requests
    from people_gator.core.connector import Connector

    connector = Connector('private-user', 'private-password', 'login', 'refresh', [], login=False)
    connector.refresh_token = 'private-token'
    connector.session = Mock()
    error = None
    if failure == 'transport':
        error = requests.ConnectionError('private request')
        connector.session.post.side_effect = error
    else:
        response = Mock(status_code=200)
        connector.session.post.return_value = response
        if failure == 'invalid-json':
            error = ValueError('private response')
            response.json.side_effect = error
        else:
            response.json.return_value = {
                'invalid-shape': [], 'missing-token': {}, 'invalid-token': {'access_token': 42, 'refresh_token': 42},
            }[failure]

    authenticate = connector.login if operation == 'login' else connector.refresh
    if error is not None:
        with pytest.raises(type(error)) as caught:
            authenticate()
        assert caught.value is error
    elif failure == 'invalid-shape':
        with pytest.raises(AttributeError):
            authenticate()
    else:
        authenticate()
        assert connector.access_token == (42 if failure == 'invalid-token' else None)
    assert any(operation in record.message and record.levelno >= logging.WARNING for record in caplog.records)
    assert 'private' not in caplog.text


@pytest.mark.parametrize('retry_fails', [False, True])
def test_expired_token_and_failed_retry_are_logged(processing, caplog, retry_fails):
    import requests
    from people_gator.core.connector import Connector

    connector = Connector('user', 'password', 'login', 'refresh', [], login=False)
    connector.refresh_token = 'old-private-token'
    connector.session = Mock()
    connector.session.post.return_value = Mock(status_code=200, json=Mock(return_value={
        'access_token': 'new-private-access', 'refresh_token': 'new-private-refresh',
    }))
    failure = requests.ConnectionError('private URL')
    success = Mock(status_code=200)
    connector.session.get.side_effect = [Mock(status_code=401), failure if retry_fails else success]

    if retry_fails:
        with pytest.raises(requests.ConnectionError) as caught:
            connector.get('https://example.invalid')
        assert caught.value is failure
        assert any('HTTP operation get failed' in record.message and record.levelno >= logging.WARNING
                   for record in caplog.records)
    else:
        assert connector.get('https://example.invalid') is success
    assert any('returned 401' in record.message and record.levelno >= logging.WARNING for record in caplog.records)
    assert connector.session.get.call_count == 2
    connector.session.post.assert_called_once()
    assert 'private' not in caplog.text


@pytest.mark.parametrize('operation, status, data', [
    ('search_entities', 200, {'items': None}),
    ('search_people', 200, {'items': [{}]}),
    ('get_person_info', 200, {}),
    ('update_person', 200, {'entity_type': 'person', 'name': 'private response'}),
    ('create_person', 201, {'entity_id': 'private response'}),
    ('create_entity', 201, {'entity_id': 'private response'}),
    ('update_entity_descriptions', 200, {'entity_id': 'entity'}),
    ('get_faces_for_page', 200, {'items': None}),
    ('get_faces_for_document', 200, {'items': 'private response'}),
    ('get_text_mentions_for_page', 200, {'items': [{}]}),
    ('get_text_mentions_for_document', 200, {'items': [None]}),
    ('get_entities_for_page', 200, {'items': [{'entity_id': 'entity', 'name': 'private response'}]}),
    ('get_entities_for_document', 200, {'items': [{'entity_id': 42}]}),
    ('get_document_pages', 200, {'items': [{'source_id': 'private response'}]}),
    ('get_face_models', 200, {'items': [{'model_stub': 'private response'}]}),
    ('get_entity_info', 200, None),
    ('put_person_entity', 201, {'name': 'private response'}),
    ('get_document_info', 200, {}),
    ('create_document', 201, {'name': 'private response'}),
    ('get_page_info', 200, {'source_id': None}),
    ('create_page', 201, {'private': 'private response'}),
    ('create_face', 201, {'identifier': 'private response'}),
    ('put_page_image', 200, {'media_type': 'image/jpeg'}),
    ('put_page_layout', 200, {'media_type': 'application/json'}),
    ('merge_entities', 200, {'merged_entity': 'private response'}),
])
def test_invalid_raw_app_response_is_logged_and_returned(processing, caplog, operation, status, data):
    import numpy as np
    from people_gator.core.db import DatabaseApiService
    from test_entity_matching import face_only, identity

    service = object.__new__(DatabaseApiService)
    service.api_url = 'https://example.invalid/'
    service.connector = Mock()
    response = Mock(status_code=status, json=Mock(return_value=data))
    service.connector.get.return_value = response
    service.connector.post.return_value = response
    service.connector.put.return_value = response
    service.connector.patch.return_value = response
    person = identity()
    portrait, = face_only(person).faces
    requests = {
        'search_entities': (service.search_entities, ('name',)),
        'search_people': (service.search_people, ('name',)),
        'get_person_info': (service.get_person_info, ('entity',)),
        'update_person': (service.update_person, ('entity',)),
        'create_person': (service.create_person, ('name',)),
        'create_entity': (service.create_entity, ('name',)),
        'update_entity_descriptions': (service.update_entity_descriptions, ('entity',)),
        'get_faces_for_page': (service.get_faces_for_page, ('source',)),
        'get_faces_for_document': (service.get_faces_for_document, ('source',)),
        'get_text_mentions_for_page': (service.get_text_mentions_for_page, ('source',)),
        'get_text_mentions_for_document': (service.get_text_mentions_for_document, ('source',)),
        'get_entities_for_page': (service.get_entities_for_page, ('source',)),
        'get_entities_for_document': (service.get_entities_for_document, ('source',)),
        'get_document_pages': (service.get_document_pages, ('document', 'library')),
        'get_face_models': (service.get_face_models, ()),
        'get_entity_info': (service.get_entity_info, ('entity',)),
        'put_person_entity': (service.put_person_entity, ('entity', person)),
        'get_document_info': (service.get_document_info, ('document', 'library')),
        'create_document': (service.create_document, ('document', 'name', 'library')),
        'get_page_info': (service.get_page_info, ('document', 'page', 'library')),
        'create_page': (service.create_page, ('page', 'document', 'library')),
        'create_face': (service.create_face, (portrait, 'source')),
        'put_page_image': (service.put_page_image, (np.zeros((2, 2, 3), dtype=np.uint8), 'page')),
        'put_page_layout': (service.put_page_layout, ({}, 'page')),
        'merge_entities': (service.merge_entities, ('entity', ['other'])),
    }
    request, args = requests[operation]

    assert request(*args) is data
    response.json.assert_called_once()
    record, = (record for record in caplog.records if record.levelno >= logging.WARNING)
    assert operation in record.message
    assert 'private' not in caplog.text


def test_import_logs_unusable_face_geometry_and_preserves_exception(processing, caplog):
    from people_gator.core.document_parser import import_document

    page = processing.PeopleGatorPageLayout(id='P1', page_size=(10, 10))
    doc = processing.PeopleGatorDocument(id='doc1', library='library1', page_layouts=[page])
    service = Mock()
    service.get_document_info.return_value = {'source_id': 'document-source'}
    service.get_page_info.return_value = {'source_id': 'page-source'}
    service.get_faces_for_page.return_value = {'items': [
        {'entity_id': None, 'detection_id': 'app-face', 'identifier': 'private response', 'bounding_box': {}},
    ]}

    with pytest.raises(KeyError, match='confidence'):
        import_document(doc, service)

    assert any('unusable face or entity record' in entry.message and entry.levelno >= logging.WARNING
               for entry in caplog.records)
    assert 'private' not in caplog.text and page.regions == []
