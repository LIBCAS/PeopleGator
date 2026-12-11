"""Worker command regression checks, without a DocAPI server or GPU."""

from concurrent.futures import ThreadPoolExecutor
import importlib
import itertools
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.fixture
def worker_module(runtime_mode):
    if runtime_mode != "full":
        pytest.skip("DocAPI worker is outside this installation mode")
    return importlib.import_module("processing_api.worker")


@pytest.fixture
def invoke(worker_module, monkeypatch, tmp_path):
    monkeypatch.setattr(worker_module.DocWorkerWrapper, "__init__", Mock(return_value=None))
    from doc_worker.doc_worker_wrapper import WorkerResponseStatus

    run_process = Mock()
    run_process.return_value.returncode = 0
    monkeypatch.setattr(worker_module.subprocess, "run", run_process)
    engine_dir = tmp_path / "engine"
    engine_dir.mkdir()
    config_path = engine_dir / "config.ini"
    config = "[DB_API]\napi_url = https://example.invalid\nusername = test\npassword = test\n"
    config += (
        "[PARSE_FOLDER]\nCONSOLE_LOGGING_LEVEL = CRITICAL\n"
        "FILE_LOGGING_LEVEL = CRITICAL\nLOG_FILE_PATH = elsewhere.log\n"
    )
    config_path.write_text(config)

    def run(settings=None, alto=False, page=False, metadata=False, device="cpu", gpu_id=None,
            alto_dir="input alto", page_xml_dir="input page", meta_file=None, images=(), expect_success=True):
        run_process.reset_mock()
        worker = worker_module.PeopleGatorWorker(
            "https://example.invalid", Mock(), device=device, gpu_id=gpu_id,
        )
        job = SimpleNamespace(id=None, engine_settings=settings, alto_required=alto,
                              page_required=page, meta_json_required=metadata, images=images)
        response = worker.process_job(
            job, "input images", str(tmp_path / "results"),
            alto_dir=alto_dir, page_xml_dir=page_xml_dir, meta_file=meta_file,
            engine_dir=str(tmp_path / "engine"),
        )
        assert response.status == (WorkerResponseStatus.OK if expect_success else WorkerResponseStatus.FAIL)
        if not expect_success:
            run_process.assert_not_called()
            return response
        run_process.assert_called_once()
        command, *args = run_process.call_args.args[0]
        assert command == "peoplegator"
        assert all(isinstance(value, str) and value for value in args)
        jsonlines = "--embeddings-jsonlines" in args
        if jsonlines:
            args.remove("--embeddings-jsonlines")
        options = dict(zip(args[::2], args[1::2]))
        assert len(options) * 2 == len(args)
        if jsonlines:
            options["--embeddings-jsonlines"] = True
        assert options["--config"] == str(tmp_path / "engine" / "config.ini")
        assert options["--input-image-path"] == "input images"
        assert config_path.read_text() == config
        # An allowlist also guards against leaking DocAPI or DB credentials.
        assert options.keys() <= {
            "--config", "--input-image-path", "--input-alto-path", "--input-xml-path",
            "--input-metadata-path", "--output-alto-path", "--output-xml-path",
            "--output-render-path", "--device", "--gpu-id", "--console-logging-level",
            "--file-logging-level", "--log-file-path",
            "--output-face-prompts-path", "--output-embeddings-path", "--embeddings-jsonlines",
        }
        return options

    run.run_process = run_process
    return run


@pytest.mark.parametrize("input_format", ["alto", "page"])
@pytest.mark.parametrize("outputs", list(itertools.product([False, True], repeat=6)))
def test_input_and_output_combinations(invoke, tmp_path, input_format, outputs):
    settings = dict(zip(("alto", "page", "renders", "face_prompts", "embeddings", "embeddings_jsonlines"), outputs))
    options = invoke({"outputs": settings}, alto=input_format == "alto", page=input_format == "page")
    assert options.get("--input-alto-path") == ("input alto" if input_format == "alto" else None)
    assert options.get("--input-xml-path") == ("input page" if input_format == "page" else None)
    for key, option in (
        ("alto", "--output-alto-path"),
        ("page", "--output-xml-path"),
        ("renders", "--output-render-path"),
        ("face_prompts", "--output-face-prompts-path"),
        ("embeddings", "--output-embeddings-path"),
    ):
        assert options.get(option) == (str(tmp_path / "results" / key) if settings[key] else None)
    assert ("--embeddings-jsonlines" in options) == settings["embeddings_jsonlines"]


@pytest.mark.parametrize("settings", [None, {}, {"outputs": {}}, {"outputs": {"crops": True}},
    {"outputs": {"page": True}}, {"outputs": {"alto": False, "renders": True}}])
def test_missing_and_partial_output_settings(invoke, settings):
    options = invoke(settings)
    outputs = (settings or {}).get("outputs", {})
    for key, option in (("alto", "--output-alto-path"), ("page", "--output-xml-path"),
                        ("renders", "--output-render-path"), ("face_prompts", "--output-face-prompts-path"),
                        ("embeddings", "--output-embeddings-path"), ("embeddings_jsonlines", "--embeddings-jsonlines")):
        assert (option in options) == bool(outputs.get(key))


@pytest.mark.parametrize("required", [False, True])
@pytest.mark.parametrize("delivery", ["explicit", "supplement", "none"])
def test_effective_metadata(invoke, tmp_path, required, delivery):
    original = tmp_path / "meta.json"
    data = {"document": {"id": "test"}, "pages_metadata": {"page": {"note": "Čapek"}}, "extra": [1]}
    images = [SimpleNamespace(name="later.jpg", order=12), SimpleNamespace(name="page.003.jpg", order=4)]
    if delivery == "explicit":
        data["page_order"] = ["later", "page.003"]
    if delivery != "none":
        original.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        original_bytes = original.read_bytes()
    options = dict(metadata=required, meta_file=str(original) if delivery != "none" else None, images=images)
    effective = Path(invoke(**options)["--input-metadata-path"])
    if delivery == "explicit":
        assert effective == original
        # A present key is forwarded as-is even with an invalid list or ambiguous job order.
        assert original.read_bytes() == original_bytes
        original.write_text('{"page_order": null}', encoding="utf-8")
        assert invoke(meta_file=str(original), images=[images[0], images[0]])["--input-metadata-path"] == str(original)
        assert original.read_text() == '{"page_order": null}'
    else:
        assert effective.parent == tmp_path
        assert effective != original
        first_payload = effective.read_bytes()
        assert json.loads(first_payload) == {
            **(data if delivery == "supplement" else {}), "page_order": ["page.003", "later"]}
        effective.write_text("stale partial metadata")
        assert Path(invoke(**options)["--input-metadata-path"]) == effective
        assert effective.read_bytes() == first_payload
    if delivery == "supplement":
        assert original.read_bytes() == original_bytes
    elif delivery == "none":
        assert not original.exists()


@pytest.mark.parametrize(("payload", "message", "diagnostic"), [
    ('{"private-input"', "valid UTF-8 JSON", "delivered metadata is not valid UTF-8 JSON"),
    ('null', "must be an object", "delivered metadata is not a JSON object"),
    ('[]', "must be an object", "delivered metadata is not a JSON object"),
])
def test_malformed_delivered_metadata_fails_without_exposing_contents(
        invoke, tmp_path, caplog, payload, message, diagnostic):
    original = tmp_path / "meta.json"
    original.write_text(payload)
    with caplog.at_level(logging.ERROR):
        response = invoke(meta_file=str(original), expect_success=False)
    assert message in response.final_log_user
    assert diagnostic in caplog.text
    assert "private-input" not in response.final_log_user + caplog.text
    assert original.read_text() == payload


@pytest.mark.parametrize(("images", "message", "diagnostic"), [
    ([("private-a.jpg", 2), ("private-b.jpg", 2)], "duplicate order value 2", "duplicate DocAPI image order"),
    ([("private-a.jpg", 2), ("private-a.png", 9)], "duplicate filename stems", "duplicate DocAPI image filename stems"),
])
def test_ambiguous_job_order_fails(invoke, images, message, diagnostic, caplog):
    with caplog.at_level(logging.ERROR):
        response = invoke(images=[SimpleNamespace(name=name, order=order) for name, order in images],
                          expect_success=False)
    assert message in response.final_log_user
    assert diagnostic in caplog.text
    assert "private-" not in caplog.text


@pytest.mark.parametrize("input_format", ["alto", "page"])
@pytest.mark.parametrize("path", [None, ""])
def test_missing_optional_xml_path(invoke, input_format, path):
    options = invoke(alto=input_format == "alto", page=input_format == "page",
                     alto_dir=path, page_xml_dir=path)
    assert "--input-alto-path" not in options
    assert "--input-xml-path" not in options


def test_mutually_exclusive_xml_inputs(invoke):
    with pytest.raises(ValueError, match="ALTO.*PAGE"):
        invoke(alto=True, page=True)
    invoke.run_process.assert_not_called()


@pytest.mark.parametrize(("device", "gpu_id"), [("cpu", None), ("gpu", None), ("gpu", 0), ("gpu", 2)])
def test_device_and_gpu_id(invoke, device, gpu_id):
    options = invoke(device=device, gpu_id=gpu_id)
    assert options["--device"] == device
    assert options.get("--gpu-id") == (str(gpu_id) if gpu_id is not None else None)


@pytest.mark.parametrize("worker_level", [logging.DEBUG, logging.INFO, logging.ERROR])
def test_processing_logging_arguments(invoke, worker_module, monkeypatch, tmp_path, worker_level):
    monkeypatch.setattr(worker_module.logger, "level", worker_level)
    options = invoke()
    assert options["--console-logging-level"] == "INFO"
    assert options["--file-logging-level"] == "DEBUG"
    assert options["--log-file-path"] == str(tmp_path / "processing.log")


@pytest.mark.parametrize("gpu_id", [None, 0, 3])
def test_cli_and_main_forwarding(worker_module, monkeypatch, tmp_path, gpu_id):
    arguments = ["peoplegator_worker", "--api-url", "https://example.invalid", "--api-key", "test",
                 "--base-dir", str(tmp_path), "--device", "cpu", "--logging-level", "DEBUG"]
    if gpu_id is not None:
        arguments += ["--gpu-id", str(gpu_id)]
    monkeypatch.setattr(sys, "argv", arguments)
    constructor = Mock()
    monkeypatch.setattr(worker_module, "PeopleGatorWorker", constructor)
    monkeypatch.setattr(worker_module, "setup_logging", Mock())
    monkeypatch.setattr(worker_module, "Connector", Mock())
    assert worker_module.main() == 0
    assert constructor.call_args.kwargs["device"] == "cpu"
    assert constructor.call_args.kwargs["gpu_id"] == gpu_id
    assert constructor.call_args.kwargs["base_dir"] == str(tmp_path)
    constructor.return_value.start.assert_called_once_with()


def test_existing_defaults(worker_module, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["peoplegator_worker"])
    args = worker_module.parse_arguments()
    assert args.device == "gpu"
    assert args.gpu_id is None
    assert args.logging_level == "INFO"
    assert args.base_dir == "peoplegator_worker_data"
    assert args.polling_interval == 1.0
    monkeypatch.setattr(worker_module.DocWorkerWrapper, "__init__", Mock(return_value=None))
    worker = worker_module.PeopleGatorWorker("https://example.invalid", Mock())
    assert worker.device == "cpu"
    assert worker.gpu_id is None


@pytest.fixture
def invoke_completion(worker_module, monkeypatch, tmp_path):
    instance = object.__new__(worker_module.PeopleGatorWorker)
    instance.device = "cpu"
    instance.gpu_id = 0
    process = Mock(returncode=0)
    run_process = Mock(return_value=process)
    monkeypatch.setattr(worker_module.subprocess, "run", run_process)

    meta_file = tmp_path / "meta.json"
    meta_file.write_text('{"page_order": ["page"]}')

    def run(returncode=0, job_id="job-29", input_format="alto"):
        process.returncode = returncode
        job = SimpleNamespace(id=job_id, alto_required=input_format == "alto",
                              page_required=input_format == "page",
                              meta_json_required=True,
                              engine_settings={"outputs": {"alto": True, "page": True, "renders": True}})
        return instance.process_job(job, "input images", "results",
                                    alto_dir="input alto", page_xml_dir="input page",
                                    meta_file=str(meta_file), engine_dir="engine")

    run.meta_file = str(meta_file)
    run.run_process = run_process
    return run


def test_success_response(invoke_completion, caplog, worker_module):
    with caplog.at_level(logging.DEBUG, logger=worker_module.__name__):
        response = invoke_completion()
    assert response == worker_module.WorkerResponse.ok()
    assert not [record for record in caplog.records if record.levelno >= logging.ERROR]


@pytest.mark.parametrize("returncode", [1, 2, -15])
@pytest.mark.parametrize("job_id", ["job-29", None])
def test_failure_response_and_diagnostics(invoke_completion, worker_module, caplog, returncode, job_id):
    with caplog.at_level(logging.ERROR, logger=worker_module.__name__):
        response = invoke_completion(returncode, job_id)
    job_label = job_id or "unknown"
    message = f"peoplegator processing for job {job_label} failed with return code {returncode}"
    assert response == worker_module.WorkerResponse.fail(final_log=message, final_log_user=message)
    messages = [record.getMessage() for record in caplog.records
                if record.name == worker_module.__name__ and record.levelno == logging.ERROR]
    assert response.final_log_user in messages


@pytest.mark.parametrize("returncode", [0, 2])
def test_processing_console_is_live(worker_module, monkeypatch, tmp_path, capfd, returncode):
    release = tmp_path / "finish"
    original_run = subprocess.run
    script = """
import logging
from pathlib import Path
import sys
import time

from people_gator.user_scripts.parse_folder import parse_arguments, setup_logging

release, returncode = Path(sys.argv.pop(1)), int(sys.argv.pop(1))
args = parse_arguments()
setup_logging(args.console_logging_level, args.file_logging_level, args.log_file_path)
logger = logging.getLogger("people_gator.test")
logger.debug("processing debug record")
logger.info("processing info record")
sys.stdout.write("private stdout " * 100_000)
sys.stdout.flush()
logger.warning("processing warning record")
logger.error("processing error record")
deadline = time.monotonic() + 15
while not release.exists() and time.monotonic() < deadline:
    time.sleep(0.01)
sys.exit(returncode if release.exists() else 99)
"""

    def run_child(command, **kwargs):
        return original_run(
            [sys.executable, "-c", script, str(release), str(returncode), *command[1:]],
            timeout=30, **kwargs,
        )

    worker = object.__new__(worker_module.PeopleGatorWorker)
    worker.device = "cpu"
    worker.gpu_id = None
    job = SimpleNamespace(id="job-29", alto_required=False, page_required=False,
                          engine_settings={}, images=[])
    monkeypatch.setattr(subprocess, "run", run_child)
    with ThreadPoolExecutor(max_workers=1) as executor:
        completed = executor.submit(
            worker.process_job, job, "images", str(tmp_path / "result"), engine_dir="engine",
        )
        console = ""
        deadline = time.monotonic() + 25
        try:
            while "processing error record" not in console and time.monotonic() < deadline:
                captured = capfd.readouterr()
                assert captured.out == ""
                console += captured.err
                if completed.done():
                    break
                time.sleep(0.01)
            for record in ("info", "warning", "error"):
                assert console.count(f"processing {record} record") == 1
            assert "processing debug record" not in console
            assert "private stdout" not in console
            assert not completed.done()
        finally:
            release.touch()
        response = completed.result()

    assert "processing error record" not in capfd.readouterr().err
    log = (tmp_path / "processing.log").read_text(encoding="utf-8")
    for level in ("debug", "info", "warning", "error"):
        assert log.count(f"processing {level} record") == 1
    if returncode:
        message = "peoplegator processing for job job-29 failed with return code 2"
        assert response.final_log == response.final_log_user == message
    else:
        assert response.final_log is response.final_log_user is None


@pytest.mark.parametrize("input_format", ["alto", "page"])
@pytest.mark.parametrize("returncode", [0, 2])
def test_command_unchanged(invoke_completion, worker_module, monkeypatch, caplog, input_format, returncode):
    monkeypatch.setenv("WORKER_TEST_VALUE", "preserved")
    with caplog.at_level(logging.INFO, logger=worker_module.__name__):
        invoke_completion(returncode=returncode, input_format=input_format)
    option = "--input-alto-path" if input_format == "alto" else "--input-xml-path"
    path = "input alto" if input_format == "alto" else "input page"
    invoke_completion.run_process.assert_called_once_with(
        ["peoplegator", "--config", os.path.join("engine", "config.ini"),
         "--input-image-path", "input images",
         "--console-logging-level", "INFO", "--file-logging-level", "DEBUG",
         "--log-file-path", "processing.log", "--device", "cpu", "--gpu-id", "0",
         option, path, "--input-metadata-path", invoke_completion.meta_file,
         "--output-alto-path", os.path.join("results", "alto"),
         "--output-xml-path", os.path.join("results", "page"),
         "--output-render-path", os.path.join("results", "renders")],
        stdout=subprocess.DEVNULL, env=os.environ.copy(),
    )
