"""Smoke checks for an installed package; no model downloads or live services."""

import importlib
from importlib.metadata import version
import itertools
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import Mock

import pytest


def command(name, *arguments, cwd):
    executable = Path(sys.executable).parent / (name + (".exe" if os.name == "nt" else ""))
    result = subprocess.run([str(executable), *arguments], cwd=cwd, text=True, capture_output=True)
    assert result.returncode == 0, result.stdout + result.stderr
    return result.stdout


def test_installed_imports(tmp_path, runtime_mode):
    result = subprocess.run([sys.executable, "-I", "-c", """
import importlib
import importlib.util
import sys
mode = sys.argv[1]
processing_modules = (
    'people_gator.core.layout', 'people_gator.core.document_parser',
    'people_gator.core.db', 'people_gator.engines.face_detection',
    'people_gator.engines.face_assignment', 'people_gator.engines.entity_matching',
    'people_gator.engines.embedding', 'timm',
    'people_gator.engines.llm', 'people_gator.user_scripts.parse_folder',
    'people_gator.user_scripts.merge_document_entities',
)
if mode == 'tool':
    modules = processing_modules
elif mode == 'client':
    modules = ('people_gator.api.client',)
else:
    modules = processing_modules + ('people_gator.api.api', 'people_gator.api.client', 'people_gator.api.worker')
for module in modules:
    importlib.import_module(module)
if mode == 'tool':
    assert importlib.util.find_spec('doc_api') is None
if mode == 'client':
    for module in ('torch', 'timm', 'ultralytics', 'anno_page', 'pero_ocr'):
        assert importlib.util.find_spec(module) is None, module + ' must be absent in the client-only environment'
""", runtime_mode], cwd=tmp_path, text=True, capture_output=True)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(("name", "options"), [
    ("peoplegator", ["--config", "--input-alto-path", "--input-xml-path", "--device",
                     "--console-logging-level", "--file-logging-level", "--log-file-path"]),
    ("peoplegator_client", ["--api-url", "--alto-xmls", "--page-xmls", "--output-alto",
                           "--output-page", "--output-renders", "--output-face-prompts",
                           "--output-embeddings", "--output-embeddings-jsonlines"]),
    ("peoplegator_worker", ["--api-url", "--engines-dir", "--device", "--gpu-id", "--logging-level"]),
])
def test_installed_cli_help(name, options, tmp_path, runtime_mode):
    if runtime_mode == "tool" and name in {"peoplegator_client", "peoplegator_worker"}:
        pytest.skip("DocAPI commands are outside the tool installation mode")
    if runtime_mode == "client" and name != "peoplegator_client":
        pytest.skip("Only client command is exercised in the client installation mode")
    output = command(name, "--help", cwd=tmp_path)
    for option in options:
        assert option in output


def test_installed_processing_cli_hides_malformed_config_contents(tmp_path, runtime_mode):
    if runtime_mode == "client":
        pytest.skip("Processing is outside the client installation mode")
    config = tmp_path / "config.ini"
    secret = "private-test-password"
    malformed_line = f"password {secret}"
    config.write_text(f"[DB_API]\n{malformed_line}\n", encoding="utf-8")
    log_path = tmp_path / "processing.log"
    executable = Path(sys.executable).parent / ("peoplegator.exe" if os.name == "nt" else "peoplegator")
    result = subprocess.run(
        [str(executable), "--config", str(config), "--log-file-path", str(log_path)],
        cwd=tmp_path, text=True, capture_output=True,
    )
    assert result.returncode == 1
    assert secret not in result.stderr
    assert malformed_line not in result.stderr
    assert "Traceback" not in result.stderr
    assert f"Cannot parse configuration file '{config}' (ParsingError)." in result.stderr
    assert result.stdout == ""
    assert not log_path.exists()


@pytest.mark.parametrize(("listing", "exit_status", "message"), [
    ("populated", 0, "Name: 'engine'"),
    ("empty", 0, "No available engines."),
    ("failed", 1, "Failed to list available engines."),
])
def test_installed_client_list_engines(tmp_path, runtime_mode, listing, exit_status, message):
    if runtime_mode == "tool":
        pytest.skip("DocAPI is outside the tool installation mode")
    result = subprocess.run([sys.executable, "-I", "-c", """
from doc_api.adapter import AdapterResponse
from doc_api.api.schemas.base_objects import Engine
from importlib.metadata import distribution
from unittest.mock import patch
import importlib
import sys

entry, = (e for e in distribution('people-gator').entry_points if e.name == 'peoplegator_client')
main = entry.load()
module = importlib.import_module(main.__module__)
listing = sys.argv[1]
sys.argv = ['peoplegator_client', '--api-url', 'https://example.invalid',
            '--api-key', 'private-test-credential', '--list-engines']
if listing == 'failed':
    response = AdapterResponse(status=403)
else:
    engines = []
    if listing == 'populated':
        engines.append(Engine(name='engine', version='1', description='A test engine', default=True))
    response = AdapterResponse(data=engines, status=200)
with patch.object(module, 'Adapter') as adapter:
    adapter.return_value.get_engines.return_value = response
    exit_status = main()
    adapter.return_value.get_engines.assert_called_once_with()
raise SystemExit(exit_status)
""", listing], cwd=tmp_path, text=True, capture_output=True)
    assert result.returncode == exit_status, result.stdout + result.stderr
    assert message in result.stderr
    assert "private-test-credential" not in result.stderr
    if listing == "failed":
        assert "No available engines." not in result.stderr


@pytest.mark.parametrize("outputs", list(itertools.product([False, True], repeat=6)))
def test_client_engine_settings(runtime_mode, outputs):
    if runtime_mode == "tool":
        pytest.skip("DocAPI is outside the tool installation mode")
    from people_gator.api.client import build_engine_settings

    keys = ("alto", "page", "renders", "face_prompts", "embeddings", "embeddings_jsonlines")
    arguments = {f"output_{key}": enabled for key, enabled in zip(keys, outputs)}
    assert build_engine_settings(**arguments) == {
        "outputs": {key: True for key, enabled in zip(keys, outputs) if enabled}
    }
    assert build_engine_settings() == {"outputs": {}}


@pytest.mark.parametrize("exit_status", [0, 1])
@pytest.mark.parametrize("selected", [(), ("alto", "page", "renders", "face_prompts",
                                          "embeddings", "embeddings_jsonlines")])
def test_client_pipeline_exit_status(monkeypatch, runtime_mode, exit_status, selected):
    if runtime_mode == "tool":
        pytest.skip("DocAPI is outside the tool installation mode")
    from doc_api.api.schemas.base_objects import Job
    from people_gator.api import client

    monkeypatch.setattr(sys, "argv", [
        "peoplegator_client", "--api-url", "https://example.invalid", "--api-key", "test",
        "--images", "input", "--page-xmls", "page", "--metadata", "meta.json",
        "--engine-name", "engine", "--output", "output",
        *(f"--output-{key.replace('_', '-')}" for key in selected),
    ])
    pipeline = Mock(return_value=Job.model_construct() if exit_status == 0 else None)
    monkeypatch.setattr(client.PeopleGatorClient, "run_job_pipeline", pipeline)
    monkeypatch.setattr(client, "setup_logging", Mock())

    assert client.main() == exit_status
    pipeline.assert_called_once_with(images_dir="input", result_dir="output", alto_dir=None,
                                     page_xml_dir="page", meta_file="meta.json", engine_name="engine",
                                     engine_settings={"outputs": dict.fromkeys(selected, True)})


def test_installed_client_invalid_arguments(tmp_path, runtime_mode):
    if runtime_mode == "tool":
        pytest.skip("DocAPI is outside the tool installation mode")
    executable = Path(sys.executable).parent / ("peoplegator_client.exe" if os.name == "nt" else "peoplegator_client")
    result = subprocess.run([str(executable)], cwd=tmp_path, text=True, capture_output=True)
    assert result.returncode == 2, result.stdout + result.stderr
    assert "usage:" in result.stderr


def test_api_wrapper(monkeypatch, runtime_mode):
    if runtime_mode != "full":
        pytest.skip("API startup is outside this installation mode")
    api = importlib.import_module("people_gator.api.api")
    calls = []
    monkeypatch.delenv("SERVER_NAME", raising=False)
    monkeypatch.setenv("APP_PORT", "8123")
    # main adds defaults for these keys; restore the environment after the test.
    for key in ("SERVER_NAME", "APP_VERSION", "APP_HOST", "PRODUCTION", "KEY_PREFIX", "BASE_DIR"):
        monkeypatch.setenv(key, "")
    monkeypatch.setattr(api, "doc_api_main", lambda: calls.append(True))
    assert api.main() == 0
    assert os.environ["SERVER_NAME"] == "PeopleGatorAPI"
    assert os.environ["APP_PORT"] == "8123"
    assert calls == [True]


@pytest.mark.parametrize("runner", ["cli", "worker"])
def test_installed_model_free_processing(tmp_path, runtime_mode, runner):
    if runtime_mode == "client":
        pytest.skip("Processing is outside the client installation mode")
    if runtime_mode == "tool" and runner == "worker":
        pytest.skip("DocAPI is outside the tool installation mode")
    import cv2
    import numpy as np
    from lxml import etree

    images = tmp_path / "images"
    pages = tmp_path / "pages"
    images.mkdir()
    pages.mkdir()
    assert cv2.imwrite(str(images / "P0001.jpg"), np.full((64, 64, 3), 255, dtype=np.uint8))
    (pages / "P0001.xml").write_text('''<?xml version="1.0"?>
<PcGts xmlns="http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15">
  <Metadata><Creator>packaging smoke test</Creator>
    <Created>2026-01-01T00:00:00Z</Created><LastChange>2026-01-01T00:00:00Z</LastChange>
  </Metadata>
  <Page imageFilename="P0001.jpg" imageWidth="64" imageHeight="64">
    <TextRegion id="r1"><Coords points="0,0 63,0 63,63 0,63"/>
      <TextLine id="l1"><Coords points="1,1 60,1 60,20 1,20"/>
        <Baseline points="1,18 60,18"/>
        <TextEquiv><Unicode>Test page</Unicode></TextEquiv>
      </TextLine>
    </TextRegion>
  </Page>
</PcGts>''')
    config = tmp_path / "config.ini"
    configured_log = tmp_path / "configured.log"
    log_path = configured_log if runner == "cli" else tmp_path / "processing.log"
    config.write_text(
        f"[PARSE_FOLDER]\nCONSOLE_LOGGING_LEVEL = CRITICAL\nLOG_FILE_PATH = {configured_log}\n"
        + ("FILE_LOGGING_LEVEL = CRITICAL\n" if runner == "worker" else ""),
        encoding="utf-8",
    )
    output_page = tmp_path / "output-page"
    output_alto = tmp_path / "output-alto"
    if runner == "cli":
        executable = Path(sys.executable).parent / ("peoplegator.exe" if os.name == "nt" else "peoplegator")
        result = subprocess.run(
            [str(executable), "--config", str(config), "--input-image-path", str(images),
             "--input-xml-path", str(pages), "--output-xml-path", str(output_page),
             "--output-alto-path", str(output_alto), "--device", "cpu", "--console-logging-level", "INFO"],
            cwd=tmp_path, text=True, capture_output=True,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        assert "Processing completed." in result.stderr
        assert "Processing CLI initialized" not in result.stderr
        assert result.stdout == ""
    else:
        # Exercise the installed worker and its real processing subprocess away from the checkout.
        result = subprocess.run([sys.executable, "-I", "-c", """
import logging
from pathlib import Path
from uuid import UUID
from doc_api.api.schemas.base_objects import Image, Job
from doc_api.connector import Connector
from doc_worker.doc_worker_wrapper import WorkerResponseStatus
from people_gator.api.worker import PeopleGatorWorker
logging.basicConfig(level=logging.INFO)
root = Path.cwd()
worker = PeopleGatorWorker('https://example.invalid', Connector('test'), base_dir=str(root / 'worker'))
job = Job.model_construct(
    id=UUID('12345678-1234-1234-1234-123456789abc'),
    alto_required=False, page_required=True, meta_json_required=False,
    engine_settings={'outputs': {'alto': True, 'page': True, 'renders': True}},
    images=[Image.model_construct(name='P0001.jpg', order=10)],
)
response = worker.process_job(job=job, images_dir=str(root / 'images'), result_dir=str(root / 'results'),
                              page_xml_dir=str(root / 'pages'), engine_dir=str(root))
assert response.status == WorkerResponseStatus.OK
"""], cwd=tmp_path, text=True, capture_output=True,
            env={**os.environ, "PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")})
        assert result.returncode == 0, result.stdout + result.stderr
        assert result.stderr.count("Processing completed.") == 1
        assert "Processing CLI initialized" not in result.stderr
        assert result.stdout == ""
        assert not configured_log.exists()
        output_page = tmp_path / "results" / "page"
        output_alto = tmp_path / "results" / "alto"
        rendered = cv2.imread(str(tmp_path / "results" / "renders" / "P0001.jpg"))
        assert rendered is not None and rendered.shape == (64, 64, 3)
    assert "Processing CLI initialized" in log_path.read_text(encoding="utf-8")
    installed_version = version("people-gator")
    page = etree.parse(str(output_page / "P0001.xml"))
    assert page.xpath("//*[local-name()='Unicode']/text()") == ["Test page"]
    assert page.xpath("//*[local-name()='Page']/@imageWidth") == ["64"]
    assert page.xpath(
        "//*[local-name()='MetadataItem'][@type='processingStep']"
        "[@name='Face detection and analysis and named entity recognition']/@value"
    ) == [f"PeopleGator v{installed_version}"]
    alto = etree.parse(str(output_alto / "P0001.xml"))
    assert alto.xpath("//*[local-name()='String']/@CONTENT") == ["Test", "page"]
    assert alto.xpath("//*[local-name()='Page']/@WIDTH") == ["64"]
    assert alto.xpath(
        "//*[local-name()='processingSoftware'][*[local-name()='softwareName']='PeopleGator']"
        "/*[local-name()='softwareVersion']/text()"
    ) == [installed_version]
