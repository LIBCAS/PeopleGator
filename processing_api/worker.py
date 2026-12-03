import os
import logging
import json
import argparse
import subprocess

from typing import Optional
from logging.handlers import TimedRotatingFileHandler
from pathlib import Path

from doc_api.api.schemas.base_objects import Job
from doc_api.connector import Connector
from doc_worker.doc_worker_wrapper import DocWorkerWrapper, WorkerResponse


logger = logging.getLogger(__name__)


def parse_arguments():
    """Parse this command's arguments from the process command line.

    Returns:
        An argparse.Namespace with the parsed command options.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--api-url", type=str, help="URL of the API endpoint.")
    parser.add_argument("--api-key", type=str, help="API key for authentication.")

    parser.add_argument("--base-dir", help="Base directory for jobs and engines (creates subdirectories 'jobs' and 'engines')", default="peoplegator_worker_data")
    parser.add_argument("--jobs-dir", help="Directory for job data (overrides base-dir/jobs)")
    parser.add_argument("--engines-dir", help="Directory for engine files (overrides base-dir/engines)")

    parser.add_argument("--polling-interval", default=1.0, type=float, help="Time in seconds to wait between job requests.")
    parser.add_argument("--cleanup-job-dir", action="store_true", help="Remove job directory after successful processing")
    parser.add_argument("--cleanup-old-engines", action="store_true", help="Remove old engine versions when downloading new ones")

    parser.add_argument("--logging-level", choices=["DEBUG", "INFO", "WARNING", "ERROR"], default="INFO", help="Logging level")
    parser.add_argument("--logging-format", type=str, default="[%(levelname)s|%(asctime)s|%(filename)s:%(name)s]: %(message)s", help="Logging format string")
    parser.add_argument("--logging-date-format", type=str, default="%Y-%m-%d_%H-%M-%S", help="Logging date format string")
    parser.add_argument("--log-file-path", type=str, default=None, required=False, help="Path to a directory where log files will be stored")

    parser.add_argument("--device", choices=["gpu", "cpu"], default="gpu")
    parser.add_argument("--gpu-id", type=int, default=None, help="GPU index to use (if device is gpu).")

    return parser.parse_args()


def setup_logging(logging_level, logging_format="", logging_date_format=None, log_file_path=None):
    """Set the root logging level and format, adding handlers only when needed.

    Args:
        logging_level: Root logging level name accepted by the CLI.
        logging_format: Log-record format string.
        logging_date_format: Optional timestamp format string.
        log_file_path: Optional rotating log filename; repeated setup reuses its handler.
    """
    level = logging.getLevelName(logging_level)

    console_log_formatter = logging.Formatter(logging_format, datefmt=logging_date_format)

    root_logger = logging.getLogger()
    root_logger.setLevel(level)

    if not root_logger.handlers:
        console_handler = logging.StreamHandler()
        root_logger.addHandler(console_handler)

    if log_file_path is not None and not any(
        isinstance(handler, TimedRotatingFileHandler)
        and handler.baseFilename == os.path.abspath(log_file_path)
        for handler in root_logger.handlers
    ):
        time_rotating_file_handler = TimedRotatingFileHandler(
            filename=log_file_path,
            when="midnight",
            utc=True)

        root_logger.addHandler(time_rotating_file_handler)

    for root_handler in root_logger.handlers:
        root_handler.setFormatter(console_log_formatter)


class PeopleGatorWorker(DocWorkerWrapper):
    """DocAPI worker invoking the local PeopleGator processing command."""

    def __init__(self,
                 api_url: str,
                 connector: Connector,
                 base_dir: Optional[str] = None,
                 jobs_dir: Optional[str] = None,
                 engines_dir: Optional[str] = None,
                 polling_interval: float = 5.0,
                 cleanup_job_dir: bool = False,
                 cleanup_old_engines: bool = False,
                 download_engine_using_stream: bool = False,
                 device="cpu",
                 gpu_id: Optional[int] = None):
        """Initialize PeopleGatorWorker from the supplied settings and data.

        Args:
            api_url: Service base URL.
            connector: Authenticated DocAPI connector.
            base_dir: Optional base directory for jobs and engines.
            jobs_dir: Optional job directory overriding the base.
            engines_dir: Optional engine directory overriding the base.
            polling_interval: Seconds between DocAPI polling attempts.
            cleanup_job_dir: Whether successful job data is removed; defaults to False.
            cleanup_old_engines: Whether old engine versions are removed; defaults to False.
            download_engine_using_stream: Whether engine downloads are streamed; defaults to False.
            device: Processing device (torch device or cpu/gpu selection).
            gpu_id: Optional CUDA index forwarded to processing; defaults to None.
        """
        super().__init__(
            api_url=api_url,
            connector=connector,
            base_dir=base_dir,
            jobs_dir=jobs_dir,
            engines_dir=engines_dir,
            polling_interval=polling_interval,
            cleanup_job_dir=cleanup_job_dir,
            cleanup_old_engines=cleanup_old_engines,
            download_engine_using_stream=download_engine_using_stream
        )

        self.device = device
        self.gpu_id = gpu_id

    def _effective_metadata_path(self, job: Job, meta_file: str | None, result_dir: str) -> str:
        """Resolve the metadata input for the processing subprocess.

        Args:
            job: DocAPI job supplying image filenames and order values.
            meta_file: Original metadata JSON delivered by DocAPI, if any.
            result_dir: Job output directory; generated metadata goes beside it.

        Raises:
            ValueError: If delivered metadata is invalid or image order is ambiguous.
            OSError: If metadata cannot be read or written.
        """
        metadata = {}
        if meta_file:
            try:
                with open(meta_file, encoding="utf-8") as stream:
                    metadata = json.load(stream)
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                logger.debug("Job %s: delivered metadata decoding failed (%s)", job.id, type(exc).__name__)
                raise ValueError("Delivered metadata must contain valid UTF-8 JSON.") from None
            if not isinstance(metadata, dict):
                raise ValueError("Delivered metadata JSON must be an object.")
            if "page_order" in metadata:
                return meta_file

        order_values = set()
        stems = set()
        page_order = []
        for image in sorted(job.images, key=lambda image: image.order):
            if image.order in order_values:
                raise ValueError(f"DocAPI images have duplicate order value {image.order}.")
            stem = os.path.splitext(image.name)[0]
            if stem in stems:
                raise ValueError("DocAPI images have duplicate filename stems; use distinct image names.")
            order_values.add(image.order)
            stems.add(stem)
            page_order.append(stem)

        metadata["page_order"] = page_order
        effective_path = Path(result_dir).parent / "peoplegator-effective-metadata.json"
        with effective_path.open("w", encoding="utf-8") as stream:
            json.dump(metadata, stream, ensure_ascii=False)
        return str(effective_path)

    def process_job(self,
                    job: Job,
                    job_log_file_handler: logging.FileHandler,
                    images_dir: str,
                    result_dir: str,
                    alto_dir: Optional[str] = None,
                    page_xml_dir: Optional[str] = None,
                    meta_file: Optional[str] = None,
                    engine_dir: Optional[str] = None) -> WorkerResponse:
        """Run processing and return success only for a zero subprocess exit status.

        Args:
            job: DocAPI job with input requirements.
            job_log_file_handler: Job log handler supplied by DocAPI; retained for interface compatibility.
            images_dir: Downloaded page-image directory.
            result_dir: Directory for job results.
            alto_dir: Input ALTO XML directory.
            page_xml_dir: Optional downloaded PAGE XML directory.
            meta_file: Optional original metadata path delivered by DocAPI.
            engine_dir: Directory containing the engine config.ini.

        Raises:
            OSError: If the processing executable cannot be started.
            ValueError: If both ALTO and PAGE inputs are required.
        """
        job_id = job.id or "unknown"
        logger.info("Starting processing subprocess for job %s", job_id)
        config_path = os.path.join(engine_dir, "config.ini")

        if job.alto_required and job.page_required:
            logger.error("Job %s: subprocess launch skipped; ALTO and PAGE inputs are mutually exclusive", job_id)
            raise ValueError("ALTO and PAGE XML inputs are mutually exclusive")

        try:
            metadata_path = self._effective_metadata_path(job, meta_file, result_dir)
        except (ValueError, OSError) as exc:
            if isinstance(exc, OSError):
                detail = f"Cannot read or write job metadata ({type(exc).__name__})."
            else:
                detail = str(exc)
            message = f"Cannot prepare metadata for job {job_id}. {detail}"
            logger.error("Job %s: failed to prepare metadata (%s); subprocess launch skipped",
                         job_id, type(exc).__name__)
            return WorkerResponse.fail(message)

        engine_settings = job.engine_settings if job.engine_settings else {}
        outputs_settings = engine_settings.get("outputs", {})

        process_env = os.environ.copy()
        process_params = [
            "peoplegator",
            "--config", config_path,
            "--input-image-path", images_dir,
            "--console-logging-level", logging.getLevelName(logger.getEffectiveLevel()),
            "--device", self.device
        ]

        if self.gpu_id is not None:
            process_params += ["--gpu-id", str(self.gpu_id)]

        if job.alto_required and alto_dir:
            process_params += ["--input-alto-path", alto_dir]

        if job.page_required and page_xml_dir:
            process_params += ["--input-xml-path", page_xml_dir]

        process_params += ["--input-metadata-path", metadata_path]

        if outputs_settings.get("alto", False):
            process_params += ["--output-alto-path", os.path.join(result_dir, "alto")]

        if outputs_settings.get("page", False):
            process_params += ["--output-xml-path", os.path.join(result_dir, "page")]

        if outputs_settings.get("renders", False):
            process_params += ["--output-render-path", os.path.join(result_dir, "renders")]

        logger.debug("Job %s: launching processing on %s; ALTO input=%s, PAGE input=%s",
                     job_id, self.device, bool(job.alto_required and alto_dir), bool(job.page_required and page_xml_dir))
        try:
            process = subprocess.Popen(
                process_params,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=process_env,
                text=True
            )
        except OSError as exc:
            logger.error("Job %s: could not launch peoplegator (%s, errno=%s)",
                         job_id, type(exc).__name__, exc.errno)
            raise

        try:
            stdout, stderr = process.communicate()
        except (OSError, UnicodeError) as exc:
            logger.error("Job %s: could not collect processing subprocess output (%s)", job_id, type(exc).__name__)
            raise
        # Child output can contain document text, credentials or service payloads.
        # Report its presence without forwarding arbitrary subprocess text.
        if process.returncode != 0:
            message = (
                f"peoplegator processing for job {job_id} failed "
                f"with return code {process.returncode}"
            )
            logger.error("%s", message)
            logger.error("Job %s subprocess output: stdout=%d chars, stderr=%d chars",
                         job_id, len(stdout or ""), len(stderr or ""))
            return WorkerResponse.fail(message)

        logger.debug("Job %s subprocess output: stdout=%d chars, stderr=%d chars",
                     job_id, len(stdout or ""), len(stderr or ""))
        logger.info("Job %s subprocess completed with exit status %s", job_id, process.returncode)

        return WorkerResponse.ok()


def main():
    """Initialize logging and start the DocAPI worker loop.

    Returns:
        Zero after the command completes normally.
    """
    args = parse_arguments()

    if args.base_dir is not None:
        os.makedirs(args.base_dir, exist_ok=True)

    if args.jobs_dir is not None:
        os.makedirs(args.jobs_dir, exist_ok=True)

    if args.engines_dir is not None:
        os.makedirs(args.engines_dir, exist_ok=True)

    if args.log_file_path is not None:
        os.makedirs(os.path.dirname(args.log_file_path), exist_ok=True)

    setup_logging(args.logging_level,
                  logging_format=args.logging_format,
                  logging_date_format=args.logging_date_format,
                  log_file_path=args.log_file_path)

    connector = Connector(args.api_key, user_agent="PeopleGatorWorker/1.0")
    logger.debug("Connector initialized.")

    worker = PeopleGatorWorker(
        api_url=args.api_url,
        connector=connector,
        base_dir=args.base_dir,
        jobs_dir=args.jobs_dir,
        engines_dir=args.engines_dir,
        polling_interval=args.polling_interval,
        cleanup_job_dir=args.cleanup_job_dir,
        cleanup_old_engines=args.cleanup_old_engines,
        download_engine_using_stream=True,
        device=args.device,
        gpu_id=args.gpu_id
    )
    logger.debug("PeopleGatorWorker initialized.")

    logger.debug("Starting worker...")
    worker.start()
    logger.debug("Worker finished.")

    return 0


if __name__ == "__main__":
    exit(main())
