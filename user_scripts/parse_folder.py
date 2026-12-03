import os
import json
import sys
from pathlib import Path
from urllib.parse import quote
import cv2
import torch
import logging
import argparse
import configparser

from safe_gpu import safe_gpu

from people_gator.core.layout import PeopleGatorDocument, PeopleGatorFaceRegionLayout, render_to_image


logger = logging.getLogger(__name__)
LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")


def parse_arguments():
    """Parse this command's arguments from the process command line.

    Returns:
        An argparse.Namespace with the parsed command options.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", help="Path to config file.", required=True)
    parser.add_argument("--input-image-path", help="Path to directory with images to process.")
    parser.add_argument("--input-metadata-path", help="Path to a metadata file.")

    group1 = parser.add_mutually_exclusive_group()
    group1.add_argument("--input-xml-path", help="Path to directory with PAGE XML files", required=False, default=None)
    group1.add_argument("--input-alto-path", help="Path to directory with ALTO XML files", required=False, default=None)

    parser.add_argument("--output-xml-path", help="Path to directory where PAGE XML files will be saved.")
    parser.add_argument("--output-alto-path", help="Path to directory where ALTO files will be saved.")
    parser.add_argument("--output-render-path", help="Path to directory where rendered images will be saved.")
    parser.add_argument("--output-face-prompts-path", help="Directory for per-face rendered LLM prompts and raw responses as JSON.")
    embedding_output = parser.add_mutually_exclusive_group()
    embedding_output.add_argument("--output-embeddings-path", help="Directory for one face-embedding file per page.")
    embedding_output.add_argument("--output-embeddings-file", help="File for all face embeddings in the document.")
    parser.add_argument("--embeddings-jsonlines", action="store_true", help="Write face embeddings as JSON Lines instead of a JSON array.")
    parser.add_argument("--processing-checkpoints", help="Directory for private per-engine JSON metadata + Pickle checkpoints (empty disables).")
    parser.add_argument("--resume-from-checkpoint", help="Continue from a trusted local checkpoint directory or checkpoint.json using the supplied configuration. Pickle can execute code.")

    parser.add_argument("--import-from-app", action="store_true", help="Import the document from the People Gator app instead of processing it locally.")
    parser.add_argument("--export-to-app", action="store_true", help="Export the processed document to the People Gator app.")
    parser.add_argument("--drop-existing-annotations", action="store_true", help="Drop existing annotations in the document before exporting.")

    parser.add_argument("--device", choices=["gpu", "cpu"], default="cpu", help="Device to use for processing (default: cpu).")
    parser.add_argument("--gpu-id", type=int, default=None, help="GPU index to use (if device is gpu).")

    parser.add_argument("--console-logging-level", choices=LOG_LEVELS, help="Minimum stderr log level (default: WARNING).")
    parser.add_argument("--file-logging-level", choices=LOG_LEVELS, help="Minimum file log level (default: DEBUG).")
    parser.add_argument("--log-file-path", help="Append processing logs to this UTF-8 file.")

    args = parser.parse_args()
    return args


def processing_log_filter(record):
    """Keep full PeopleGator diagnostics and third-party warnings or higher.

    Args:
        record: Log record submitted to a processing log handler.
    """
    return (
        record.levelno >= logging.WARNING
        or record.name.partition(".")[0] in {"people_gator", "user_scripts", "processing_api", "__main__"}
    )


def route_ultralytics_record(record):
    """Send eligible Ultralytics records through the processing handlers.

    Args:
        record: Log record submitted to the Ultralytics logger.

    Returns:
        False to prevent its own stdout handler from emitting the record.
    """
    root_logger = logging.getLogger()
    if record.levelno >= logging.WARNING and root_logger.isEnabledFor(record.levelno):
        root_logger.handle(record)
    return False


def setup_logging(console_logging_level="WARNING", file_logging_level="DEBUG", log_file_path=None):
    """Configure the processing CLI's stderr and optional file destinations.

    Args:
        console_logging_level: Minimum severity for stderr.
        file_logging_level: Minimum severity for the file.
        log_file_path: Optional path to append to, creating parents as needed.

    Raises:
        OSError: A configured log file or its parent directories cannot be opened or created.
    """
    console_handler = logging.StreamHandler()
    console_handler.setLevel(console_logging_level)
    handlers = [("peoplegator-processing-console", console_handler)]
    if log_file_path is not None:
        path = Path(log_file_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(path, mode="a", encoding="utf-8")
        file_handler.setLevel(file_logging_level)
        handlers.append(("peoplegator-processing-file", file_handler))

    formatter = logging.Formatter('[%(levelname)s|%(asctime)s|%(filename)s:%(name)s]: %(message)s', datefmt="%Y-%m-%d_%H-%M-%S")
    root_logger = logging.getLogger()
    for handler in root_logger.handlers[:]:
        if handler.name in {"peoplegator-processing-console", "peoplegator-processing-file"} or (
            type(handler) is logging.StreamHandler and handler.stream is sys.stderr
        ):
            root_logger.removeHandler(handler)
            handler.close()

    for name, handler in handlers:
        handler.set_name(name)
        handler.setFormatter(formatter)
        handler.addFilter(processing_log_filter)
        root_logger.addHandler(handler)
    root_logger.setLevel(min(handler.level for _, handler in handlers))

    # Install the filter before the parser imports Ultralytics and it adds its stdout handler.
    logging.getLogger("ultralytics").addFilter(route_ultralytics_record)

    logger.info("Logging initialized")


def get_device(device, gpu_index=None, logger=None):
    """Select a torch device, claiming GPUs when no explicit GPU index is supplied.

    Args:
        device: Processing device (torch device or cpu/gpu selection).
        gpu_index: Optional explicit CUDA index; overrides automatic device selection.
        logger: Optional logger passed to GPU allocation.

    Returns:
        The selected torch.device.
    """
    if gpu_index is None:
        if device == "gpu":
            safe_gpu.claim_gpus(logger=logger)
            torch_device = torch.device("cuda")
        else:
            torch_device = torch.device("cpu")
    else:
        torch_device = torch.device(f"cuda:{gpu_index}")

    return torch_device


def get_value_or_none(config, section, key, getboolean: bool = False):
    """Return an INI value, optionally parsed as a boolean, or None if absent.

    Args:
        config: INI configuration or engine section for this component.
        section: INI section name.
        key: Configuration key or landmark label for this operation.
        getboolean: Whether to parse the value as a boolean; defaults to False.
    """
    if config.has_option(section, key):
        if getboolean:
            value = config.getboolean(section, key)
        else:
            value = config[section][key]
    else:
        value = None
    return value


def load_config(config_path):
    """Read an INI file and return its ConfigParser.

    Args:
        config_path: Path to the INI configuration file to read.
    """
    config = configparser.ConfigParser()
    config.read(config_path)
    return config


def create_document_parser(config, device, config_path):
    """Create the configured document-processing pipeline.

    Args:
        config: INI configuration or engine section for this component.
        device: Processing device (torch device or cpu/gpu selection).
        config_path: Base directory for relative engine resource paths.

    Returns:
        A parser with engines in configuration section order.
    """
    from people_gator.core.document_parser import DocumentParser

    document_parser = DocumentParser(config, device, config_path)
    return document_parser


def load_document(input_images_path, input_xml_path=None, input_alto_path=None, input_metadata_path=None):
    """Construct a document from images, optional XML layouts, and metadata.

    Args:
        input_images_path: Input directory containing page JPEGs.
        input_xml_path: Optional PAGE XML directory.
        input_alto_path: Optional ALTO XML directory.
        input_metadata_path: Optional document/page metadata JSON path.

    Returns:
        A document with the supplied inputs loaded according to its defaults.
    """
    document = PeopleGatorDocument(page_images_dir=input_images_path, page_xmls_dir=input_xml_path, alto_xmls_dir=input_alto_path, metadata_path=input_metadata_path)
    return document


def save_face_prompts(document, output_path):
    """Write a separate UTF-8 JSON attempt list for every face, including empty ones.

    Args:
        document: Processed document with page layouts and face metadata.
        output_path: Output directory, relative to the working directory or absolute.
    """
    os.makedirs(output_path, exist_ok=True)
    for page_index, page in enumerate(document.page_layouts):
        page_id = quote(str(page.id or "page"), safe="").replace("_", "%5F")
        for region_index, face in enumerate(page.regions):
            if not isinstance(face, PeopleGatorFaceRegionLayout):
                continue
            metadata = face.face_metadata
            tag_id = metadata.tag_id if metadata is not None else None
            tag = tag_id or face.id or "face"
            face_id = quote(str(tag), safe="").replace("_", "%5F")
            filename = f"{page_index}_{page_id}_{region_index}_{face_id}.json"
            with open(os.path.join(output_path, filename), 'w', encoding='utf-8') as stream:
                json.dump(metadata.prompts if metadata is not None else [], stream, ensure_ascii=False, indent=4)


def write_face_embeddings(faces, output_file, jsonlines):
    """Write all stored embeddings from the supplied faces using AnnoPage's format.

    Args:
        faces: Face regions in output order.
        output_file: Destination file path.
        jsonlines: Whether to write one JSON object per line instead of an array.
    """
    embeddings = (embedding for face in faces for embedding in face.embeddings)
    with output_file.open('w', encoding='utf-8') as stream:
        if jsonlines:
            for embedding in embeddings:
                stream.write(embedding.model_dump_json() + '\n')
        else:
            json.dump([embedding.model_dump() for embedding in embeddings], stream, ensure_ascii=False, indent=4)


def main():
    """Process configured input pages and write the requested outputs.

    Returns:
        Zero after the command completes normally.
    """
    args = parse_arguments()
    config_path = args.config

    config_exists = os.path.isfile(config_path)
    config = load_config(config_path) if config_exists else configparser.ConfigParser()
    console_level = args.console_logging_level or config.get('PARSE_FOLDER', 'CONSOLE_LOGGING_LEVEL', fallback='WARNING')
    file_level = args.file_logging_level or config.get('PARSE_FOLDER', 'FILE_LOGGING_LEVEL', fallback='DEBUG')
    log_file_path = args.log_file_path
    if log_file_path is None:
        log_file_path = config.get('PARSE_FOLDER', 'LOG_FILE_PATH', fallback=None)

    for key, level in (('CONSOLE_LOGGING_LEVEL', console_level), ('FILE_LOGGING_LEVEL', file_level)):
        if level not in LOG_LEVELS:
            raise SystemExit(f"Invalid {key}. Expected one of: {', '.join(LOG_LEVELS)}.")

    try:
        setup_logging(console_level, file_level, log_file_path)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"Cannot open processing log {log_file_path!r}: {exc}") from exc

    logger.debug("Processing CLI initialized on device %s", args.device)

    if not config_exists:
        logger.error("Config file does not exist: '%s'.", config_path)
        exit(-1)

    logger.debug("Processing configuration loaded")

    if 'PARSE_FOLDER' not in config:
        config.add_section('PARSE_FOLDER')

    if args.input_image_path is not None:
        config['PARSE_FOLDER']['INPUT_IMAGE_PATH'] = args.input_image_path

    if args.input_xml_path is not None:
        config['PARSE_FOLDER']['INPUT_XML_PATH'] = args.input_xml_path

    if args.input_alto_path is not None:
        config['PARSE_FOLDER']['INPUT_ALTO_PATH'] = args.input_alto_path

    if args.input_metadata_path is not None:
        config['PARSE_FOLDER']['INPUT_METADATA_PATH'] = args.input_metadata_path

    if args.output_xml_path is not None:
        config['PARSE_FOLDER']['OUTPUT_XML_PATH'] = args.output_xml_path

    if args.output_alto_path is not None:
        config['PARSE_FOLDER']['OUTPUT_ALTO_PATH'] = args.output_alto_path

    if args.output_render_path is not None:
        config['PARSE_FOLDER']['OUTPUT_RENDER_PATH'] = args.output_render_path

    if args.output_face_prompts_path is not None:
        config['PARSE_FOLDER']['OUTPUT_FACE_PROMPTS_PATH'] = args.output_face_prompts_path

    if args.output_embeddings_path is not None:
        config['PARSE_FOLDER']['OUTPUT_EMBEDDINGS_PATH'] = args.output_embeddings_path

    if args.output_embeddings_file is not None:
        config['PARSE_FOLDER']['OUTPUT_EMBEDDINGS_FILE'] = args.output_embeddings_file

    if args.processing_checkpoints is not None:
        config['PARSE_FOLDER']['PROCESSING_CHECKPOINTS'] = args.processing_checkpoints

    if args.import_from_app:
        config['PARSE_FOLDER']['IMPORT_FROM_APP'] = 'yes'

    if args.export_to_app:
        config['PARSE_FOLDER']['EXPORT_TO_APP'] = 'yes'

    if args.drop_existing_annotations:
        config['PARSE_FOLDER']['DROP_EXISTING_ANNOTATIONS'] = 'yes'

    output_embeddings_path = get_value_or_none(config, 'PARSE_FOLDER', 'OUTPUT_EMBEDDINGS_PATH')
    output_embeddings_file = get_value_or_none(config, 'PARSE_FOLDER', 'OUTPUT_EMBEDDINGS_FILE')
    if output_embeddings_path and output_embeddings_file:
        logger.error("Choose only one embedding destination (OUTPUT_EMBEDDINGS_PATH or OUTPUT_EMBEDDINGS_FILE).")
        return 2

    device = get_device(args.device, args.gpu_id, logging.getLogger("safe_gpu"))

    config_dir = os.path.dirname(config_path)

    document_parser = create_document_parser(config, device, config_path=config_dir)

    input_image_path = get_value_or_none(config, 'PARSE_FOLDER', 'INPUT_IMAGE_PATH')
    input_xml_path = get_value_or_none(config, 'PARSE_FOLDER', 'INPUT_XML_PATH')
    input_alto_path = get_value_or_none(config, 'PARSE_FOLDER', 'INPUT_ALTO_PATH')
    input_metadata_path = get_value_or_none(config, 'PARSE_FOLDER', 'INPUT_METADATA_PATH')
    output_xml_path = get_value_or_none(config, 'PARSE_FOLDER', 'OUTPUT_XML_PATH')
    output_alto_path = get_value_or_none(config, 'PARSE_FOLDER', 'OUTPUT_ALTO_PATH')
    output_render_path = get_value_or_none(config, 'PARSE_FOLDER', 'OUTPUT_RENDER_PATH')
    output_face_prompts_path = get_value_or_none(config, 'PARSE_FOLDER', 'OUTPUT_FACE_PROMPTS_PATH')

    import_from_app = get_value_or_none(config, 'PARSE_FOLDER', 'IMPORT_FROM_APP', getboolean=True)
    export_to_app = get_value_or_none(config, 'PARSE_FOLDER', 'EXPORT_TO_APP', getboolean=True)
    drop_existing_annotations = get_value_or_none(config, 'PARSE_FOLDER', 'DROP_EXISTING_ANNOTATIONS', getboolean=True)

    if import_from_app is None:
        import_from_app = False

    if export_to_app is None:
        export_to_app = False

    if drop_existing_annotations is None:
        drop_existing_annotations = False

    document = None if args.resume_from_checkpoint else load_document(input_images_path=input_image_path,
                             input_xml_path=input_xml_path,
                             input_alto_path=input_alto_path,
                             input_metadata_path=input_metadata_path)

    processing_options = dict(import_from_app=import_from_app, export_to_app=export_to_app,
                              drop_existing_annotations=drop_existing_annotations)
    if args.resume_from_checkpoint:
        processing_options['resume_from_checkpoint'] = args.resume_from_checkpoint
    document = document_parser.process_document(document, **processing_options)


    if output_xml_path and not os.path.exists(output_xml_path):
        os.makedirs(output_xml_path)

    if output_alto_path and not os.path.exists(output_alto_path):
        os.makedirs(output_alto_path)

    if output_xml_path:
        logger.info("Writing PAGE XML output")
        document.to_pagexml(output_xml_path)

    if output_alto_path:
        logger.info("Writing ALTO XML output")
        document.to_altoxml(output_alto_path)

    render_failures = 0
    if output_render_path:
        if not os.path.exists(output_render_path):
            os.makedirs(output_render_path)

        for page_image, page_layout in document.pages_iterator():
            rendered_image = render_to_image(page_image, page_layout)
            output_image_path = os.path.join(output_render_path, f"{page_layout.id}.jpg")
            if cv2.imwrite(output_image_path, rendered_image):
                logger.debug("Document %s page %s: wrote rendered image", document.id, page_layout.id)
            else:
                render_failures += 1
                logger.warning("Document %s page %s: could not write rendered image; continuing output",
                               document.id, page_layout.id)

    if output_face_prompts_path:
        logger.info("Document %s: writing face interaction files", document.id)
        save_face_prompts(document, output_face_prompts_path)

    if output_embeddings_path:
        logger.info("Document %s: writing per-page embedding files", document.id)
        directory = Path(output_embeddings_path)
        directory.mkdir(parents=True, exist_ok=True)
        extension = 'jsonl' if args.embeddings_jsonlines else 'json'
        for page in document.page_layouts:
            write_face_embeddings(page.faces, directory / f"{page.id}.{extension}", args.embeddings_jsonlines)
    elif output_embeddings_file:
        logger.info("Document %s: writing document embedding file", document.id)
        output_file = Path(output_embeddings_file)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        write_face_embeddings(document.faces, output_file, args.embeddings_jsonlines)

    if render_failures:
        logger.info("Processing finished with %d failed render writes", render_failures)
    elif import_from_app or export_to_app:
        logger.info("Processing finished; see app import/export diagnostics for transfer outcomes")
    else:
        logger.info("Processing completed successfully.")

    return 0


if __name__ == "__main__":
    exit(main())
