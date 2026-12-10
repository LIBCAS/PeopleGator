import logging
import argparse

from doc_api.adapter import Adapter
from doc_api.connector import Connector
from doc_api.api.schemas.base_objects import Engine
from doc_client.doc_client_wrapper import DocClientWrapper


def parse_args():
    """Parse client submission or engine-listing arguments from the command line.

    Returns:
        An argparse.Namespace with the parsed command options.
    """
    parser = argparse.ArgumentParser()

    parser.add_argument("--api-url", type=str, help="URL of the API endpoint.", required=True)
    parser.add_argument("--api-key", type=str, help="API key for authentication.", required=True)

    group1 = parser.add_mutually_exclusive_group(required=True)
    group1.add_argument("--list-engines", action="store_true", help="List available engines and exit.")

    group1.add_argument("--images", type=str, help="Path to directory with images.")

    parser.add_argument("--metadata", type=str, help="Path to the metadata JSON.", required=False, default=None)
    parser.add_argument("--engine-name", type=str, help="Name of the processing engine to use.", required=False, default=None)
    parser.add_argument("--output", type=str, help="Path to the output dir.", required=False, default="./")

    group2 = parser.add_mutually_exclusive_group(required=False)
    group2.add_argument("--alto-xmls", type=str, help="Path to directory with ALTO XMLs.", required=False, default=None)
    group2.add_argument("--page-xmls", type=str, help="Path to directory with PAGE XMLs.", required=False, default=None)

    parser.add_argument("--output-alto", action="store_true", help="Include enriched ALTO XML in the job results.")
    parser.add_argument("--output-page", action="store_true", help="Include enriched PAGE XML in the job results.")
    parser.add_argument("--output-renders", action="store_true", help="Include annotated page images in the job results.")
    parser.add_argument("--output-face-prompts", action="store_true", help="Include per-face prompt and response diagnostics.")
    parser.add_argument("--output-embeddings", action="store_true", help="Include per-page face embeddings in the job results.")
    parser.add_argument("--output-embeddings-jsonlines", action="store_true",
                        help="Use JSON Lines for embeddings requested with --output-embeddings.")

    parser.add_argument("--polling-interval", help="Time in seconds to wait between result checks.", required=False, default=1.0, type=float)
    parser.add_argument("--logging-level", help="Logging level.", required=False, type=str, choices=["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"], default="INFO")

    args = parser.parse_args()
    return args


def build_engine_settings(output_alto: bool = False,
                          output_page: bool = False,
                          output_renders: bool = False,
                          output_face_prompts: bool = False,
                          output_embeddings: bool = False,
                          output_embeddings_jsonlines: bool = False) -> dict:
    """Build DocAPI job settings from the requested outputs.

    Args:
        output_alto: Include enriched ALTO XML.
        output_page: Include enriched PAGE XML.
        output_renders: Include annotated page images.
        output_face_prompts: Include per-face prompt and response diagnostics.
        output_embeddings: Include per-page face embeddings.
        output_embeddings_jsonlines: Use JSON Lines for embedding files.

    Returns:
        Job settings containing only enabled keys in the outputs dictionary.
    """
    outputs = {}
    if output_alto:
        outputs["alto"] = True
    if output_page:
        outputs["page"] = True
    if output_renders:
        outputs["renders"] = True
    if output_face_prompts:
        outputs["face_prompts"] = True
    if output_embeddings:
        outputs["embeddings"] = True
    if output_embeddings_jsonlines:
        outputs["embeddings_jsonlines"] = True
    return {"outputs": outputs}


class PeopleGatorClient(DocClientWrapper):
    """DocAPI client using the inherited job submission and retrieval pipeline."""
    pass


def setup_logging(logging_level):
    """Set the root logging level and format, adding handlers only when needed.

    Args:
        logging_level: Root logging level name accepted by the CLI.
    """
    level = logging.getLevelName(logging_level)

    console_log_formatter = logging.Formatter('%(message)s')

    root_logger = logging.getLogger()
    root_logger.setLevel(level)

    if not root_logger.handlers:
        console_handler = logging.StreamHandler()
        root_logger.addHandler(console_handler)

    root_handler = root_logger.handlers[0]
    root_handler.setFormatter(console_log_formatter)


def format_engines(engines: list[Engine]) -> str:
    """Return human-readable engine names and descriptions, including an empty message.

    Args:
        engines: Available DocAPI engine descriptions.
    """
    if not engines:
        return "No available engines."

    lines = ["Available engines:", ""]
    for engine in engines:
        lines.append(f"Name: '{engine.name}'")

        if len(engine.description) > 80 or "\n" in engine.description:
            lines.append("Description:")
            lines.append(engine.description)
        else:
            lines.append(f"Description: {engine.description}")

        lines.append("")

    output = "\n".join(lines).strip()
    return output


def main():
    """List engines or submit and retrieve a document job.

    Returns:
        Zero on success, or one if the job pipeline or engine listing fails.
    """
    args = parse_args()

    setup_logging(args.logging_level)
    logger = logging.getLogger(__name__)

    logger.debug("Initializing DocAPI client")
    connector = Connector(args.api_key, user_agent="AnnoPageClient/1.0")

    if args.list_engines:
        adapter = Adapter(args.api_url, connector)
        engines = adapter.get_engines()
        if not engines.is_success:
            logger.error("Failed to list available engines.")
            return 1
        if engines.data:
            output = format_engines(engines.data)
            logger.info(output)
        else:
            logger.info("No available engines.")

    else:
        client = PeopleGatorClient(api_url=args.api_url,
                                   connector=connector,
                                   polling_interval=args.polling_interval)
        engine_settings = build_engine_settings(
            output_alto=args.output_alto,
            output_page=args.output_page,
            output_renders=args.output_renders,
            output_face_prompts=args.output_face_prompts,
            output_embeddings=args.output_embeddings,
            output_embeddings_jsonlines=args.output_embeddings_jsonlines,
        )

        logger.info("Submitting document job and waiting for results")
        job = client.run_job_pipeline(
            images_dir=args.images,
            result_dir=args.output,
            alto_dir=args.alto_xmls,
            page_xml_dir=args.page_xmls,
            meta_file=args.metadata,
            engine_name=args.engine_name,
            engine_settings=engine_settings,
        )
        if job is None:
            return 1

    logger.debug("Client operation completed")
    return 0


if __name__ == "__main__":
    exit(main())
