"""Shared fixture builders for processing regressions."""


UNKNOWN_PERSON_FIELDS = dict(first_name=None, middle_names=None, surname=None, birth_date=None, death_date=None)


def responses_result(status, output_text='', *, incomplete_details=None, usage=None):
    """Model a Responses result at the mocked SDK request boundary."""
    from openai.types.responses import Response, ResponseOutputMessage, ResponseOutputText

    text = ResponseOutputText.model_construct(type='output_text', text=output_text)
    message = ResponseOutputMessage.model_construct(type='message', content=[text])
    return Response.model_construct(
        status=status, output=[message], incomplete_details=incomplete_details, usage=usage)


def mention_fields(mention):
    """Snapshot source evidence while retaining the original line and identity references."""
    identity = mention.page_identity.identity if mention.page_identity is not None else None
    return (
        mention.name, mention.context, tuple(mention.spans),
        identity.to_dict() if identity is not None else None, mention.page_identity,
    )
