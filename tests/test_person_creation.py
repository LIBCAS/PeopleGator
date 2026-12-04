"""PeopleGatorApp person creation through the database service."""

from unittest.mock import Mock

import pytest


@pytest.fixture
def service(runtime_mode):
    if runtime_mode == "client":
        pytest.skip("Database service requires processing extras")

    from people_gator.core.db import DatabaseApiService

    service = object.__new__(DatabaseApiService)
    service.api_url = "https://example.invalid/"
    service.connector = Mock()
    return service


@pytest.mark.parametrize(("birth_date", "death_date"), [
    ("1890-01-09", "1938-12-25"),
    ("1890-01", "1938"),
    (None, None),
])
def test_create_person_posts_supplied_fields(service, birth_date, death_date):
    fields = {
        "name": "Karel Čapek",
        "first_name": "Karel",
        "middle_names": "Josef Jan",
        "surname": "Čapek",
        "birth_date": birth_date,
        "death_date": death_date,
        "description": "A Czech writer and playwright.",
        "short_description": "Writer",
        "aliases": ["K. Čapek"],
        "wikidata_id": "Q155147",
        "nlcr_authority_id": "jk01021023",
    }
    created = {"entity_id": "new", **fields}
    service.connector.post.return_value = Mock(status_code=201)
    service.connector.post.return_value.json.return_value = created

    assert service.create_person(**fields) == created
    service.connector.post.assert_called_once_with("https://example.invalid/api/v1/people", json=fields)


def test_create_person_returns_requested_model(service):
    from pydantic import BaseModel

    class PersonResponse(BaseModel):
        entity_id: str

    service.connector.post.return_value = Mock(status_code=201)
    service.connector.post.return_value.json.return_value = {"entity_id": "new"}

    assert service.create_person("Karel Čapek", response_model=PersonResponse) == PersonResponse(entity_id="new")
    service.connector.post.assert_called_once_with("https://example.invalid/api/v1/people", json={
        "name": "Karel Čapek",
        "first_name": None,
        "middle_names": None,
        "surname": None,
        "birth_date": None,
        "death_date": None,
        "description": None,
        "short_description": None,
        "aliases": [],
        "wikidata_id": None,
        "nlcr_authority_id": None,
    })


@pytest.mark.parametrize("status", [200, 422])
def test_create_person_requires_created_status(service, caplog, status):
    response = Mock(status_code=status, text="Request rejected")
    service.connector.post.return_value = response

    assert service.create_person("Karel Čapek") is None
    response.json.assert_not_called()
    assert f"create_person failed (HTTP {status}); expected 201 [POST people endpoint]" in caplog.text
    assert "API response: Request rejected" in caplog.text


def test_create_person_propagates_invalid_json(service, caplog):
    response = Mock(status_code=201, text="Invalid JSON body")
    failure = ValueError("Invalid JSON")
    response.json.side_effect = failure
    service.connector.post.return_value = response

    with pytest.raises(ValueError) as caught:
        service.create_person("Karel Čapek")

    assert caught.value is failure
    assert "create_person: invalid JSON response (HTTP 201) [POST people endpoint]" in caplog.text


def test_create_person_returns_none_for_invalid_response_model(service, caplog):
    from pydantic import BaseModel

    class PersonResponse(BaseModel):
        entity_id: str

    response = Mock(status_code=201, text="{}")
    response.json.return_value = {}
    service.connector.post.return_value = response

    assert service.create_person("Karel Čapek", response_model=PersonResponse) is None
    assert "create_person: invalid response model (ValidationError, HTTP 201)" in caplog.text
    assert "validation error count: 1" in caplog.text
