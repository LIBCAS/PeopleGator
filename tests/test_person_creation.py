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
    created = {"entity_id": "new", "entity_type": "person", **fields}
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


def test_search_people_sends_existing_query_terms(service):
    result = {'items': [{'entity_id': 'person'}]}
    service.connector.get.return_value = Mock(status_code=200)
    service.connector.get.return_value.json.return_value = result

    assert service.search_people(['Karel', ' Karel ', '', 'writer']) is result
    service.connector.get.assert_called_once_with(
        'https://example.invalid/api/v1/search-people', params={'query.text': ['Karel', 'writer']})


@pytest.mark.parametrize('birth_date', ['1890-01-09', '1890-01', '1890', None])
def test_get_and_patch_person_pass_partial_dates_and_distinguish_omission(service, birth_date):
    from people_gator.core.db import AppPersonResponse

    record = {
        'entity_id': 'person', 'entity_type': 'person', 'name': 'Karel Čapek',
        'first_name': 'Karel', 'middle_names': None, 'surname': 'Čapek',
        'birth_date': birth_date, 'death_date': '1938', 'description': 'Writer',
        'short_description': None, 'wikidata_id': None, 'nlcr_authority_id': None,
    }
    service.connector.get.return_value = Mock(status_code=200)
    service.connector.get.return_value.json.return_value = record
    service.connector.patch.return_value = Mock(status_code=200)
    service.connector.patch.return_value.json.return_value = record | {'death_date': None}

    person = service.get_person_info('person', response_model=AppPersonResponse)
    assert person.to_identity(None).birth_date == birth_date
    assert person.to_identity(None).death_date == '1938'
    service.connector.get.assert_called_once_with('https://example.invalid/api/v1/people/person')

    updated = service.update_person('person', birth_date=birth_date, death_date=None)
    service.connector.patch.assert_called_once_with(
        'https://example.invalid/api/v1/people/person', json={'birth_date': birth_date, 'death_date': None})
    assert updated == record | {'death_date': None}


@pytest.mark.parametrize(('operation', 'method'), [
    ('search_people', 'get'), ('get_person_info', 'get'), ('update_person', 'patch'),
])
@pytest.mark.parametrize('failure', ['status', 'invalid-json'])
def test_person_endpoint_failure_logs_without_private_data(service, caplog, operation, method, failure):
    import logging

    response = Mock(status_code=503 if failure == 'status' else 200, text='private response body')
    error = ValueError('private invalid JSON')
    response.json.side_effect = error
    requests = {'get': service.connector.get, 'patch': service.connector.patch}
    requests[method].return_value = response
    operations = {
        'search_people': service.search_people, 'get_person_info': service.get_person_info,
        'update_person': service.update_person,
    }
    if failure == 'status':
        assert operations[operation]('private argument') is None
        response.json.assert_not_called()
    else:
        with pytest.raises(ValueError) as caught:
            operations[operation]('private argument')
        assert caught.value is error
    assert any(operation in record.message and record.levelno >= logging.WARNING for record in caplog.records)
    assert 'private' not in caplog.text
