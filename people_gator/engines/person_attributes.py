"""Structured person fields shared by the processing LLM responses."""

from datetime import date

from pydantic import BaseModel, ConfigDict, field_validator, model_validator


def _require_person_attributes(schema):
    """Make nullable person values explicit in the strict provider schema.

    Args:
        schema: Generated object schema. Local validation accepts missing optional values.
    """
    schema['additionalProperties'] = False
    required = schema.setdefault('required', [])
    for field in ('first_name', 'middle_names', 'surname', 'birth_date', 'death_date'):
        schema['properties'][field].pop('default', None)
        required.append(field)


class PersonAttributesResult(BaseModel):
    """Optional source-supported name components and full calendar life dates."""

    model_config = ConfigDict(json_schema_extra=_require_person_attributes)

    first_name: str | None = None
    middle_names: str | None = None
    surname: str | None = None
    birth_date: str | None = None
    death_date: str | None = None

    @field_validator('birth_date', 'death_date')
    @classmethod
    def validate_date(cls, value):
        """Require a complete calendar date in YYYY-MM-DD form.

        Args:
            value: Proposed life date or None.
        """
        if value is not None and date.fromisoformat(value).isoformat() != value:
            raise ValueError('Life dates must use YYYY-MM-DD')
        return value

    @model_validator(mode='after')
    def validate_life_dates(self):
        """Require chronological order when both life dates are known."""
        if self.birth_date is not None and self.death_date is not None and self.death_date < self.birth_date:
            raise ValueError('Death date precedes birth date')
        return self

    def person_attributes(self):
        """Return the known person fields for evidence or person creation."""
        values = {
            'first_name': self.first_name, 'middle_names': self.middle_names, 'surname': self.surname,
            'birth_date': self.birth_date, 'death_date': self.death_date,
        }
        return {key: value for key, value in values.items() if value is not None}
