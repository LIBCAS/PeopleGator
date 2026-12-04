import os
import logging
import cv2
import json
import numpy as np

from dataclasses import replace
from functools import partial
from lxml import etree as ET
from typing import Tuple

from pero_ocr.core.layout import RegionLayout, TextLine, ALTOVersion, PAGEVersion, create_ocr_processing_element
from anno_page.core.layout import AnnoPagePageLayout, AnnoPageRegionLayout, set_position_and_size, get_next_id, get_page_element, get_print_space_coords, update_print_space_and_margins
from anno_page.core.metadata import BaseMetadata as AnnoPageBaseMetadata
from anno_page.core.utils import find_or_create_tags_element, get_root_element, find_or_create_element
from anno_page.enums import Language

from people_gator.text import SourceLine, SourceSpan
from people_gator import globals
from people_gator.core.utils import load_image, find_source_region_by_bounding_box
from people_gator.core.services import DateTimeService


logger = logging.getLogger(__name__)


class Position:
    """A point in page-image pixel coordinates; x and y are stored unchanged."""

    def __init__(self, x: float|int, y: float|int):
        """Store horizontal and vertical pixel coordinates.

        Args:
            x: Horizontal page coordinate in pixels.
            y: Vertical page coordinate in pixels.
        """
        self.x = x
        self.y = y

    def __repr__(self):
        """Return a diagnostic representation of the stored fields.

        Returns:
            A diagnostic string; it may contain document or person data.
        """
        return f"Position(x={self.x}, y={self.y})"

    def to_json(self):
        """Return the point as an x/y mapping."""
        return {"x": self.x, "y": self.y}

    @classmethod
    def from_json(cls, data):
        """Build a point from the mapping's optional x and y values.

        Args:
            data: Serialized object field mapping.
        """
        x = data.get("x")
        y = data.get("y")
        return cls(x, y)


class PeopleGatorIdentity:
    """A proposed person name and attributes, optional app ID, and external IDs."""

    def __init__(self, name: str|None, peoplegator_id: str|None, other_ids: dict[str, str]|None = None,
                 *, first_name: str | None = None, middle_names: str | None = None,
                 surname: str | None = None, birth_date: str | None = None,
                 death_date: str | None = None):
        """Store a proposed name and optional app/external identifiers.

        Args:
            name: Proposed person name, or None when unknown.
            peoplegator_id: App person identifier, or None when unresolved.
            other_ids: External authority-to-identifier mapping, or None.
            first_name: Optional given name.
            middle_names: Optional space-separated middle names.
            surname: Optional family name.
            birth_date: Optional full birth date in YYYY-MM-DD form.
            death_date: Optional full death date in YYYY-MM-DD form.
        """
        self.name: str|None = name
        self.peoplegator_id: str|None = peoplegator_id
        self.other_ids: dict[str, str]|None = other_ids
        self.first_name: str | None = first_name
        self.middle_names: str | None = middle_names
        self.surname: str | None = surname
        self.birth_date: str | None = birth_date
        self.death_date: str | None = death_date

    def __repr__(self):
        """Return a diagnostic representation of the stored fields.

        Returns:
            A diagnostic string; it may contain document or person data.
        """
        return f"PeopleGatorIdentity(name={self.name}, peoplegator_id={self.peoplegator_id}, other_ids={self.other_ids})"

    def to_altoxml(self, mods, mods_namespace):
        """Append the personal name and authority IDs to a MODS element.

        Args:
            mods: Parent MODS XML element.
            mods_namespace: MODS namespace URI.
        """
        self._add_name_element(mods, mods_namespace, self.name, self.peoplegator_id, self.other_ids)    

    def to_dict(self):
        """Return a serializable mapping of the stored fields."""
        attributes = {
            "first_name": self.first_name, "middle_names": self.middle_names, "surname": self.surname,
            "birth_date": self.birth_date, "death_date": self.death_date,
        }
        return {
            "name": self.name,
            "peoplegator_id": self.peoplegator_id,
            "other_ids": self.other_ids,
            **{key: value for key, value in attributes.items() if value is not None},
        }

    @classmethod
    def from_dict(cls, data: dict):
        """Build an instance from its serialized field mapping.

        Args:
            data: Serialized object field mapping.
        """
        name: str|None = data.get("name")
        peoplegator_id: str|None = data.get("peoplegator_id")
        other_ids: dict[str, str]|None = data.get("other_ids")

        return cls(name=name, peoplegator_id=peoplegator_id, other_ids=other_ids,
                   first_name=data.get("first_name"), middle_names=data.get("middle_names"),
                   surname=data.get("surname"), birth_date=data.get("birth_date"),
                   death_date=data.get("death_date"))
    
    @staticmethod
    def _add_name_element(mods, mods_namespace, name: str|None, peoplegator_id: str|None, other_ids: dict[str, str]|None = None):
        """Append a personal MODS name and available authority identifiers.

        Args:
            mods: Parent MODS XML element.
            mods_namespace: MODS namespace URI.
            name: Proposed person name, or None when unknown.
            peoplegator_id: App person identifier, or None when unresolved.
            other_ids: External authority-to-identifier mapping, or None.
        """
        name_element = ET.SubElement(mods, f"{{{mods_namespace}}}name")
        name_element.attrib["type"] = "personal"
        name_element.attrib["authority"] = "peoplegator"

        if name:
            name_part = ET.SubElement(name_element, f"{{{mods_namespace}}}namePart")
            name_part.text = name

        if peoplegator_id:
            name_identifier_peoplegator = ET.SubElement(name_element, f"{{{mods_namespace}}}nameIdentifier")
            name_identifier_peoplegator.attrib["type"] = "peoplegator"
            name_identifier_peoplegator.text = f"uuid:{peoplegator_id}"

        if other_ids:
            for id_type, id_value in other_ids.items():
                name_identifier_other = ET.SubElement(name_element, f"{{{mods_namespace}}}nameIdentifier")
                name_identifier_other.attrib["type"] = id_type
                name_identifier_other.text = id_value


class PeopleGatorPageIdentity(AnnoPageBaseMetadata):
    """Page-local XML identifiers and provenance for a shared person identity."""

    def __init__(self,
                 tag_id: str,
                 mods_id: str,
                 identity: PeopleGatorIdentity,
                 mods_uuid: str | None = None,
                 record_identifier: str | None = None,
                 used_ai_models: dict | None = None,
                 creation_date_time=None,
                 confidence: float | None = None):
        """Initialize PeopleGatorPageIdentity from the supplied settings and data.

        Args:
            tag_id: Page-local ALTO tag identifier.
            mods_id: MODS record identifier used by XML references.
            identity: Person identity shared by the occurrences.
            mods_uuid: Optional MODS UUID forwarded to the metadata base class.
            record_identifier: Optional provenance record identifier.
            used_ai_models: Optional model-name provenance mapping.
            creation_date_time: Optional record creation timestamp.
            confidence: Optional confidence value.
        """
        super().__init__(tag_id,
                         mods_id,
                         mods_uuid,
                         record_identifier,
                         used_ai_models,
                         creation_date_time,
                         confidence)

        self.identity = identity

    def __repr__(self):
        """Return a diagnostic representation of the stored fields.

        Returns:
            A diagnostic string; it may contain document or person data.
        """
        return f"PeopleGatorPageIdentity(identity={self.identity}, tag_id={self.tag_id}, mods_id={self.mods_id}, mods_uuid={self.mods_uuid}, record_identifier={self.record_identifier}, used_ai_models={self.used_ai_models}, creation_date_time={self.creation_date_time}, confidence={self.confidence})"

    def to_altoxml(self, tags):
        """Append a person NamedEntityTag with MODS identity and provenance.

        Args:
            tags: Parent ALTO Tags element.
        """
        named_entity_tag = ET.SubElement(tags, "NamedEntityTag")
        xml_data = ET.SubElement(named_entity_tag, "XmlData")

        named_entity_tag.set("ID", self.tag_id)
        named_entity_tag.set("LABEL", "person")

        mods_namespace = globals.mods_xml_namespace
        mods_xmlns = {globals.mods_xml_prefix: mods_namespace}
        mods = ET.SubElement(xml_data, f"{{{mods_namespace}}}mods", nsmap=mods_xmlns)

        mods.set("ID", self.mods_id)

        self.identity.to_altoxml(mods, mods_namespace)

        if self.creation_date_time is not None:
            creation_date_time = self.creation_date_time
        else:
            creation_date_time = DateTimeService.get_datetime_now().isoformat(timespec='seconds')

        self._add_record_info_element(mods,
                                      mods_namespace,
                                      content_source=globals.software_name,
                                      creation_date_time=creation_date_time,
                                      record_identifier=self.record_identifier,
                                      confidence=self.confidence,
                                      used_ai_models=self.used_ai_models)

    @classmethod
    def from_altoxml(cls):
        """Reserved ALTO reader; raises NotImplementedError.

        Raises:
            NotImplementedError: ALTO face/identity import is not implemented.
        """
        raise NotImplementedError("Not implemented yet.")

    def to_dict(self):
        """Return a serializable mapping of the stored fields."""
        result = super().to_dict()
        result.update({
            "identity": self.identity.to_dict() if self.identity is not None else None
        })

        return result

    @classmethod
    def from_dict(cls, data: dict):
        """Build an instance from its serialized field mapping.

        Args:
            data: Serialized object field mapping.

        Raises:
            ValueError: If tag_id, mods_id, or identity is missing or None.
        """
        tag_id: str|None = data.get("tag_id")
        if tag_id is None:
            raise ValueError("Missing 'tag_id' in data.")

        mods_id: str|None = data.get("mods_id")
        if mods_id is None:
            raise ValueError("Missing 'mods_id' in data.")

        identity_data: dict|None = data.get("identity")
        if identity_data is None:
            raise ValueError("Missing 'identity' in data.")

        identity: PeopleGatorIdentity = PeopleGatorIdentity.from_dict(identity_data)

        name: str|None = data.get("name")
        peoplegator_id: str|None = data.get("peoplegator_id")

        return cls(tag_id=tag_id,
                   mods_id=mods_id,
                   mods_uuid=data.get("mods_uuid"),
                   record_identifier=data.get("record_identifier"),
                   used_ai_models=data.get("used_ai_models"),
                   creation_date_time=data.get("creation_date_time"),
                   confidence=data.get("confidence"),
                   identity=identity)


class PeopleGatorFaceMetadata(AnnoPageBaseMetadata):
    """Face landmarks, provenance, identity and separate LLM diagnostics.

    Attributes:
        prompts: Ordered face-associated LLM attempts; excluded from XML/app mappings.
    """

    def __init__(self,
                 tag_id: str,
                 mods_id: str,
                 page_identity: PeopleGatorPageIdentity,
                 left_eye_position: Position,
                 right_eye_position: Position,
                 nose_position: Position,
                 left_mouth_corner_position: Position,
                 right_mouth_corner_position: Position,
                 mods_uuid: str|None = None,
                 record_identifier: str|None = None,
                 used_ai_models: dict|None = None,
                 creation_date_time=None,
                 confidence: float|None = None):
        """Initialize PeopleGatorFaceMetadata from the supplied settings and data.

        Args:
            tag_id: Page-local ALTO tag identifier.
            mods_id: MODS record identifier used by XML references.
            page_identity: Page-local metadata for the linked person identity.
            left_eye_position: Left-eye landmark in page pixels.
            right_eye_position: Right-eye landmark in page pixels.
            nose_position: Nose landmark in page pixels.
            left_mouth_corner_position: Left mouth-corner landmark in page pixels.
            right_mouth_corner_position: Right mouth-corner landmark in page pixels.
            mods_uuid: Optional MODS UUID forwarded to the metadata base class.
            record_identifier: Optional provenance record identifier.
            used_ai_models: Optional model-name provenance mapping.
            creation_date_time: Optional record creation timestamp.
            confidence: Optional confidence value.
        """
        super().__init__(tag_id,
                         mods_id,
                         mods_uuid,
                         record_identifier,
                         used_ai_models,
                         creation_date_time,
                         confidence)

        self.page_identity: PeopleGatorPageIdentity = page_identity
        self.prompts: list[dict] = []

        self.left_eye_position: Position = left_eye_position
        self.right_eye_position: Position = right_eye_position
        self.nose_position: Position = nose_position
        self.left_mouth_corner_position: Position = left_mouth_corner_position
        self.right_mouth_corner_position: Position = right_mouth_corner_position

    def record_interactions(self, engine, interactions):
        """Append independent engine-labelled attempt dictionaries in chronological order.

        Args:
            engine: Calling engine's method name.
            interactions: Caller-owned rendered prompt/raw response records.
        """
        self.prompts.extend(dict(engine=engine, **record) for record in interactions)

    def __repr__(self):
        """Return a diagnostic representation of the stored fields.

        Returns:
            A diagnostic string; it may contain document or person data.
        """
        return f"PeopleGatorFaceMetadata(tag_id={self.tag_id}, mods_id={self.mods_id}, page_identity={repr(self.page_identity)}, left_eye_position={repr(self.left_eye_position)}, right_eye_position={repr(self.right_eye_position)}, nose_position={repr(self.nose_position)}, left_mouth_corner_position={repr(self.left_mouth_corner_position)}, right_mouth_corner_position={repr(self.right_mouth_corner_position)})"

    @property
    def identity_name(self):
        """Return the associated person name."""
        return self.page_identity.identity.name

    def to_dict(self):
        """Return a serializable mapping of the stored fields."""
        result = super().to_dict()

        result.update({
            "left_eye_position": self.left_eye_position.to_json() if self.left_eye_position is not None else None,
            "right_eye_position": self.right_eye_position.to_json() if self.right_eye_position is not None else None,
            "nose_position": self.nose_position.to_json() if self.nose_position is not None else None,
            "left_mouth_corner_position": self.left_mouth_corner_position.to_json() if self.left_mouth_corner_position is not None else None,
            "right_mouth_corner_position": self.right_mouth_corner_position.to_json() if self.right_mouth_corner_position is not None else None,
            "page_identity": self.page_identity.to_dict() if self.page_identity is not None else None
        })

        return result

    @classmethod
    def from_dict(cls, data: dict):
        """Build an instance from its serialized field mapping.

        Args:
            data: Serialized object field mapping.
        """
        page_identity = PeopleGatorPageIdentity.from_dict(data["page_identity"])

        left_eye_position = Position.from_json(data["left_eye_position"])
        right_eye_position = Position.from_json(data["right_eye_position"])
        nose_position = Position.from_json(data["nose_position"])
        left_mouth_corner_position = Position.from_json(data["left_mouth_corner_position"])
        right_mouth_corner_position = Position.from_json(data["right_mouth_corner_position"])

        return cls(tag_id=data["tag_id"],
                   mods_id=data["mods_id"],
                   page_identity=page_identity,
                   left_eye_position=left_eye_position,
                   right_eye_position=right_eye_position,
                   nose_position=nose_position,
                   left_mouth_corner_position=left_mouth_corner_position,
                   right_mouth_corner_position=right_mouth_corner_position,
                   mods_uuid=data.get("mods_uuid", None),
                   record_identifier=data.get("record_identifier", None),
                   used_ai_models=data.get("used_ai_models", None),
                   creation_date_time=data.get("creation_date_time", None),
                   confidence=data.get("confidence", None))

    def to_altoxml(self, print_space, bounding_box, source_region=None):
        """Append linked face and identity tags to the enclosing ALTO tree.

        Args:
            print_space: Parent ALTO PrintSpace element.
            bounding_box: Bounds as (x_min, y_min, x_max, y_max) in page pixels.
            source_region: Original graphical region, or None when unavailable.
        """
        tags = find_or_create_tags_element(print_space)
        self.to_altoxml_layout(tags, bounding_box, source_region)
        self.to_altoxml_identity(tags)

    def to_altoxml_layout(self, tags, bounding_box, source_region=None):
        """Append the face LayoutTag, MODS provenance, and facial landmarks.

        Args:
            tags: Parent ALTO Tags element.
            bounding_box: Bounds as (x_min, y_min, x_max, y_max) in page pixels.
            source_region: Original graphical region, or None when unavailable.
        """
        layout_tag = ET.SubElement(tags, "LayoutTag")
        xml_data = ET.SubElement(layout_tag, "XmlData")

        layout_tag.set("ID", self.tag_id)
        layout_tag.set("TYPE", "Structural")
        layout_tag.set("LABEL", "face")

        mods_namespace = globals.mods_xml_namespace
        mods_xmlns = {globals.mods_xml_prefix: mods_namespace}
        mods = ET.SubElement(xml_data, f"{{{mods_namespace}}}mods", nsmap=mods_xmlns)

        mods.set("ID", self.mods_id)

        self._add_size_element(mods, mods_namespace, bounding_box)
        self._add_type_of_resource_element(mods, mods_namespace, "person faces")

        self._add_genre_element(mods, mods_namespace, language=None, content="face")
        self._add_genre_element(mods, mods_namespace, str(Language.ENGLISH), content="face")
        self._add_genre_element(mods, mods_namespace, str(Language.CZECH), content="obličej")

        if self.page_identity is not None:
            self._add_related_item_element(mods, mods_namespace, item_type=None, item_other_type="info", item_id=self.page_identity.mods_id)

        if source_region is not None and source_region.graphical_metadata is not None:
            self._add_related_item_element(mods, mods_namespace, item_type="host", item_id=source_region.graphical_metadata.mods_id)

        self._add_identifier_element(mods, mods_namespace, self.mods_uuid)

        if self.creation_date_time is not None:
            creation_date_time = self.creation_date_time
        else:
            creation_date_time = DateTimeService.get_datetime_now().isoformat(timespec='seconds')

        self._add_record_info_element(mods,
                                      mods_namespace,
                                      content_source=globals.software_name,
                                      creation_date_time=creation_date_time,
                                      record_identifier=self.record_identifier,
                                      confidence=self.confidence,
                                      used_ai_models=self.used_ai_models)

        peoplegator_namespace = globals.peoplegator_xml_namespace
        pg_xmlns = {globals.peoplegator_xml_prefix: peoplegator_namespace}

        peoplegator = ET.SubElement(xml_data, f"{{{peoplegator_namespace}}}peoplegator", nsmap=pg_xmlns)
        key_points = ET.SubElement(peoplegator, f"{{{peoplegator_namespace}}}key-points")

        self._add_point(key_points, peoplegator_namespace, "left-eye", self.left_eye_position)
        self._add_point(key_points, peoplegator_namespace, "right-eye", self.right_eye_position)
        self._add_point(key_points, peoplegator_namespace, "nose", self.nose_position)
        self._add_point(key_points, peoplegator_namespace, "left-mouth-corner", self.left_mouth_corner_position)
        self._add_point(key_points, peoplegator_namespace, "right-mouth-corner", self.right_mouth_corner_position)

    def to_altoxml_identity(self, tags):
        """Append the person NamedEntityTag unless its MODS ID is already present.

        Args:
            tags: Parent ALTO Tags element.
        """
        namespaces = tags.nsmap

        ns = {
            "alto": namespaces[None],
            globals.mods_xml_prefix: globals.mods_xml_namespace
        }

        named_entity_tag = tags.xpath(f"./alto:NamedEntityTag[alto:XmlData/mods:mods[@ID='{self.page_identity.mods_id}']]", namespaces=ns)
        if not named_entity_tag:
            self.page_identity.to_altoxml(tags)

    @staticmethod
    def _add_size_element(mods, mods_namespace, bounding_box):
        """Append MODS physical dimensions from a pixel bounding box.

        Args:
            mods: Parent MODS XML element.
            mods_namespace: MODS namespace URI.
            bounding_box: Bounds as (x_min, y_min, x_max, y_max) in page pixels.
        """
        x_min, y_min, x_max, y_max = bounding_box
        width = round(x_max - x_min)
        height = round(y_max - y_min)

        physical_description = ET.SubElement(mods, f"{{{mods_namespace}}}physicalDescription")
        extent = ET.SubElement(physical_description, f"{{{mods_namespace}}}extent")
        extent.text = f"{width}x{height}"
        extent.attrib["unit"] = "pixels"

    @staticmethod
    def _add_point(parent, peoplegator_namespace:str, key: str, position: Position, unit: str = "pixels"):
        """Append a named landmark with coordinates formatted to two decimal places.

        Args:
            parent: Parent XML element.
            peoplegator_namespace: PeopleGator namespace URI.
            key: Landmark label written to XML.
            position: Landmark point in page-image coordinates.
            unit: Coordinate unit written to XML; defaults to pixels.
        """
        point = ET.SubElement(parent, f"{{{peoplegator_namespace}}}points")
        point.attrib["key"] = key
        point.attrib["x"] = f"{position.x:.2f}"
        point.attrib["y"] = f"{position.y:.2f}"
        point.attrib["unit"] = unit

    @staticmethod
    def _add_namespace(element, prefix: str, uri: str):
        """Return the namespace for a prefix, attempting to register it if absent.

        Args:
            element: XML element whose root supplies namespace bindings.
            prefix: Identifier or namespace prefix.
            uri: Namespace URI to register.
        """
        root_element = get_root_element(element)
        if prefix not in root_element.nsmap:
            nsmap = dict(root_element.nsmap)
            nsmap[prefix] = uri
            root_element.nsmap = nsmap

        namespace = root_element.nsmap[prefix]

        return namespace

    @classmethod
    def from_altoxml(cls):
        """Reserved ALTO reader; raises NotImplementedError.

        Raises:
            NotImplementedError: ALTO face/identity import is not implemented.
        """
        raise NotImplementedError("Not implemented yet.")


class PeopleGatorFaceRegionLayout(RegionLayout):
    """A face polygon linked to its source region and facial metadata.

    Attributes:
        face_metadata: Landmarks, provenance, and identity.
        source_region: Originating graphical region, when available.
    """

    def __init__(self,
                 id: str,
                 polygon: np.ndarray,
                 face_metadata: PeopleGatorFaceMetadata,
                 source_region: RegionLayout|None,
                 region_type: str|None = None,
                 category: str|None = None,
                 detection_confidence: float|None = None):
        """Initialize PeopleGatorFaceRegionLayout from the supplied settings and data.

        Args:
            id: Face region identifier.
            polygon: Region vertices in page-image pixel coordinates.
            face_metadata: Face landmarks, provenance, and identity metadata.
            source_region: Original graphical region, or None when unavailable.
            region_type: Optional XML region type.
            category: Optional region category.
            detection_confidence: Optional detector confidence.
        """
        super().__init__(id=id,
                         polygon=polygon,
                         region_type=region_type,
                         category=category,
                         detection_confidence=detection_confidence)

        self.face_metadata: PeopleGatorFaceMetadata = face_metadata
        self.source_region: RegionLayout|None = source_region

    def __repr__(self):
        """Return a diagnostic representation of the stored fields.

        Returns:
            A diagnostic string; it may contain document or person data.
        """
        return f"PeopleGatorFaceRegionLayout(id={self.id}, polygon={self.polygon.tolist()}, region_type={self.region_type}, category={self.category}, detection_confidence={self.detection_confidence}, source_region_id={self.source_region.id if self.source_region else None}, face_metadata={repr(self.face_metadata)})"

    def to_altoxml(self, print_space, arabic_helper, min_line_confidence,
                   print_space_coords: Tuple[int, int, int, int], version: ALTOVersion, word_splitters=["-"]) -> Tuple[int, int, int, int]:
        """Append this object's ALTO/MODS annotations to the supplied XML element.

        Args:
            print_space: Parent ALTO PrintSpace element.
            arabic_helper: Compatibility argument for the layout writer; unused here.
            min_line_confidence: Compatibility argument for the layout writer; unused here.
            print_space_coords: Current print-space (height, width, vpos, hpos).
            version: ALTO version passed by the layout writer.
            word_splitters: Compatibility argument for the layout writer; unused here.

        Returns:
            Updated print-space (height, width, vpos, hpos).
        """
        page_element = get_page_element(print_space)
        page_id = page_element.attrib["ID"]

        composed_block_id = get_next_id(print_space, "ComposedBlock", prefix=f"{page_id}_CB", padding=4)
        composed_block_element = ET.SubElement(print_space, "ComposedBlock")
        composed_block_element.set("ID", composed_block_id)
        composed_block_element.set("TYPE", "Face")

        graphical_element_id = get_next_id(print_space, "GraphicalElement", prefix=f"{page_id}_GE", padding=4)
        graphical_element = ET.SubElement(composed_block_element, "GraphicalElement")
        graphical_element.set("ID", graphical_element_id)

        bounding_box = self.get_polygon_bounding_box()
        set_position_and_size(composed_block_element, bounding_box)
        set_position_and_size(graphical_element, bounding_box)

        x_min, y_min, x_max, y_max = bounding_box
        block_height, block_width, block_vpos, block_hpos = y_max - y_min, x_max - x_min, y_min, x_min
        print_space_height, print_space_width, print_space_vpos, print_space_hpos = print_space_coords

        print_space_height = max([print_space_vpos + print_space_height, block_vpos + block_height])
        print_space_width = max([print_space_hpos + print_space_width, block_hpos + block_width])
        print_space_vpos = min([print_space_vpos, block_vpos])
        print_space_hpos = min([print_space_hpos, block_hpos])
        print_space_height = print_space_height - print_space_vpos
        print_space_width = print_space_width - print_space_hpos

        if self.face_metadata is not None:
            self.face_metadata.to_altoxml(print_space,
                                          bounding_box=bounding_box,
                                          source_region=self.source_region)

            composed_block_element.set("TAGREFS", self.face_metadata.tag_id)

        return print_space_height, print_space_width, print_space_vpos, print_space_hpos


    @classmethod
    def from_altoxml(cls, text_block, schema, generated_block_id=None):
        """Reserved ALTO reader; raises NotImplementedError.

        Args:
            text_block: Source ALTO block; reserved for future import.
            schema: Layout-reader compatibility argument; unused here.
            generated_block_id: Optional fallback block ID; reserved for future import.

        Raises:
            NotImplementedError: ALTO face/identity import is not implemented.
        """
        raise NotImplementedError("Not implemented yet.")

    def to_pagexml(self, page_element, validate_id: bool = False):
        """Append a PAGE ImageRegion with face metadata.

        Args:
            page_element: Parent PAGE Page element.
            validate_id: Layout-writer compatibility flag; unused here.
        """
        custom = {
            "category": self.category,
            "detection_confidence": round(self.detection_confidence, 3) if self.detection_confidence is not None else None,
            "metadata": self.face_metadata.to_dict() if self.face_metadata is not None else None,
            "source_region": self.source_region.id if self.source_region is not None else None
        }

        region_element = ET.SubElement(page_element, "ImageRegion")
        region_element.attrib["id"] = self.id
        region_element.attrib["custom"] = json.dumps(custom)

        if self.region_type is not None:
            region_element.attrib["type"] = self.region_type

        coords = ET.SubElement(region_element, "Coords")
        coords.attrib["points"] = " ".join([f"{int(x)},{int(y)}" for x, y in self.polygon])

    @classmethod
    def from_pagexml(cls, region_element, schema, page_layout=None):
        """Read a face region and resolve its optional source-region reference.

        Args:
            region_element: PAGE ImageRegion containing polygon and custom face data.
            schema: Layout-reader compatibility argument; unused here.
            page_layout: Page layout supplying regions, OCR, or source references.

        Returns:
            A face region, or None when its custom category is not face.
        """
        if "custom" not in region_element.attrib:
            return None
        custom = json.loads(region_element.attrib["custom"])
        category = custom.get("category")
        if not isinstance(category, str) or category.lower() != "face":
            return None

        region_id = region_element.attrib["id"]
        region_type = region_element.attrib.get("type", None)

        polygon = []
        coords_element = region_element.find("Coords", region_element.nsmap)
        if coords_element is not None:
            points_str = coords_element.attrib.get("points", "")
            for point_str in points_str.split():
                x_str, y_str = point_str.split(",")
                polygon.append((float(x_str), float(y_str)))

        polygon = np.array(polygon)

        detection_confidence = custom.get("detection_confidence", None)
        source_region_id = custom.get("source_region", None)

        source_region = None
        if source_region_id is not None and page_layout is not None:
            for region in page_layout.regions:
                if region.id == source_region_id:
                    source_region = region
                    break

        face_metadata = PeopleGatorFaceMetadata.from_dict(custom["metadata"])

        region = cls(region_id,
                     polygon=polygon,
                     region_type=region_type,
                     category=category,
                     detection_confidence=detection_confidence,
                     source_region=source_region,
                     face_metadata=face_metadata)

        return region

    @classmethod
    def from_app_dict(cls, db_face, db_entity, page_layout):
        """Build a face region from app coordinates, keypoints, and optional identity.

        Args:
            db_face: App face record with bounding box, keypoints, and confidence.
            db_entity: Optional app person record linked to the face.
            page_layout: Page layout supplying regions, OCR, or source references.

        Returns:
            A face region with page-image coordinates and app identity metadata.
        """
        region_id = db_face["identifier"]
        bounding_box = db_face["bounding_box"]
        confidence = db_face["confidence"]

        x = bounding_box["x"]
        y = bounding_box["y"]
        width = bounding_box["width"]
        height = bounding_box["height"]

        polygon = np.array([[x, y],
                            [x + width, y],
                            [x + width, y + height],
                            [x, y + height],
                            [x, y]])

        left_eye = Position.from_json([keypoint for keypoint in db_face["keypoints"] if keypoint["type"] == "left_eye"][0])
        right_eye = Position.from_json([keypoint for keypoint in db_face["keypoints"] if keypoint["type"] == "right_eye"][0])
        nose = Position.from_json([keypoint for keypoint in db_face["keypoints"] if keypoint["type"] == "nose"][0])
        left_mouth_corner = Position.from_json([keypoint for keypoint in db_face["keypoints"] if keypoint["type"] == "left_mouth_corner"][0])
        right_mouth_corner = Position.from_json([keypoint for keypoint in db_face["keypoints"] if keypoint["type"] == "right_mouth_corner"][0])

        source_region = find_source_region_by_bounding_box(page_layout, (x, y, x + width, y + height))

        identity_name = None
        peoplegator_id = None

        if db_entity is not None:
            identity_name = db_entity.get("name")
            peoplegator_id = db_entity.get("entity_id")

        identity = PeopleGatorIdentity(name=identity_name, peoplegator_id=peoplegator_id)

        person_region_id = get_next_region_id(page_layout, prefix="person")
        page_identity = PeopleGatorPageIdentity(tag_id=person_region_id,
                                                mods_id=get_next_mods_id(page_layout, prefix="MODS_PERSON"),
                                                identity=identity)

        face_metadata = PeopleGatorFaceMetadata(tag_id=region_id,
                                                mods_id=get_next_mods_id(page_layout, prefix="MODS_FACE"),
                                                page_identity=page_identity,
                                                left_eye_position=left_eye,
                                                right_eye_position=right_eye,
                                                nose_position=nose,
                                                left_mouth_corner_position=left_mouth_corner,
                                                right_mouth_corner_position=right_mouth_corner,)

        region = cls(id=region_id,
                     polygon=polygon,
                     face_metadata=face_metadata,
                     source_region=source_region,
                     category="face",
                     detection_confidence=confidence)

        return region


class PeopleGatorTextEntityMention:
    """An OCR occurrence with optional identity and ordered SourceSpan provenance.

    Single-line callers retain line/span. Multiline detection uses None for both
    and stores every original line interval in source_spans. Names and contexts
    retain OCR spelling; proposed_name/description are separate model evidence.
    """

    def __init__(self,
                 name: str,
                 text: str,
                 line: TextLine | None = None,
                 span: tuple[int, int] | None = None,
                 page_identity: PeopleGatorPageIdentity | None = None,
                 source_spans: tuple[SourceSpan, ...] = (),
                 proposed_name: str | None = None,
                 description: str | None = None,
                 identity: PeopleGatorIdentity | None = None):
        """Initialize PeopleGatorTextEntityMention from the supplied settings and data.

        Args:
            name: Person name as associated with this text occurrence.
            text: OCR text containing the person mention.
            line: OCR line containing the mention.
            span: Character start/end offsets within the line.
            page_identity: Optional page-local metadata for a linked identity.
            source_spans: Ordered original OCR addresses; empty for legacy mentions.
            proposed_name: Optional canonical detection name, separate from OCR.
            description: Optional detection context in the source language.
            identity: Optional identity from detection, used until a PAGE wrapper is present.
        """
        self.source_spans = tuple(source_spans)
        self.proposed_name = proposed_name
        self.description = description
        self.name: str = name
        self.text: str = text
        self.line: TextLine | None = line
        self.span: tuple[int, int] | None = span
        self._identity: PeopleGatorIdentity | PeopleGatorPageIdentity | None = (
            page_identity if page_identity is not None else identity
        )

    @property
    def identity(self) -> PeopleGatorIdentity | None:
        """Return the mention identity from detection or its existing PAGE annotation."""
        if isinstance(self._identity, PeopleGatorPageIdentity):
            return self._identity.identity
        return self._identity

    @identity.setter
    def identity(self, identity: PeopleGatorIdentity | None):
        """Set the person identity while retaining any PAGE metadata.

        Args:
            identity: Person identity, or None to clear it.
        """
        if isinstance(self._identity, PeopleGatorPageIdentity):
            self._identity.identity = identity
        else:
            self._identity = identity

    @property
    def page_identity(self) -> PeopleGatorPageIdentity | None:
        """Return the PAGE identity wrapper when the mention has one."""
        return self._identity if isinstance(self._identity, PeopleGatorPageIdentity) else None

    @page_identity.setter
    def page_identity(self, page_identity: PeopleGatorPageIdentity | None):
        """Attach or remove the PAGE identity wrapper.

        Args:
            page_identity: PAGE annotation, or None to remove it.
        """
        if page_identity is not None or isinstance(self._identity, PeopleGatorPageIdentity):
            self._identity = page_identity

    def resolve_sources(self, page, page_index):
        """Resolve this occurrence to original source spans and OCR line objects.

        Args:
            page: Original page containing this mention.
            page_index: Authoritative index, or None for unknown standalone provenance.

        Returns:
            Span/line pairs, or an empty list when any mapped address is invalid.
            Legacy line references remain usable with an unknown page index.
        """
        if not self.source_spans:
            if (self.line is None or not isinstance(self.span, (tuple, list)) or len(self.span) != 2
                    or any(type(offset) is not int for offset in self.span)):
                return []
            start, end = self.span
            for ri, region in enumerate(page.regions):
                for li, line in enumerate(region.lines):
                    if (line is self.line and isinstance(line.transcription, str)
                            and 0 <= start < end <= len(line.transcription)):
                        source = SourceLine(page_index, page.id, ri, region.id, li, line.id)
                        return [(SourceSpan(source, start, end), line)]
            return []
        if page_index is None:
            return []
        resolved = []
        for span in self.source_spans:
            source = span.source
            if (source.page_index != page_index or source.page_id != page.id
                    or type(source.region_index) is not int
                    or not 0 <= source.region_index < len(page.regions)):
                return []
            region = page.regions[source.region_index]
            if type(source.line_index) is not int or not 0 <= source.line_index < len(region.lines):
                return []
            line = region.lines[source.line_index]
            if (not isinstance(line.transcription, str) or type(span.start) is not int
                    or type(span.end) is not int or not 0 <= span.start < span.end <= len(line.transcription)):
                return []
            resolved.append((span, line))
        return resolved

    def to_evidence_record(self, page, page_index, sources, provenance, cluster=None):
        """Serialize original mention data and an optional cluster without resolving it again.

        Args:
            page: Original source page.
            page_index: Known source index, or None for unknown standalone provenance.
            sources: Already-resolved source span/line pairs.
            provenance: Evidence label selected by the calling engine.
            cluster: Optional owning cluster whose provisional metadata is included.

        Returns:
            A fresh record, including independent source and optional cluster dictionaries.
        """
        record = dict(provenance=provenance, page_index=page_index, page_id=page.id,
                      name=self.name, context=self.text, proposed_name=self.proposed_name,
                      description=self.description, source_spans=[span.to_dict() for span, _ in sources])
        identity = self.identity
        if self.page_identity is None and identity is not None:
            attributes = {key: value for key, value in identity.to_dict().items()
                          if key not in ('name', 'peoplegator_id', 'other_ids')}
            if attributes:
                record['person_attributes'] = attributes
        if cluster is not None:
            record['cluster'] = dict(name=cluster.name, short_description=cluster.short_description,
                                     description=cluster.description, provisional=True)
            if cluster.identity is not None:
                attributes = {key: value for key, value in cluster.identity.to_dict().items()
                              if key not in ('name', 'peoplegator_id', 'other_ids')}
                if attributes:
                    record['cluster']['person_attributes'] = attributes
        return record

    @property
    def identity_name(self):
        """Return the associated person name."""
        return self.page_identity.identity.name if self.page_identity and self.page_identity.identity else None

    def __repr__(self):
        """Return a diagnostic representation of the stored fields.

        Returns:
            A diagnostic string; it may contain document or person data.
        """
        return f"PeopleGatorTextEntityMention(name={self.name}, text={self.text}, line_id={self.line.id if self.line is not None else None}, span={self.span}, identity={repr(self.page_identity) if self.page_identity else None})"


class PeopleGatorPageLayout(AnnoPagePageLayout):
    """An AnnoPage layout with face regions and text-entity mentions.

    Attributes:
        text_entities: Text mentions attached to this page.
        faces: Computed list of face regions.
    """

    def __init__(self, id: str|None = None, page_size: tuple[int, int] = (0, 0), file: str|None = None):
        """Initialize PeopleGatorPageLayout from the supplied settings and data.

        Args:
            id: Page identifier; None when loaded from the optional file.
            page_size: Page (height, width) in pixels; defaults to (0, 0).
            file: Optional PAGE XML file to load.
        """
        super().__init__(id, page_size, file=None)

        self.text_entities: list[PeopleGatorTextEntityMention] = []
        self._entity_linking_journal: list[dict] | None = None

        self.from_altoxml_ended += altoxml_load_regions
        self.from_pagexml_ended += pagexml_load_regions
        self.from_pagexml_ended += pagexml_load_text_entities

        self.to_altoxml_processing_added += altoxml_add_processing_step
        self.to_altoxml_regions_ended += altoxml_postprocess_lines
        self.to_pagexml_processing_added += pagexml_add_processing_step

        if file is not None:
            self.from_pagexml(file)

        if self.reading_order is not None and len(self.regions) > 0:
            self.sort_regions_by_reading_order()

    def to_pagexml_string(self, creator='Pero OCR', validate_id=False,
                          version=PAGEVersion.PAGE_2019_07_15, *, page_index=None):
        """Serialize PAGE XML through the native writer and the line metadata hook.

        Args:
            creator: Software creator recorded by the native writer.
            validate_id: Whether to apply the native ID prefix.
            version: PAGE version to write. Text annotations use PAGE 2019 only.
            page_index: Authoritative document index, or None for a standalone page.
        """
        if version != PAGEVersion.PAGE_2019_07_15:
            return super().to_pagexml_string(creator, validate_id, version)

        # Checkpoints created before PAGE text annotations have no registered write hook.
        postprocess = partial(pagexml_postprocess_lines, page_index=page_index)
        self.to_pagexml_regions_ended += postprocess
        try:
            return super().to_pagexml_string(creator, validate_id, version)
        finally:
            self.to_pagexml_regions_ended -= postprocess

    def to_pagexml(self, file_name, creator='Pero OCR', validate_id=False,
                   version=PAGEVersion.PAGE_2019_07_15, *, page_index=None):
        """Write PAGE XML with the document index available for resolving spans.

        Args:
            file_name: Output path.
            creator: Software creator recorded by the native writer.
            validate_id: Whether to apply the native ID prefix.
            version: PAGE version to write.
            page_index: Authoritative document index, or None for a standalone page.
        """
        xml = self.to_pagexml_string(creator, validate_id, version, page_index=page_index)
        with open(file_name, "w", encoding="utf-8") as file:
            file.write(xml)

    @property
    def faces(self):
        """Return the face regions in layout order."""
        return [region for region in self.regions if isinstance(region, PeopleGatorFaceRegionLayout)]

    def resolve_text_entities(self, page_index=None):
        """Resolve unique original occurrences once, inferring standalone provenance.

        Args:
            page_index: Document position, or None to infer it from valid mapped mentions.

        Returns:
            The known/inferred index and ordered mention/source-pair lists.
            Conflicting mapped indices stay unresolved; legacy lines retain geometry.
        """
        mentions = list({id(m): m for m in self.text_entities}.values())
        mapped = {}
        if page_index is None:
            indices = set()
            for mention in mentions:
                if mention.source_spans:
                    index = mention.source_spans[0].source.page_index
                    if type(index) is int and index >= 0:
                        sources = mention.resolve_sources(self, index)
                        mapped[id(mention)] = sources
                        if sources:
                            indices.add(index)
            page_index = next(iter(indices)) if len(indices) == 1 else None
        occurrences = []
        for mention in mentions:
            if id(mention) in mapped:
                sources = mapped[id(mention)] if page_index is not None else []
            else:
                sources = mention.resolve_sources(self, page_index)
            occurrences.append((mention, sources))
        return page_index, occurrences

    def to_app_dict(self):
        """Return the app page-layout mapping with text regions and OCR lines."""
        regions = []
        for region in self.regions:
            if region.category not in {'text', None}:
                continue

            lines = []
            for line in region.lines:
                if type(line.heights) is not np.ndarray:
                    line.heights = np.array(line.heights)

                line_data = {
                    "id": line.id,
                    "polygon": line.polygon.tolist(),
                    "heights": line.heights.tolist(),
                    "baseline": line.baseline.tolist(),
                    "transcription": line.transcription,
                    "transcription_confidence": 1
                }

                lines.append(line_data)

            if type(region.polygon) is not np.ndarray:
                region.polygon = np.array(region.polygon)

            region_data = {
                "id": region.id,
                "polygon": region.polygon.tolist(),
                "transcription": "",
                "lines": lines
            }

            regions.append(region_data)

        data = {
            "id": self.id,
            "page_size": [self.page_size[0], self.page_size[1]],
            "regions": regions,
            "reading_order": {}
        }

        return data


class PeopleGatorTextEntityCluster:
    """Document-wide mention group with a proposed name and optional app identity."""

    def __init__(self,
                 text_entities: list[PeopleGatorTextEntityMention],
                 identity: PeopleGatorIdentity | None = None,
                 name: str|None = None,
                 description: str|None = None,
                 short_description: str|None = None):
        """Initialize PeopleGatorTextEntityCluster from the supplied settings and data.

        Args:
            text_entities: Text mentions belonging to this identity cluster.
            identity: Optional consolidated person identity, with an app ID after linking.
            name: Proposed person name, or None when unknown.
            description: Optional long person or cluster description.
            short_description: Optional concise evidence-based description.
        """
        self.text_entities: list[PeopleGatorTextEntityMention] = text_entities
        self.identity: PeopleGatorIdentity | None = identity
        self.name: str|None = name
        self.description: str|None = description
        self.short_description: str|None = short_description

    def __repr__(self):
        """Return a diagnostic representation of the stored fields.

        Returns:
            A diagnostic string; it may contain document or person data.
        """
        return f"PeopleGatorTextEntityCluster(name={self.name}, identity_id={self.identity.peoplegator_id if self.identity else None}, num_entities={len(self.text_entities)})"


class PageOrderError(ValueError):
    """An invalid page_order or ambiguous source filenames."""


class PeopleGatorDocument:
    """Document metadata, page layouts, image cache, and shared text identities.

    Attributes:
        page_layouts: Ordered page layouts.
        page_order: Resolved source filename stems, empty without file provenance.
        page_images: Page-ID-to-image cache.
        text_entity_clusters: Shared identities for text mentions.
        source_metadata: Complete original metadata JSON, including uninterpreted keys.
    """

    def __init__(self,
                 id: str|None = None,
                 name: str|None = None,
                 library: str|None = None,
                 page_layouts: list[PeopleGatorPageLayout]|None = None,
                 page_xmls_dir: str|None = None,
                 alto_xmls_dir: str|None = None,
                 metadata_path: str|None = None,
                 text_entity_clusters: list[PeopleGatorTextEntityCluster]|None = None,
                 page_images: dict[str, np.ndarray]|None = None,
                 page_images_dir: str|None = None,
                 load_images: bool = False,
                 keep_images_in_memory: bool = False):
        """Initialize document metadata and layouts, loading optional inputs.

        Args:
            id: Optional document identifier within its library.
            name: Optional document display name.
            library: Library identifier used for app document lookup.
            page_layouts: Existing page layouts; None starts with an empty list.
            page_xmls_dir: Optional input PAGE XML directory; mutually exclusive with ALTO.
            alto_xmls_dir: Optional input ALTO XML directory; mutually exclusive with PAGE.
            metadata_path: Optional document/page metadata JSON path.
            text_entity_clusters: Existing identity clusters; None starts with an empty list.
            page_images: Optional page-ID-to-image cache.
            page_images_dir: Optional directory containing page JPEGs.
            load_images: Whether to load images at construction; defaults to False.
            keep_images_in_memory: Whether loaded images are cached; defaults to False.

        Raises:
            ValueError: If both XML input directories are supplied without layouts.
        """
        self.id = id
        self.name = name
        self.library = library

        self.page_layouts: list[PeopleGatorPageLayout] = page_layouts if page_layouts is not None else []
        self.page_order: list[str] = []
        self.page_xmls_dir: str|None = page_xmls_dir
        self.alto_xmls_dir: str|None = alto_xmls_dir
        self.metadata_path: str|None = metadata_path
        self.source_metadata = None

        self.text_entity_clusters: list[PeopleGatorTextEntityCluster] = text_entity_clusters if text_entity_clusters is not None else []

        # In-memory mutation receipts, retained across retries of this document.
        # Targets are original objects, not names or database-ID cluster groups.
        self.entity_linking_journal: list[dict] = []

        self.page_images = page_images if page_images is not None else {}
        self.page_images_dir: str|None = page_images_dir

        self.load_images: bool = load_images
        self.keep_images_in_memory: bool = keep_images_in_memory

        if self.metadata_path:
            self.load_metadata()

        if not self.page_layouts:
            if self.page_xmls_dir and self.alto_xmls_dir:
                raise ValueError("Cannot specify both page_xmls_dir and alto_xmls_dir.")

            if self.page_xmls_dir:
                self.from_pagexml(self.page_xmls_dir, _strip_jpg_suffix=True)

            elif self.alto_xmls_dir:
                self.from_altoxml(self.alto_xmls_dir, _strip_jpg_suffix=True)

        if self.load_images:
            self.load_page_images()

    def pages_iterator(self):
        """Yield (image, layout) pairs in page order, loading images as needed."""
        if self.page_layouts:
            for page_layout in self.page_layouts:
                page_image = self.get_page_image(page_layout)
                yield page_image, page_layout

    @property
    def text_entities(self):
        """Return all text mentions in document page order."""
        text_entities = []
        for page_layout in self.page_layouts:
            text_entities.extend(page_layout.text_entities)
        return text_entities

    @property
    def faces(self):
        """Return the face regions in layout order."""
        faces = []
        for page_layout in self.page_layouts:
            faces.extend(page_layout.faces)
        return faces

    def text_entity_membership(self):
        """Return first-cluster membership keyed by original mention object identity."""
        membership = {}
        for cluster in self.text_entity_clusters:
            for mention in cluster.text_entities:
                membership.setdefault(id(mention), cluster)
        return membership

    def text_entity_pages(self):
        """Locate original mentions in page order; repeated references use their first page."""
        pages = {}
        for index, page in enumerate(self.page_layouts):
            for mention in page.text_entities:
                pages.setdefault(id(mention), (index, page))
        return pages

    def validate_text_entity_clusters(self, clusters):
        """Validate nonempty, original, disjoint membership without choosing an identity.

        Args:
            clusters: Groups to validate; callers retain their own duplicate-cluster policy.

        Returns:
            Object-identity keys of the covered original mentions.

        Raises:
            ValueError: A group is empty or has foreign, repeated or overlapping members.
        """
        available = {id(m) for m in self.text_entities}
        covered = set()
        for cluster in clusters:
            members = [id(m) for m in cluster.text_entities]
            if (not members or len(set(members)) != len(members)
                    or covered.intersection(members) or set(members) - available):
                raise ValueError('Text clusters require nonempty, disjoint original members')
            covered.update(members)
        return covered

    def load_page_images(self):
        """Load all page images, caching them only when configured.

        Raises:
            Exception: If the required image directory is absent or an image cannot be read.
        """
        if self.page_images_dir:
            for page_layout in self.page_layouts:
                self.load_page_image(page_layout)
        else:
            raise Exception("Cannot load page images: no page_images_dir specified.")

    def load_page_image(self, page_layout):
        """Read a page JPEG and optionally cache it by page ID.

        Args:
            page_layout: Page layout supplying regions, OCR, or source references.

        Returns:
            The decoded BGR page image.

        Raises:
            Exception: If the required image directory is absent or an image cannot be read.
        """
        if self.page_images_dir:
            image_name = page_layout.id if page_layout.id.endswith(".jpg") else f"{page_layout.id}.jpg"
            image_path = os.path.join(self.page_images_dir, image_name)
            image = load_image(image_path)
            if self.keep_images_in_memory:
                self.page_images[page_layout.id] = image
            return image
        else:
            raise Exception(f"Cannot load page image for page '{page_layout.id}': no page_images_dir specified.")

    def load_metadata(self):
        """Load document and page metadata from the configured JSON file.

        Raises:
            ValueError: If the metadata JSON root is not an object.
        """
        if self.metadata_path:
            with open(self.metadata_path, 'r', encoding='utf-8') as f:
                metadata = json.load(f)
            if not isinstance(metadata, dict):
                raise ValueError("Document metadata JSON must be an object.")
            self.source_metadata = metadata

            self.id = metadata["document"]["id"] if "document" in metadata and "id" in metadata["document"] else None
            self.name = metadata["document"]["name"] if "document" in metadata and "name" in metadata["document"] else None
            self.library = metadata["document"]["library"] if "document" in metadata and "library" in metadata["document"] else None

            self._apply_page_metadata()

    def _apply_page_metadata(self):
        """Apply source metadata by the existing page IDs once layouts are available."""
        if self.source_metadata is None:
            return

        pages_metadata = self.source_metadata.get("pages_metadata", {})
        for page_layout in self.page_layouts:
            if page_layout.id in pages_metadata:
                page_layout.metadata["people_gator_metadata"] = pages_metadata[page_layout.id]

    def _resolve_page_files(self, directory):
        """Return parallel source stems and XML filenames in document order.

        Args:
            directory: Directory containing source XML files.

        Raises:
            PageOrderError: If source stems are ambiguous or explicit order does
                not identify every input page exactly once.
        """
        files_by_stem = {}
        for filename in sorted(os.listdir(directory)):
            if not filename.lower().endswith('.xml'):
                continue
            stem = os.path.splitext(filename)[0]
            if stem in files_by_stem:
                raise PageOrderError(
                    f"Ambiguous source XML stem {stem!r}: {files_by_stem[stem]!r} and {filename!r}.")
            files_by_stem[stem] = filename

        if self.source_metadata is None or 'page_order' not in self.source_metadata:
            return list(files_by_stem), list(files_by_stem.values())

        order = self.source_metadata['page_order']
        if not isinstance(order, list):
            raise PageOrderError("Metadata page_order must be an array of image filename stems.")

        seen = set()
        for index, stem in enumerate(order):
            if (not isinstance(stem, str) or not stem or stem in ('.', '..')
                    or '/' in stem or '\\' in stem):
                raise PageOrderError(f"Metadata page_order[{index}] must be a nonempty filename stem without a path.")
            if stem in seen:
                raise PageOrderError(f"Metadata page_order contains duplicate stem {stem!r}.")
            seen.add(stem)

        unknown = seen - files_by_stem.keys()
        missing = files_by_stem.keys() - seen
        if unknown or missing:
            raise PageOrderError(
                f"Metadata page_order must match every source XML stem. "
                f"Unknown stems: {sorted(unknown)!r}. Missing stems: {sorted(missing)!r}.")

        return list(order), [files_by_stem[stem] for stem in order]

    def get_page_image(self, page_layout, force_reload=False):
        """Return a cached page image or load it when missing or forced.

        Args:
            page_layout: Page layout supplying regions, OCR, or source references.
            force_reload: Whether to bypass the image cache; defaults to False.

        Returns:
            The cached or newly decoded BGR page image.

        Raises:
            Exception: If the required image directory is absent or an image cannot be read.
        """
        if force_reload or page_layout.id not in self.page_images:
            page_image = self.load_page_image(page_layout)
        elif page_layout.id in self.page_images:
            page_image = self.page_images[page_layout.id]
        else:
            raise Exception(f"Cannot load page image for page '{page_layout.id}': no page_images_dir specified and image not in memory.")

        return page_image

    def from_altoxml(self, alto_dir, *, _strip_jpg_suffix=False):
        """Load ordered ALTO files and rebuild document text-identity clusters.

        Args:
            alto_dir: Input ALTO XML directory.
            _strip_jpg_suffix: Normalize image filenames for the file-based document constructor.
        """
        page_order, files = self._resolve_page_files(alto_dir)
        page_layouts = []

        for file in files:
            file_path = os.path.join(alto_dir, file)
            page_layout = PeopleGatorPageLayout()
            page_layout.from_altoxml(file_path)
            if _strip_jpg_suffix and page_layout.id is not None:
                page_layout.id = page_layout.id.removesuffix(".jpg")
            page_layouts.append(page_layout)

        self.page_order = page_order
        self.page_layouts = page_layouts
        logger.debug("Document %s: loaded %d page layouts", self.id, len(page_layouts))
        self.build_text_entity_clusters()
        self._apply_page_metadata()

    def to_altoxml(self, output_dir, alto_version=ALTOVersion.ALTO_v4_4):
        """Write enriched ALTO files, retaining source OCR when available.

        Args:
            output_dir: Existing directory for generated output files.
            alto_version: ALTO writer version; defaults to ALTO v4.4.
        """
        if self.page_layouts:
            self.distribute_text_entity_identities()
            parser = ET.XMLParser(remove_blank_text=True)

            for page_layout in self.page_layouts:
                file_name = page_layout.id

                if file_name.lower().endswith('.jpg'):
                    file_name = file_name[:-len('.jpg')]

                if not file_name.lower().endswith('.xml'):
                    file_name += '.xml'

                output_path = os.path.join(output_dir, file_name)

                if self.alto_xmls_dir is not None:
                    input_path = os.path.join(self.alto_xmls_dir, file_name)

                    tree = ET.parse(input_path, parser)
                    alto = tree.getroot()

                    alto = remove_peoplegator_elements(alto)
                    alto = add_page_layout_to_alto(page_layout, alto)

                    with open(output_path, 'w', encoding="utf-8") as file:
                        file.write(ET.tostring(alto, pretty_print=True, encoding="utf-8", xml_declaration=True).decode("utf-8"))
                else:
                    page_layout.to_altoxml(output_path)
                logger.debug("Document %s: wrote ALTO page %s", self.id, page_layout.id)

    def from_pagexml(self, pagexml_dir: str, *, _strip_jpg_suffix=False):
        """Load PAGE files and rebuild document text-identity clusters.

        Args:
            pagexml_dir: Input PAGE XML directory.
            _strip_jpg_suffix: Normalize image filenames for the file-based document constructor.
        """
        page_order, files = self._resolve_page_files(pagexml_dir)
        page_layouts = []

        for index, file in enumerate(files):
            file_path = os.path.join(pagexml_dir, file)
            page_layout = PeopleGatorPageLayout(file=file_path)
            if _strip_jpg_suffix and page_layout.id is not None:
                page_layout.id = page_layout.id.removesuffix(".jpg")
            for mention in page_layout.text_entities:
                mention.source_spans = tuple(
                    replace(span, source=replace(span.source, page_index=index, page_id=page_layout.id))
                    for span in mention.source_spans
                )
            page_layouts.append(page_layout)

        self.page_order = page_order
        self.page_layouts = page_layouts
        logger.debug("Document %s: loaded %d page layouts", self.id, len(page_layouts))
        self.build_text_entity_clusters()
        self._apply_page_metadata()

    def to_pagexml(self, output_dir):
        """Write PAGE files after distributing shared text identities.

        Args:
            output_dir: Existing directory for generated output files.
        """
        if self.page_layouts:
            self.distribute_text_entity_identities()
            for index, page_layout in enumerate(self.page_layouts):
                output_path = os.path.join(output_dir, f"{page_layout.id}.xml")
                page_layout.to_pagexml(output_path, page_index=index)
                logger.debug("Document %s: wrote PAGE page %s", self.id, page_layout.id)

    def build_text_entity_clusters(self, drop_mentions_identities=False, create_clusters_without_identity=False):
        """Group text mentions by app identity and optionally detach their identities.

        Args:
            drop_mentions_identities: Whether to detach mention identities after clustering; defaults to False.
            create_clusters_without_identity: Whether to include mentions without an app ID; defaults to False.
        """
        clusters = []
        identity_to_cluster = {}
        for page_layout in self.page_layouts:
            for text_entity in page_layout.text_entities:
                identity = text_entity.page_identity.identity if text_entity.page_identity else None
                identity_id = identity.peoplegator_id if identity else None
                if identity_id is None and not create_clusters_without_identity:
                    continue

                if identity_id in identity_to_cluster:
                    cluster = identity_to_cluster[identity_id]
                    cluster.text_entities.append(text_entity)
                else:
                    cluster = PeopleGatorTextEntityCluster(text_entities=[text_entity], identity=identity)
                    clusters.append(cluster)
                    identity_to_cluster[identity_id] = cluster

                if drop_mentions_identities and text_entity.page_identity:
                    text_entity.page_identity.identity = None

        self.text_entity_clusters = clusters

    def distribute_text_entity_identities(self, clusters=None):
        """Propagate resolved IDs without replacing protected links or local metadata.

        Args:
            clusters: Optional subset of original clusters; None uses all clusters.

        Unresolved/conflicting clusters remain unchanged. New page wrappers get
        unique nonblank XML identifiers. Existing identity objects, names, external
        IDs and page-local provenance are retained; only missing app IDs are filled.
        """
        pages = {id(m): page for page in self.page_layouts for m in page.text_entities}
        for cluster in self.text_entity_clusters if clusters is None else clusters:
            identity = cluster.identity
            if identity is None or identity.peoplegator_id is None:
                continue
            protected = {m.page_identity.identity.peoplegator_id for m in cluster.text_entities
                         if m.page_identity and m.page_identity.identity
                         and m.page_identity.identity.peoplegator_id is not None}
            if protected - {identity.peoplegator_id}:
                logger.warning('Text cluster has conflicting protected IDs; distribution skipped')
                continue
            for mention in cluster.text_entities:
                if mention.page_identity is None:
                    page = pages.get(id(mention))
                    if page is None:
                        continue
                    tag_id, mods_id = new_text_identity_ids(page)
                    mention.page_identity = PeopleGatorPageIdentity(tag_id, mods_id, identity)
                elif mention.page_identity.identity is None:
                    mention.page_identity.identity = identity
                elif mention.page_identity.identity.peoplegator_id is None:
                    mention.page_identity.identity.peoplegator_id = identity.peoplegator_id


def new_text_identity_ids(page):
    """Allocate unused page-local tag and MODS IDs for a text identity wrapper.

    Args:
        page: Original page containing OCR, faces and existing local identity tags.
    """
    used = set()
    for region in page.regions:
        used.add(region.id)
        if isinstance(region, AnnoPageRegionLayout) and region.graphical_metadata is not None:
            metadata = region.graphical_metadata
            used.update((metadata.tag_id, metadata.mods_id))
        if isinstance(region, PeopleGatorFaceRegionLayout) and region.face_metadata is not None:
            metadata = region.face_metadata
            used.update((metadata.tag_id, metadata.mods_id))
            if metadata.page_identity is not None:
                used.update((metadata.page_identity.tag_id, metadata.page_identity.mods_id))
    for mention in page.text_entities:
        if mention.page_identity is not None:
            used.update((mention.page_identity.tag_id, mention.page_identity.mods_id))
    index = 1
    while f'person_text_{index:03}' in used or f'MODS_PERSON_TEXT_{index:04}' in used:
        index += 1
    return f'person_text_{index:03}', f'MODS_PERSON_TEXT_{index:04}'


def remove_peoplegator_elements(alto_root):
    """Return the ALTO root unchanged; annotation removal is not implemented.

    Args:
        alto_root: ALTO root element modified or returned by the operation.
    """
    return alto_root


def add_page_layout_to_alto(page_layout: AnnoPagePageLayout, alto_root, alto_version=ALTOVersion.ALTO_v4_4):
    """Append face annotations and processing metadata to an existing ALTO tree.

    Args:
        page_layout: Page layout supplying regions, OCR, or source references.
        alto_root: ALTO root element modified or returned by the operation.
        alto_version: ALTO writer version; defaults to ALTO v4.4.
    """
    description_element = find_or_create_element(alto_root, "Description")
    tags_element = find_or_create_element(alto_root, "Tags")
    layout_element = find_or_create_element(alto_root, "Layout")
    page_element = find_or_create_element(layout_element, "Page")
    print_space_element = find_or_create_element(page_element, "PrintSpace")

    altoxml_add_processing_step(page_layout, description_element, alto_version)

    print_space_coords = get_print_space_coords(page_layout, print_space_element)

    for region in page_layout.regions:
        if isinstance(region, PeopleGatorFaceRegionLayout):
            print_space_coords = region.to_altoxml(print_space_element, None, 0.0, print_space_coords, alto_version)

    update_print_space_and_margins(page_layout, page_element, print_space_coords)

    altoxml_postprocess_lines(page_layout, print_space_element, alto_version)

    return alto_root


def altoxml_load_regions(page_layout, root):
    """Reserved ALTO import hook; currently leaves the layout unchanged.

    Args:
        page_layout: Page layout supplying regions, OCR, or source references.
        root: Source XML root supplied by the reader hook.
    """
    pass


def pagexml_load_regions(page_layout, page_tree):
    """Append face regions read from PAGE ImageRegion elements.

    Args:
        page_layout: Page layout supplying regions, OCR, or source references.
        page_tree: Parsed PAGE XML tree.
    """
    root = page_tree.getroot()
    for region_element in root.findall(".//ImageRegion", root.nsmap):
        region = PeopleGatorFaceRegionLayout.from_pagexml(region_element, root.nsmap, page_layout=page_layout)
        if region is not None:
            page_layout.regions.append(region)


def pagexml_load_text_entities(page_layout, page_tree):
    """Reconstruct PAGE person occurrences from original line attributes.

    Args:
        page_layout: Layout containing the lines created by the native reader.
        page_tree: Source PAGE tree supplied by the reader hook.
    """
    schema = f"{{{globals.page_xml_namespace}}}"
    if page_tree.getroot().tag != schema + "PcGts":
        return

    text_regions = {
        region.id: (ri, region)
        for ri, region in enumerate(page_layout.regions)
        if not isinstance(region, (AnnoPageRegionLayout, PeopleGatorFaceRegionLayout))
    }
    fragments_by_id = {}
    page_layout.text_entities.clear()
    for element in page_tree.iter(schema + "TextRegion"):
        match = text_regions.get(element.get("id"))
        if match is None:
            continue
        ri, region = match
        lines = {line.id: (li, line) for li, line in enumerate(region.lines)}
        for child in element.iter(schema + "TextLine"):
            line_match = lines.get(child.get("id"))
            raw = child.get("custom")
            if line_match is None or raw is None:
                continue
            li, line = line_match
            try:
                custom = json.loads(raw)
            except json.JSONDecodeError:
                custom = None
            if not isinstance(custom, dict):
                logger.warning("PAGE line %s has malformed or non-object custom metadata", line.id)
                continue
            entries = custom.get("text_entities", [])
            if not isinstance(entries, list):
                logger.warning("PAGE line %s has an invalid text_entities array", line.id)
                continue
            source = SourceLine(0, page_layout.id, ri, region.id, li, line.id)
            for entry in entries:
                try:
                    mention_id = entry["mention_id"] if isinstance(entry, dict) else None
                except KeyError:
                    mention_id = None
                if not isinstance(mention_id, str) or not mention_id:
                    logger.warning("PAGE line %s has an invalid text mention identifier", line.id)
                    continue
                fragments_by_id.setdefault(mention_id, []).append((entry, source, line))

    for mention_id, parts in fragments_by_id.items():
        try:
            page_layout.text_entities.append(pagexml_text_mention(parts))
        except (ValueError, KeyError):
            logger.warning("PAGE %s: could not load complete text mention %s", page_layout.id, mention_id)


def pagexml_text_mention(parts):
    """Reconstruct one occurrence from its PAGE line fragments.

    Args:
        parts: Serialized fragment, source address and original line triples.

    Raises:
        ValueError: If offsets, fragment counts, ordering or identity types are invalid.
        KeyError: If a required fragment field is missing.
    """
    first = parts[0][0]
    name = first["name"]
    identity_data = first["page_identity"]
    multipart = len(parts) > 1 or "part" in first or "part_count" in first
    if multipart:
        part_count = first["part_count"]
        if type(part_count) is not int or part_count < 2 or part_count != len(parts):
            raise ValueError("Invalid PAGE mention fragment count")

    spans = {}
    for entry, source, line in parts:
        start, end = entry["start"], entry["end"]
        part = 0
        if multipart:
            part = entry["part"]
            count = entry["part_count"]
            if type(count) is not int or count != part_count:
                raise ValueError("Inconsistent PAGE mention fragment count")
        pagexml_validate_mention_identity(entry["page_identity"])
        if (entry["type"] != "person" or not isinstance(name, str) or entry["name"] != name
                or entry["page_identity"] != identity_data or type(part) is not int
                or not 0 <= part < len(parts) or part in spans
                or type(start) is not int or type(end) is not int
                or not isinstance(line.transcription, str) or not 0 <= start < end <= len(line.transcription)):
            raise ValueError("Invalid PAGE mention fragment")
        spans[part] = SourceSpan(source, start, end)

    identity = PeopleGatorPageIdentity.from_dict(identity_data) if identity_data is not None else None
    if not multipart:
        span = spans[0]
        return PeopleGatorTextEntityMention(name, "", line=parts[0][2], span=(span.start, span.end),
                                            page_identity=identity)
    return PeopleGatorTextEntityMention(name, "", page_identity=identity,
                                        source_spans=tuple(spans[i] for i in range(len(parts))))


def pagexml_validate_mention_identity(data):
    """Check the types of PAGE text-mention identity fields before deserialization.

    Args:
        data: Serialized page identity, or None for an unresolved mention.

    Raises:
        ValueError: If a field has an invalid type.
        KeyError: If a required identity field is missing.
    """
    if data is None:
        return
    if not isinstance(data, dict):
        raise ValueError("Invalid PAGE mention page identity")
    for field in ("tag_id", "mods_id"):
        if not isinstance(data[field], str):
            raise ValueError("Invalid PAGE mention identity identifier")
    for field in ("mods_uuid", "record_identifier", "creation_date_time"):
        if not isinstance(data.get(field), (str, type(None))):
            raise ValueError("Invalid PAGE mention identity provenance field")
    if not isinstance(data.get("used_ai_models"), (dict, type(None))):
        raise ValueError("Invalid PAGE mention identity model mapping")
    if type(data.get("confidence")) not in (int, float, type(None)):
        raise ValueError("Invalid PAGE mention identity confidence")

    identity = data["identity"]
    if not isinstance(identity, dict):
        raise ValueError("Invalid PAGE mention nested identity")
    for field in ("name", "peoplegator_id", "first_name", "middle_names", "surname", "birth_date", "death_date"):
        if not isinstance(identity.get(field), (str, type(None))):
            raise ValueError("Invalid PAGE mention nested identity field")
    other_ids = identity.get("other_ids")
    if other_ids is not None and (not isinstance(other_ids, dict)
                                  or any(not isinstance(value, str) for value in other_ids.values())):
        raise ValueError("Invalid PAGE mention identity authority mapping")


def pagexml_postprocess_lines(page_layout, page, page_index):
    """Update the text mention member of native PAGE line attributes.

    Args:
        page_layout: Layout and current text mentions being written.
        page: XML Page element supplied by the writer hook.
        page_index: Authoritative document index, or None for a standalone page.
    """
    # Pair in writer order, so native changes to XML IDs do not affect the match.
    text_regions = (region for region in page_layout.regions
                    if not isinstance(region, (AnnoPageRegionLayout, PeopleGatorFaceRegionLayout)))
    elements = {
        line: element
        for region, xml_region in zip(text_regions, page.iterchildren("TextRegion"))
        for line, element in zip(region.lines, xml_region.iterchildren("TextLine"))
    }
    custom_by_line = {}
    for line, element in elements.items():
        try:
            custom = json.loads(element.get("custom", "{}"))
        except ValueError:
            custom = None
        if not isinstance(custom, dict):
            logger.warning("PAGE output line %s has malformed or non-object custom metadata", line.id)
            continue
        custom_by_line[line] = custom

    fragments = {}
    _, occurrences = page_layout.resolve_text_entities(page_index)
    for number, (mention, sources) in enumerate(occurrences, start=1):
        if not sources or any(
                line not in elements
                or (span.source.region_id is not None
                    and span.source.region_id != page_layout.regions[span.source.region_index].id)
                or (span.source.line_id is not None and span.source.line_id != line.id)
                for span, line in sources):
            logger.warning("PAGE %s: skipping text mention with invalid source mapping", page_layout.id)
            continue
        if any(line not in custom_by_line for _, line in sources):
            continue

        identity = mention.page_identity.to_dict() if mention.page_identity is not None else None
        part_count = len(sources)
        for part, (span, line) in enumerate(sources):
            entry = dict(mention_id=f"text_mention_{number:03}", type="person", name=mention.name,
                         start=span.start, end=span.end, page_identity=identity)
            if part_count > 1:
                entry.update(part=part, part_count=part_count)
            fragments.setdefault(line, []).append(entry)

    for line, custom in custom_by_line.items():
        if line in fragments:
            custom["text_entities"] = fragments[line]
        elif "text_entities" in custom:
            del custom["text_entities"]
        else:
            continue
        elements[line].set("custom", json.dumps(custom))


def altoxml_add_processing_step(page_layout, description_element, alto_version=ALTOVersion.ALTO_v4_4):
    """Append PeopleGator software provenance to the ALTO description.

    Args:
        page_layout: Page layout supplying regions, OCR, or source references.
        description_element: ALTO Description element receiving provenance.
        alto_version: ALTO writer version; defaults to ALTO v4.4.
    """
    processing_element = create_ocr_processing_element(id=globals.software_name,
                                                       software_creator_str=globals.software_creator,
                                                       software_name_str=globals.software_name,
                                                       software_version_str=globals.software_version,
                                                       alto_version=alto_version)

    description_element.append(processing_element)


def pagexml_add_processing_step(page_layout, metadata):
    """Append a timestamped PeopleGator processing item to PAGE metadata.

    Args:
        page_layout: Page layout supplying regions, OCR, or source references.
        metadata: PAGE Metadata element.
    """
    metadata_item = ET.SubElement(metadata, "MetadataItem")
    metadata_item.set("type", "processingStep")
    metadata_item.set("name", "Face detection and analysis and named entity recognition")
    metadata_item.set("value", globals.software_fullname)
    metadata_item.set("date", DateTimeService.get_datetime_now().isoformat())


def altoxml_postprocess_lines(page_layout, print_space_element, alto_version=ALTOVersion.ALTO_v4_4):
    """Reserved ALTO line-processing hook; currently performs no changes.

    Args:
        page_layout: Page layout supplying regions, OCR, or source references.
        print_space_element: ALTO PrintSpace element supplied by the writer hook.
        alto_version: ALTO writer version; defaults to ALTO v4.4.
    """
    pass


def get_next_mods_id(page_layout, prefix="MODS_FACE", padding=4):
    """Return the first unused padded MODS ID among existing face metadata.

    Args:
        page_layout: Page layout supplying regions, OCR, or source references.
        prefix: Identifier or namespace prefix.
        padding: Zero-padding width for generated numeric suffixes.
    """
    regions = [region for region in page_layout.regions if isinstance(region, PeopleGatorFaceRegionLayout)]
    existing_mods_ids = set([region.face_metadata.mods_id for region in regions if region.face_metadata and region.face_metadata.mods_id])

    index = 1
    new_id = f"{prefix}_{str(index).zfill(padding)}"

    while new_id in existing_mods_ids:
        index += 1
        new_id = f"{prefix}_{str(index).zfill(padding)}"

    return new_id


def get_next_region_id(page_layout, prefix, padding=3):
    """Return the first unused padded region ID for a prefix.

    Args:
        page_layout: Page layout supplying regions, OCR, or source references.
        prefix: Identifier or namespace prefix.
        padding: Zero-padding width for generated numeric suffixes.
    """
    existing_region_ids = set([region.id for region in page_layout.regions])

    index = 1
    new_id = f"{prefix}_{str(index).zfill(padding)}"

    while new_id in existing_region_ids:
        index += 1
        new_id = f"{prefix}_{str(index).zfill(padding)}"

    return new_id


def render_to_image(image, page_layout):
    """Return an image copy annotated with face boxes, names, and landmarks.

    Args:
        image: OpenCV image array.
        page_layout: Page layout supplying regions, OCR, or source references.
    """
    render = np.copy(image)

    for region in page_layout.regions:
        if isinstance(region, PeopleGatorFaceRegionLayout):
            x_min, y_min, x_max, y_max = region.get_polygon_bounding_box()
            cv2.rectangle(render, (round(x_min), round(y_min)), (round(x_max), round(y_max)), (255, 0, 0), 3)

            name = None
            if region.face_metadata:
                name = region.face_metadata.identity_name

            if name is not None:
                cv2.putText(render, name, (round(x_min), round(y_min) - 10), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (255, 0, 0), 1)

            if region.face_metadata:
                for position, color in [(region.face_metadata.left_eye_position, (75, 180, 60)),
                                        (region.face_metadata.right_eye_position, (200, 130, 0)),
                                        (region.face_metadata.nose_position, (48, 130, 245)),
                                        (region.face_metadata.left_mouth_corner_position, (75, 25, 230)),
                                        (region.face_metadata.right_mouth_corner_position, (230, 50, 240))]:
                    if position is not None:
                        cv2.circle(render, (round(position.x), round(position.y)), radius=3, color=color, thickness=-1)

    return render
