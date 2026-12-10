# Output formats

PeopleGator enriches document layouts with face regions, person identities, facial landmarks, and processing metadata. ALTO XML and PAGE XML are the primary formats. The examples below use one photograph with a detected face associated with Karel Čapek; identifiers and dates are illustrative.

See the [output examples](../Documentation.md#5-example-outputs) and [serialization overview](../Documentation.md#6-data-serialization) in the formal documentation.

## ALTO XML

PeopleGator generates ALTO 4.4 by default and can enrich an existing ALTO 4.4
tree. Each linked person has one page-local `NamedEntityTag` and MODS record
shared by their linked face and text occurrences. People with the same name
and different linked app IDs retain separate records.

During enrichment, existing source IDs and references are preserved. When a
PeopleGator annotation ID is already in use anywhere in the source tree, the
writer uses the first free slot in its ID sequence and uses that ID in the
new references. This also accounts for IDs in embedded MODS records and
preserves the original page identity objects.

A face's `ComposedBlock TYPE="Face"` contains a `GraphicalElement` and references
its face `LayoutTag`. For a linked face the block also references the shared
person tag, and the face MODS record links to the shared person MODS record.
The face tag's `DESCRIPTION` and MODS supplied title use the canonical name
when available. The face MODS record links to the source photograph when
available, including for unresolved faces. Unresolved faces retain their
structural annotation, geometry, landmarks and provenance.

A linked text mention adds the shared person tag ID to every existing ALTO
`String/@TAGREFS` covered by its original line spans. This includes Strings
with attached punctuation and all participating lines for multiline or
hyphenated mentions. Existing references and OCR content are preserved. When
a linked occurrence has an invalid or unmappable span, the writer logs a
warning and skips the whole occurrence. Unresolved text mentions leave the
Strings unchanged.

```xml
<alto xmlns="http://www.loc.gov/standards/alto/ns-v4#">
  <Description>
    <MeasurementUnit>pixel</MeasurementUnit>
    <sourceImageInformation><fileName>P0001.jpg</fileName></sourceImageInformation>
    <!-- Existing OCR and PeopleGator processing information -->
  </Description>
  <Tags>
    <!-- Photograph annotation already present in the source ALTO -->
    <LayoutTag TYPE="Structural" ID="photograph_001" LABEL="photograph">
      <XmlData>
        <mods:mods xmlns:mods="http://www.loc.gov/mods/v3" ID="MODS_PICT_0001">
          <mods:genre>photograph</mods:genre>
        </mods:mods>
      </XmlData>
    </LayoutTag>

    <!-- Face annotation added by PeopleGator -->
    <LayoutTag TYPE="Structural" ID="face_001" LABEL="face" DESCRIPTION="Karel Čapek">
      <XmlData>
        <mods:mods xmlns:mods="http://www.loc.gov/mods/v3" ID="MODS_FACE_0001">
          <mods:titleInfo supplied="yes"><mods:title>Karel Čapek</mods:title></mods:titleInfo>
          <mods:physicalDescription>
            <mods:extent unit="pixels">80x80</mods:extent>
          </mods:physicalDescription>
          <mods:typeOfResource>person faces</mods:typeOfResource>
          <mods:genre altRepGroup="genre-1">face</mods:genre>
          <mods:genre lang="eng" altRepGroup="genre-1">face</mods:genre>
          <mods:genre lang="cze" altRepGroup="genre-1">obličej</mods:genre>
          <mods:relatedItem otherType="info" IDREF="MODS_PERSON_0001"/>
          <mods:relatedItem type="host" IDREF="MODS_PICT_0001"/>
          <mods:identifier type="uuid">uuid:4812610d-85c3-4400-af58-dce19d9e8a5f</mods:identifier>
          <mods:recordInfo>
            <mods:recordCreationDate>2026-10-19T12:00:00+00:00</mods:recordCreationDate>
            <mods:recordContentSource>PeopleGator</mods:recordContentSource>
            <mods:descriptionStandard>StandardNDK</mods:descriptionStandard>
            <mods:recordOrigin>machine-generated</mods:recordOrigin>
            <mods:recordInfoNote type="confidence">0.879</mods:recordInfoNote>
            <mods:recordInfoNote type="model.face-detection">yolo</mods:recordInfoNote>
            <mods:recordIdentifier source="AnnoPage">uuid:4812610d-85c3-4400-af58-dce19d9e8a5f</mods:recordIdentifier>
            <mods:languageOfCataloging>
              <mods:languageTerm authority="iso639-2b">eng</mods:languageTerm>
              <mods:languageTerm authority="iso639-2b">cze</mods:languageTerm>
            </mods:languageOfCataloging>
          </mods:recordInfo>
        </mods:mods>
        <pg:people-gator xmlns:pg="https://orbis.lib.cas.cz/ns/people-gator">
          <pg:key-points>
            <pg:points key="left-eye" x="525.00" y="625.00" unit="pixels"/>
            <pg:points key="right-eye" x="555.00" y="625.00" unit="pixels"/>
            <pg:points key="nose" x="540.00" y="644.00" unit="pixels"/>
            <pg:points key="left-mouth-corner" x="530.00" y="660.00" unit="pixels"/>
            <pg:points key="right-mouth-corner" x="550.00" y="660.00" unit="pixels"/>
          </pg:key-points>
        </pg:people-gator>
      </XmlData>
    </LayoutTag>

    <!-- Person identity added by PeopleGator -->
    <NamedEntityTag ID="person_001" LABEL="person" DESCRIPTION="Karel Čapek, 1890-1938">
      <XmlData>
        <mods:mods xmlns:mods="http://www.loc.gov/mods/v3" ID="MODS_PERSON_0001">
          <mods:name type="personal" authority="peoplegator">
            <mods:namePart>Karel Čapek</mods:namePart>
            <mods:namePart type="given">Karel</mods:namePart>
            <mods:namePart type="family">Čapek</mods:namePart>
            <mods:namePart type="date">1890-1938</mods:namePart>
            <mods:namePart type="birth-date">1890-01-09</mods:namePart>
            <mods:namePart type="death-date">1938-12</mods:namePart>
            <mods:nameIdentifier type="peoplegator">uuid:ed8bae46-adff-4c10-81d7-2b03c210cc3e</mods:nameIdentifier>
            <mods:nameIdentifier type="wikidata">Q155855</mods:nameIdentifier>
            <mods:nameIdentifier type="nacr">jk01021023</mods:nameIdentifier>
          </mods:name>
          <mods:recordInfo>
            <mods:recordCreationDate>2026-10-19T12:00:00+00:00</mods:recordCreationDate>
            <mods:recordContentSource>PeopleGator</mods:recordContentSource>
            <mods:descriptionStandard>StandardNDK</mods:descriptionStandard>
            <mods:recordOrigin>machine-generated</mods:recordOrigin>
            <mods:recordIdentifier source="AnnoPage">uuid:e41b380b-e1f9-457b-a4c8-50db3a06328b</mods:recordIdentifier>
            <mods:languageOfCataloging>
              <mods:languageTerm authority="iso639-2b">eng</mods:languageTerm>
              <mods:languageTerm authority="iso639-2b">cze</mods:languageTerm>
            </mods:languageOfCataloging>
          </mods:recordInfo>
        </mods:mods>
      </XmlData>
    </NamedEntityTag>
  </Tags>
  <Layout>
    <Page ID="P0001" PHYSICAL_IMG_NR="1" HEIGHT="2128" WIDTH="1500">
      <PrintSpace ID="P0001_PS0001" HEIGHT="2042" WIDTH="1416" VPOS="85" HPOS="83">
        <ComposedBlock ID="P0001_CB0001" TYPE="Photograph"
                       HEIGHT="820" WIDTH="583" VPOS="577" HPOS="486"
                       TAGREFS="photograph_001">
          <GraphicalElement ID="P0001_GE0001"
                            HEIGHT="820" WIDTH="583" VPOS="577" HPOS="486"/>
        </ComposedBlock>
        <ComposedBlock ID="P0001_CB0002" TYPE="Face"
                       HEIGHT="80" WIDTH="80" VPOS="600" HPOS="500"
                       TAGREFS="person_001 face_001">
          <GraphicalElement ID="P0001_GE0002"
                            HEIGHT="80" WIDTH="80" VPOS="600" HPOS="500"/>
        </ComposedBlock>
        <TextBlock ID="P0001_TB0001" HEIGHT="40" WIDTH="250" VPOS="700" HPOS="500">
          <TextLine ID="P0001_TL0001" HEIGHT="40" WIDTH="250" VPOS="700" HPOS="500">
            <String CONTENT="Karla" TAGREFS="person_001"/>
            <String CONTENT="Čapka." TAGREFS="person_001"/>
          </TextLine>
        </TextBlock>
      </PrintSpace>
    </Page>
  </Layout>
</alto>
```

The face bounding box, extent and five landmarks use page-image pixels. AnnoPage
supplies the source photograph and its metadata. The writer also adds processing
records and generated MODS provenance.

The untyped MODS `namePart` carries the canonical name. The `given`, `middle`
and `family` parts carry `first_name`, `middle_names` and `surname` separately.
The `birth-date` and `death-date` parts retain the stored date precision.
Unknown parts are omitted. During export, the years form the `date` part as
`birth year-death year`, `birth year-` or `-death year` according to the
available dates. The person tag's `DESCRIPTION` is the canonical name followed
by a comma and that year range when available. With neither date it contains
only the name. An unnamed person has no `DESCRIPTION`.

ALTO maps `wikidata_id` and `nlcr_authority_id` to the MODS identifier types
`wikidata` and `nacr`. Other authority keys and all identifier values are
preserved. The app ID remains `type="peoplegator"` with the `uuid:` prefix.

## PAGE XML

`PeopleGatorFaceRegionLayout.to_pagexml()` creates an `ImageRegion` with polygon coordinates and JSON stored in its `custom` attribute. The JSON includes detection data, five landmark positions, person identity, and the source-region ID.

```xml
<PcGts xmlns="http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15"
       xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
       xsi:schemaLocation="http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15/pagecontent.xsd">
  <Metadata>
    <Creator>Pero OCR</Creator>
    <Created>2026-10-19T12:00:00+00:00</Created>
    <LastChange>2026-10-19T12:00:00+00:00</LastChange>
    <MetadataItem type="processingStep"
                  name="Face detection and analysis and named entity recognition"
                  value="PeopleGator v0.0.1"
                  date="2026-10-19T12:00:00+00:00"/>
  </Metadata>
  <Page imageFilename="P0001" imageWidth="1500" imageHeight="2128">
    <!-- Source region from the document layout -->
    <ImageRegion id="photograph_001">
      <Coords points="486,577 1069,577 1069,1397 486,1397"/>
    </ImageRegion>

    <!-- Face region added by PeopleGator -->
    <ImageRegion id="face_001"
      custom='{
        "category": "face",
        "detection_confidence": 0.879,
        "metadata": {
          "tag_id": "face_001",
          "mods_id": "MODS_FACE_0001",
          "mods_uuid": "4812610d-85c3-4400-af58-dce19d9e8a5f",
          "record_identifier": "4812610d-85c3-4400-af58-dce19d9e8a5f",
          "used_ai_models": {"model.face-detection": "yolo"},
          "creation_date_time": "2026-10-19T12:00:00+00:00",
          "confidence": 0.879,
          "left_eye_position": {"x": 525, "y": 625},
          "right_eye_position": {"x": 555, "y": 625},
          "nose_position": {"x": 540, "y": 644},
          "left_mouth_corner_position": {"x": 530, "y": 660},
          "right_mouth_corner_position": {"x": 550, "y": 660},
          "page_identity": {
            "tag_id": "person_001",
            "mods_id": "MODS_PERSON_0001",
            "mods_uuid": "e41b380b-e1f9-457b-a4c8-50db3a06328b",
            "record_identifier": "e41b380b-e1f9-457b-a4c8-50db3a06328b",
            "used_ai_models": {},
            "creation_date_time": "2026-10-19T12:00:00+00:00",
            "confidence": null,
            "identity": {
              "name": "Karel Čapek",
              "first_name": "Karel",
              "surname": "Čapek",
              "birth_date": "1890-01-09",
              "death_date": "1938-12",
              "peoplegator_id": "ed8bae46-adff-4c10-81d7-2b03c210cc3e",
              "other_ids": {"wikidata_id": "Q155855", "nlcr_authority_id": "jk01021023"}
            }
          }
        },
        "source_region": "photograph_001"
      }'>
      <Coords points="500,600 500,680 580,680 580,600 500,600"/>
    </ImageRegion>
  </Page>
</PcGts>
```

The JSON is formatted across lines and enclosed in single-quoted XML attribute delimiters for readability. The writer serializes it with `json.dumps` and escapes the quotes in the resulting XML. The field names and nested objects come from `PeopleGatorFaceMetadata.to_dict()` and `PeopleGatorPageIdentity.to_dict()`. The optional `type` attribute is emitted when a face region has `region_type`.

Faces and text mentions use the same `page_identity.identity` snapshot.
Its optional `first_name`, `middle_names`, `surname`, `birth_date` and
`death_date` fields accept strings or null. Life dates use `YYYY-MM-DD`,
`YYYY-MM` or `YYYY` and retain their precision. Unknown or unparseable dates
are represented by `None` on the identity. Missing fields load as `None`
and fields with that value are omitted on write.

### PAGE text mentions

PeopleGator stores person occurrences in the JSON object in each PAGE
2019-07-15 `TextLine/@custom` attribute. The optional `text_entities` array
contains one object for each occurrence or occurrence fragment on that line.

| Field | Type | Meaning |
| --- | --- | --- |
| `mention_id` | string | Page-local occurrence identifier shared by all fragments of that occurrence. Separate occurrences have different IDs, even when they share a person identity. |
| `type` | string | `person` |
| `name` | string | Full detected name with the original OCR spelling, repeated on every fragment. |
| `start`, `end` | integer | Zero-based Unicode character offsets into the original line transcription used by the layout (`TextEquiv/Unicode`). The start is inclusive and the end is exclusive. |
| `part` | integer | Zero-based position in the ordered source spans. Required on every multipart fragment and omitted for a single span. |
| `part_count` | integer, at least two | Total number of fragments. Required on every multipart fragment and omitted for a single span. |
| `page_identity` | object or null | Complete `PeopleGatorPageIdentity.to_dict()` record, repeated on every fragment. Null indicates no page identity. |

On import, the page identity object requires string `tag_id` and `mods_id`
fields and a nested `identity` object. The optional `mods_uuid`,
`record_identifier` and `creation_date_time` fields accept strings or null,
`used_ai_models` accepts an object or null, and `confidence` accepts a number
or null. The nested identity's optional `name`, `peoplegator_id`,
`description` and `short_description` fields accept strings or null, as do
the parsed name and life date fields described above. The `other_ids` field
accepts an object of string values or null. Authority keys keep their
full field names, including `wikidata_id` and `nlcr_authority_id`. MODS uses
these keys as the `type` of each `nameIdentifier`. Omitted descriptions
load as `None` and are omitted when writing.
A missing app ID stays missing. The identity IDs and occurrence ID serve
different purposes.

For the transcription `Jan Novák met Jan Novák.`, this decoded `custom`
object includes the heights emitted by PERO OCR and two occurrences with
different links.

```json
{
  "heights": [32.6, 11.1],
  "text_entities": [
    {
      "mention_id": "text_mention_001",
      "type": "person",
      "name": "Jan Novák",
      "start": 0,
      "end": 9,
      "page_identity": {
        "tag_id": "person_001",
        "mods_id": "MODS_PERSON_0001",
        "mods_uuid": "e41b380b-e1f9-457b-a4c8-50db3a06328b",
        "record_identifier": "4812610d-85c3-4400-af58-dce19d9e8a5f",
        "used_ai_models": {},
        "creation_date_time": "2026-10-19T12:00:00+00:00",
        "confidence": null,
        "identity": {
          "name": "Jan Novák",
          "peoplegator_id": "ed8bae46-adff-4c10-81d7-2b03c210cc3e",
          "other_ids": {"wikidata_id": "Q1", "nlcr_authority_id": "jk01021023"},
          "description": "Czech writer and journalist",
          "short_description": "Writer"
        }
      }
    },
    {
      "mention_id": "text_mention_002",
      "type": "person",
      "name": "Jan Novák",
      "start": 14,
      "end": 23,
      "page_identity": null
    }
  ]
}
```

For `He met Jan` and `Novák yesterday.` on consecutive lines, the two decoded
`custom` objects share the same occurrence ID and repeat the full name and
identity value. A linked multipart mention repeats its complete identity
object in the same way.

```json
{
  "heights": [32.6, 11.1],
  "text_entities": [
    {"mention_id": "text_mention_003", "type": "person", "name": "Jan Novák",
     "start": 7, "end": 10, "part": 0, "part_count": 2, "page_identity": null}
  ]
}
```

```json
{
  "heights": [31.2, 10.4],
  "text_entities": [
    {"mention_id": "text_mention_003", "type": "person", "name": "Jan Novák",
     "start": 0, "end": 5, "part": 1, "part_count": 2, "page_identity": null}
  ]
}
```

The reader restores ordered references and offsets on the original OCR lines
and any recorded page identity. It groups fragments by occurrence ID and orders them
by `part`. All fragments must agree on `part_count`, and the reader must find
one fragment at every index from zero through `part_count - 1`. Missing
fragments, inconsistent fragment data or invalid identity field types cause
a warning and omission of the entire occurrence. Other valid occurrences
still load.

PAGE carries the OCR name, source spans and any page identity for the
occurrence. Canonical names, parsed names, life dates and descriptions live
in the nested person identity, including when its app ID is null. Imported
mentions have empty OCR context. OCR context and cluster membership are available in
[processing checkpoints](CHECKPOINTS.md), which also retain shared wrapper
references through native Pickle. On each PAGE load, agreeing face and mention
snapshots with the same app ID share the first wrapper, in face order followed
by mention order. Occurrence IDs and original source spans remain separate.
PAGE 2013 face records also restore shared wrappers. Text mentions use PAGE
2019. The document then rebuilds linked text clusters across pages. Inconsistent
person snapshots retain their fields and produce a warning.

The writer adds or replaces `text_entities` in the JSON object emitted by
PERO OCR and removes that member when the line has no current mentions.
It creates a JSON object when annotations need an attribute. Other emitted
properties, OCR text, and geometry retain their native values. Height rounding
and selection of input custom properties for output follow PERO OCR's native
serialization. The XML library escapes the serialized JSON as an attribute value.

After successful native loading, PeopleGator matches XML regions and lines to
the layout by ID and reads the custom attribute to reconstruct text mentions.
The loaded occurrences are stored on the page layout. If a custom attribute
encountered during import or export is malformed or contains a non-object JSON
value, PeopleGator warns and skips that attribute. On export, the value stays
as emitted by the native writer and any occurrence that needs to annotate that
line is omitted. Native parser and writer errors propagate to the caller.
PeopleGator also warns and skips occurrences with invalid source mappings.

## XML import and repeat processing

The PAGE reader restores face `ImageRegion` elements marked with the
`face` category in the JSON `custom` attribute and restores PAGE text mentions
from `TextLine/@custom` in PAGE 2019. Use PAGE XML to resume work from saved face annotations. During ALTO enrichment, the writer keeps the source tree and adds annotations to it.

## PeopleGatorApp face import

With app import enabled, the parser looks up the document by ID and library,
then looks up each loaded layout's page ID. It uses the returned page
`source_id` to read stored faces from `GET /api/v1/faces`. For linked faces
it reads the recorded entity record from `GET /api/v1/entities/{entity_id}`.
The layout model reconstructs the face region, geometry, landmarks and person
snapshot. The import operation appends the face to the loaded page.

## PeopleGatorApp face export

Export looks up the document and pages by their external IDs and library and
uses the registered page `source_id` in annotation and upload requests. It
creates missing document and page records, sends faces and text mentions, then
uploads the JPEG and app layout to `PUT /api/v1/pages/{source_id}/image` and
`PUT /api/v1/pages/{source_id}/page-layout`.

Each `POST /api/v1/faces` sends the page `source_id`, face region ID as
`identifier`, a pixel bounding box (`x`, `y`, `width`, `height`), five typed
pixel keypoints and export confidence `1`. Linked faces include the recorded
`entity_id` and `entity_link_state: automatic`. Unlinked faces omit those
fields.

Page creation sends the one-based `page_number` from the
[resolved document order](PROCESSING.md#document-metadata-and-page-order).
The value is the absolute document position. Existing pages keep their
stored page numbers, including null.

For each face with a valid recorded person UUID, export calls the existing
`GET /api/v1/entities/{entity_id}` lookup, including for faces sharing the
same UUID. A lookup that returns a record reuses that entity. When the lookup
returns `None`, export sends `PUT /api/v1/entities/{entity_id}` with
`entity_type: person`, the recorded name (an empty string when missing), and
recorded Wikidata and NLCR authority IDs when available. A successful PUT allows the face to export
with its original UUID. An unsuccessful PUT response is logged and the affected
face is skipped. Export leaves the in-memory identity and input XML untouched.

[PeopleGatorApp's PUT route](https://github.com/DCGM/PeopleGatorApp/pull/174)
returns 201 for creation, 200 for replacement and 409 for an entity-type
conflict. A lookup returning `None` selects the PUT path. Replacement clears omitted
optional fields.

Before exporting pages, PeopleGator reads the destination app's model registry
once via `GET /api/v1/face-models`. The endpoint requires browse permission and returns
an `items` list containing `model_stub` and `embedding_dim` for each registered
model. Each face creation request includes an `embeddings` list only when the
face has eligible vectors. The stored `processing_info.model` must exactly
match a registered `model_stub`, and the vector length must match that model's
`embedding_dim`. Each entry sends the stored identifier as `model_identifier`
and the original `vector` in record order.

Export skips all-zero vectors and keeps the first eligible vector for each
stored model identifier. It warns with the face and model identifiers when
skipping a zero vector or a duplicate. Filtered entries stay in the original
face records.

Export warns about each embedding whose model is absent from a successfully
read registry, including an empty registry. When registry retrieval fails, it
warns once at the document level and continues without embeddings. Faces
without qualifying embeddings are still created with the field omitted.
Model registration is managed separately in PeopleGatorApp.

Re-export reuses existing entities and sends new annotation create requests.
`--drop-existing-annotations` removes stored faces before exporting and
leaves stored entities and text mentions in place. See the
[CLI invocation](PROCESSING.md#export-pre-annotated-page-xml).

## In-memory text clusters

`TEXT_ENTITY_CLUSTERING` populates `PeopleGatorDocument.text_entity_clusters`
with original mention references and consolidated person identities that hold
the chosen name and optional descriptions. Newly resolved clusters have a null
app ID. Clustering leaves each member's page wrapper and person identity
untouched. Cluster membership is an in-memory and checkpoint contract. Member occurrences can later be written to PAGE XML or sent
through app export below. See
[clustering configuration and safety](engines/text_entity_clustering.md).


## In-memory linked text and face identities

After a successful text link, each member wrapper refers to the same person
object as its consolidated cluster. A face that explicitly shares a member's
person identity follows that member to the consolidated object. Separate
clusters for the same confirmed app person share the object and write
consistent person snapshots. Conflicting linked app IDs block distribution.
At the end of matching, the page model shares the first wrapper among
occurrences of the same linked person when their snapshots agree. The wrapper
keeps its provenance and unique XML identifiers. Collisions with distinct
records receive fresh identifiers using the existing face and text prefixes.
OCR occurrence fields and face metadata stay with their respective occurrences.

The app-connected processing workflow refreshes known linked text people once
per app ID through the person endpoint before engines or export. Successful
matching and refresh synchronize the complete confirmed person fields, including
parsed names and life dates as returned by the app. PAGE output writes the
resulting in-memory snapshots and
keeps locally available snapshots when a refresh fails. When creating a missing
app person for a recorded face, app export sends the supported authority IDs
`wikidata_id` and `nlcr_authority_id` when present.

The PAGE writer can persist member occurrences, their spans and page identities. The app exporter handles linked and
unlinked occurrences through its separate export path. Face output can use
resolved IDs through its existing fields. Recoverable
entity-matching unit failures return the document with that unit unresolved, so
configured final XML/render/face-prompt outputs can still be written. Failed
face-associated LLM attempts remain in the separate diagnostic JSON; safe logs
and a failed/skipped summary distinguish partial linking. Unrelated engine,
serialization and global document errors can still abort output. The in-memory
`entity_linking_journal` retains creation receipts for retries of the same document
but is not part of either XML format or the app persistence contract. Reconstructing
a document from XML loses these receipts. Optional [processing checkpoints](CHECKPOINTS.md)
preserve the receipts present after each completed engine. Resuming an older
snapshot runs the subsequent stages with the receipts recorded at that boundary. See
[linking/retry rules](engines/entity_matching.md#propagation-protected-links-and-retry-limits).


## PeopleGatorApp text-mention export

Normal `export_document()` / `export_to_app` sends one request per eligible page
occurrence, independently of document clusters or unique names. The app's
[`TextMentionCreateRequest`](https://github.com/DCGM/PeopleGatorApp/blob/main/people-gator-api/src/people_gator_api/schemas/mentions.py)
accepts these exported fields:

| Field | Source |
| --- | --- |
| `name` | Exact recorded `mention.name`, preserving spelling and whitespace |
| `context` | Existing `mention.context`, or null when absent/empty |
| `entity_id` | Resolved `mention.page_identity.identity.peoplegator_id` UUID for linked occurrences |
| `source_id` | Registered app page `source_id`, not the archive/layout ID |
| `entity_link_state` | `automatic` for linked occurrences |

When the page identity is absent or has no resolved app ID, the create request
omits both `entity_id` and `entity_link_state`. The app returns null for both
fields, and the mention can be assigned manually in PeopleGatorApp.

Malformed non-null IDs and unusable recorded names are skipped with diagnostic
counts. Export preserves mention data and identity associations without creating
placeholder entities. Each failed create is logged independently, and export
continues with the remaining annotations and page artifacts.

Source spans, OCR character offsets and local annotation IDs belong to the
in-memory occurrence and the PAGE serialization. The app receives the fields
in the table. Each export submits new create requests, including for occurrences
with identical names at separate positions. `--drop-existing-annotations`
applies to faces. See [processing behavior](PROCESSING.md#text-mention-export).


## Face embeddings

The optional `FACE_EMBEDDING` engine appends an AnnoPage `ObjectEmbedding` to
each processed face region's `embeddings` list. The record identifies the
face occurrence by its MODS UUID, face region ID and page layout ID. It stores
the normalized vector and the computation's software, model, timestamp,
precision and rounding settings.

Embeddings are available in memory and in [complete document checkpoints](CHECKPOINTS.md).
ALTO and PAGE exports omit these vectors. See [PeopleGatorApp face export](#peoplegatorapp-face-export)
for API export of compatible vectors.

The local CLI can write all stored face embeddings after processing, independent
of PeopleGatorApp export or model support. Both destinations use the complete
AnnoPage `ObjectEmbedding` schema, with the original metadata and vector values.

- `--output-embeddings-path DIR` writes `<page-id>.json` for every page, or
  `<page-id>.jsonl` when `--embeddings-jsonlines` is set.
- `--output-embeddings-file FILE` writes a flat sequence of records from the
  entire document to the supplied filename.

Both modes write UTF-8. JSON uses an array, and JSON Lines writes one complete
record per line. A file with zero records contains an empty array in JSON or
zero lines in JSON Lines. Records follow the
[resolved document order](PROCESSING.md#document-metadata-and-page-order),
face order within each page and embedding order within each face.
See [CLI and INI destination options](PROCESSING.md#parse_folder-configuration).

## Face LLM diagnostics

`[PARSE_FOLDER] OUTPUT_FACE_PROMPTS_PATH` or `--output-face-prompts-path DIR`
optionally writes one UTF-8 `.json` file for every face on every processed page.
Each file contains only that face's ordered `PeopleGatorFaceMetadata.prompts`
list, with `ensure_ascii=False` and four-space indentation. Unused faces have `[]`.

```json
[
    {
        "engine": "LLM_FACE_ASSIGNMENT",
        "prompt": "[system]\nIdentify the face.\n[user]\nCaption: Karel Čapek",
        "response": "{\"name_normalized\": \"Karel Čapek\", \"name_in_text\": null}"
    }
]
```

The engine is `LLM_FACE_ASSIGNMENT`, `LLM_BATCH_FACE_ASSIGNMENT`, or
`ENTITY_MATCHING`. Responses retain original text, including whitespace,
Markdown fences and invalid JSON; attempts without a response use `null`.
The prompt includes rendered text parts and their roles, including image labels
when supplied, without image binary/base64 or request authentication/settings.

Filenames use `<page_id>_<face_tag_or_id>.json`. A face without a tag
uses its region ID. Missing page and face IDs fall back to `page` and `face`.
The exporter percent-encodes each ID, including underscores and path separators.
Page IDs are expected to be unique to address the source page files. If faces
would receive the same filename in one export, the first keeps the base name
and subsequent collisions gain `_2`, `_3` and so on before `.json`. This suffix
only distinguishes files in that export. The same document and order produce
the same filenames on rerun, replacing the corresponding files. The exporter
leaves other files in the directory.

These records are separate debugging artifacts, excluded from ALTO/PAGE XML,
face `to_dict()` mappings and PeopleGatorApp payloads/imports. Complete trusted
[Pickle checkpoints](CHECKPOINTS.md) retain the lists and resumed final output
can enable or relocate this directory. Faces with no
metadata export `[]`.
Without the output setting, processing writes no prompt files.
