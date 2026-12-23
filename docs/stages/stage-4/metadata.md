# Scientific job metadata

A project owns its scientific history. One closed SQLite file named **job.wtmd** describes one successful scientific job revision, possibly covering multiple series. Inputs and outputs are references. The file contains no movie, image, native log or volume bytes. Copy it to inspect the fit or trace a result without the project or processing packages.

## Work from a transferred file

Use the CLI from an installed WedgeTomo environment. These commands never invoke a producer or require a registry entry.

~~~bash
wedge metadata inspect job.wtmd
wedge metadata inspect job.wtmd --series P1
wedge metadata validate job.wtmd --sha256 "$EXPECTED" --assets "$ORIGINAL_PROJECT"
wedge metadata export job.wtmd --json > job.json
wedge metadata import job.wtmd --project "$OTHER_PROJECT" --preview
wedge metadata import job.wtmd --project "$OTHER_PROJECT" --sha256 "$EXPECTED"
~~~

Provide an independently obtained digest when known. Internal validation checks structure, semantic rules and scientific values. A self-consistent file cannot authenticate its own history. A supplied outer digest is checked over every file byte. Single-member inspection reads only the selected member and its numerical blocks. Without an outer digest it skips a full scan of the database and makes no assertion about sibling payloads. Validation checks all members.

Asset access requires an explicit root. Without it, availability is unresolved. With it, verified, missing, damaged and unsafe or damaged are reported separately from file integrity. Every locator is relative and must stay below the root. Each component is opened without following links. The reader rejects symlinks, hard-linked files, nonregular files, traversal, empty components and drive-qualified paths. An absent asset does not invalidate a historical fit. A downstream operation must establish usable inputs independently.

Import is explicit. It assigns a new local job, attempt and revision. It retains prior project, job, revision and attempt identities, upstream producer details and pins. A second import creates distinct records. Source commands are inert. Supply the optional **--assets DIR** on import to copy verified files to immutable project objects. Missing files remain unresolved. Changed or unsafe files stop the transfer. An unavailable asset is never sought under a coincidentally matching project path. To transfer missing bytes later, import the original file again with a complete asset root. Every generation retains its upstream output roles, digests and original relative locators, even for header-only evidence. An explicit unresolved locator always reports missing. The strongest known length applies across aliases of the same digest. Each generation carries a distinct attempt and revision. A pin can only refer to earlier generations or a separate input. Editing a native file or snapshot never updates canonical values.

## Project upgrade and recovery

Start with a separate backup, using the previous installed client for an older project if needed. Stop active or uncertain work and cancel outstanding queue entries before backup. Preserve the original. Work on a restored copy.

~~~bash
wedge project backup "$ORIGINAL" "$SEALED_BACKUP"
wedge project restore "$SEALED_BACKUP" "$COPY"
wedge metadata migrate "$COPY" --preview
wedge metadata migrate "$COPY"
wedge metadata project "$COPY"
wedge metadata project "$COPY" --revision "$REVISION" --series "$SERIES"
wedge metadata recover "$COPY"
~~~

The ordinary, locally managed and scheduled schema versions 3, 4 and 5 become 6, 7 and 8. Earlier versions still use the existing base migration. The preview works on a read-only connection. Writing scientific results activates the extension on first publication. The added tables and previous scientific revisions are populated transactionally. No ID, attempt log, pin, previous metadata or artifact is rewritten. Historical preparations without a job and exercise-only probe attempts have no job snapshot. Unrecognized historical product types block migration. The previous client rejects the new schema. Return to the separate original for old-client access. Follow the master’s existing ownership rules for managed projects.

The new tables are science_jobs, science_members, science_views, science_blocks, science_uses, publications and pending_files. The project indexes by series, stage, revision, section, exposure and tilt order. Equal typed blocks share one payload. Two zlib representations of the same specification and exact uncompressed values are interchangeable for deduplication. Existing snapshots and source digests stay unchanged. Stored JSON, relational fields and numerical checksums must agree. A snapshot is generated only after reloading frozen records. It is staged privately and checked independently of the write connection. The coordinator commits the destination, SHA-256 and pending token with the successful revision, then installs the file without replacing an existing name. The path is OPERATION/JOB/revisions/REVISION/job.wtmd. P1 jobs without browsing folders use Metadata/jobNNN.

After an interruption, use **metadata recover** or an authorized writer. It finishes the exact pending digest. A reader encountering pending work stops. The two-name window after a hard link is accepted only for the same inode. A conflicting destination or changed stage requires investigation and preservation of both copies. Private orphans from uncommitted transactions carry no authority. Use normal job reconciliation on an interrupted attempt before retry. Never drop a job directory to hide an error. A damaged or missing previously published snapshot stays visible as such. A new revision cannot replace it. A sealed backup and restore check the canonical rows, managed assets and each metadata snapshot.

## Wire format 1

SQLite application_id 0x57544D44, user_version 1, 4096-byte pages, rollback journal mode, closed without journal, WAL or SHM. UTF-8 documents are compact sorted-key JSON with unescaped Unicode, no duplicate keys and no nonfinite numbers. All fields, including empty tuples and explicit nulls, are serialized. Version 1 rejects unexpected schema objects, fields and versions. A full artifact is bounded at 512 MiB, 4096 members, 64 MiB of header and member documents, 65536 blocks, 16 MiB per document or decoded block and 256 MiB decoded arrays in total.

| Table | Meaning |
|---|---|
| header | Exactly one row, singleton 1. The document has format wedge.job-metadata/1, provenance and ordered members. The sha256 column covers the document’s UTF-8 bytes. |
| member | Primary key series and document with schema_id wedge.series/1. Each corresponding header entry holds the series and document SHA-256. The missing list records absent members with a code and reason. |
| block | Primary key id, JSON spec and BLOB data. The key hashes the compact sorted spec with JSON ASCII escapes. The spec carries wedge.array/1, dtype, shape, axes, unit, encoding and SHA-256 of the uncompressed C-order bytes. |

Numerical payloads use raw bytes or a single bounded zlib stream. Valid dtypes are <f8, <f4, <i8, <i4, <u4, <u2 and |u1. The less-than prefix means little endian. The CLI JSON export has header, members keyed by series and blocks keyed by id. Decode **base64** to recover the exact stored BLOB, then follow the **spec** encoding. Preserve original precision and order. See [independent example](../../../scripts/stage4/read_wtmd.py) for checks and evaluation. It expects an already validated file and trusted digest.

~~~bash
python scripts/stage4/read_wtmd.py job.wtmd --sha256 "$EXPECTED" --series P1 --view e00 --xy 54.25 36.5
~~~

## Scientific semantics

The [typed records](../../../src/wedgetomo/science.py) and [numerical routines](../../../src/wedgetomo/fields.py) define the versioned profile.

- Each member carries an independent view ledger. Sections and tilt ranks start at zero. Acquisition ranks retain original identifiers and need only be unique when known. Equal angles can have distinct IDs. Excluded exposures remain in the dose ledger. The incoming dose may be unknown. Do not infer zero. Separate stack_ids, aligned_ids and projection_ids record original stack order, aligned stack order and included projection order. An empty projection_ids uses the included section order.
- Frame identity is the movie ID plus a zero-based frame index. Uniform groups are half-open with a final shortened interval. Group doses, if known, sum to the exposure. Use uniform_e_A2 for a constant dose per frame or dose_e_A2 for a vector of group doses. The MDOC tolerance of one part in 100,000 applies to each prior-dose increment against the intervening exposure sum. A preparation may recover confirmed doses from its pinned acquisition or its verified MDOC when the source and view identities agree. Gain records distinguish operation, transpose and flips. The acquisition record keeps the original detector dimensions, sampling and provenance, binning, sampling after preparation and nominal axis. A detector window declares crop start, extent, flips and binning in that order. Legacy records with no confirmed crop or flip convention have no inferred window. With no resampling or window the detector dimensions must equal prepared dimensions multiplied by the binning factor. MDOC defocus readouts retain their reported sign after conversion from µm to Å.
- Detector axes increase with stored columns and rows. Pixel centers use (N−1)/2. The physical specimen is right handed. The single-axis projection of (x,y,z) in Å is (x cos θ + z sin θ,y). Store the 2 × 4 row-major affine projection separately from the fitted mapping. Tilt angles are degrees. A known zero model carries actual coefficients. Unknown and absent are separate states.
- In the forward rigid mapping, subtract the source center and multiply by its pitch, rotate, add the shift in target pixels times target pitch, then add any local displacement in Å evaluated at the original physical point. Divide by target pitch and add its center. Local knots are ordered y, x, xy with a declared start and spacing. Interpolate bilinearly on the closed rectangle. Reject extrapolation and undefined local inversion. A resampled image must never receive the same transform again. An estimated fit with the original stack is still usable before any resampling. Fit descriptors include producer, method and evidence roles. For the global-rigid-fixed-tilts model, the nominal and effective angle must agree. The rotation must equal the negative of the declared fit axis to within 2e−6 per matrix coefficient. Native observations that were never decoded remain a stated gap. For historical centered reframing the verified record or the matching preparation supplies the source grid. When that grid cannot be recovered, unlocated preserves the reported rigid coefficients by view. These coefficients are unavailable for point transformations.
- A motion trajectory records corrective displacement in Å, axes time, y, x, xy, knot counts, origin and spacing in group coordinates and detector Å. Discrete samples and clamped spline coefficients are distinct. Track rows contain integer-valued track and view indices, u and v in the named pixel frame, and optional confidence. Preserve the residual definition. Quality metrics identify method, units, population, sample count and any known uncertainty.
- Optics record voltage in kV, Cs in mm, amplitude contrast as a fraction, and separate specimen and defocus hand. Positive U and V defocus denote underfocus in Å. The U direction is measured from positive column toward positive row modulo 180°. Phase is in radians. Gradients are Å per Å. Requested, estimated, applied and unknown treatments are distinct, in recorded order and by output branch. Preserve unweighted assets when applying dose weights. Distinct branch files can have the same digest, for example at zero dose. Their source identities stay separate even when their bytes are missing.
- Volume shape, voxel pitch and origin use XYZ. Signed axes_crs map increasing column, row and section to the three physical axes, numbered 1 to 3. Origin is the first voxel center. Keep included IDs, parent digests, algorithm, filter and any available half-set identities. Keep producer and weighting descriptions separate from the algorithm and filter. A linked reconstruction must identify the input pixel digest, including the aligned stack whenever the alignment has been applied. Associated reconstructions are tied to the original aligned stack and projection list. A new exclusion cannot inherit their validity. A standalone map can lack all projection evidence. Reference and mask records keep their reported grids and density metadata. Associated measured-v1 volumes retain the aligned detector XY dimensions and pitch. P1 control volumes retain known filter settings, input directives, landmark and voxel checks. A legacy filter with no verified definition stays unknown.
- Provenance includes the source identity, operation, adapter, producer builds, wrapper chain, environment digest, native arguments, resources, requested and effective values, conversion verdict, losses, pinned parents and output hashes. Explicit machine paths and credential settings are refused in portable settings and commands, including transferred upstream commands. Treat all imported strings as untrusted text. Review free-form notes before sharing a file. Imported lineage has separate prior identities and pin sets. Historical roles with gaps remain inspectable. A historical verdict cannot substitute for current compatibility checks.
