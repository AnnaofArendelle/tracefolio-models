# bounded-raster-v1

The capability `runtime.json.pack.capabilities = ["bounded-raster-v1"]` binds the
following request and receipt contract to the exact installed worker bytes.
Old input schema 2 and existing caption requests remain supported. They retain
their 16 MP decoded-source limit and EXIF behavior. The supervisor resolves the
new direction policy once and passes an explicit direction; the worker does not
guess that every malformed EXIF field means orientation 1.

## Short-lived preparation

Send the normal schema 1 protocol envelope with `module: "image-prepare"` and:

```json
{
  "staging": "/private/attempt",
  "source": {"path": "source", "sha256": "<original SHA256>"},
  "orientation_override": 1,
  "policy": "bounded-raster-v1"
}
```

The process rejects `--session`. It loads no recognition model. The supervisor
reaps it before starting recognition, using a 768 MiB process-group RSS
threshold, 120 second startup/idle deadlines and a 5 second exit deadline.

Inputs are JPEG or PNG, greater than 16,000,000 and at most 32,000,000 pixels,
at most 16,384 pixels on either axis and 128 MiB on disk. Smaller images retain
the previous path. Preparation uses the bundled Pillow and LANCZOS resize to
`floor(W*r), floor(H*r)`, each at least one pixel, with
`r = sqrt(16,000,000 / (W*H))`. Non-RGB images first convert to RGB with the
existing worker's alpha and color conversion behavior. Each full-sized image
is closed before the next stage. EXIF direction is applied after resizing.
The fixed `prepared.png` output is created exclusively, without inherited
metadata, at PNG compression level 1 and with a 64 MiB output limit.

The worker emits acknowledged `ready` and `artifact` events, then `done` and
exits. Ready is `{"module":"image-prepare","policy":"bounded-raster-v1"}`.
The artifact is `{"module":"image-prepare","result":R}`. R has exactly:

```json
{
  "policy": "bounded-raster-v1",
  "path": "prepared.png",
  "bytes": 12345,
  "sha256": "<prepared PNG SHA256>",
  "source_sha256": "<original SHA256>",
  "source_width": 4220,
  "source_height": 6420,
  "orientation": 1,
  "width": 3243,
  "height": 4933,
  "scale_x": 1.301264261486278,
  "scale_y": 1.301439286438273
}
```

The example dimensions are exact; scale values are computed from actual
original display size divided by actual prepared display size. Directions 5–8
swap the displayed axes. The original CAS object is never replaced.

## Recognition

OCR, objects and pose use input schema 3, adding mandatory fields
`image_input_policy: "bounded-raster-v1"`, `prepared_image: R | null` and
`orientation_override: 1..8`. For prepared input, `source` identifies
`prepared.png`, and `orientation_override` must be 1. For an original image at
or below 16 MP, prepared_image is null and the resolved original direction is
used. Description adds the same policy and receipt fields to its existing
image request, without changing PDF requests.

All crop, unit and manual correction coordinates remain in the original
display space. A prepared crop samples its exact floating-point bounds with
LANCZOS; its dimensions use ceiling after per-axis scaling, limited by the
prepared full-image dimensions. Manual correction composes this scale with
the original correction matrix and the original corrected tile offset.
The worker returns OCR polygons and candidates, object boxes, pose points,
parent boxes and pose transform values in original crop-local display pixels.
Width, height and EXIF direction retain their old wire meaning. The supervisor
must not apply a second resize transformation.

OCR processing records actual model-input and detector dimensions, includes
`prepared_image: R`, and uses `reduced_resolution_text_crops` or
`reduced_resolution_manually_corrected_text_crops`. Objects/pose and captions
include optional top-level `prepared_image: R`. Descriptions retain their
384-pixel thumbnail and final JPEG image digest. Small images and legacy
requests omit these new output fields.

Every new-policy OCR result also includes `processing.image_input_policy`;
objects, pose and descriptions include top-level `image_input_policy`. These
fields are present for small original images as well as prepared images. Legacy
requests omit the policy marker, preserving their earlier result shape.

These receipts record scale and provenance, not recognition accuracy. Original
frozen tasks, failures and raw results are not rewritten when new tasks use
this capability.
