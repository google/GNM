# GNM Fitter Sample Media (Synthetic GenAI)

This directory contains synthetic portrait videos and extracted frames generated
with Google Veo for demonstrating and testing GNM 2D landmark prediction, 3D
mesh regression, iterative fitting, and OpenXR blendshape conversion across
single-image, multi-image same-person, and video-tracking scenarios.

## License

The media files in this directory are licensed under the **Apache License,
Version 2.0** (matching the repository root `LICENSE`).

- **Attribution:** Google LLC (GNM Team)
- **Content Note:** All subjects are AI-generated synthetic faces (no
  real-person PII or third-party stock-media restrictions).

## Directory Layout

- `video/set_01/clip_01.mp4` – `video/set_04/clip_01.mp4`: Four 10-second
  synthetic facial-expression portrait clips (`384x480`, `10 fps`, `100`
  frames).
- `single_image/image_01.jpg` – `image_04.jpg`: Representative single frames
  (frame `15`) extracted from `video/set_01` – `video/set_04`.
- `same_person_images/set_01/` & `set_02/`: Four diverse-expression frames
  (frames `10`, `35`, `65`, `90`) extracted from `video/set_01/clip_01.mp4` and
  `video/set_02/clip_01.mp4`.

Load any bundled sample directly via `sample_data_loader.load_sample(...)`
(for example, `"single_image/image_01.jpg"`, `"same_person_images/set_01"`, or
`"video/set_01/clip_01.mp4"`).

## Provenance & Encoding Specifications

- **Generator Model:** Google Veo (`9:16` vertical aspect ratio)
- **Raw Generation Output:** `720x1280`, `24 fps`, `10.0 s` (`240` frames)
- **Post-Processing (`ffmpeg`):**
  - Filtergraph: `crop=720:900:0:10,scale=384:480:flags=lanczos,fps=10`
  - Codec / Container: MP4 (`H.264` / `libx264`, `yuv420p`, `crf=14`, `-an` no
    audio, `+faststart`)
  - Final Specs: `384x480`, `10 fps`, `10.0 s` (`100` frames per clip, video-only)

## Source Video Manifest & Prompts

### 1. `video/set_01/clip_01.mp4` (smile & tongue)

- **Size:** `1,038,051` bytes (~0.99 MiB)
- **SHA-256:**
  `d956a3e23cd7ead4bb032182ff119a0dbf415ed803c93e6246f96b3c85bcc9e3`
- **Prompt:**
  > Close-up vertical selfie portrait of a cheerful young woman looking directly
  > into the camera in bright natural indoor light, blinking, raising eyebrows
  > in surprise, then sticking out her tongue playfully and wagging it left and
  > right, then giving a big toothy smile, sharp focus on her face, steady
  > camera

### 2. `video/set_02/clip_01.mp4` (frown, wink & tongue)

- **Size:** `1,198,642` bytes (~1.14 MiB)
- **SHA-256:**
  `69db0a093568a01890af4e23d10c3853a9cd1d22f852ec1437dd6a094f2a48b7`
- **Prompt:**
  > Close-up vertical selfie portrait of an expressive Black man in his 40s with
  > short curly hair and subtle stubble looking directly into a webcam in warm
  > natural indoor light, furrowing his eyebrows in a deep frown, then winking
  > one eye with puffed cheeks and blowing out air, then playfully sticking his
  > tongue out to the side, then breaking into a big laugh, sharp focus on
  > face, steady camera

### 3. `video/set_03/clip_01.mp4` (yawn, scrunch & tongue)

- **Size:** `981,552` bytes (~0.94 MiB)
- **SHA-256:**
  `de9e5a2e562ea67d542d807e345967a6355f0b3bb501c1a22353d946722c59c5`
- **Prompt:**
  > Close-up vertical selfie portrait of an expressive East Asian man in his
  > late 20s looking directly into a webcam in bright daylight, opening his
  > mouth wide in a huge yawn and surprised jaw drop, then wrinkling his nose in
  > a goofy scrunch, then sticking his tongue far out trying to curl it up and
  > down, then flashing an asymmetric smirk and warm smile, sharp focus on face,
  > steady camera

### 4. `video/set_04/clip_01.mp4` (pucker, wink & smile)

- **Size:** `1,175,821` bytes (~1.12 MiB)
- **SHA-256:**
  `048f054b804fb68205739d21621ea324876a7bc59ee4731bbce05717edaf3940`
- **Prompt:**
  > Close-up vertical selfie portrait of an expressive South Asian woman in her
  > 30s with dark wavy hair looking directly into a webcam in soft studio
  > daylight, making an exaggerated puckered kiss face, then sucking her cheeks
  > and lips inward, then sticking her tongue out playfully and winking, then
  > giving a bright expressive smile with raised eyebrows, sharp focus on face,
  > steady camera
