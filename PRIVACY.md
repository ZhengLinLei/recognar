# Privacy

Recognar recognises people by their face and clothing. Face and body embeddings are
**biometric data**: in the EU (GDPR art. 9) and many other jurisdictions processing them
to identify people needs a legal basis, usually explicit consent, and a data protection
impact assessment. This document describes what Recognar stores and the controls it
gives you. It is not legal advice: the operator of the robot is responsible for
compliance.

## What is stored

| Data | Where | Contents |
|---|---|---|
| Identity gallery | `gallery.path` (SQLite) | Per identity: gid, domain (person / pet / object), optional label, enrolled flag, first / last seen time. Per sample: the embedding vector, model name, modality, quality, time. |
| Landmark map | `spatial.map_path` (SQLite) | Static / semi-static objects: class, world position, state. No people. |
| Events | your outputs (JSONL, MQTT, WebSocket, ROS 2) | gid, class, label, box, time, position. No embeddings. |

**Never stored:** images, crops, video. The gallery refuses `store_images: true`. An
embedding cannot be turned back into a photo, but it *is* a biometric template: anyone
with the gallery and the same model can check whether a given photo shows a stored person.

**Never sent off the device:** Recognar makes no network connection except to the outputs
you configure, and they carry events, not embeddings. Models are loaded from local files
only; nothing is downloaded at run time (a missing model file is an error). Weights are
fetched only when you run `recognar weights download` (see README, "Models and data").

## Controls

| Control | How |
|---|---|
| Encryption at rest | `gallery.encrypt: true`. Embeddings are encrypted with AES-GCM (256-bit with the generated key); the key comes from the environment variable named by `gallery.key_env` (default `RECOGNAR_KEY`) and is never written to disk by Recognar. Generate one with `python -c "from recognar.privacy.crypto import generate_key; print(generate_key())"`. Without the key the gallery cannot be opened. |
| Retention | `gallery.retention_days: N`. Identities that are **not enrolled** and have not been seen for N days are deleted automatically (checked when the resolver starts and every hour of robot time) or on demand with `recognar gallery purge`. Enrolled identities are kept until deleted. |
| Right of access | `recognar gallery list` shows every stored identity (labels, counts, times; no biometric data). |
| Right to erasure | `recognar gallery delete <gid>...` or `--label "Name"` deletes the identity and all its embeddings. SQLite `secure_delete` is on and the write-ahead log is truncated, so the bytes are overwritten, not just unlinked. The Python API offers `Gallery.delete(gid)`. |
| Consent for named recognition | Nobody is recognised *by name* unless they were enrolled on purpose (`recognar enroll`, with photos you provide). Everyone else only gets an anonymous gid. |
| Anonymous-only mode | `resolver.persistent: false`: people get short-lived tracker ids only and nothing is stored. With `embedders: []` and the persistent resolver, people get a new gid per track and the gallery holds only gids and times, no embeddings. |
| Pets and objects only | List only the classes you need under `classes`; detections of other classes (e.g. `person`) are ignored and never embedded. |

## Recommended set-up for a deployment with people

1. Decide the purpose and legal basis; inform people (signage) where the robot operates.
2. Enrol only people who gave explicit consent; record it outside Recognar.
3. `gallery.encrypt: true` with the key in a secret store or the robot's keyring.
4. `gallery.retention_days` as short as the purpose allows (the server-room scenario uses 30).
5. Restrict file permissions on `gallery.path` to the service user; back it up encrypted.
6. Handle access and erasure requests with `recognar gallery list / delete`.
7. Do not log or publish embeddings; outputs carry gids, labels and boxes only.

## Datasets and models

Public face datasets used for evaluation (LFW) contain biometric data of real people. They
are downloaded only on explicit request, kept under `data/` (ignored by git), used locally,
and never redistributed. Check each model's and dataset's licence before commercial use
(see `docs/modules/person.md`, `docs/modules/pet.md` and `eval/datasets/download.py`).
