# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Where large artifact bytes live (ADR 0002, as amended).

Only the *location* of bytes is pluggable. ``data_artifacts`` stays the
catalogue and ``SessionScopedStorage`` the only way to reach an artifact; a row
whose ``storage_uri`` is set keeps its bytes in a backend here instead of in
``content``. Holding a URI grants nothing.

Lifetime stays session-scoped and ephemeral: every key sits under
``sessions/{session_id}/``, the reset (``python -m api.db.reset``) deletes that
prefix, and a sweeper deletes anything older than AEVOM_BLOB_MAX_AGE_HOURS.

Backends:
- ``s3``: any S3-compatible endpoint (SeaweedFS in the dev stack).
- ``memory``: in-process, for tests and harnesses.
- none (the default, AEVOM_BLOB_BACKEND unset or "db"): everything stays in
  Postgres, as before this module existed.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time
from typing import AsyncIterator, Optional, Protocol

logger = logging.getLogger(__name__)

DEFAULT_CHUNK = 1024 * 1024

# Types that always live in the blob store when one is configured: trajectory
# and simulation-state files, which are large by nature.
ALWAYS_BLOB_TYPES = frozenset({"dcd", "xtc", "openmm_state", "openmm_system", "mtz", "ccp4"})


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


BLOB_MIN_BYTES = _env_int("AEVOM_BLOB_MIN_BYTES", 8 * 1024 * 1024)
MAX_INMEMORY_BYTES = _env_int("AEVOM_MAX_INMEMORY_BYTES", 64 * 1024 * 1024)
BLOB_MAX_AGE_HOURS = _env_int("AEVOM_BLOB_MAX_AGE_HOURS", 72)


def blob_key(session_id: Optional[str], reference: str) -> str:
    return f"sessions/{session_id or '_shared'}/{reference}"


class BlobBackend(Protocol):
    scheme: str

    async def ensure_ready(self) -> None: ...

    def uri_for(self, key: str) -> str: ...

    async def put(self, key: str, data: bytes) -> str: ...

    def open(self, uri: str, byte_range: Optional[tuple[int, int]] = None) -> AsyncIterator[bytes]: ...

    async def size(self, uri: str) -> Optional[int]: ...

    async def delete(self, uri: str) -> None: ...

    async def delete_prefix(self, prefix: str) -> int: ...

    def presign_put(self, key: str, expires_s: int = 3600) -> str: ...

    def presign_get(self, key: str, expires_s: int = 3600) -> str: ...

    async def list_older_than(self, prefix: str, age_s: int) -> list[str]: ...


class MemoryBlobs:
    """Blobs in a dict; ``presign_put`` URLs are not reachable over HTTP."""

    scheme = "mem"

    def __init__(self):
        self.objects: dict[str, tuple[bytes, float]] = {}

    async def ensure_ready(self) -> None:
        return None

    def uri_for(self, key: str) -> str:
        return f"mem://{key}"

    def _key(self, uri: str) -> str:
        return uri.removeprefix("mem://")

    async def put(self, key: str, data: bytes) -> str:
        self.objects[key] = (bytes(data), time.time())
        return self.uri_for(key)

    async def open(self, uri: str, byte_range: Optional[tuple[int, int]] = None) -> AsyncIterator[bytes]:
        data, _ = self.objects[self._key(uri)]
        if byte_range is not None:
            data = data[byte_range[0] : byte_range[1] + 1]
        for start in range(0, len(data), DEFAULT_CHUNK):
            yield data[start : start + DEFAULT_CHUNK]

    async def size(self, uri: str) -> Optional[int]:
        entry = self.objects.get(self._key(uri))
        return len(entry[0]) if entry else None

    async def delete(self, uri: str) -> None:
        self.objects.pop(self._key(uri), None)

    async def delete_prefix(self, prefix: str) -> int:
        doomed = [key for key in self.objects if key.startswith(prefix)]
        for key in doomed:
            del self.objects[key]
        return len(doomed)

    def presign_put(self, key: str, expires_s: int = 3600) -> str:
        return f"memory-presigned://{key}"

    def presign_get(self, key: str, expires_s: int = 3600) -> str:
        return f"memory-presigned-get://{key}"

    async def list_older_than(self, prefix: str, age_s: int) -> list[str]:
        cutoff = time.time() - age_s
        return [self.uri_for(k) for k, (_, t) in self.objects.items() if k.startswith(prefix) and t < cutoff]


class S3Blobs:
    """An S3-compatible bucket, through boto3 (calls run in worker threads).

    Path-style addressing, so a plain hostname such as ``s3:8333`` works
    without wildcard DNS. Presigned URLs are signed for the endpoint as given,
    so whoever uses one (the md service) must reach the store by that name.
    """

    scheme = "s3"

    def __init__(self, endpoint: str, bucket: str, access_key: str, secret_key: str, region: str = "us-east-1"):
        import boto3
        from botocore.config import Config

        self.bucket = bucket
        self._client = boto3.client(
            "s3",
            endpoint_url=endpoint,
            aws_access_key_id=access_key,
            aws_secret_access_key=secret_key,
            region_name=region,
            config=Config(signature_version="s3v4", s3={"addressing_style": "path"},
                          retries={"max_attempts": 3, "mode": "standard"}),
        )
        self._ready = False

    def uri_for(self, key: str) -> str:
        return f"s3://{self.bucket}/{key}"

    def _key(self, uri: str) -> str:
        prefix = f"s3://{self.bucket}/"
        if not uri.startswith(prefix):
            raise ValueError(f"{uri} is not in bucket {self.bucket}")
        return uri[len(prefix):]

    async def ensure_ready(self) -> None:
        if self._ready:
            return
        from botocore.exceptions import ClientError

        def ensure() -> None:
            try:
                self._client.head_bucket(Bucket=self.bucket)
            except ClientError:
                self._client.create_bucket(Bucket=self.bucket)
            # Backstop for the sweeper (which needs a running API): the store
            # itself expires session objects a day after the sweeper would.
            days = -(-BLOB_MAX_AGE_HOURS // 24) + 1
            try:
                self._client.put_bucket_lifecycle_configuration(
                    Bucket=self.bucket,
                    LifecycleConfiguration={"Rules": [{
                        "ID": "aevom-sessions-backstop",
                        "Status": "Enabled",
                        "Filter": {"Prefix": "sessions/"},
                        "Expiration": {"Days": days},
                    }]},
                )
            except ClientError as exc:
                logger.warning("Blob store refused a lifecycle rule (%s); relying on the sweeper alone", exc)

        await asyncio.to_thread(ensure)
        self._ready = True

    async def put(self, key: str, data: bytes) -> str:
        await asyncio.to_thread(self._client.put_object, Bucket=self.bucket, Key=key, Body=data)
        return self.uri_for(key)

    async def open(self, uri: str, byte_range: Optional[tuple[int, int]] = None) -> AsyncIterator[bytes]:
        kwargs = {"Bucket": self.bucket, "Key": self._key(uri)}
        if byte_range is not None:
            kwargs["Range"] = f"bytes={byte_range[0]}-{byte_range[1]}"
        response = await asyncio.to_thread(self._client.get_object, **kwargs)
        body = response["Body"]
        try:
            while True:
                chunk = await asyncio.to_thread(body.read, DEFAULT_CHUNK)
                if not chunk:
                    break
                yield chunk
        finally:
            body.close()

    async def size(self, uri: str) -> Optional[int]:
        from botocore.exceptions import ClientError

        try:
            head = await asyncio.to_thread(self._client.head_object, Bucket=self.bucket, Key=self._key(uri))
        except ClientError:
            return None
        return int(head["ContentLength"])

    async def delete(self, uri: str) -> None:
        await asyncio.to_thread(self._client.delete_object, Bucket=self.bucket, Key=self._key(uri))

    def _keys(self, prefix: str, older_than: Optional[float] = None) -> list[str]:
        keys = []
        paginator = self._client.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=self.bucket, Prefix=prefix):
            for item in page.get("Contents", []):
                if older_than is None or item["LastModified"].timestamp() < older_than:
                    keys.append(item["Key"])
        return keys

    async def delete_prefix(self, prefix: str) -> int:
        def delete_all() -> int:
            keys = self._keys(prefix)
            for start in range(0, len(keys), 1000):
                batch = [{"Key": k} for k in keys[start : start + 1000]]
                self._client.delete_objects(Bucket=self.bucket, Delete={"Objects": batch, "Quiet": True})
            return len(keys)

        return await asyncio.to_thread(delete_all)

    def presign_put(self, key: str, expires_s: int = 3600) -> str:
        return self._client.generate_presigned_url(
            "put_object", Params={"Bucket": self.bucket, "Key": key}, ExpiresIn=expires_s
        )

    def presign_get(self, key: str, expires_s: int = 3600) -> str:
        return self._client.generate_presigned_url(
            "get_object", Params={"Bucket": self.bucket, "Key": key}, ExpiresIn=expires_s
        )

    async def list_older_than(self, prefix: str, age_s: int) -> list[str]:
        cutoff = time.time() - age_s
        keys = await asyncio.to_thread(self._keys, prefix, cutoff)
        return [self.uri_for(k) for k in keys]


_backend: Optional[BlobBackend] = None
_configured = False


def configured_blob_backend() -> Optional[BlobBackend]:
    """The deployment's blob backend, or None to keep every artifact in Postgres."""
    global _backend, _configured
    if _configured:
        return _backend
    kind = os.environ.get("AEVOM_BLOB_BACKEND", "db").strip().lower()
    if kind == "s3":
        missing = [n for n in ("AEVOM_S3_ENDPOINT", "AEVOM_S3_BUCKET", "AEVOM_S3_ACCESS_KEY", "AEVOM_S3_SECRET_KEY")
                   if not os.environ.get(n)]
        if missing:
            raise RuntimeError(f"AEVOM_BLOB_BACKEND=s3 needs {', '.join(missing)}")
        _backend = S3Blobs(
            endpoint=os.environ["AEVOM_S3_ENDPOINT"],
            bucket=os.environ["AEVOM_S3_BUCKET"],
            access_key=os.environ["AEVOM_S3_ACCESS_KEY"],
            secret_key=os.environ["AEVOM_S3_SECRET_KEY"],
            region=os.environ.get("AEVOM_S3_REGION", "us-east-1"),
        )
    elif kind == "memory":
        _backend = MemoryBlobs()
    elif kind in ("db", ""):
        _backend = None
    else:
        raise RuntimeError(f"Unknown AEVOM_BLOB_BACKEND {kind!r}: use db, s3 or memory")
    _configured = True
    return _backend


def set_blob_backend(backend: Optional[BlobBackend]) -> None:
    """Use ``backend`` from now on (tests and harnesses)."""
    global _backend, _configured
    _backend = backend
    _configured = True


def reset_blob_backend() -> None:
    """Forget the chosen backend, so the next call reads the environment again."""
    global _backend, _configured
    _backend = None
    _configured = False
