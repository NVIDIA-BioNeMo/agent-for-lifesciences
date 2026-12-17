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

"""Backend-proxied PubChem and RCSB CCD lookups for zero-egress sandboxes."""

import json
import urllib.error
import urllib.request
from typing import Any, Optional

from .errors import AevomError


class ClientExternalMixin:
    """PubChem and RCSB CCD lookups routed through ``/api/sandbox/*``."""

    _session_token: str
    _backend_url: str
    _allowed_refs: set[str]

    def lookup_ccd_code(self, molecule_name: str) -> Optional[str]:
        """Look up the PDB Chemical Component Dictionary (CCD) code for a molecule."""
        if not molecule_name or not molecule_name.strip():
            raise AevomError("Molecule name cannot be empty")

        molecule_name = molecule_name.strip()
        url = f"{self._backend_url}/api/sandbox/rcsb/ccd"
        headers = {
            "X-Sandbox-Session": self._session_token,
            "Content-Type": "application/json",
        }
        request = urllib.request.Request(
            url,
            data=json.dumps({"molecule_name": molecule_name}).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                result = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = ""
            try:
                detail = e.read().decode("utf-8")
            except Exception:
                pass
            raise AevomError(
                f"Failed to query CCD code for '{molecule_name}': HTTP {e.code}. {detail}"
            )
        except urllib.error.URLError as e:
            raise AevomError(f"Network error querying CCD code: {e}")

        if result.get("error"):
            raise AevomError(result["error"])
        if not result.get("found"):
            return None
        return result.get("ccd_code")

    def search_pubchem(self, name: str) -> Optional[dict[str, Any]]:
        """Search PubChem for a molecule by common or IUPAC name."""
        if not name or not name.strip():
            raise AevomError("Molecule name cannot be empty")

        name = name.strip()
        url = f"{self._backend_url}/api/sandbox/pubchem/search"
        headers = {
            "X-Sandbox-Session": self._session_token,
            "Content-Type": "application/json",
        }
        request = urllib.request.Request(
            url,
            data=json.dumps({"name": name}).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                result = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = ""
            try:
                detail = e.read().decode("utf-8")
            except Exception:
                pass
            raise AevomError(
                f"Error searching PubChem for '{name}': HTTP {e.code}. {detail}"
            )
        except urllib.error.URLError as e:
            raise AevomError(f"Network error searching PubChem for '{name}': {e}")

        if result.get("error"):
            raise AevomError(result["error"])
        if not result.get("found"):
            return None
        return result.get("compound")

    def get_pubchem_properties(self, cid: int) -> Optional[dict[str, Any]]:
        """Get molecular properties from PubChem by Compound ID."""
        if isinstance(cid, bool) or not isinstance(cid, int) or cid <= 0:
            raise AevomError(f"CID must be a positive integer, got: {cid}")

        url = f"{self._backend_url}/api/sandbox/pubchem/properties"
        headers = {
            "X-Sandbox-Session": self._session_token,
            "Content-Type": "application/json",
        }
        request = urllib.request.Request(
            url,
            data=json.dumps({"cid": cid}).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                result = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = ""
            try:
                detail = e.read().decode("utf-8")
            except Exception:
                pass
            raise AevomError(
                f"Error getting PubChem properties for CID {cid}: HTTP {e.code}. {detail}"
            )
        except urllib.error.URLError as e:
            raise AevomError(
                f"Network error getting PubChem properties for CID {cid}: {e}"
            )

        if result.get("error"):
            raise AevomError(result["error"])
        if not result.get("found"):
            return None
        return result.get("properties")

    def download_pubchem_sdf(self, cid: int, name: Optional[str] = None) -> str:
        """Download 3D (or fallback 2D) SDF from PubChem via backend and store it."""
        if isinstance(cid, bool) or not isinstance(cid, int) or cid <= 0:
            raise AevomError(f"CID must be a positive integer, got: {cid}")

        payload: dict[str, Any] = {"cid": cid}
        if name:
            payload["name"] = name

        url = f"{self._backend_url}/api/sandbox/pubchem/sdf"
        headers = {
            "X-Sandbox-Session": self._session_token,
            "Content-Type": "application/json",
        }
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                result = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            detail = ""
            try:
                detail = e.read().decode("utf-8")
            except Exception:
                pass
            raise AevomError(
                f"Failed to download SDF for CID {cid}: HTTP {e.code}. {detail}"
            )
        except urllib.error.URLError as e:
            raise AevomError(f"Network error downloading SDF for CID {cid}: {e}")

        if not result.get("success"):
            raise AevomError(
                result.get("error") or f"Failed to download SDF for CID {cid}"
            )
        reference = result.get("reference")
        if not reference:
            raise AevomError("download_pubchem_sdf did not return a reference")
        self._allowed_refs.add(reference)
        return reference
