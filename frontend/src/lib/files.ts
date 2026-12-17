/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/**
 * Reading browser files and uploading them into a session's storage through
 * POST /api/session/{id}/artifacts, and saving artifacts back out as files
 * through GET /api/storage/artifact/{ref}/file.
 */

export const readFileAsText = (file: File): Promise<string> =>
  new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve((reader.result as string) ?? "");
    reader.onerror = () => reject(reader.error);
    reader.readAsText(file);
  });

export const readFileAsBase64 = (file: File): Promise<string> =>
  new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => {
      const result = reader.result as string;
      // result is a data URL: "data:...;base64,XXXX"
      const comma = result.indexOf(",");
      resolve(comma >= 0 ? result.slice(comma + 1) : result);
    };
    reader.onerror = () => reject(reader.error);
    reader.readAsDataURL(file);
  });

/** The `upload` block of /api/info. */
export interface UploadConfig {
  /** Extensions the backend can type; empty means "let the backend decide". */
  extensions: string[];
  max_file_bytes: number;
  max_request_bytes: number;
  max_files_per_request: number;
}

/** Used when /api/info predates the upload block or could not be fetched. */
export const DEFAULT_UPLOAD_CONFIG: UploadConfig = {
  extensions: [],
  max_file_bytes: 32 * 1024 * 1024,
  max_request_bytes: 128 * 1024 * 1024,
  max_files_per_request: 64,
};

/**
 * The deployed ingress rejects request bodies over 50 MiB, which is tighter
 * than the backend's own request limit once base64 has grown each file by a
 * third. Leaves headroom for the JSON around the payloads.
 */
export const ENCODED_REQUEST_BUDGET = 45 * 1024 * 1024;

/** Formats offered first in the picker; everything else is still accepted. */
export const PRIMARY_UPLOAD_FORMATS = ["SDF", "CSV", "PDB", "mmCIF"];

/** What one stored file became, as returned by the artifacts endpoint. */
export interface StoredArtifact {
  reference: string;
  data_type: string;
  size_bytes: number;
  filename?: string | null;
  description?: string | null;
  data_type_source: string;
  /** SDF only: how many records the file holds, each addressable as `${reference}:N`. */
  num_records?: number | null;
  /** SDF only: the table listing a multi-record file's records. */
  manifest_ref?: string | null;
}

/** The detail line for a stored file: its reference, plus its record count when it has several. */
export function storedSummary(stored: StoredArtifact): string {
  const records = stored.num_records ?? 0;
  return records > 1 ? `${stored.reference} - ${records} records` : stored.reference;
}

export function fileExtension(name: string): string {
  const dot = name.lastIndexOf(".");
  return dot > 0 ? name.slice(dot + 1).toLowerCase() : "";
}

export function isAcceptedFile(name: string, config: UploadConfig): boolean {
  return (
    config.extensions.length === 0 ||
    config.extensions.includes(fileExtension(name))
  );
}

/** Value for an `<input type="file" accept>`; empty accepts anything. */
export function acceptAttribute(config: UploadConfig): string {
  return config.extensions.map((ext) => `.${ext}`).join(",");
}

export function base64Size(bytes: number): number {
  return 4 * Math.ceil(bytes / 3);
}

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export interface UploadPlan<T> {
  /** Requests to send, in order; files keep the order they were given in. */
  batches: T[][];
  /** Files over the per-file limit, which no request could carry. */
  tooLarge: T[];
}

/**
 * Split files into requests that fit every ceiling between the browser and
 * storage: the ingress body limit on the encoded payload, and the backend's
 * per-request byte and count limits on the decoded one.
 */
export function planUploadBatches<T extends { size: number }>(
  files: T[],
  config: UploadConfig,
  encodedBudget: number = ENCODED_REQUEST_BUDGET,
): UploadPlan<T> {
  const batches: T[][] = [];
  const tooLarge: T[] = [];
  let current: T[] = [];
  let encoded = 0;
  let raw = 0;

  for (const file of files) {
    if (file.size > config.max_file_bytes) {
      tooLarge.push(file);
      continue;
    }
    const size = base64Size(file.size);
    const fits =
      current.length < config.max_files_per_request &&
      encoded + size <= encodedBudget &&
      raw + file.size <= config.max_request_bytes;
    if (current.length > 0 && !fits) {
      batches.push(current);
      current = [];
      encoded = 0;
      raw = 0;
    }
    current.push(file);
    encoded += size;
    raw += file.size;
  }
  if (current.length > 0) batches.push(current);

  return { batches, tooLarge };
}

/** Pull a readable message out of a failed response. */
async function errorMessage(response: Response): Promise<string> {
  if (response.status === 413) {
    return "The upload was too large for the server. Try fewer or smaller files.";
  }
  try {
    const body = (await response.json()) as { detail?: unknown };
    if (typeof body.detail === "string") return body.detail;
    if (Array.isArray(body.detail)) {
      return body.detail
        .map((item) => (item as { msg?: string }).msg ?? String(item))
        .join("; ");
    }
  } catch {
    // Not JSON: fall through to the status line.
  }
  return `Upload failed (${response.status} ${response.statusText})`.trim();
}

/** Store one batch of files into a session and return what each became. */
export async function uploadBatch(
  sessionId: string,
  files: File[],
): Promise<StoredArtifact[]> {
  const artifacts = await Promise.all(
    files.map(async (file) => ({
      filename: file.name,
      content_base64: await readFileAsBase64(file),
      metadata: { source: "chat_upload" },
    })),
  );

  const response = await fetch(
    `/api/session/${encodeURIComponent(sessionId)}/artifacts`,
    {
      method: "POST",
      credentials: "same-origin",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ artifacts }),
    },
  );
  if (!response.ok) throw new Error(await errorMessage(response));

  const data = (await response.json()) as { artifacts: StoredArtifact[] };
  return data.artifacts;
}

/** The `download` block of /api/info: which artifacts the download route serves. */
export interface DownloadConfig {
  /** Storage type to file extension. */
  types: Record<string, string>;
  /** `metadata.format` of a `text` artifact to file extension; other text is not downloadable. */
  text_formats: Record<string, string>;
}

/** Used until /api/info answers: offer nothing the backend has not said it serves. */
export const DEFAULT_DOWNLOAD_CONFIG: DownloadConfig = { types: {}, text_formats: {} };

/** The extension an artifact downloads as, or null when it cannot be downloaded. */
export function downloadExtension(
  artifact: { data_type: string; metadata?: Record<string, unknown> | null },
  config: DownloadConfig,
): string | null {
  const dataType = artifact.data_type.toLowerCase();
  if (dataType === "text") {
    const format = String(artifact.metadata?.format ?? "").trim().toLowerCase();
    return config.text_formats[format] ?? null;
  }
  return config.types[dataType] ?? null;
}

/** Where the browser saves `reference` from; `label` names the file. */
export function artifactFileUrl(reference: string, sessionId: string, label?: string | null): string {
  const params = new URLSearchParams({ session_id: sessionId });
  if (label) params.set("filename", label);
  return `/api/storage/artifact/${encodeURIComponent(reference)}/file?${params.toString()}`;
}

/**
 * Have the browser save a same-origin URL as a file. The route names the file
 * in its Content-Disposition, and the session cookie goes with the request.
 */
export function triggerBrowserDownload(url: string, filename?: string): void {
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename ?? "";
  anchor.rel = "noopener";
  anchor.style.display = "none";
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
}
