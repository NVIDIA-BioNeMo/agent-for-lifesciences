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

import {
  useState,
  useEffect,
  useRef,
  useCallback,
  type ChangeEvent,
  type DragEvent,
} from "react";
import {
  PRIMARY_UPLOAD_FORMATS,
  acceptAttribute,
  fileExtension,
  formatBytes,
  isAcceptedFile,
  planUploadBatches,
  storedSummary,
  uploadBatch,
  type StoredArtifact,
  type UploadConfig,
} from "../lib/files";

interface DataUploadModalProps {
  isOpen: boolean;
  onClose: () => void;
  sessionId: string;
  config: UploadConfig;
  /** Called with every file stored by an upload pass, in the order picked. */
  onUploaded: (stored: StoredArtifact[]) => void;
}

type EntryStatus = "pending" | "uploading" | "done" | "error";

interface Entry {
  key: string;
  file: File;
  status: EntryStatus;
  error?: string;
  stored?: StoredArtifact;
}

const entryKey = (file: File) => `${file.name}:${file.size}:${file.lastModified}`;

const UploadIcon = () => (
  <svg
    width="20"
    height="20"
    viewBox="0 0 24 24"
    fill="none"
    stroke="currentColor"
    strokeWidth="2"
    strokeLinecap="round"
    strokeLinejoin="round"
  >
    <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"></path>
    <polyline points="17 8 12 3 7 8"></polyline>
    <line x1="12" y1="3" x2="12" y2="15"></line>
  </svg>
);

const CloseIcon = () => (
  <svg
    width="20"
    height="20"
    viewBox="0 0 24 24"
    fill="none"
    stroke="currentColor"
    strokeWidth="2"
    strokeLinecap="round"
    strokeLinejoin="round"
  >
    <line x1="18" y1="6" x2="6" y2="18"></line>
    <line x1="6" y1="6" x2="18" y2="18"></line>
  </svg>
);

/**
 * Pick or drop data files and store them into the current session.
 *
 * Files are typed by the backend from their extension (falling back to their
 * content), so the label shown here is the extension rather than a promise of
 * the stored type; the stored type is shown once the upload returns.
 */
export default function DataUploadModal({
  isOpen,
  onClose,
  sessionId,
  config,
  onUploaded,
}: DataUploadModalProps) {
  const [entries, setEntries] = useState<Entry[]>([]);
  const [isDragging, setIsDragging] = useState(false);
  const [isUploading, setIsUploading] = useState(false);
  const [progress, setProgress] = useState<{ done: number; total: number } | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  const close = useCallback(() => {
    if (isUploading) return;
    setEntries([]);
    setProgress(null);
    onClose();
  }, [isUploading, onClose]);

  useEffect(() => {
    if (!isOpen) return;
    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") close();
    };
    document.addEventListener("keydown", handleKeyDown);
    return () => document.removeEventListener("keydown", handleKeyDown);
  }, [isOpen, close]);

  const addFiles = useCallback(
    (files: File[]) => {
      setEntries((current) => {
        const seen = new Set(current.map((entry) => entry.key));
        const added: Entry[] = [];
        for (const file of files) {
          const key = entryKey(file);
          if (seen.has(key)) continue;
          seen.add(key);
          if (!isAcceptedFile(file.name, config)) {
            added.push({
              key,
              file,
              status: "error",
              error: `Unsupported file type${
                fileExtension(file.name) ? ` .${fileExtension(file.name)}` : ""
              }.`,
            });
          } else if (file.size > config.max_file_bytes) {
            added.push({
              key,
              file,
              status: "error",
              error: `Over the ${formatBytes(config.max_file_bytes)} per-file limit.`,
            });
          } else if (file.size === 0) {
            added.push({ key, file, status: "error", error: "File is empty." });
          } else {
            added.push({ key, file, status: "pending" });
          }
        }
        return [...current, ...added];
      });
    },
    [config],
  );

  const handleInput = (e: ChangeEvent<HTMLInputElement>) => {
    addFiles(Array.from(e.target.files ?? []));
    // Allow picking the same file again after removing it.
    e.target.value = "";
  };

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
    if (isUploading) return;
    addFiles(Array.from(e.dataTransfer.files));
  };

  const removeEntry = (key: string) => {
    setEntries((current) => current.filter((entry) => entry.key !== key));
  };

  const patchEntries = (keys: Set<string>, patch: (entry: Entry) => Entry) => {
    setEntries((current) =>
      current.map((entry) => (keys.has(entry.key) ? patch(entry) : entry)),
    );
  };

  // Failed entries that only failed in transit are worth retrying; ones the
  // picker rejected outright (type, size, empty) would fail the same way again.
  const isRetryable = (entry: Entry) =>
    entry.status === "pending" ||
    (entry.status === "error" &&
      isAcceptedFile(entry.file.name, config) &&
      entry.file.size > 0 &&
      entry.file.size <= config.max_file_bytes);

  const sendable = entries.filter(isRetryable);

  const handleUpload = async () => {
    if (sendable.length === 0 || !sessionId) return;
    const { batches } = planUploadBatches(
      sendable.map((entry) => ({ entry, size: entry.file.size })),
      config,
    );

    setIsUploading(true);
    setProgress({ done: 0, total: batches.length });
    const stored: StoredArtifact[] = [];

    for (const [index, planned] of batches.entries()) {
      const batch = planned.map((item) => item.entry);
      const keys = new Set(batch.map((entry) => entry.key));
      patchEntries(keys, (entry) => ({ ...entry, status: "uploading", error: undefined }));
      try {
        const result = await uploadBatch(
          sessionId,
          batch.map((entry) => entry.file),
        );
        const byKey = new Map(batch.map((entry, i) => [entry.key, result[i]]));
        patchEntries(keys, (entry) => ({
          ...entry,
          status: "done",
          stored: byKey.get(entry.key),
        }));
        stored.push(...result);
      } catch (err) {
        const message = err instanceof Error ? err.message : String(err);
        patchEntries(keys, (entry) => ({ ...entry, status: "error", error: message }));
      }
      setProgress({ done: index + 1, total: batches.length });
    }

    setIsUploading(false);
    if (stored.length > 0) onUploaded(stored);
    const nothingLeftBehind = entries.every(
      (entry) => entry.status === "done" || isRetryable(entry),
    );
    if (stored.length === sendable.length && nothingLeftBehind) {
      setEntries([]);
      setProgress(null);
      onClose();
    }
  };

  if (!isOpen) return null;

  const pendingCount = sendable.length;

  return (
    <div
      className="modal-backdrop"
      onClick={(e) => {
        if (e.target === e.currentTarget) close();
      }}
    >
      <div className="modal-container data-upload-modal">
        <div className="modal-header">
          <div className="modal-title">
            <UploadIcon />
            <h2>Upload data</h2>
          </div>
          <button
            className="modal-close-btn"
            onClick={close}
            disabled={isUploading}
            title="Close"
            type="button"
          >
            <CloseIcon />
          </button>
        </div>

        <div className="modal-body">
          <div
            className={`skill-dropzone ${isDragging ? "dragging" : ""}`}
            onDragOver={(e) => {
              e.preventDefault();
              setIsDragging(true);
            }}
            onDragLeave={() => setIsDragging(false)}
            onDrop={handleDrop}
          >
            <UploadIcon />
            <p className="skill-dropzone-title">Drag &amp; drop files here</p>
            <p className="skill-dropzone-hint">
              {PRIMARY_UPLOAD_FORMATS.join(", ")} and other structure, molecule
              and sequence formats. Up to {formatBytes(config.max_file_bytes)} per
              file.
            </p>
            <div className="skill-dropzone-actions">
              <button
                type="button"
                className="modal-btn secondary"
                onClick={() => inputRef.current?.click()}
                disabled={isUploading}
              >
                Choose files
              </button>
            </div>
            <input
              ref={inputRef}
              type="file"
              multiple
              accept={acceptAttribute(config) || undefined}
              style={{ display: "none" }}
              onChange={handleInput}
            />
          </div>

          {entries.length > 0 && (
            <ul className="upload-file-list">
              {entries.map((entry) => (
                <li key={entry.key} className={`upload-file upload-file-${entry.status}`}>
                  <span className="upload-file-type">
                    {(entry.stored?.data_type || fileExtension(entry.file.name) || "?").toUpperCase()}
                  </span>
                  <span className="upload-file-main">
                    <span className="upload-file-name" title={entry.file.name}>
                      {entry.file.name}
                    </span>
                    <span className="upload-file-detail">
                      {entry.status === "done" && entry.stored
                        ? storedSummary(entry.stored)
                        : entry.status === "error"
                          ? entry.error
                          : entry.status === "uploading"
                            ? "Uploading..."
                            : formatBytes(entry.file.size)}
                    </span>
                  </span>
                  {entry.status !== "uploading" && entry.status !== "done" && (
                    <button
                      type="button"
                      className="upload-file-remove"
                      onClick={() => removeEntry(entry.key)}
                      disabled={isUploading}
                      title="Remove"
                    >
                      <CloseIcon />
                    </button>
                  )}
                </li>
              ))}
            </ul>
          )}
        </div>

        <div className="modal-footer">
          {progress && isUploading && (
            <span className="upload-progress">
              <span className="loading-spinner"></span>
              Request {Math.min(progress.done + 1, progress.total)} of {progress.total}
            </span>
          )}
          <button
            type="button"
            className="modal-btn secondary"
            onClick={close}
            disabled={isUploading}
          >
            {entries.some((entry) => entry.status === "done") ? "Done" : "Cancel"}
          </button>
          <button
            type="button"
            className="modal-btn primary"
            onClick={handleUpload}
            disabled={isUploading || pendingCount === 0 || !sessionId}
          >
            {isUploading
              ? "Uploading..."
              : `Upload${pendingCount > 0 ? ` ${pendingCount} file${pendingCount === 1 ? "" : "s"}` : ""}`}
          </button>
        </div>
      </div>
    </div>
  );
}
