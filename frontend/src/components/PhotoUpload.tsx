import { useRef, useState, type ChangeEvent, type DragEvent } from 'react';
import { MAX_PHOTO_BYTES, MAX_PHOTOS, MAX_TOTAL_BYTES } from '../api/client';

export interface SelectedPhoto {
  /** Stable React key; not sent to the backend. */
  key: string;
  file: File;
  previewUrl: string;
}

interface PhotoUploadProps {
  photos: SelectedPhoto[];
  disabled?: boolean;
  /** Called with the files that passed the client-side checks (never empty). */
  onAddFiles: (files: File[]) => void;
  /** Called with a message when some or all candidate files were rejected. */
  onFileError: (message: string) => void;
  onRemove: (key: string) => void;
  onClear: () => void;
}

const ACCEPTED_EXTENSIONS = /\.(jpe?g|png|webp|bmp|gif)$/i;

export function isImageFile(file: File): boolean {
  if (file.type) {
    return file.type.startsWith('image/');
  }
  return ACCEPTED_EXTENSIONS.test(file.name);
}

function isHeic(file: File): boolean {
  return /\.(heic|heif)$/i.test(file.name) || /image\/hei[cf]/i.test(file.type);
}

export function formatFileSize(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export interface PhotoSelectionCheck {
  accepted: File[];
  errors: string[];
}

/**
 * Client-side checks for newly selected files, given the photos already selected:
 * image type (HEIC rejected), 15 MB per photo, at most 10 photos and 80 MB in total.
 */
export function checkNewPhotos(candidates: File[], existing: File[]): PhotoSelectionCheck {
  const accepted: File[] = [];
  const errors: string[] = [];
  let count = existing.length;
  let totalBytes = existing.reduce((sum, f) => sum + f.size, 0);
  let skippedForCount = 0;

  for (const file of candidates) {
    if (isHeic(file)) {
      errors.push(
        `${file.name}: HEIC/HEIF photos are not supported. Please export the photo as JPEG (on iPhone: Settings > Camera > Formats > Most Compatible).`,
      );
      continue;
    }
    if (!isImageFile(file)) {
      errors.push(`${file.name}: not an image. Please upload JPEG or PNG photos.`);
      continue;
    }
    if (file.size > MAX_PHOTO_BYTES) {
      errors.push(`${file.name}: image is larger than 15 MB. Please upload a smaller photo.`);
      continue;
    }
    if (count >= MAX_PHOTOS) {
      skippedForCount += 1;
      continue;
    }
    if (totalBytes + file.size > MAX_TOTAL_BYTES) {
      errors.push(`${file.name}: the photos together would exceed 80 MB.`);
      continue;
    }
    accepted.push(file);
    count += 1;
    totalBytes += file.size;
  }

  if (skippedForCount > 0) {
    errors.push(
      `A lot can have at most ${MAX_PHOTOS} photos; ${skippedForCount} photo${skippedForCount === 1 ? ' was' : 's were'} not added.`,
    );
  }
  return { accepted, errors };
}

export function PhotoUpload({
  photos,
  disabled = false,
  onAddFiles,
  onFileError,
  onRemove,
  onClear,
}: PhotoUploadProps) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const isFull = photos.length >= MAX_PHOTOS;

  const handleCandidates = (list: FileList | null | undefined) => {
    const candidates = list ? Array.from(list) : [];
    if (candidates.length === 0) return;
    const { accepted, errors } = checkNewPhotos(
      candidates,
      photos.map((p) => p.file),
    );
    if (accepted.length > 0) {
      onAddFiles(accepted);
    }
    if (errors.length > 0) {
      onFileError(errors.join(' '));
    }
  };

  const handleInputChange = (e: ChangeEvent<HTMLInputElement>) => {
    handleCandidates(e.target.files);
    e.target.value = '';
  };

  const handleDragOver = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    if (!disabled) {
      setIsDragging(true);
    }
  };

  const handleDragLeave = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
  };

  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
    if (disabled) return;
    handleCandidates(e.dataTransfer.files);
  };

  const openPicker = () => inputRef.current?.click();
  const single = photos.length === 1 ? photos[0] : null;
  const totalBytes = photos.reduce((sum, p) => sum + p.file.size, 0);

  return (
    <div className="space-y-3">
      <div className="flex items-center justify-between">
        <label
          htmlFor="pallet-photo-input"
          className="block text-sm font-medium text-slate-700"
        >
          Pallet stack photos <span className="text-rose-600">*</span>
        </label>
        {photos.length > 0 && (
          <button
            type="button"
            onClick={onClear}
            disabled={disabled}
            className="whitespace-nowrap text-xs font-medium text-slate-600 hover:text-rose-700 disabled:opacity-50"
          >
            {single ? 'Remove photo' : 'Remove all'}
          </button>
        )}
      </div>

      <div
        data-testid="photo-dropzone"
        onDragOver={handleDragOver}
        onDragLeave={handleDragLeave}
        onDrop={handleDrop}
        className={`relative rounded-xl border-2 border-dashed p-4 transition-colors focus-within:ring-2 focus-within:ring-blue-500/40 ${
          isDragging
            ? 'border-blue-500 bg-blue-50'
            : 'border-slate-300 bg-slate-50/70 hover:border-slate-400'
        }`}
      >
        <input
          ref={inputRef}
          id="pallet-photo-input"
          type="file"
          accept="image/*"
          multiple
          disabled={disabled || isFull}
          onChange={handleInputChange}
          className="sr-only"
        />

        {single ? (
          <div className="space-y-3">
            <div className="overflow-hidden rounded-lg border border-slate-200 bg-slate-900/5">
              <img
                src={single.previewUrl}
                alt="Selected pallet stack preview"
                className="max-h-64 w-full object-contain mx-auto"
              />
            </div>
            <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-600">
              <span className="truncate font-medium" title={single.file.name}>
                {single.file.name} ({formatFileSize(single.file.size)})
              </span>
              <button
                type="button"
                onClick={openPicker}
                disabled={disabled}
                className="rounded-md border border-slate-300 bg-white px-2.5 py-1 font-medium text-slate-700 hover:bg-slate-100 disabled:opacity-50"
              >
                Add more photos
              </button>
            </div>
          </div>
        ) : photos.length > 1 ? (
          <div className="space-y-3">
            <ul
              data-testid="photo-thumbnails"
              aria-label="Selected photos"
              className="grid grid-cols-3 gap-2 sm:grid-cols-4"
            >
              {photos.map((p, i) => (
                <li
                  key={p.key}
                  className="group relative overflow-hidden rounded-lg border border-slate-200 bg-slate-900/5"
                >
                  <img
                    src={p.previewUrl}
                    alt={`Photo ${i + 1}: ${p.file.name}`}
                    title={`${p.file.name} (${formatFileSize(p.file.size)})`}
                    className="aspect-square w-full object-cover"
                  />
                  <span className="absolute bottom-1 left-1 rounded bg-slate-900/75 px-1.5 py-0.5 text-[10px] font-semibold text-white">
                    {i + 1}
                  </span>
                  <button
                    type="button"
                    onClick={() => onRemove(p.key)}
                    disabled={disabled}
                    aria-label={`Remove photo ${i + 1} (${p.file.name})`}
                    className="absolute right-1 top-1 flex h-6 w-6 items-center justify-center rounded-full bg-white/90 text-sm font-bold leading-none text-slate-700 shadow hover:bg-rose-50 hover:text-rose-700 disabled:opacity-50"
                  >
                    <span aria-hidden="true">×</span>
                  </button>
                </li>
              ))}
              {!isFull && (
                <li>
                  <button
                    type="button"
                    onClick={openPicker}
                    disabled={disabled}
                    className="flex aspect-square w-full flex-col items-center justify-center rounded-lg border border-dashed border-slate-300 bg-white text-xs font-medium text-slate-600 hover:border-slate-400 hover:bg-slate-100 disabled:opacity-50"
                  >
                    <span className="text-xl leading-none" aria-hidden="true">+</span>
                    Add photos
                  </button>
                </li>
              )}
            </ul>
            <p className="text-xs text-slate-500" data-testid="photo-count">
              {photos.length} of {MAX_PHOTOS} photos · {formatFileSize(totalBytes)}
            </p>
          </div>
        ) : (
          <div className="flex flex-col items-center justify-center py-6 text-center">
            <svg
              className="mb-2 h-9 w-9 text-slate-400"
              fill="none"
              viewBox="0 0 24 24"
              stroke="currentColor"
              aria-hidden="true"
            >
              <path
                strokeLinecap="round"
                strokeLinejoin="round"
                strokeWidth={1.5}
                d="M3 16.5v2.25A2.25 2.25 0 005.25 21h13.5A2.25 2.25 0 0021 18.75V16.5m-13.5-9L12 3m0 0l4.5 4.5M12 3v13.5"
              />
            </svg>
            <p className="text-sm font-medium text-slate-700">
              Drag and drop side-view photos here
            </p>
            <p className="mt-1 text-xs text-slate-500">
              JPEG or PNG, up to 15 MB each, up to {MAX_PHOTOS} photos per lot
            </p>
            <button
              type="button"
              onClick={openPicker}
              disabled={disabled}
              className="mt-3 rounded-lg border border-slate-300 bg-white px-3.5 py-1.5 text-sm font-medium text-slate-700 shadow-sm hover:bg-slate-100 disabled:opacity-50"
            >
              Choose photos
            </button>
          </div>
        )}
      </div>
    </div>
  );
}
